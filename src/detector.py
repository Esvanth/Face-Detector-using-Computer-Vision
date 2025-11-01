import cv2
import numpy as np
import time
class FaceDetector:
    def __init__(self, model_type):
        self.model_type = model_type
        self.detections_log = []
        
        if model_type == "haar":
            self.detector = cv2.CascadeClassifier('../models/haarcascade_frontalface_default.xml')
        elif model_type == "caffe":
            self.net = cv2.dnn.readNetFromCaffe('../models/deploy.prototxt', 
                                              '../models/res10_300x300_ssd_iter_140000.caffemodel')
        elif model_type == "yunet":
            self.detector = cv2.FaceDetectorYN.create(
                '../models/face_detection_yunet_2023mar.onnx',
                "",
                (320, 320),
                0.3,  # Low threshold for minimal false negatives
                0.4,
                5000
            )
    def detect_faces(self, frame):
        confidences = []
        bboxes = []
        if self.model_type == "haar":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            for (x, y, w, h) in faces:
                bboxes.append([x, y, w, h])
                confidences.append(0.8)  # Haar doesn't provide confidence     
        elif self.model_type == "caffe":
            (h, w) = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,                            (300, 300), (104.0, 177.0, 123.0))
            self.net.setInput(blob)
            detections = self.net.forward()
            
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > 0.1:  # Very low threshold
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (startX, startY, endX, endY) = box.astype("int")
                    bboxes.append([startX, startY, endX-startX, endY-startY])
                    confidences.append(float(confidence))          
        elif self.model_type == "yunet":
            height, width = frame.shape[:2]
            self.detector.setInputSize((width, height))
            _, results = self.detector.detect(frame)
            if results is not None:
                for det in results:
                    bbox = det[0:4].astype(np.int32)
                    confidence = det[-1]
                    bboxes.append(bbox)
                    confidences.append(confidence)
        # Log detection for analysis
        for bbox, confidence in zip(bboxes, confidences):
            self.detections_log.append({
                'timestamp': time.time(),
                'bbox': bbox,
                'confidence': confidence,
                'model': self.model_type
            })
        return bboxes, confidences
    def draw_detections(self, frame, bboxes, confidences):
        """Draw bounding boxes and confidence scores on frame"""
        for bbox, confidence in zip(bboxes, confidences):
            x, y, w, h = bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f'{confidence:.2f}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return frame