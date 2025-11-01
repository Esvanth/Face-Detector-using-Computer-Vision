import cv2
import time
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
class FaceDetector:
    def __init__(self, model_type):
        self.model_type = model_type
        if model_type == "haar":
            self.detector = cv2.CascadeClassifier('models/haarcascade_frontalface_default.xml')
        elif model_type == "caffe":
            # Check if Caffe files exist
            if not os.path.exists('models/deploy.prototxt'):
                raise FileNotFoundError("deploy.prototxt not found in models folder")
            if not os.path.exists('models/res10_300x300_ssd_iter_140000.caffemodel'):
                raise FileNotFoundError("res10_300x300_ssd_iter_140000.caffemodel not found in models folder")  
            self.net = cv2.dnn.readNetFromCaffe('models/deploy.prototxt', 
                                              'models/res10_300x300_ssd_iter_140000.caffemodel')
        elif model_type == "yunet":
            self.detector = cv2.FaceDetectorYN.create(
                'models/face_detection_yunet_2023mar.onnx',
                "",
                (320, 320),
                0.3,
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
                confidences.append(0.8)      
        elif self.model_type == "caffe":
            (h, w) = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, 
                                       (300, 300), (104.0, 177.0, 123.0))
            self.net.setInput(blob)
            detections = self.net.forward()
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > 0.1:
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
        return bboxes, confidences
def run_complete_analysis():
    # Create directories
    os.makedirs('results', exist_ok=True)
    models_to_test = ['yunet', 'caffe']  # We'll try both
    all_detections = []
    performance_results = []
    print("=== FACE DETECTOR ANALYSIS ===")
    for model_name in models_to_test:
        print(f"\nTesting {model_name}...")
        try:
            detector = FaceDetector(model_name)
            for video_name in ['video_benchmark.mp4', 'video_stress_test.mp4']:
                video_path = f'videos/{video_name}'
                if not os.path.exists(video_path):
                    print(f"  {video_path} not found - skipping")
                    continue
                print(f"  Processing {video_name}...")
                cap = cv2.VideoCapture(video_path)
                frame_count = 0
                start_time = time.time()
                video_detections = []
                # Process first 100 frames for quick test
                while frame_count < 100:
                    ret, frame = cap.read()
                    if not ret:
                        break  
                    bboxes, confidences = detector.detect_faces(frame)  
                    for bbox, confidence in zip(bboxes, confidences):
                        all_detections.append({
                            'model': model_name,
                            'video': video_name,
                            'confidence': confidence,
                            'frame': frame_count
                        })
                        video_detections.append(confidence)
                    frame_count += 1
                end_time = time.time()
                fps = frame_count / (end_time - start_time)
                performance_results.append({
                    'model': model_name,
                    'video': video_name,
                    'fps': round(fps, 2),
                    'total_detections': len(video_detections),
                    'avg_confidence': round(np.mean(video_detections), 3) if video_detections else 0
                })
                cap.release()
                print(f"    FPS: {fps:.2f}, Detections: {len(video_detections)}")        
        except Exception as e:
            print("   Please download the missing model files")
            continue
    # Save results
    if performance_results:
        pd.DataFrame(performance_results).to_csv('results/performance_results.csv', index=False)
        print("\n Performance results saved!")
    if all_detections:
        pd.DataFrame(all_detections).to_csv('results/confidence_scores.csv', index=False)
        print(" Confidence scores saved!")
        # Create histograms
        df = pd.DataFrame(all_detections)
        models = df['model'].unique()
        plt.figure(figsize=(12, 6))
        for i, model in enumerate(models, 1):
            plt.subplot(1, len(models), i)
            model_data = df[df['model'] == model]
            plt.hist(model_data['confidence'], bins=30, alpha=0.7, edgecolor='black')
            plt.title(f'{model} Confidence Distribution')
            plt.xlabel('Confidence Score')
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/confidence_histograms.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(" Histograms saved!")
    print("\n ANALYSIS COMPLETE!")
if __name__ == "__main__":
    run_complete_analysis()