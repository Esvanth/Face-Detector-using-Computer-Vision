import cv2
import pandas as pd
import os
import sys

# Add the parent directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import FaceDetector

class ConfidenceLogger:
    def __init__(self):
        self.all_detections = []
    
    def log_video_detections(self, video_path, models):
        for model_name in models:
            print(f"Logging confidence scores for {model_name}...")
            
            detector = FaceDetector(model_name)
            cap = cv2.VideoCapture(video_path)
            frame_idx = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                bboxes, confidences = detector.detect_faces(frame)
                
                for bbox, confidence in zip(bboxes, confidences):
                    self.all_detections.append({
                        'frame': frame_idx,
                        'model': model_name,
                        'confidence': confidence,
                        'bbox_width': bbox[2],
                        'bbox_height': bbox[3],
                        'video': os.path.basename(video_path)
                    })
                
                frame_idx += 1
                if frame_idx % 100 == 0:
                    print(f"  - Processed {frame_idx} frames")
            
            cap.release()
    
    def save_to_csv(self, filename):
        df = pd.DataFrame(self.all_detections)
        os.makedirs('../results', exist_ok=True)
        df.to_csv(f"../results/{filename}", index=False)
        print(f"Saved {len(df)} detections to {filename}")
        return df