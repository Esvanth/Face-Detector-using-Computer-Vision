import cv2
import time
import pandas as pd
import os
import sys
import os

# Add the parent directory to Python path so we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import FaceDetector

class PerformanceAnalyzer:
    def __init__(self):
        self.results = []
    
    def test_video_performance(self, video_path, models, output_prefix):
        for model_name in models:
            print(f"Testing {model_name} on {video_path}")
            
            detector = FaceDetector(model_name)
            cap = cv2.VideoCapture(video_path)
            
            frame_count = 0
            start_time = time.time()
            total_faces = 0
            all_confidences = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every frame for accurate FPS measurement
                bboxes, confidences = detector.detect_faces(frame)
                total_faces += len(bboxes)
                all_confidences.extend(confidences)
                frame_count += 1
                
                # Visualize every 30th frame for manual analysis
                if frame_count % 30 == 0:
                    visualized_frame = detector.draw_detections(frame.copy(), bboxes, confidences)
                    cv2.imwrite(f"../results/{output_prefix}_{model_name}_frame_{frame_count}.jpg", visualized_frame)
            
            end_time = time.time()
            fps = frame_count / (end_time - start_time)
            avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0
            
            self.results.append({
                'model': model_name,
                'video': os.path.basename(video_path),
                'fps': round(fps, 2),
                'total_frames': frame_count,
                'total_detections': total_faces,
                'avg_detections_per_frame': round(total_faces / frame_count, 2) if frame_count > 0 else 0,
                'avg_confidence': round(avg_confidence, 3)
            })
            
            print(f"  - FPS: {fps:.2f}, Detections: {total_faces}")
            cap.release()
    
    def save_results(self, filename):
        df = pd.DataFrame(self.results)
        df.to_csv(f"../results/{filename}", index=False)
        return df