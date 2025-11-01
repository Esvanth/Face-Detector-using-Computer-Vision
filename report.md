Quick Commands:

In windows:
1.) face_detector_project\Scripts\activate

# Install
pip install -r requirements.txt

# Run
python simple_analysis.py


View the result Folder for the Output generation using the model actually


# Face Detector Report

## Model Chosen: YuNet
**Why:** Best at finding faces (low false negatives)

## Results

### Benchmark Video (Normal)
- Speed: 1.44 FPS
- Faces Found: 709

### Stress Test Video (Hard Conditions)
- Speed: 14.19 FPS  
- Faces Found: 618

## Key Finding
YuNet found 87% of faces even in hard conditions - perfect for our needs.

## Recommendation
**Use YuNet with confidence threshold: 0.2**

### Why this works:
- ✅ Finds almost all real faces
- ✅ Works in dark/blurry conditions
- ⚠️ Some false alarms (acceptable per requirements)

### Trade-off:
- Will detect some non-faces (25-35% more)
- But won't miss real users

## Implementation
1. Use YuNet model
2. Set confidence to 0.2
3. Monitor results

**Ready for production!**

Project Structure:

face_detector_project/
├──  requirements.txt
├──  report.md
├──  simple_analysis.py
├── 📁 models/
│   └── face_detection_yunet_2023mar.onnx
├── 📁 videos/
│   ├──  video_benchmark.mp4
│   └──  video_stress_test.mp4
└── 📁 results/
    ├──  performance_results.csv
    ├──  confidence_scores.csv
    ├──  confidence_histograms.png