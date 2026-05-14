# UAV Drone Detection and Tracking

## Overview

This project implements a complete pipeline for **UAV drone detection and tracking** in video sequences. The system combines:

- A **deep learning object detector (YOLOv8s)** for frame-level drone detection  
- A **Kalman filter (FilterPy)** for temporal tracking across frames  

The goal is to detect drones reliably and track their motion over time, producing visualized trajectories in output videos.

Final Video links:
- [Video 1](https://youtu.be/rGtg9k5pJqY)
- [Video 2](https://youtu.be/YZ-mgl9bFVI)


---

## Pipeline Summary

1. **Download videos** and **Extract frames** 
2. **Train YOLOv8s** on a custom dataset
3. **Run YOLOv8 detection** on each frame
4. **Track detections** using a Kalman filter
5. **Render output videos** with bounding boxes and trajectories

---

## Dataset

### Source

- Drone detection dataset (~9000 labeled images) [https://universe.roboflow.com/sukay/drone-8iddp]
- Sky images (767 images as negative samples) [https://universe.roboflow.com/pertama-x/sky-detection-3cecz]
- Cloud images (111 images as negative samples)[https://universe.roboflow.com/qkrtkdtj/cloud-8z7z8]
- Format: YOLO (images + labels(only drone))

### Final Training Dataset

[train]
  Total images: 4000
  Drone images: 2000
  Not-Drone images (Sky+Cloud):   2000

[valid]
  Total images: 508
  Drone images: 254
  Not-Drone images (Sky+Cloud):   254

[test]
  Total images: 496
  Drone images: 248
  Not-Drone images (Sky+Cloud):   248

### Experiments Conducted

| Experiment | Description | Result |
|----------|------------|--------|
| 2000 drone images | Initial training | Poor performance, many false negatives |
| 2000 drone images + thresholding | increase threshold | reduced false negatives, but lacks ability to detect small drones |
| 2000 drone images + Sky dataset | Attempt to reduce false positives | Did not significantly improve results |
| 3000 drone images | Increased dataset size | Still has false negatives |
| 2000 drone + sky + cloud | comprehensive dataset | Improved but still has false negatives |
| 2000 drone + sky + cloud with balanced classes | Balanced dataset | Best performance, reduced false negatives |

---

## Model: YOLOv8s

### Choice Justification

- Lightweight and fast
- Easy fine-tuning using datasets in YOLO format
- Good trade-off between speed and accuracy

### Training Configuration

```python
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=960,
    batch=32
)
```

note: first trained 10 epochs to test, then train 40 epochs to get best performance. So total is 50 epochs.

### Key Parameters

- **Model**: YOLOv8s  
- **Epochs**: 50  
- **Image Size**: 960  
- **Training Samples**: 4000  

### Inference Configuration

```python
results = model.predict(
    source=frame,
    conf=0.4
)
```

- **Confidence Threshold**: `0.4`
- Using this threshold because after testing, it can correctly detect most of the drones while avoiding too many false positives like sky and clouds.


### Design Insight

- Large dataset size improved recall
- Adding sky and cloud dataset as negative samples reduces false positives
- Balancing classes (drone vs not-drone) significantly improved performance

---

## Detection Results

### Video 1

- Strong detection performance
- Consistent bounding boxes
- Minimal false negatives

### Video 2

- Detect most drones, but some of the drones are missed 
- The drones are too small to be detected reliably
- Motion blur also causes some detections to be missed


---

## Kalman Filter Tracking

### Library

- `filterpy`

### State Design

The state vector includes position and velocity:

x = [x, y, v_x, v_y]^T

- x, y: center of bounding box  
- v_x, v_y: velocity  

### Motion Model

- Constant velocity model

### Noise Parameters

The tracker uses the following covariance settings:

- **Initial covariance (P)**

```python
kf.P = np.array([
  [50, 0,   0,   0],
  [0,  50,  0,   0],
  [0,  0,  200,  0],
  [0,  0,   0, 200]
], dtype=float)
```

Interpretation:
- Lower uncertainty for initial position (`cx`, `cy`)
- Higher uncertainty for initial velocity (`vx`, `vy`)

- **Measurement noise (R)**

```python
kf.R = np.array([
  [20, 0],
  [0, 20]
], dtype=float)
```

Interpretation:
- Detection measurements are treated as moderately noisy

- **Process noise (Q)**

```python
q_pos = 1.0
q_vel = 0.5
kf.Q = np.array([
  [q_pos, 0,     0,     0],
  [0,     q_pos, 0,     0],
  [0,     0,     q_vel, 0],
  [0,     0,     0,     q_vel]
], dtype=float)
```

Interpretation:
- Small process noise for smooth tracking
- Slightly lower velocity noise than position noise (`q_vel < q_pos`)
- These parameters are empirically chosen and can be tuned per video conditions (small targets, blur, fast motion)

### Process

1. **Initialization**
   - First detection initializes the state

2. **Prediction**
   - Estimate next position based on velocity

3. **Update**
   - Correct prediction using detector output

4. **Missing Detection Handling**
   - Continue predicting for a few frames
   - Prevents track loss when detection fails temporarily

---

## Tracking Logic

- Each frame:
  - If detection exists → update Kalman filter
  - If no detection → prediction only
- Store predicted centers to build trajectory

---

## Trajectory Visualization

- Draw bounding boxes (detector output)
- Draw trajectory using a polyline:
  - Connect all past predicted positions
- Only frames with detections are included in output video

---

## Output

### Generated Files

- `detections/`  
  - Frames containing detected drones  

- Output videos:
  - One per input video
  - Includes:
    - Bounding boxes
    - Trajectory overlay

---

## Code Generality

- Automatically processes **all `.mp4` files in a directory**
- Modular pipeline:
  - Detection
  - Tracking
  - Visualization


---

## How Tracker Helps

- Kalman filter fills gaps when detections are missing
- Maintains smooth trajectory
- Reduces jitter in bounding box positions

---

## Future Improvements

- Use **YOLOv8m/l** for better accuracy
- Use **multi-object tracking (MOT)** framework (e.g., DeepSORT)
- Incorporate appearance features

---

## Conclusion

This project demonstrates a complete **detection + tracking pipeline**:

- YOLOv8s provides efficient drone detection
- Kalman filter ensures temporal consistency
- The system performs well on most videos

The final configuration (balanced dataset) achieved the best balance between precision and recall.