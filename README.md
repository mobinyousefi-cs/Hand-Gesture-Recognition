# Hand Gesture Recognition

### 🎯 Project Overview
This project implements a **real-time Hand Gesture Recognition System** using **Python** and **OpenCV**. The system detects hand gestures through a webcam or video input by segmenting the hand region, analyzing contours, and counting fingers. Based on these detections, different actions can be performed.

This project demonstrates classic **computer vision** and **image processing** techniques without requiring a deep learning model or dataset.

---

### 🧠 Concept
The system identifies the gesture by following these main steps:
1. **Background subtraction** – The static background is modeled using a running average.
2. **Region of Interest (ROI)** – The frame area where the hand is expected is defined.
3. **Foreground segmentation** – The hand is separated from the background.
4. **Contour extraction** – The largest contour (the hand) is found.
5. **Convex hull and defects** – These are analyzed to determine the number of fingers.
6. **Gesture classification** – The number of fingers determines the type of gesture.

---

### ⚙️ Features
- ✅ Real-time detection using a webcam.
- ✅ Configurable Region of Interest (ROI).
- ✅ Dynamic background capture and reset.
- ✅ Displays hand contours, hulls, and fingertip markers.
- ✅ Rule-based gesture recognition (no dataset required).
- ✅ Modular and extensible project structure.
- ✅ Pytest-based testing and CI-ready layout.

---

### 🧩 Folder Structure
```
hand-gesture-recognition/
├── src/
│   └── hand_gesture_recognition/
│       ├── __init__.py
│       ├── app.py
│       ├── actions.py
│       ├── background_subtractor.py
│       ├── config.py
│       ├── gesture_classifier.py
│       ├── hand_segmenter.py
│       ├── utils/
│       │   ├── drawing_utils.py
│       │   └── logging_utils.py
│       └── video_stream.py
├── tests/
│   └── test_gesture_classifier.py
├── pyproject.toml
├── LICENSE
├── .gitignore
├── .editorconfig
└── README.md
```

---

### 🧰 Requirements
- Python ≥ 3.9
- OpenCV ≥ 4.8.0
- NumPy ≥ 1.24.0
- Imutils ≥ 0.5.4

You can install all dependencies with:

```bash
pip install -e .[dev]
```

---

### 🚀 How to Run
#### 1. Clone the repository
```bash
git clone https://github.com/mobinyousefi-cs/hand-gesture-recognition.git
cd hand-gesture-recognition
```

#### 2. Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

#### 3. Install dependencies
```bash
pip install -e .[dev]
```

#### 4. Run the application
```bash
hand-gesture-recognition --camera-index 0
```

#### 5. Controls
| Key | Function |
|-----|-----------|
| **b** | Capture/reset background |
| **q** | Quit the application |

---

### 🧠 How It Works (Step-by-Step)
1. **Capture Frame:** The webcam captures each frame.
2. **ROI Definition:** A green box defines the area where the hand should appear.
3. **Background Capture:** On pressing `b`, the background model is initialized.
4. **Segmentation:** The moving hand is extracted by subtracting the background.
5. **Contour Extraction:** The largest contour in the binary mask is selected as the hand.
6. **Convex Hull & Defects:** These help estimate the number of fingers.
7. **Gesture Classification:** The number of fingers maps to predefined gestures like FIST, POINT, PEACE, etc.
8. **Action Dispatch:** Corresponding action or log message is triggered.

---

### 🧠 Gesture Mapping
| Finger Count | Gesture Name |
|---------------|--------------|
| 0 | FIST |
| 1 | POINT |
| 2 | PEACE |
| 3 | THREE |
| 4 | FOUR |
| 5 | OPEN_HAND |

---

### 📦 Modules Breakdown
#### `config.py`
Holds configurable parameters such as ROI dimensions, thresholds, and visualization options.

#### `background_subtractor.py`
Maintains and updates a running average model of the background.

#### `hand_segmenter.py`
Processes binary masks to extract the largest contour, convex hull, and fingertip points.

#### `gesture_classifier.py`
Simple rule-based classifier that maps finger counts to gesture names.

#### `actions.py`
Defines what happens when a gesture is detected (e.g., print, trigger command).

#### `app.py`
Main entry point for webcam capture, gesture detection loop, and display rendering.

---

### 🧪 Running Tests
```bash
pytest -q
```
Tests include validation of gesture mappings and classifier logic.

---

### 🖼️ Output Preview
After running the app, you’ll see:
- A **green box (ROI)** where the hand should be placed.
- **Contours** and **convex hulls** drawn on your hand.
- The **gesture name** and **finger count** displayed in real-time.

---

### 🔍 Example Actions
You can easily extend `actions.py` to control:
- Volume or brightness.
- Slide navigation (next/previous).
- Music player controls.
- Home automation tasks.

Example snippet:
```python
from hand_gesture_recognition.actions import create_default_dispatcher

def play_music(pred):
    if pred.label == "PEACE":
        print("▶️ Playing music...")

dispatcher = create_default_dispatcher()
dispatcher.register("PEACE", play_music)
```

---

### 🧠 Future Improvements
- Replace rule-based classification with a CNN-based model.
- Add gesture customization and calibration.
- Implement gesture-to-action mapping via configuration file.
- Introduce multi-hand tracking.

---

### 🧑‍💻 Author
**Mobin Yousefi**  
Master’s Student in Computer Science  
GitHub: [mobinyousefi-cs](https://github.com/mobinyousefi-cs)

---

### 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

### 💬 Citation
If you use or modify this project, please consider citing it:
```bibtex
@software{Yousefi_2025_HandGestureRecognition,
  author = {Mobin Yousefi},
  title = {Hand Gesture Recognition},
  year = {2025},
  url = {https://github.com/mobinyousefi-cs/hand-gesture-recognition},
  license = {MIT}
}
```

---

### 🌟 Acknowledgments
- OpenCV Team for the computer vision library.
- NumPy and Imutils contributors.
- Inspiration from DataFlair and PyImageSearch community tutorials.

---

### 🖐️ Summary
This project provides a clean, professional, and modular implementation of **Hand Gesture Recognition** in real time. It’s ideal for learning computer vision, prototyping gesture-based controls, and extending into deep learning applications.

