# Hand Gesture Recognition System

A real-time computer vision application that uses a webcam, OpenCV, and MediaPipe to detect hands, draw their landmarks, and classify common hand gestures. The detected gesture and current FPS are displayed directly on the camera feed.

## Features

- Real-time webcam capture with mirrored preview
- MediaPipe hand landmark detection
- Support for up to two hands at the same time
- Landmark and connection drawing for every detected hand
- Gesture labels with left/right hand identification
- FPS counter for live performance feedback
- Simple `q` key command to close the application

## Supported Gestures

| Gesture | Detection idea |
| --- | --- |
| Open Palm | All five fingers are extended |
| Fist | No fingers are extended |
| Thumbs Up | Thumb is raised while the other fingers are closed |
| Thumbs Down | Thumb is lowered while the other fingers are closed |
| Victory | Index and middle fingers are extended |
| Point | Only the index finger is extended |
| Pinch | Thumb and index fingertips are close together |
| OK | Thumb and index fingertips touch while the other fingers are extended |
| Call Me | Thumb and pinky are extended |
| Rock | Index and pinky are extended |
| Three | Index, middle, and ring fingers are extended |

## How It Works

```mermaid
flowchart TD
    A([Start application]) --> B[Open webcam]
    B --> C{Camera available?}
    C -- No --> D[Print camera error and exit]
    C -- Yes --> E[Read video frame]
    E --> F[Flip frame for mirror preview]
    F --> G[Convert BGR image to RGB]
    G --> H[MediaPipe detects hand landmarks]
    H --> I{Hands detected?}
    I -- No --> J[Show No hands detected]
    I -- Yes --> K[Read handedness and finger states]
    K --> L[Classify each gesture]
    L --> M[Draw landmarks and connections]
    J --> N[Calculate FPS and draw overlay]
    M --> N
    N --> O[Display annotated frame]
    O --> P{User pressed q?}
    P -- No --> E
    P -- Yes --> Q[Release webcam and close windows]
    Q --> R([Exit])
```

### Processing pipeline

1. The application opens the default webcam (`camera index 0`).
2. Each frame is flipped horizontally so the preview behaves like a mirror.
3. OpenCV converts the frame from BGR to RGB for MediaPipe.
4. MediaPipe finds hand landmarks and identifies the left or right hand.
5. The classifier compares finger positions and fingertip distances with gesture rules.
6. OpenCV draws the hand skeleton, gesture labels, and FPS on the frame.
7. The loop continues until the user presses `q`.

## Requirements

- Python 3.8 or newer
- A working webcam
- `opencv-python`
- `mediapipe`
- `numpy<2`

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/Shweta-J21/Hand-Gesture-Recognition-System.git
cd Hand-Gesture-Recognition-System
```

Create and activate a virtual environment:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If NumPy 2.x is already installed, install the compatible version explicitly:

```bash
python -m pip install "numpy<2"
```

## Run the Application

```bash
python main.py
```

Keep your hand visible in front of the webcam. Press `q` while the camera window is focused to stop the application.

## Project Structure

```text
Hand-Gesture-Recognition-System/
|-- main.py             # Webcam loop, detection, classification, and display
|-- requirements.txt    # Python dependencies
|-- README.md           # Project documentation
|-- .gitignore          # Local and generated files excluded from Git
```

## Configuration

The recognizer is initialized with:

- Maximum hands: `2`
- Minimum detection confidence: `0.75`
- Minimum tracking confidence: `0.75`

The default webcam is camera index `0`. If the wrong camera opens, change the `VideoCapture` index in `main.py` to another available device index.

## Troubleshooting

### MediaPipe or NumPy import error

Install the project dependencies in the active virtual environment:

```bash
python -m pip install -r requirements.txt
python -m pip install "numpy<2"
```

### Webcam cannot be opened

- Check that the webcam is connected and not being used by another application.
- Allow camera access for Python or your terminal.
- Try another camera index in `main.py`.

### Gesture labels are inaccurate

Use good lighting, keep the complete hand inside the camera frame, and avoid covering the finger joints. The classifier uses landmark geometry, so extreme angles and partial hands can produce `Unknown` results.

## Future Improvements

- Add configurable gesture-to-action mapping
- Add a graphical user interface for camera and confidence settings
- Improve classification using a trained machine-learning model
- Add gesture history and exportable detection logs

## License

This project is provided for learning and experimentation.
