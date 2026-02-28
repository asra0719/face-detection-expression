# Face Detection + Expression Recognition System

A production-ready real-time face detection and expression recognition system built with Python and deep learning.

## Features

- **Real-time Face Detection** — detects faces in live webcam feed using `dlib` (via `face_recognition`)
- **Person Identification** — matches detected faces against a photo database (128-d face encodings)
- **Emotion Recognition** — classifies 7 emotions (angry, disgust, fear, happy, sad, surprise, neutral) using a mini-Xception CNN
- **Person Details Lookup** — retrieves person information from an Excel spreadsheet
- **Rich HUD Overlay** — displays bounding boxes, info panels, emotion bar charts, and FPS counter

## Project Structure

```
Face detection/
├── data/
│   ├── known_faces/          ← Person photos (one per person)
│   │   ├── john_doe.jpg
│   │   └── jane_smith.jpg
│   └── person_details.xlsx   ← Excel with person info
├── src/
│   ├── __init__.py
│   ├── config.py             ← All settings and constants
│   ├── face_encoder.py       ← Encode & match known faces
│   ├── emotion_detector.py   ← CNN-based expression recognition
│   ├── person_lookup.py      ← Excel-based person details lookup
│   └── display_utils.py      ← Draw bounding boxes & info panels
├── scripts/
│   └── create_sample_data.py ← Generate sample Excel template
├── main.py                   ← Entry point
├── requirements.txt
└── README.md
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Sample Excel Template

```bash
python scripts/create_sample_data.py
```

This creates `data/person_details.xlsx` with sample person records.

### 3. Add Known Face Photos

Place photos in `data/known_faces/`. **Naming convention**:

- Use the person's name with underscores for spaces
- Example: `john_doe.jpg` → matches "John Doe" in Excel
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`
- **One face per image**, clearly visible

### 4. Edit Person Details

Open `data/person_details.xlsx` and add/edit entries:

| Name | Age | Department | Role | Email | Phone |
|---|---|---|---|---|---|
| John Doe | 30 | Engineering | Developer | john@co.com | 555-0101 |

> **Important**: The `Name` column must match the photo filename (underscores → spaces, title case).

## Usage

```bash
python main.py
```

### Controls

| Key | Action |
|---|---|
| `Q` | Quit |
| `ESC` | Quit |

## Configuration

Edit `src/config.py` to customize:

- **Face recognition tolerance** (default: 0.5, lower = stricter)
- **Camera index** (default: 0)
- **Frame processing scale** (default: 0.5 for speed)
- **Process every N frames** (default: 3 for performance)
- **UI colors and font sizes**

## How It Works

```
Camera Frame
     ↓
[Resize for Speed]
     ↓
[face_recognition: Detect + Encode Faces]
     ↓
[Match against Known Face Database]
     ↓
[FER CNN: Detect Emotion per Face]
     ↓
[Lookup Person Details from Excel]
     ↓
[Draw Overlays: Boxes, Names, Info Panels, Emotion Bars]
     ↓
Display
```

## Dependencies

- Python 3.10+
- OpenCV (`opencv-python`)
- face_recognition (+ dlib)
- FER (Facial Expression Recognition)
- TensorFlow / Keras
- pandas + openpyxl

## License

MIT
