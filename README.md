# 🎯 Real-Time Face Recognition System

Detect a specific person in videos using deep learning — real-time, CPU-friendly.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

- 🎯 **Detect a specific person** in any video using a reference photo
- 📸 **Multiple reference images** for higher accuracy (front, side, different angles)
- ⚡ **Real-time playback** — optimized for CPU-only machines
- 🎨 **Live visual overlay** — red block on target, grey boxes on others
- 💾 **Auto-saves** annotated output video
- 🎥 **Webcam support** — test with your own face
- 🖥️ **Auto-sizes window** to fit your screen

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/ShehryarRaza09/face_recognition_system.git
cd face_recognition_system
```

### 2. Set up environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your files

Place your files in the correct folders:

```
data/
├── reference_faces/
│   ├── target_1.jpg     ← Front face
│   ├── target_2.jpg     ← Side angle
│   └── target_3.jpg     ← Different lighting
└── input_videos/
    └── crowd.mp4        ← Video to process
```

### 5. Run detection

```bash
python detect_multi.py
```

Press **Q** to quit, **SPACE** to pause.

## 📂 Project Structure

```
face_recognition_system/
├── detect_multi.py          # Main detection script (multi-reference)
├── detect_fast.py           # Faster single-reference version
├── detect_person.py         # Simple single-reference version
├── auto_test.py             # Headless run that reports similarity stats
├── check_image.py           # Check that a reference photo contains a detectable face
├── extract_frames.py        # Extract frames from video as references
├── record_test.py           # Record yourself with webcam
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    ├── reference_faces/     # Target person photos
    ├── input_videos/        # Videos to process
    └── output_videos/       # Auto-saved results
```

## 🎓 How It Works

1. **MTCNN** detects all faces in each frame
2. **FaceNet** (InceptionResnetV1, VGGFace2 weights) converts each face – standardized as `(pixel − 127.5) / 128`, the
   preprocessing the model was trained with – into a 512-D embedding
3. **Cosine similarity** compares each face to the reference embeddings
4. If similarity **≥ threshold** → it's the target → red block
5. Best match across **all reference images** is used for maximum accuracy

## 🎛️ Tuning

Edit the top of `detect_multi.py`:

```python
THRESHOLD = 0.55        # 0.5 = loose, 0.7 = strict
PROCESS_WIDTH = 480     # Lower = faster
FRAME_SKIP = 3          # Higher = faster
MAX_FACES = 5           # Cap faces per frame
```

## 📸 Reference Images Tips

- **3 images minimum** — front, left, right
- **5-10 images ideal** — different scenes, lighting, angles
- Name them `target_1.jpg`, `target_2.jpg`, etc.
- Clear, well-lit, large faces work best

## 🖥️ Requirements

- Python 3.9+
- Works on CPU (no GPU required)
- ~4 GB RAM recommended

## 📜 License

MIT — free to use, modify, and distribute.

## 🙏 Credits

- [facenet-pytorch](https://github.com/timesler/facenet-pytorch) by Tim Esler
- [MTCNN](https://github.com/ipazc/mtcnn) face detection
- [FaceNet](https://arxiv.org/abs/1503.03832) original paper