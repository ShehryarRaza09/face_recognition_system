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

### 4. Run the app (easiest)

```bash
streamlit run app.py
```

The Face Search app opens in your browser:

1. **Add photos of the person** - upload several photos (front, turned left/right,
   different light) or take them with the webcam. Each photo is checked for a face.
2. **Choose where to look:**
   - **A video file** - upload any video (mp4, avi, mov, mkv, webm). The app shows a live
     preview while it searches, then the result video, the times when the person appears,
     the best matching frames and a download button.
   - **Live webcam** - the person is marked live on the camera feed, using the same
     detection and matching as the video search.
3. Adjust the **match threshold** in the sidebar (higher = fewer false matches).

### 5. Or use the command line

Take reference photos with the webcam (SPACE = photo, Q = done):

```bash
python capture_reference.py          # add --clear to delete old photos first
```

Or place your files in the folders yourself:

```
data/
├── reference_faces/
│   ├── target_1.jpg     ← Front face
│   ├── target_2.jpg     ← Side angle
│   └── target_3.jpg     ← Different lighting
└── input_videos/
    └── crowd.mp4        ← Video to process
```

Then search a video - a file picker asks which video to use:

```bash
python detect_multi.py                       # pick the video in a dialog
python detect_multi.py --video my_video.mp4  # or pass it directly
python detect_multi.py --threshold 0.6       # stricter matching
```

Press **Q** to quit, **SPACE** to pause.

## 📂 Project Structure

```
face_recognition_system/
├── app.py                   # Face Search app (photos + video or live webcam)
├── face_core.py             # Shared detection / recognition code used by the app
├── capture_reference.py     # Take reference photos with the webcam
├── detect_multi.py          # Command-line search (multi-reference, picks the video)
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