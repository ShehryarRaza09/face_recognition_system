"""
⚡ FAST Multi-Reference Face Recognition
- Loads ALL images matching: data/reference_faces/target_*.jpg
- Compares each face against every reference and keeps the best match
- Resizes display window to fit screen
"""

import os
import sys
import glob
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.preprocessing import normalize

import argparse

# ============ CONFIG ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REFERENCE_PATTERN = os.path.join(BASE_DIR, "data", "reference_faces", "target_*.jpg")
LEGACY_REFERENCE = os.path.join(BASE_DIR, "data", "reference_faces", "target.jpg")  # fallback
DEFAULT_VIDEO = os.path.join(BASE_DIR, "data", "input_videos", "crowd.mp4")
OUTPUT_VIDEO = os.path.join(BASE_DIR, "data", "output_videos", "detected.mp4")


def choose_video():
    """Open a file picker so the user can choose (upload) any video."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Choose a video to search for the person",
            initialdir=os.path.dirname(DEFAULT_VIDEO),
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv *.webm *.m4v"),
                       ("All files", "*.*")])
        root.destroy()
        return path or None
    except Exception as e:  # no display / tkinter missing
        print(f"⚠️  File picker unavailable ({e})")
        return None


parser = argparse.ArgumentParser(description="Find the person from data/reference_faces in a video")
parser.add_argument("--video", help="Video file to search (default: opens a file picker)")
parser.add_argument("--threshold", type=float, default=0.55,
                    help="Similarity needed to mark a face as the target (0-1)")
args = parser.parse_args()
THRESHOLD = args.threshold

# Speed tuning
PROCESS_WIDTH = 480       # smaller = faster (try 384 if still slow)
FRAME_SKIP = 3            # process every Nth frame
MAX_FACES = 5             # check only N largest faces per frame
MIN_FACE = 50             # min face size in pixels
DISPLAY_MAX_WIDTH = 1280  # limit window width

# ============ LOAD MODELS ============
print("📥 Loading models...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
detector = MTCNN(keep_all=True, min_face_size=MIN_FACE, device=device,
                 post_process=False, factor=0.8)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
print(f"✅ Ready on {device}\n")


def encode_face(face_img):
    try:
        face_img = cv2.resize(face_img, (160, 160))
        if face_img.dtype == np.uint8:
            # FaceNet (vggface2) expects fixed_image_standardization: (x - 127.5) / 128
            face_img = (face_img.astype(np.float32) - 127.5) / 128.0
        tensor = torch.tensor(face_img).permute(2, 0, 1).float().unsqueeze(0).to(device)
        with torch.no_grad():
            emb = facenet(tensor).cpu().numpy()
        return normalize(emb.reshape(1, -1))[0]
    except:
        return None


def detect_faces(frame):
    h, w = frame.shape[:2]
    scale = PROCESS_WIDTH / w if w > PROCESS_WIDTH else 1.0
    small = cv2.resize(frame, (PROCESS_WIDTH, int(h * scale))) if scale < 1 else frame
    
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    boxes, probs = detector.detect(rgb)
    
    faces = []
    if boxes is not None:
        indexed = []
        for box, prob in zip(boxes, probs):
            if prob is None or prob < 0.9:
                continue
            x1, y1, x2, y2 = box
            area = (x2 - x1) * (y2 - y1)
            indexed.append((area, x1, y1, x2, y2))
        indexed.sort(reverse=True, key=lambda t: t[0])
        indexed = indexed[:MAX_FACES]
        
        inv = 1.0 / scale
        for area, x1, y1, x2, y2 in indexed:
            x1 = int(x1 * inv); y1 = int(y1 * inv)
            x2 = int(x2 * inv); y2 = int(y2 * inv)
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            if x2 - x1 > 30 and y2 - y1 > 30:
                faces.append((x1, y1, x2, y2))
    return faces


# ============ LOAD ALL REFERENCE IMAGES ============
def load_reference_embeddings():
    """Load all target_*.jpg files and return list of embeddings"""
    paths = sorted(glob.glob(REFERENCE_PATTERN))
    
    # Fallback to single target.jpg if no target_*.jpg found
    if not paths and os.path.exists(LEGACY_REFERENCE):
        paths = [LEGACY_REFERENCE]
    
    if not paths:
        print(f"❌ No reference images found!")
        print(f"   Take photos with:  python capture_reference.py")
        print(f"   or add files like: data/reference_faces/target_1.jpg, target_2.jpg, ...")
        sys.exit(1)
    
    print(f"📸 Loading {len(paths)} reference image(s):")
    embeddings = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"   ⚠️  Skipped (unreadable): {p}")
            continue
        faces = detect_faces(img)
        if not faces:
            print(f"   ⚠️  Skipped (no face): {os.path.basename(p)}")
            continue
        x1, y1, x2, y2 = faces[0]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        crop = rgb[y1:y2, x1:x2]
        emb = encode_face(crop)
        if emb is not None:
            embeddings.append(emb)
            print(f"   ✅ {os.path.basename(p)} (face: {x2-x1}x{y2-y1})")
    
    if not embeddings:
        print("❌ No usable reference faces!")
        sys.exit(1)
    
    print(f"\n🎯 Loaded {len(embeddings)} reference face(s)")
    return embeddings


ref_embeddings = load_reference_embeddings()

VIDEO_PATH = args.video or choose_video()
if not VIDEO_PATH:
    if os.path.exists(DEFAULT_VIDEO):
        VIDEO_PATH = DEFAULT_VIDEO
    else:
        print("❌ No video chosen. Run again and pick a video, or use --video path/to/video.mp4")
        sys.exit(1)

# ============ PROCESS VIDEO ============
print(f"\n🎬 Playing: {VIDEO_PATH}")
print(f"⚡ Speed: width={PROCESS_WIDTH}, skip={FRAME_SKIP}, max_faces={MAX_FACES}")
print(f"📌 Press 'q' to quit | SPACE to pause\n")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Cannot open video!")
    sys.exit(1)

fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_delay = max(1, int(1000 / fps))
paused = False
frame_num = 0
hits = 0
last_annotations = []

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Window sizing - fit to screen
screen_w = 1280
screen_h = 720
try:
    # Try to get actual screen size
    import ctypes
    user32 = ctypes.windll.user32
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)
except:
    pass

# Fit video into screen with 85% max
max_win_w = int(screen_w * 0.85)
max_win_h = int(screen_h * 0.85)
ratio = min(max_win_w / w, max_win_h / h)
win_w = int(w * ratio)
win_h = int(h * ratio)
print(f"🖥️  Screen: {screen_w}x{screen_h} → Window: {win_w}x{win_h}")

# Output writer (original size)
os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
out = cv2.VideoWriter(OUTPUT_VIDEO,
                      cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

# Create resizable window with fit size
WIN_NAME = 'Face Recognition (q=quit, space=pause)'
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_NAME, win_w, win_h)

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            print("\n✅ Video finished")
            break

        frame_num += 1

        if frame_num % FRAME_SKIP == 0:
            faces = detect_faces(frame)
            last_annotations = []

            for (fx1, fy1, fx2, fy2) in faces:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_crop = rgb[fy1:fy2, fx1:fx2]
                emb = encode_face(face_crop)
                if emb is None:
                    continue
                
                # Best match against ALL reference embeddings
                sims = [float(np.dot(ref, emb)) for ref in ref_embeddings]
                best_sim = max(sims)
                is_target = best_sim >= THRESHOLD
                
                if is_target:
                    hits += 1
                
                last_annotations.append({
                    'box': (fx1, fy1, fx2, fy2),
                    'sim': best_sim,
                    'is_target': is_target
                })

        # Draw
        for ann in last_annotations:
            fx1, fy1, fx2, fy2 = ann['box']
            sim = ann['sim']
            if ann['is_target']:
                overlay = frame.copy()
                cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 0, 255), 4)

                s, t = 25, 5
                for (px1, py1, px2, py2) in [(fx1,fy1,fx1+s,fy1), (fx1,fy1,fx1,fy1+s),
                                              (fx2,fy1,fx2-s,fy1), (fx2,fy1,fx2,fy1+s),
                                              (fx1,fy2,fx1+s,fy2), (fx1,fy2,fx1,fy2-s),
                                              (fx2,fy2,fx2-s,fy2), (fx2,fy2,fx2,fy2-s)]:
                    cv2.line(frame, (px1, py1), (px2, py2), (0,0,255), t)

                label = f"TARGET {sim:.0%}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (fx1, fy1-lh-15), (fx1+lw+10, fy1), (0,0,255), -1)
                cv2.putText(frame, label, (fx1+5, fy1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            else:
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (150,150,150), 2)
                cv2.putText(frame, f"{sim:.0%}", (fx1, fy1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

        # Status bar
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (20, 20, 20), -1)
        status = f"Frame: {frame_num} | Faces: {len(last_annotations)} | Hits: {hits} | Refs: {len(ref_embeddings)}"
        cv2.putText(frame, status, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out.write(frame)
        cv2.imshow(WIN_NAME, frame)

    key = cv2.waitKey(frame_delay) & 0xFF
    if key == ord('q'):
        break
    if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break  # window closed with the X button
    elif key == ord(' '):
        paused = not paused

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\n📊 DONE")
print(f"   Frames: {frame_num}")
print(f"   Target hits: {hits}")
print(f"   Output: {OUTPUT_VIDEO}")