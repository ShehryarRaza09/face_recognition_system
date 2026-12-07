"""
⚡ FAST Face Recognition - Optimized for CPU
"""

import os
import sys
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.preprocessing import normalize

# ============ CONFIG ============
REFERENCE_IMAGE = "data/reference_faces/target.jpg"
VIDEO_PATH = "data/input_videos/crowd.mp4"
THRESHOLD = 0.55

# Speed tuning
PROCESS_WIDTH = 640      # Downscale frames to this width (lower = faster)
FRAME_SKIP = 3           # Process 1 in every N frames
MAX_FACES = 5            # Only check the N largest faces per frame
MIN_FACE = 60            # Minimum face size in pixels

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
    """Detect faces on a small frame, return coords in original scale"""
    h, w = frame.shape[:2]
    scale = PROCESS_WIDTH / w if w > PROCESS_WIDTH else 1.0
    
    if scale < 1.0:
        small = cv2.resize(frame, (PROCESS_WIDTH, int(h * scale)))
    else:
        small = frame
    
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    boxes, probs = detector.detect(rgb)
    
    faces = []
    if boxes is not None:
        # Sort by area (largest first), keep only top MAX_FACES
        indexed = []
        for box, prob in zip(boxes, probs):
            if prob is None or prob < 0.9:
                continue
            x1, y1, x2, y2 = box
            area = (x2 - x1) * (y2 - y1)
            indexed.append((area, x1, y1, x2, y2))
        
        indexed.sort(reverse=True, key=lambda t: t[0])
        indexed = indexed[:MAX_FACES]
        
        # Convert back to original frame coordinates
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


# ============ LOAD REFERENCE ============
print(f"📸 Loading reference: {REFERENCE_IMAGE}")
ref_img = cv2.imread(REFERENCE_IMAGE)
if ref_img is None:
    print(f"❌ Cannot read {REFERENCE_IMAGE}")
    sys.exit(1)

ref_faces = detect_faces(ref_img)
if not ref_faces:
    print("❌ No face in reference image!")
    sys.exit(1)

x1, y1, x2, y2 = ref_faces[0]
rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
ref_crop = rgb[y1:y2, x1:x2]
ref_emb = encode_face(ref_crop)
print(f"🎯 Target encoded!\n")


# ============ PROCESS VIDEO ============
print(f"🎬 Playing: {VIDEO_PATH}")
print(f"⚡ Speed settings: width={PROCESS_WIDTH}, skip={FRAME_SKIP}, max_faces={MAX_FACES}")
print(f"📌 Press 'q' to quit | SPACE to pause\n")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Cannot open video!")
    sys.exit(1)

fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_delay = max(1, int(1000 / fps))  # ms between frames
paused = False
frame_num = 0
hits = 0

# Last known annotations (for skipped frames)
last_annotations = []

# Output writer
os.makedirs("data/output_videos", exist_ok=True)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("data/output_videos/detected.mp4",
                      cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            print("\n✅ Video finished")
            break

        frame_num += 1

        # Only run detection every FRAME_SKIP frames
        if frame_num % FRAME_SKIP == 0:
            faces = detect_faces(frame)
            last_annotations = []

            for (fx1, fy1, fx2, fy2) in faces:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_crop = rgb[fy1:fy2, fx1:fx2]
                emb = encode_face(face_crop)
                if emb is None:
                    continue
                sim = float(np.dot(ref_emb, emb))
                is_target = sim >= THRESHOLD
                if is_target:
                    hits += 1
                last_annotations.append({
                    'box': (fx1, fy1, fx2, fy2),
                    'sim': sim,
                    'is_target': is_target
                })

        # Draw the last known boxes on every frame (fast)
        for ann in last_annotations:
            fx1, fy1, fx2, fy2 = ann['box']
            sim = ann['sim']
            if ann['is_target']:
                overlay = frame.copy()
                cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 0, 255), 4)

                s, t = 25, 5
                cv2.line(frame, (fx1, fy1), (fx1+s, fy1), (0,0,255), t)
                cv2.line(frame, (fx1, fy1), (fx1, fy1+s), (0,0,255), t)
                cv2.line(frame, (fx2, fy1), (fx2-s, fy1), (0,0,255), t)
                cv2.line(frame, (fx2, fy1), (fx2, fy1+s), (0,0,255), t)
                cv2.line(frame, (fx1, fy2), (fx1+s, fy2), (0,0,255), t)
                cv2.line(frame, (fx1, fy2), (fx1, fy2-s), (0,0,255), t)
                cv2.line(frame, (fx2, fy2), (fx2-s, fy2), (0,0,255), t)
                cv2.line(frame, (fx2, fy2), (fx2, fy2-s), (0,0,255), t)

                label = f"TARGET {sim:.0%}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (fx1, fy1-lh-15), (fx1+lw+10, fy1), (0,0,255), -1)
                cv2.putText(frame, label, (fx1+5, fy1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            else:
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (150,150,150), 2)
                cv2.putText(frame, f"{sim:.0%}", (fx1, fy1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

        # Status
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (20, 20, 20), -1)
        status = f"Frame: {frame_num} | Faces: {len(last_annotations)} | Hits: {hits}"
        cv2.putText(frame, status, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out.write(frame)
        cv2.imshow('Face Recognition (q=quit, space=pause)', frame)

    key = cv2.waitKey(frame_delay) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        paused = not paused

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\n📊 DONE")
print(f"   Frames: {frame_num}")
print(f"   Target hits: {hits}")
print(f"   Output: data/output_videos/detected.mp4")