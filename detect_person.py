"""
Detect a specific person (from reference image) in a video
"""

import os
import sys
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.preprocessing import normalize

# ============ INPUTS ============
REFERENCE_IMAGE = "data/reference_faces/target.jpg"
VIDEO_PATH = "data/input_videos/crowd.mp4"
THRESHOLD = 0.55

# ============ LOAD MODELS ============
print("📥 Loading models...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
detector = MTCNN(keep_all=True, min_face_size=50, device=device, post_process=False)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
print(f"✅ Models ready on {device}\n")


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
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, probs = detector.detect(rgb)
    faces = []
    if boxes is not None:
        for box, prob in zip(boxes, probs):
            if prob is None or prob < 0.9:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            if x2 - x1 > 40 and y2 - y1 > 40:
                faces.append((x1, y1, x2, y2))
    return faces


# ============ ENCODE REFERENCE ============
print(f"📸 Loading reference: {REFERENCE_IMAGE}")
ref_img = cv2.imread(REFERENCE_IMAGE)
if ref_img is None:
    print(f"❌ Cannot read {REFERENCE_IMAGE}")
    sys.exit(1)

ref_faces = detect_faces(ref_img)
if not ref_faces:
    print("❌ No face found in reference image!")
    sys.exit(1)

ref_faces.sort(key=lambda b: (b[2]-b[0]) * (b[3]-b[1]), reverse=True)
x1, y1, x2, y2 = ref_faces[0]
rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
ref_crop = rgb[y1:y2, x1:x2]
ref_emb = encode_face(ref_crop)

if ref_emb is None:
    print("❌ Failed to encode reference face!")
    sys.exit(1)

print(f"🎯 Target locked (ref face size: {x2-x1}x{y2-y1})\n")


# ============ PROCESS VIDEO ============
print(f"🎬 Playing video: {VIDEO_PATH}")
print(f"📌 Press 'q' to quit | SPACE to pause\n")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ Cannot open video!")
    sys.exit(1)

fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_delay = int(1000 / fps)
paused = False
frame_num = 0
hits = 0
faces_seen = 0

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
        faces = detect_faces(frame)
        faces_seen += len(faces)
        target_found = False

        for (fx1, fy1, fx2, fy2) in faces:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_crop = rgb[fy1:fy2, fx1:fx2]
            emb = encode_face(face_crop)
            if emb is None:
                continue
            sim = float(np.dot(ref_emb, emb))

            if sim >= THRESHOLD:
                target_found = True
                hits += 1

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

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (20, 20, 20), -1)
        status = f"Frame: {frame_num} | Faces: {len(faces)} | Hits: {hits}"
        color = (0, 255, 0) if target_found else (200, 200, 200)
        cv2.putText(frame, status, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        out.write(frame)
        cv2.imshow('Target Detection (q=quit, space=pause)', frame)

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
print(f"   Faces seen: {faces_seen}")
print(f"   Target hits: {hits}")
print(f"   Output: data/output_videos/detected.mp4")