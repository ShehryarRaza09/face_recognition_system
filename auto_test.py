"""
Auto-test: Find a face in the video, use it as reference, then detect it live
"""

import os
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.preprocessing import normalize

VIDEO_PATH = "data/input_videos/crowd.mp4"
THRESHOLD = 0.55

# ============ LOAD MODELS ============
print("📥 Loading models...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
detector = MTCNN(keep_all=True, min_face_size=50, device=device, post_process=False)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
print(f"✅ Models loaded on {device}\n")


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
            if x2 - x1 > 60 and y2 - y1 > 60:
                faces.append((x1, y1, x2, y2, prob))
    return faces


# ============ SCAN VIDEO FOR BIG CLEAR FACE ============
print(f"🔍 Scanning video for a clear face...")
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ Cannot open: {VIDEO_PATH}")
    exit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"   Total frames: {total_frames}")

best_face = None
best_area = 0
best_frame = None
best_idx = 0

# Scan every 10th frame
for idx in range(0, total_frames, 10):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    if not ret:
        continue
    faces = detect_faces(frame)
    for (x1, y1, x2, y2, prob) in faces:
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best_face = (x1, y1, x2, y2)
            best_frame = frame.copy()
            best_idx = idx
    # Progress
    if idx % 100 == 0:
        print(f"   Scanned frame {idx}/{total_frames}...")

cap.release()

if best_face is None:
    print("❌ No clear faces found in video!")
    exit(1)

x1, y1, x2, y2 = best_face
print(f"\n✅ Best face found at frame {best_idx} (size: {x2-x1}x{y2-y1})")

# Save reference
os.makedirs("data/reference_faces", exist_ok=True)
rgb = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
ref_crop = rgb[y1:y2, x1:x2]
cv2.imwrite("data/reference_faces/target.jpg", best_frame)
print(f"✅ Saved reference: data/reference_faces/target.jpg")

ref_emb = encode_face(ref_crop)
if ref_emb is None:
    print("❌ Failed to encode reference!")
    exit(1)
print(f"🎯 Target encoded!\n")


# ============ PLAY VIDEO WITH DETECTION ============
print("🎬 Playing video with real-time detection...")
print("📌 Press 'q' to quit | SPACE to pause\n")

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_delay = int(1000 / fps)
paused = False
frame_num = 0
hits = 0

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
        target_found = False

        for (fx1, fy1, fx2, fy2, prob) in faces:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_crop = rgb[fy1:fy2, fx1:fx2]
            emb = encode_face(face_crop)
            if emb is None:
                continue
            sim = float(np.dot(ref_emb, emb))

            if sim >= THRESHOLD:
                target_found = True
                hits += 1

                # Red block overlay
                overlay = frame.copy()
                cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 0, 255), 4)

                # Corner markers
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
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (150, 150, 150), 2)
                cv2.putText(frame, f"{sim:.0%}", (fx1, fy1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        # Status bar
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (20, 20, 20), -1)
        status = f"Frame: {frame_num} | Faces: {len(faces)} | Hits: {hits}"
        color = (0, 255, 0) if target_found else (200, 200, 200)
        cv2.putText(frame, status, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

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

print(f"\n📊 RESULTS:")
print(f"   Frames: {frame_num}")
print(f"   Target hits: {hits}")
print(f"   Output: data/output_videos/detected.mp4")