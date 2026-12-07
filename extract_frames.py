"""Extract frames from video to use as reference images"""
import glob
import os
import re

import cv2

video = "data/input_videos/crowd.mp4"
cap = cv2.VideoCapture(video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if not cap.isOpened():
    raise SystemExit(f"Cannot open video: {video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # some files report 0 FPS

# Continue numbering after any existing target_N.jpg so nothing is overwritten
os.makedirs("data/reference_faces", exist_ok=True)
existing = [int(m.group(1)) for p in glob.glob("data/reference_faces/target_*.jpg")
            if (m := re.search(r"target_(\d+)\.jpg$", p))]
next_index = max(existing, default=0) + 1

print(f"Video: {total} frames @ {fps:.1f} FPS")
print("SPACE=save frame | D=+3s | A=-3s | Q=quit\n")

frame_num = 0
saved = 0
while True:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    if not ret:
        break
    cv2.putText(frame, f"Frame {frame_num}/{total} ({frame_num/fps:.1f}s)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(frame, "SPACE=save | D=+3s | A=-3s | Q=quit",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
    cv2.imshow("Extract Reference Frames", frame)
    
    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        path = f"data/reference_faces/target_{next_index}.jpg"
        next_index += 1
        cv2.imwrite(path, frame)
        print(f"✅ {path}")
        saved += 1
    elif key == ord('d'):
        frame_num = min(total - 1, frame_num + int(fps * 3))
    elif key == ord('a'):
        frame_num = max(0, frame_num - int(fps * 3))

cap.release()
cv2.destroyAllWindows()
print(f"\n✅ Saved {saved} reference images")