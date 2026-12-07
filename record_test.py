"""
Record your face + video for testing (uses your webcam)
"""
import cv2
import os
import time

os.makedirs("data/reference_faces", exist_ok=True)
os.makedirs("data/input_videos", exist_ok=True)

print("=" * 60)
print("  STEP 1: Capture Reference Photo")
print("=" * 60)
print("Look at the camera. Press SPACE to capture.")
print("Press Q to skip if you already have a photo.\n")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam!")
    exit(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.putText(frame, "SPACE=capture | Q=quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Capture Reference', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '):
        cv2.imwrite("data/reference_faces/target.jpg", frame)
        print("✅ Photo saved!")
        break
    elif key == ord('q'):
        break

cv2.destroyAllWindows()
cap.release()

print("\n" + "=" * 60)
print("  STEP 2: Record Video")
print("=" * 60)
print("Move around, turn head. Press Q to stop recording.\n")

cap = cv2.VideoCapture(0)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Measure the real camera speed so the video plays back at normal speed
# (webcams often deliver 15-25 FPS, not 30)
start, n = time.time(), 0
while n < 20 and cap.read()[0]:
    n += 1
fps = max(5.0, min(60.0, n / max(time.time() - start, 1e-3)))
print(f"Camera speed: {fps:.1f} FPS")
writer = cv2.VideoWriter("data/input_videos/crowd.mp4",
                         cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

frames = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    writer.write(frame)
    frames += 1
    cv2.putText(frame, f"RECORDING {frames} frames | Q to stop",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow('Recording', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
cap.release()
writer.release()

print(f"\n✅ Video saved ({frames} frames)")
print("\n🎬 Now run:  python detect_multi.py")