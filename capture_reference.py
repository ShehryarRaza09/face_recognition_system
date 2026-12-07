"""
Take reference photos of the person to find, using the webcam.

    python capture_reference.py           # add photos to data/reference_faces/
    python capture_reference.py --clear   # delete old target_*.jpg first

SPACE = take photo (saved only if a face is found) | Q / ESC = finish

Take 3-6 photos: facing the camera, turned a little left and right,
and with different lighting if you can. Then run:  python detect_multi.py
"""
import argparse
import glob
import os
import re
import sys

import cv2
from facenet_pytorch import MTCNN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "data", "reference_faces")
WIN = "Take reference photos (SPACE = photo, Q = done)"


def next_index():
    nums = [int(m.group(1)) for p in glob.glob(os.path.join(REF_DIR, "target_*.jpg"))
            if (m := re.search(r"target_(\d+)\.jpg$", p))]
    return max(nums, default=0) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clear", action="store_true",
                        help="Delete existing target_*.jpg photos before starting")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(REF_DIR, exist_ok=True)
    if args.clear:
        for p in glob.glob(os.path.join(REF_DIR, "target_*.jpg")):
            os.remove(p)
        print("Removed old reference photos")

    print("Loading face detector...")
    detector = MTCNN(keep_all=True, min_face_size=60, post_process=False)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open webcam {args.camera}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WIN, 960, 720)
    saved = 0
    message, message_color, message_frames = "", (0, 255, 0), 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        cv2.rectangle(view, (0, 0), (view.shape[1], 40), (20, 20, 20), -1)
        cv2.putText(view, f"SPACE = take photo | Q = done | Photos taken: {saved}",
                    (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        if message_frames > 0:
            cv2.putText(view, message, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        message_color, 2)
            message_frames -= 1
        cv2.imshow(WIN, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(' '):
            boxes, probs = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = [] if boxes is None else [b for b, p in zip(boxes, probs) if p and p >= 0.9]
            if len(faces) == 1:
                path = os.path.join(REF_DIR, f"target_{next_index()}.jpg")
                cv2.imwrite(path, frame)
                saved += 1
                print(f"Saved {os.path.relpath(path, BASE_DIR)}")
                message, message_color = f"Saved photo {saved}", (0, 255, 0)
            elif not faces:
                message, message_color = "No face found - look at the camera, more light", (0, 0, 255)
            else:
                message, message_color = "More than one face - only the person to find", (0, 0, 255)
            message_frames = 40

    cap.release()
    cv2.destroyAllWindows()
    total = len(glob.glob(os.path.join(REF_DIR, "target_*.jpg")))
    print(f"\n{saved} new photo(s), {total} reference photo(s) in total")
    if total:
        print("Next:  python detect_multi.py   (pick the video to search)")


if __name__ == "__main__":
    main()
