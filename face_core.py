"""Shared face detection / recognition helpers (used by app.py).

MTCNN finds faces, FaceNet (InceptionResnetV1, VGGFace2 weights) turns each
face into a 512-D embedding, and cosine similarity compares faces.
"""
import os

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(min_face=40):
    detector = MTCNN(keep_all=True, min_face_size=min_face, device=DEVICE,
                     post_process=False, factor=0.8)
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    return detector, facenet


def detect_faces(detector, frame, process_width=480, max_faces=5, min_prob=0.9):
    """Return face boxes (x1, y1, x2, y2) in ``frame`` coordinates, largest first."""
    h, w = frame.shape[:2]
    scale = process_width / w if w > process_width else 1.0
    small = cv2.resize(frame, (process_width, int(h * scale))) if scale < 1 else frame
    boxes, probs = detector.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    faces = []
    if boxes is None:
        return faces
    for box, prob in zip(boxes, probs):
        if prob is None or prob < min_prob:
            continue
        x1, y1, x2, y2 = (box / scale).astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 > 20 and y2 - y1 > 20:
            faces.append((x1, y1, x2, y2))
    faces.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return faces[:max_faces]


def encode_face(facenet, frame, box):
    """512-D unit-length embedding of the face at ``box`` in a BGR frame."""
    x1, y1, x2, y2 = box
    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (160, 160)).astype(np.float32)
    crop = (crop - 127.5) / 128.0  # fixed_image_standardization used in training
    tensor = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = facenet(tensor)[0].cpu().numpy()
    return emb / (np.linalg.norm(emb) + 1e-10)


def reference_embedding(detector, facenet, image):
    """Embedding of the largest face in a reference photo.

    Returns (embedding or None, message, face_count).
    """
    faces = detect_faces(detector, image, process_width=640, max_faces=10)
    if not faces:
        return None, "no face found", 0
    emb = encode_face(facenet, image, faces[0])
    if emb is None:
        return None, "could not read the face", len(faces)
    msg = "face found" if len(faces) == 1 else f"{len(faces)} faces - using the largest"
    return emb, msg, len(faces)


def match_faces(detector, facenet, frame, refs, threshold=0.55):
    """Find faces in a frame and compare each with the reference embeddings.

    ``refs`` is an (N, 512) array. Returns a list of
    {"box", "sim", "is_target"} - the same logic for videos and the live webcam.
    """
    annotations = []
    for box in detect_faces(detector, frame):
        emb = encode_face(facenet, frame, box)
        if emb is None:
            continue
        sim = float((refs @ emb).max())   # best match over all photos
        annotations.append({"box": box, "sim": sim, "is_target": sim >= threshold})
    return annotations


def _open_writer(path, fps, size):
    """H.264 (plays in browsers) if available, otherwise MPEG-4."""
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError("Could not create the output video")


def draw_annotations(frame, annotations):
    for a in annotations:
        x1, y1, x2, y2 = a["box"]
        if a["is_target"]:
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label = f"TARGET {a['sim']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(y1, th + 12)
            cv2.rectangle(frame, (x1, ty - th - 12), (x1 + tw + 10, ty), (0, 0, 255), -1)
            cv2.putText(frame, label, (x1 + 5, ty - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 2)
            cv2.putText(frame, f"{a['sim']:.0%}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
    return frame


def search_video(detector, facenet, video_path, ref_embeddings, output_path,
                 threshold=0.55, frame_skip=3, progress=None, preview=None,
                 preview_every=10):
    """Mark the reference person in every frame of a video.

    ``progress(done_fraction)`` and ``preview(annotated_bgr_frame)`` are optional
    callbacks. Returns a dict with stats, time segments and best matching frames.
    """
    refs = np.stack(ref_embeddings)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    writer = _open_writer(output_path, fps, (w, h))

    frame_idx, processed, target_frames = 0, 0, 0
    annotations, found_times, best = [], [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_skip == 0:
                annotations = match_faces(detector, facenet, frame, refs, threshold)
                processed += 1
                hit = [a for a in annotations if a["is_target"]]
                if hit:
                    target_frames += 1
                    found_times.append(frame_idx / fps)
                    sim = max(a["sim"] for a in hit)
                    best.append((sim, frame_idx / fps, draw_annotations(frame.copy(), annotations)))
                    best = sorted(best, key=lambda t: t[0], reverse=True)[:6]
            frame = draw_annotations(frame, annotations)
            writer.write(frame)
            if preview is not None and frame_idx % (frame_skip * preview_every) == 0:
                preview(frame)
            frame_idx += 1
            if progress is not None and total:
                progress(min(1.0, frame_idx / total))
    finally:
        cap.release()
        writer.release()

    return {
        "frames": frame_idx,
        "checked_frames": processed,
        "target_frames": target_frames,
        "duration": frame_idx / fps,
        "segments": _segments(found_times, gap=max(1.0, 3 * frame_skip / fps)),
        "best": best,
    }


def _segments(times, gap):
    """Merge timestamps into (start, end) ranges."""
    segs = []
    for t in times:
        if segs and t - segs[-1][1] <= gap:
            segs[-1][1] = t
        else:
            segs.append([t, t])
    return [(s, e) for s, e in segs]


class LiveRecognizer:
    """Live webcam face search.

    One thread reads the camera (always keeping only the newest frame) and
    another runs ``match_faces`` on the newest frame, so the picture stays
    smooth while recognition runs as fast as the CPU allows. Uses exactly the
    same detection and matching as the video search.
    """

    def __init__(self, detector, facenet, ref_embeddings, threshold=0.55, camera=0):
        import threading
        self.detector, self.facenet = detector, facenet
        self.refs = np.stack(ref_embeddings)
        self.threshold = threshold
        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam {camera}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame, self._frame_id = None, 0
        self.annotations, self.match_fps = [], 0.0
        self.error = None
        self._running = True
        self._threads = [threading.Thread(target=self._read, daemon=True),
                         threading.Thread(target=self._match, daemon=True)]
        for t in self._threads:
            t.start()

    def _read(self):
        failures = 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                failures += 1
                if failures > 50:
                    self.error = "The webcam stopped sending frames"
                    return
                continue
            failures = 0
            with self._lock:
                self._frame, self._frame_id = frame, self._frame_id + 1

    def _match(self):
        import time
        last = None
        while self._running:
            with self._lock:
                frame, fid = self._frame, self._frame_id
            if frame is None or fid == last:
                time.sleep(0.01)
                continue
            last = fid
            start = time.time()
            try:
                self.annotations = match_faces(self.detector, self.facenet, frame,
                                               self.refs, self.threshold)
            except Exception as e:
                self.error = str(e)
                return
            dt = max(time.time() - start, 1e-3)
            self.match_fps = 1 / dt if not self.match_fps else 0.8 * self.match_fps + 0.2 / dt

    def latest(self):
        """(annotated BGR frame or None, annotations)"""
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
        ann = list(self.annotations)
        if frame is None:
            return None, ann
        return draw_annotations(frame, ann), ann

    def stop(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=2)
        self.cap.release()
