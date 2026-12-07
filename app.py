"""Face search app: add photos of a person, add a video, find that person.

    streamlit run app.py
"""
import glob
import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st

import face_core

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "data", "reference_faces")
VIDEO_DIR = os.path.join(BASE_DIR, "data", "input_videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output_videos")
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm", "m4v", "wmv"]

st.set_page_config(page_title="Face Search", page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner="Loading face models (first time only)...")
def models():
    return face_core.load_models()


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


@st.cache_data(show_spinner=False, max_entries=500)
def analyse_photo(data):
    """(rgb thumbnail or None, embedding or None, message) - cached per photo."""
    img = decode(data)
    if img is None:
        return None, None, "unreadable image"
    det, net = models()
    emb, msg, _ = face_core.reference_embedding(det, net, img)
    thumb = cv2.resize(img, (240, int(240 * img.shape[0] / img.shape[1])))
    return cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB), emb, msg


def fmt(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


st.title("🎯 Face Search")
st.caption("Add photos of a person, then add a video - the app marks that person "
           "wherever they appear.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Match threshold", 0.40, 0.85, 0.55, 0.01,
                          help="How similar a face must be to the photos to count as the person. "
                               "Higher = fewer false matches, lower = finds the person more often.")
    frame_skip = st.select_slider("Check every Nth frame", [1, 2, 3, 4, 6], value=3,
                                  help="Higher = faster, boxes update less often.")

detector, facenet = models()

# ---------------------------------------------------------------- 1. photos
st.header("1. Add photos of the person")
st.write("Several photos (front, turned left/right, different light) give the best results.")

if "camera_photos" not in st.session_state:
    st.session_state.camera_photos = []

col_up, col_cam = st.columns(2)
with col_up:
    uploads = st.file_uploader("Upload photos", type=IMAGE_TYPES,
                               accept_multiple_files=True, key="photos")
with col_cam:
    with st.expander("📷 Or take photos with the webcam"):
        shot = st.camera_input("Take a photo", key=f"cam_{len(st.session_state.camera_photos)}")
        if shot is not None:
            st.session_state.camera_photos.append(shot.getvalue())
            st.rerun()
        if st.session_state.camera_photos and st.button("Remove webcam photos"):
            st.session_state.camera_photos = []
            st.rerun()

saved_refs = sorted(glob.glob(os.path.join(REF_DIR, "target_*.jpg")))
use_saved = False
if saved_refs:
    use_saved = st.checkbox(f"Also use the {len(saved_refs)} saved photos in data/reference_faces",
                            value=not uploads and not st.session_state.camera_photos)

photos = [(f.name, f.getvalue()) for f in (uploads or [])]
photos += [(f"webcam {i + 1}", d) for i, d in enumerate(st.session_state.camera_photos)]
if use_saved:
    photos += [(os.path.basename(p), open(p, "rb").read()) for p in saved_refs]

ref_embeddings = []
if photos:
    max_shown = 24
    cols = st.columns(6)
    with st.spinner("Checking photos for faces..."):
        for i, (name, data) in enumerate(photos):
            thumb, emb, msg = analyse_photo(data)
            if emb is not None:
                ref_embeddings.append(emb)
            if i < max_shown:
                with cols[i % 6]:
                    if thumb is not None:
                        st.image(thumb, use_container_width=True)
                    st.caption(("✅ " if emb is not None else "❌ ") + f"{name}: {msg}")
    if len(photos) > max_shown:
        st.caption(f"... and {len(photos) - max_shown} more")
    if ref_embeddings:
        st.success(f"{len(ref_embeddings)} of {len(photos)} photos have a usable face.")
    else:
        st.error("None of the photos has a detectable face. Use clear, front-facing photos.")
else:
    st.info("Upload at least one photo (or take one with the webcam).")

# ---------------------------------------------------------------- 2. source
st.header("2. Where to look for the person")
source = st.radio("Search in", ["🎬 A video file", "📹 Live webcam"], horizontal=True,
                  label_visibility="collapsed")

if source == "📹 Live webcam":
    st.write("The webcam is read on this computer, and every face is compared with the "
             "photos above - the same detection and matching as the video search.")
    cam_index = st.number_input("Camera number", 0, 9, 0,
                                help="0 = built-in webcam, 1 = second camera, ...")
    c1, c2, _ = st.columns([1, 1, 4])
    start_live = c1.button("▶ Start live search", type="primary", disabled=not ref_embeddings)
    stop_live = c2.button("⏹ Stop")
    if not ref_embeddings:
        st.info("Add at least one photo with a face first.")
    if start_live:
        st.session_state.live = True
    if stop_live:
        st.session_state.live = False

    if st.session_state.get("live"):
        status = st.empty()
        view = st.empty()
        try:
            live = face_core.LiveRecognizer(detector, facenet, ref_embeddings,
                                            threshold=threshold, camera=int(cam_index))
        except RuntimeError as e:
            st.session_state.live = False
            st.error(str(e))
            st.stop()
        frames, t0 = 0, time.time()
        try:
            while True:
                if live.error:
                    st.error(live.error)
                    break
                frame, ann = live.latest()
                if frame is None:
                    time.sleep(0.02)
                    continue
                frames += 1
                fps = frames / max(time.time() - t0, 1e-3)
                targets = [a for a in ann if a["is_target"]]
                if targets:
                    best = max(a["sim"] for a in targets)
                    status.success(f"✅ Person found - {best:.0%} match  |  "
                                   f"faces in view: {len(ann)}  |  video {fps:.0f} FPS, "
                                   f"recognition {live.match_fps:.1f}/s")
                elif ann:
                    status.warning(f"Faces in view: {len(ann)} - none match the photos  |  "
                                   f"best {max(a['sim'] for a in ann):.0%}")
                else:
                    status.info("No face in view")
                view.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB",
                           use_container_width=True)
                time.sleep(0.03)
        finally:
            live.stop()
    st.stop()

video_file = st.file_uploader("Upload a video", type=VIDEO_TYPES, key="video")
saved_videos = sorted(p for p in glob.glob(os.path.join(VIDEO_DIR, "*"))
                      if p.lower().rsplit(".", 1)[-1] in VIDEO_TYPES)
saved_choice = None
if not video_file and saved_videos:
    names = ["-"] + [os.path.basename(p) for p in saved_videos]
    pick = st.selectbox("...or use a video from data/input_videos", names)
    if pick != "-":
        saved_choice = os.path.join(VIDEO_DIR, pick)

video_path = None
if video_file is not None:
    suffix = "." + video_file.name.rsplit(".", 1)[-1]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(video_file.getvalue())
    tmp.close()
    video_path = tmp.name
elif saved_choice:
    video_path = saved_choice

# ---------------------------------------------------------------- 3. search
st.header("3. Find the person")
ready = bool(ref_embeddings) and video_path is not None
if st.button("🔍 Find this person in the video", type="primary", disabled=not ready):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"face_search_{int(time.time())}.mp4")
    bar = st.progress(0.0, text="Searching the video...")
    live = st.empty()
    start = time.time()
    try:
        result = face_core.search_video(
            detector, facenet, video_path, ref_embeddings, out_path,
            threshold=threshold, frame_skip=frame_skip,
            progress=lambda p: bar.progress(p, text=f"Searching the video... {p:.0%}"),
            preview=lambda f: live.image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB),
                                         caption="Live preview", use_container_width=True))
    except Exception as e:
        bar.empty()
        st.error(f"Could not process the video: {e}")
        st.stop()
    finally:
        if video_file is not None and video_path and os.path.exists(video_path):
            os.remove(video_path)
    bar.progress(1.0, text=f"Done in {time.time() - start:.0f} s")
    live.empty()
    st.session_state.result = (result, out_path)

if "result" in st.session_state:
    result, out_path = st.session_state.result
    found = result["target_frames"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Video length", fmt(result["duration"]))
    c2.metric("Frames checked", result["checked_frames"])
    c3.metric("Person found in", f"{found} checked frames")

    if result["segments"]:
        st.success("Person appears at: " + ", ".join(
            f"{fmt(s)}" if e - s < 0.5 else f"{fmt(s)}-{fmt(e)}" for s, e in result["segments"]))
    else:
        st.warning("The person was not found. Try more/clearer photos or a lower match threshold.")

    if os.path.exists(out_path):
        st.subheader("Result video")
        with open(out_path, "rb") as f:
            video_bytes = f.read()
        st.video(video_bytes)
        st.download_button("⬇️ Download result video", video_bytes,
                           file_name=os.path.basename(out_path), mime="video/mp4")

    if result["best"]:
        st.subheader("Best matches")
        cols = st.columns(3)
        for i, (sim, t, frame) in enumerate(result["best"]):
            with cols[i % 3]:
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                         caption=f"{fmt(t)} - {sim:.0%} match", use_container_width=True)
