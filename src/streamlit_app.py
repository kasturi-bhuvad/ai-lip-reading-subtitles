"""
streamlit_app.py

Streamlit version of the lip-reading demo, for free deployment on Streamlit
Community Cloud.
"""

import os
import tempfile

import streamlit as st
import torch

from dataset import IDX_TO_CHAR, BLANK_IDX, VOCAB_SIZE
from model import LipReadingModel, greedy_ctc_decode
from preprocess import get_face_cascade
from infer import chunk_video, extract_window_frames, prepare_tensor
from subtitles import write_srt
from llm_correction import correct_prediction
from burn_subtitles import burn_subtitles

CHECKPOINT_PATH = "checkpoints/best.pt"

st.set_page_config(page_title="AI Lip Reading & Subtitle Generator", layout="wide")


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LipReadingModel(vocab_size=VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    return model, device


@st.cache_resource
def load_face_cascade():
    return get_face_cascade()


def format_srt_preview(entries, key):
    lines = []
    for e in entries:
        lines.append(f"[{e['start']:.1f}s - {e['end']:.1f}s]  {e[key]}")
    return "\n".join(lines) if lines else "(No speech detected / no text predicted)"


def run_lipreading(video_path, model, device, face_cascade):
    windows = chunk_video(video_path)
    entries = []

    progress = st.progress(0, text="Processing video...")
    for i, (start_sec, end_sec) in enumerate(windows):
        frames = extract_window_frames(video_path, start_sec, end_sec, face_cascade)
        if frames is not None:
            tensor = prepare_tensor(frames).to(device)
            with torch.no_grad():
                log_probs = model(tensor)
                raw_text = greedy_ctc_decode(log_probs, IDX_TO_CHAR, BLANK_IDX)[0]

            if raw_text.strip():
                corrected_text = correct_prediction(raw_text)
                entries.append({
                    "start": start_sec, "end": end_sec,
                    "raw": raw_text, "corrected": corrected_text,
                })
        progress.progress((i + 1) / max(len(windows), 1))
    progress.empty()

    srt_entries = [{"start": e["start"], "end": e["end"], "text": e["corrected"]} for e in entries]
    srt_path = os.path.join(tempfile.gettempdir(), "output.srt")
    write_srt(srt_entries, srt_path)

    captioned_path = os.path.join(tempfile.gettempdir(), "captioned_output.mp4")
    burn_subtitles(video_path, srt_entries, captioned_path)

    return entries, srt_path, captioned_path


st.title("AI Lip Reading & Subtitle Generation")
st.markdown(
    "Upload a short video of someone speaking (front-facing, well-lit works best). "
    "The model reads lip movements and generates subtitles — **no audio is used at all.** "
    "A language model then cleans up the raw prediction, and captions are burned "
    "directly into the video."
)
st.info(
    "Trained on the GRID corpus (fixed command-style sentences, e.g. \"place blue "
    "at f two now\") across 5 speakers, so accuracy is best on similar short, "
    "clearly-enunciated commands rather than open, natural speech."
)

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mpg"])

if uploaded_file is not None:
    tmp_path = os.path.join(tempfile.gettempdir(), uploaded_file.name)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.video(tmp_path)

    if st.button("Generate Subtitles", type="primary"):
        model, device = load_model()
        face_cascade = load_face_cascade()

        with st.spinner("Running model..."):
            entries, srt_path, captioned_path = run_lipreading(tmp_path, model, device, face_cascade)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Raw model prediction")
            st.text_area("Raw", format_srt_preview(entries, "raw"), height=150, label_visibility="collapsed")
        with col2:
            st.subheader("AI-corrected subtitles")
            st.text_area("Corrected", format_srt_preview(entries, "corrected"), height=150, label_visibility="collapsed")

        st.subheader("Video with burned-in captions")
        st.video(captioned_path)

        with open(srt_path, "rb") as f:
            st.download_button("Download corrected .srt file", f, file_name="subtitles.srt")
