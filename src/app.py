"""
app.py

Gradio web demo for the lip-reading project. Upload a video -> model predicts raw
text -> Groq LLM cleans it up using GRID's known grammar -> subtitles shown as text
AND burned directly into a downloadable captioned video.
"""

import os
import tempfile

import gradio as gr
import torch

from dataset import IDX_TO_CHAR, BLANK_IDX, VOCAB_SIZE
from model import LipReadingModel, greedy_ctc_decode
from preprocess import get_face_cascade
from infer import chunk_video, extract_window_frames, prepare_tensor
from subtitles import write_srt
from llm_correction import correct_prediction
from burn_subtitles import burn_subtitles

CHECKPOINT_PATH = "checkpoints/best.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading model on {device}...")

model = LipReadingModel(vocab_size=VOCAB_SIZE).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.eval()

face_cascade = get_face_cascade()


def format_srt_preview(entries, key):
    lines = []
    for e in entries:
        lines.append(f"[{e['start']:.1f}s - {e['end']:.1f}s]  {e[key]}")
    return "\n".join(lines) if lines else "(No speech detected / no text predicted)"


def run_lipreading(video_path):
    if video_path is None:
        return "Please upload a video first.", "", None, None

    windows = chunk_video(video_path)
    entries = []

    for start_sec, end_sec in windows:
        frames = extract_window_frames(video_path, start_sec, end_sec, face_cascade)
        if frames is None:
            continue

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

    srt_entries = [{"start": e["start"], "end": e["end"], "text": e["corrected"]} for e in entries]
    srt_path = os.path.join(tempfile.gettempdir(), "output.srt")
    write_srt(srt_entries, srt_path)

    # Burn corrected subtitles directly into a copy of the video
    captioned_path = os.path.join(tempfile.gettempdir(), "captioned_output.mp4")
    burn_subtitles(video_path, srt_entries, captioned_path)

    raw_preview = format_srt_preview(entries, "raw")
    corrected_preview = format_srt_preview(entries, "corrected")
    return raw_preview, corrected_preview, srt_path, captioned_path


with gr.Blocks(title="AI Lip Reading & Subtitle Generator") as demo:
    gr.Markdown(
        """
        # AI Lip Reading & Subtitle Generation
        Upload a short video of someone speaking (front-facing, well-lit works best).
        The model reads lip movements and generates subtitles — no audio is used at all.
        A language model then cleans up the raw prediction, and captions are burned
        directly into the video.

        **Note:** trained on the GRID corpus (fixed command-style sentences) across
        5 speakers, so accuracy is best on similar short, clearly-enunciated commands.
        """
    )

    with gr.Row():
        video_input = gr.Video(label="Upload video or record via webcam", sources=["upload", "webcam"])
        video_output = gr.Video(label="Your video (for reference)")

    generate_btn = gr.Button("Generate Subtitles", variant="primary")

    with gr.Row():
        raw_output = gr.Textbox(label="Raw model prediction", lines=6)
        corrected_output = gr.Textbox(label="AI-corrected subtitles", lines=6)

    with gr.Row():
        srt_download = gr.File(label="Download corrected .srt file")
        captioned_video = gr.Video(label="Video with burned-in captions")

    def on_upload(video_path):
        return video_path

    video_input.change(fn=on_upload, inputs=video_input, outputs=video_output)
    generate_btn.click(
        fn=run_lipreading,
        inputs=video_input,
        outputs=[raw_output, corrected_output, srt_download, captioned_video],
    )


if __name__ == "__main__":
    demo.launch(share=True)
