"""
prepare_demo_videos.py

Batch-converts a handful of GRID videos to browser-playable .mp4 (using imageio-ffmpeg,
which needs no system-level ffmpeg install), then runs inference directly on each one
(bypassing the browser entirely) so you can see which clips the model handles well.

This solves two problems at once:
1. GRID's raw .mpg files won't play in a browser <video> tag (old codec) -> convert to mp4
2. Not every clip predicts well (single-speaker model, only 40 epochs) -> test first,
   pick your best 2-3 clips for tomorrow's live demo instead of gambling live.

Usage (run from project root):
    python src/prepare_demo_videos.py --num_videos 15
"""

import argparse
import os
import glob
import subprocess

import torch
import imageio_ffmpeg

from dataset import IDX_TO_CHAR, BLANK_IDX, VOCAB_SIZE
from model import LipReadingModel, greedy_ctc_decode
from preprocess import get_face_cascade
from infer import chunk_video, extract_window_frames, prepare_tensor


def convert_to_mp4(src_path, dst_path):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg_exe, "-y", "-i", src_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", dst_path]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def predict_video(video_path, model, face_cascade, device):
    windows = chunk_video(video_path)
    texts = []
    for start_sec, end_sec in windows:
        frames = extract_window_frames(video_path, start_sec, end_sec, face_cascade)
        if frames is None:
            continue
        tensor = prepare_tensor(frames).to(device)
        with torch.no_grad():
            log_probs = model(tensor)
            pred_text = greedy_ctc_decode(log_probs, IDX_TO_CHAR, BLANK_IDX)[0]
        if pred_text.strip():
            texts.append(pred_text)
    return " ".join(texts) if texts else "(no text predicted)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="data/raw/s1")
    parser.add_argument("--output_dir", default="demo_videos")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--num_videos", type=int, default=15)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LipReadingModel(vocab_size=VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    face_cascade = get_face_cascade()

    video_paths = sorted(glob.glob(os.path.join(args.input_dir, "*.mpg")))[: args.num_videos]

    print(f"Testing {len(video_paths)} videos...\n")
    results = []

    for src_path in video_paths:
        name = os.path.splitext(os.path.basename(src_path))[0]
        dst_path = os.path.join(args.output_dir, f"{name}.mp4")

        # Convert (skip if already converted)
        if not os.path.exists(dst_path):
            try:
                convert_to_mp4(src_path, dst_path)
            except subprocess.CalledProcessError:
                print(f"  [SKIP] {name}: conversion failed")
                continue

        # Predict directly on the original .mpg (playback format doesn't matter for inference)
        pred = predict_video(src_path, model, face_cascade, device)
        results.append((name, pred))
        print(f"  {name}: {pred}")

    print("\n--- Summary ---")
    print("Use one of these .mp4 files (in the 'demo_videos' folder) for your live demo:")
    for name, pred in results:
        if pred != "(no text predicted)":
            print(f"  GOOD: {name}.mp4  ->  '{pred}'")


if __name__ == "__main__":
    main()
