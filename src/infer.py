"""
infer.py

Runs a trained LipReadingModel on an input video and produces subtitles.

Approach (kept simple for a learning project): split the video into fixed-length
windows (default 3s, matching GRID clip length), run the model on each window
independently, and write one subtitle line per window.

Usage:
    python infer.py --video path/to/video.mp4 --checkpoint checkpoints/best.pt --out output.srt
"""

import argparse

import cv2
import numpy as np
import torch

from dataset import IDX_TO_CHAR, BLANK_IDX, VOCAB_SIZE
from model import LipReadingModel, greedy_ctc_decode
from preprocess import extract_mouth_crops, get_face_cascade, MOUTH_WIDTH, MOUTH_HEIGHT
from subtitles import write_srt

WINDOW_SECONDS = 3.0
MAX_FRAMES = 75  # must match training (dataset.py's max_frames)


def get_video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return fps


def chunk_video(video_path, window_seconds=WINDOW_SECONDS):
    """Splits a video into temporary window clips and returns list of (start_sec, end_sec)."""
    fps = get_video_fps(video_path)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    frames_per_window = int(window_seconds * fps)
    windows = []
    start_frame = 0
    while start_frame < total_frames:
        end_frame = min(start_frame + frames_per_window, total_frames)
        windows.append((start_frame / fps, end_frame / fps))
        start_frame = end_frame

    return windows


def extract_window_frames(video_path, start_sec, end_sec, face_cascade):
    """Extracts mouth-crop frames for a specific time window of the video."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    last_face_box = None

    for _ in range(end_frame - start_frame):
        ret, frame = cap.read()
        if not ret:
            break

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        if len(faces) == 0:
            if last_face_box is None:
                continue
            fx, fy, fw, fh = last_face_box
        else:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            last_face_box = (fx, fy, fw, fh)

        mouth_y1 = fy + int(fh * 0.65)
        mouth_y2 = fy + int(fh * 0.95)
        mouth_x1 = fx + int(fw * 0.15)
        mouth_x2 = fx + int(fw * 0.85)

        crop = frame[mouth_y1:mouth_y2, mouth_x1:mouth_x2]
        if crop.size == 0:
            if frames:
                frames.append(frames[-1])
            continue

        crop = cv2.resize(crop, (MOUTH_WIDTH, MOUTH_HEIGHT))
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        frames.append(gray)

    cap.release()
    if not frames:
        return None
    return np.stack(frames, axis=0)


def prepare_tensor(frames, max_frames=MAX_FRAMES):
    frames = frames.astype(np.float32) / 255.0
    T = frames.shape[0]
    if T < max_frames:
        pad = np.zeros((max_frames - T, *frames.shape[1:]), dtype=np.float32)
        frames = np.concatenate([frames, pad], axis=0)
    else:
        frames = frames[:max_frames]
    frames = np.expand_dims(frames, axis=0)  # channel dim
    frames = np.expand_dims(frames, axis=0)  # batch dim
    return torch.from_numpy(frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="output.srt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LipReadingModel(vocab_size=VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    windows = chunk_video(args.video)
    print(f"Split video into {len(windows)} windows of ~{WINDOW_SECONDS}s each.")

    entries = []
    face_cascade = get_face_cascade()
    for start_sec, end_sec in windows:
        frames = extract_window_frames(args.video, start_sec, end_sec, face_cascade)
        if frames is None:
            continue

        tensor = prepare_tensor(frames).to(device)
        with torch.no_grad():
            log_probs = model(tensor)
            pred_text = greedy_ctc_decode(log_probs, IDX_TO_CHAR, BLANK_IDX)[0]

        if pred_text.strip():
            entries.append({"start": start_sec, "end": end_sec, "text": pred_text})

    write_srt(entries, args.out)


if __name__ == "__main__":
    main()
