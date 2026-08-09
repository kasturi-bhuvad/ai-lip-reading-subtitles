"""
preprocess.py

Reads raw GRID videos, detects the face using OpenCV's built-in Haar Cascade detector,
estimates a mouth region-of-interest (ROI) as the lower third of the face bounding box,
and saves the resulting frame sequence as a .npy file (grayscale, normalized) for fast
loading during training.

Note: this uses Haar Cascades (not MediaPipe) specifically to avoid MediaPipe's
protobuf/TensorFlow dependency conflicts on some platforms (e.g. Google Colab). Haar
Cascades ship with opencv-python, so there's nothing extra to install. It's less precise
than a landmark-based mouth crop, but is reliable and more than sufficient for GRID's
fixed, frontal-camera recordings.

Usage:
    python preprocess.py --input_dir data/raw/s1 --output_dir data/processed/s1
"""

import argparse
import os
import glob

import cv2
import numpy as np
from tqdm import tqdm

# Fixed output size for the mouth crop. Matches the classic LipNet input size.
MOUTH_WIDTH = 100
MOUTH_HEIGHT = 50

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def get_face_cascade():
    cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {FACE_CASCADE_PATH}")
    return cascade


def extract_mouth_crops(video_path, face_cascade):
    """Returns a numpy array of shape (T, MOUTH_HEIGHT, MOUTH_WIDTH), grayscale, uint8."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    last_face_box = None  # (x, y, w, h) of the most recent successful detection

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        if len(faces) == 0:
            if last_face_box is None:
                # No face detected yet at all — skip this frame.
                continue
            fx, fy, fw, fh = last_face_box
        else:
            # Take the largest detected face (most likely the main speaker).
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            last_face_box = (fx, fy, fw, fh)

        # Mouth region: lower third of the face box, horizontally centered.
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

    return np.stack(frames, axis=0)  # (T, H, W)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Folder of raw .mpg/.mp4 videos")
    parser.add_argument("--output_dir", required=True, help="Where to save processed .npy files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    video_paths = sorted(
        glob.glob(os.path.join(args.input_dir, "*.mpg"))
        + glob.glob(os.path.join(args.input_dir, "*.mp4"))
    )

    if not video_paths:
        print(f"No videos found in {args.input_dir}")
        return

    face_cascade = get_face_cascade()
    for video_path in tqdm(video_paths, desc="Preprocessing videos"):
        name = os.path.splitext(os.path.basename(video_path))[0]
        out_path = os.path.join(args.output_dir, f"{name}.npy")

        if os.path.exists(out_path):
            continue  # already processed

        frames = extract_mouth_crops(video_path, face_cascade)
        if frames is None:
            print(f"Warning: no frames extracted for {video_path}, skipping.")
            continue

        np.save(out_path, frames)

    print(f"Done. Processed files saved to {args.output_dir}")


if __name__ == "__main__":
    main()
