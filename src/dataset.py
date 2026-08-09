"""
dataset.py

PyTorch Dataset for the preprocessed GRID mouth-crop sequences (.npy files) paired with
their text labels (from GRID's .align files). Encodes text as character sequences for
CTC training.

Expected folder layout:
    data/processed/s1/bbaf2n.npy
    data/raw/s1/align/bbaf2n.align   <- word-level alignment file from GRID

GRID align file format (one line per word):
    <start_frame> <end_frame> <word>
    e.g.
    0 23750 sil
    23750 29500 bin
    ...
"""

import os
import glob

import numpy as np
import torch
from torch.utils.data import Dataset

# Character vocabulary: lowercase letters + space + CTC blank token at index 0.
CHARS = " abcdefghijklmnopqrstuvwxyz"
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # +1 reserves 0 for CTC blank
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}
BLANK_IDX = 0
VOCAB_SIZE = len(CHARS) + 1  # +1 for blank


def text_to_indices(text):
    text = text.lower().strip()
    return [CHAR_TO_IDX[c] for c in text if c in CHAR_TO_IDX]


def indices_to_text(indices):
    return "".join(IDX_TO_CHAR.get(i, "") for i in indices)


def read_align_file(align_path):
    """Reads a GRID .align file and returns the sentence with 'sil' (silence) removed."""
    words = []
    with open(align_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            _, _, word = parts
            if word.lower() != "sil":
                words.append(word)
    return " ".join(words)


class GridDataset(Dataset):
    def __init__(self, processed_dir, align_dir, max_frames=75):
        """
        processed_dir: folder of .npy mouth-crop sequences (from preprocess.py)
        align_dir: folder of matching .align files
        max_frames: pad/truncate videos to this many frames (GRID clips are ~75 frames @ 25fps)
        """
        self.processed_dir = processed_dir
        self.align_dir = align_dir
        self.max_frames = max_frames

        self.samples = []
        for npy_path in sorted(glob.glob(os.path.join(processed_dir, "*.npy"))):
            name = os.path.splitext(os.path.basename(npy_path))[0]
            align_path = os.path.join(align_dir, f"{name}.align")
            if os.path.exists(align_path):
                self.samples.append((npy_path, align_path))

        if not self.samples:
            raise ValueError(
                f"No matching (video, align) pairs found in {processed_dir} / {align_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        npy_path, align_path = self.samples[idx]

        frames = np.load(npy_path).astype(np.float32) / 255.0  # (T, H, W)
        text = read_align_file(align_path)
        label = text_to_indices(text)

        # Pad or truncate frames to a fixed length for batching.
        T = frames.shape[0]
        if T < self.max_frames:
            pad = np.zeros((self.max_frames - T, *frames.shape[1:]), dtype=np.float32)
            frames = np.concatenate([frames, pad], axis=0)
            input_length = T
        else:
            frames = frames[: self.max_frames]
            input_length = self.max_frames

        # Add channel dim: (T, H, W) -> (1, T, H, W) for 3D conv (C, T, H, W)
        frames = np.expand_dims(frames, axis=0)

        return {
            "frames": torch.from_numpy(frames),          # (1, T, H, W)
            "label": torch.tensor(label, dtype=torch.long),
            "input_length": input_length,
            "label_length": len(label),
            "text": text,
        }


def collate_fn(batch):
    """Pads labels to the same length within a batch (frames are already fixed-length)."""
    frames = torch.stack([b["frames"] for b in batch])
    input_lengths = torch.tensor([b["input_length"] for b in batch], dtype=torch.long)
    label_lengths = torch.tensor([b["label_length"] for b in batch], dtype=torch.long)

    max_label_len = max(b["label_length"] for b in batch)
    labels = torch.zeros((len(batch), max_label_len), dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, : b["label_length"]] = b["label"]

    texts = [b["text"] for b in batch]

    return {
        "frames": frames,
        "labels": labels,
        "input_lengths": input_lengths,
        "label_lengths": label_lengths,
        "texts": texts,
    }
