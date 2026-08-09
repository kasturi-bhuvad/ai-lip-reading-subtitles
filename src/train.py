"""
train.py

Trains the LipReadingModel with CTC loss on preprocessed GRID data.

Usage:
    python train.py --data_dir data/processed --align_dir data/raw --epochs 50 --batch_size 8

Expects:
    data/processed/<speaker>/*.npy   (from preprocess.py)
    data/raw/<speaker>/align/*.align (GRID's own alignment files)
"""

import argparse
import os
import glob

import torch
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm
import jiwer

from dataset import GridDataset, collate_fn, VOCAB_SIZE, IDX_TO_CHAR, BLANK_IDX
from model import LipReadingModel, greedy_ctc_decode


def build_dataset(data_dir, align_dir):
    """Combines all speaker subfolders under data_dir into one dataset."""
    speaker_dirs = sorted(glob.glob(os.path.join(data_dir, "*")))
    datasets = []
    for speaker_path in speaker_dirs:
        speaker_name = os.path.basename(speaker_path)
        align_path = os.path.join(align_dir, speaker_name, "align")
        if not os.path.isdir(align_path):
            continue
        try:
            datasets.append(GridDataset(speaker_path, align_path))
        except ValueError:
            continue  # no matching pairs for this speaker, skip
    if not datasets:
        raise RuntimeError(
            "No valid (processed video, align) pairs found. Check --data_dir/--align_dir."
        )
    return ConcatDataset(datasets)


def evaluate_sample(model, batch, device):
    """Runs a forward pass on one batch and prints predicted vs. ground-truth text."""
    model.eval()
    with torch.no_grad():
        frames = batch["frames"].to(device)
        log_probs = model(frames)
        preds = greedy_ctc_decode(log_probs, IDX_TO_CHAR, BLANK_IDX)
    model.train()

    for pred, truth in zip(preds[:3], batch["texts"][:3]):
        print(f"    pred:  '{pred}'")
        print(f"    truth: '{truth}'")

    try:
        cer = jiwer.cer(batch["texts"], preds)
        print(f"    batch CER: {cer:.3f}")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder of processed speaker subfolders")
    parser.add_argument("--align_dir", required=True, help="Folder of raw speaker subfolders with align/")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = build_dataset(args.data_dir, args.align_dir)
    print(f"Total samples: {len(dataset)}")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=2,
    )

    model = LipReadingModel(vocab_size=VOCAB_SIZE).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed from {args.resume}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc_loss = torch.nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)

    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")

        for batch in pbar:
            frames = batch["frames"].to(device)
            labels = batch["labels"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            label_lengths = batch["label_lengths"].to(device)

            optimizer.zero_grad()
            log_probs = model(frames)  # (T, B, vocab_size)

            # NOTE: input_lengths here reflect original (pre-padding) video frame counts.
            # If your CNN front-end changes T (e.g., via temporal stride/pooling), you must
            # rescale these lengths accordingly before passing to CTCLoss.
            loss = ctc_loss(log_probs, labels, input_lengths, label_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch}: avg CTC loss = {avg_loss:.4f}")

        # Show a sample prediction every few epochs so you can sanity-check progress.
        if epoch % 5 == 0 or epoch == 1:
            sample_batch = next(iter(loader))
            evaluate_sample(model, sample_batch, device)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "best.pt"))

        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "last.pt"))

    print("Training complete.")


if __name__ == "__main__":
    main()
