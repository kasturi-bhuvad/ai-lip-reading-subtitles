"""
evaluate.py

Computes WER/CER for the trained model on a given dataset split, comparing greedy
decoding against beam search decoding side by side.
"""

import argparse
import os
import glob
import random
import time

import torch
from torch.utils.data import DataLoader
import jiwer

from dataset import GridDataset, collate_fn, IDX_TO_CHAR, BLANK_IDX, VOCAB_SIZE
from model import LipReadingModel, greedy_ctc_decode
from beam_search import beam_search_ctc_decode


def build_eval_dataset(data_dir, align_dir, speakers=None, max_samples=None, seed=42):
    if speakers is None:
        speakers = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(data_dir, "*"))) if os.path.isdir(p)]

    all_samples = []
    for spk in speakers:
        proc_path = os.path.join(data_dir, spk)
        align_path = os.path.join(align_dir, spk, "align")
        if not os.path.isdir(proc_path) or not os.path.isdir(align_path):
            continue
        try:
            ds = GridDataset(proc_path, align_path)
            all_samples.extend([ds[i] for i in range(len(ds))])
        except ValueError:
            continue

    if max_samples and len(all_samples) > max_samples:
        random.seed(seed)
        all_samples = random.sample(all_samples, max_samples)

    return all_samples


def report(name, truths, preds):
    pairs = [(p, t) for p, t in zip(preds, truths) if t.strip()]
    preds_f = [p for p, t in pairs]
    truths_f = [t for p, t in pairs]
    wer = jiwer.wer(truths_f, preds_f)
    cer = jiwer.cer(truths_f, preds_f)
    print(f"\n=== {name} ({len(pairs)} samples) ===")
    print(f"  WER: {wer*100:.1f}%  (Word Accuracy: {(1-wer)*100:.1f}%)")
    print(f"  CER: {cer*100:.1f}%  (Character Accuracy: {(1-cer)*100:.1f}%)")
    return wer, cer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--align_dir", default="data/raw")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--speakers", nargs="*", default=None)
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--beam_width", type=int, default=10)
    parser.add_argument("--skip_beam", action="store_true", help="Only run greedy (faster)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = LipReadingModel(vocab_size=VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    samples = build_eval_dataset(args.data_dir, args.align_dir, args.speakers, args.max_samples)
    print(f"Evaluating on {len(samples)} samples...")

    if not samples:
        print("No samples found -- check --data_dir / --align_dir / --speakers.")
        return

    all_greedy_preds = []
    all_beam_preds = []
    all_truths = []

    loader = DataLoader(samples, batch_size=args.batch_size, collate_fn=collate_fn)

    greedy_time = 0.0
    beam_time = 0.0

    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            log_probs = model(frames)

            t0 = time.time()
            greedy_preds = greedy_ctc_decode(log_probs, IDX_TO_CHAR, BLANK_IDX)
            greedy_time += time.time() - t0
            all_greedy_preds.extend(greedy_preds)

            if not args.skip_beam:
                t0 = time.time()
                beam_preds = beam_search_ctc_decode(log_probs, IDX_TO_CHAR, BLANK_IDX, beam_width=args.beam_width)
                beam_time += time.time() - t0
                all_beam_preds.extend(beam_preds)

            all_truths.extend(batch["texts"])

    print(f"\nGreedy decode time: {greedy_time:.2f}s total")
    greedy_wer, greedy_cer = report("Greedy Decoding", all_truths, all_greedy_preds)

    if not args.skip_beam:
        print(f"Beam search decode time: {beam_time:.2f}s total (beam_width={args.beam_width})")
        beam_wer, beam_cer = report("Beam Search Decoding", all_truths, all_beam_preds)

        print(f"\n=== Improvement from beam search ===")
        print(f"  WER: {greedy_wer*100:.1f}% -> {beam_wer*100:.1f}%  ({(greedy_wer-beam_wer)*100:+.1f} points)")
        print(f"  CER: {greedy_cer*100:.1f}% -> {beam_cer*100:.1f}%  ({(greedy_cer-beam_cer)*100:+.1f} points)")

    print("\n--- Sample comparison ---")
    n_show = min(5, len(all_truths))
    for i in range(n_show):
        print(f"  truth:  '{all_truths[i]}'")
        print(f"  greedy: '{all_greedy_preds[i]}'")
        if not args.skip_beam:
            print(f"  beam:   '{all_beam_preds[i]}'")
        print()


if __name__ == "__main__":
    main()
