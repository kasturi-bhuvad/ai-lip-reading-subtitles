"""
model.py

A simplified LipNet-style architecture:
    3D CNN front-end (spatiotemporal feature extraction)
    -> Bidirectional GRU (temporal sequence modeling)
    -> Linear + log_softmax (per-timestep character distribution for CTC)

Input:  (B, 1, T, H, W)  grayscale mouth-crop video clips
Output: (T, B, VOCAB_SIZE)  log-probabilities, time-major (required by CTCLoss)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LipReadingModel(nn.Module):
    def __init__(self, vocab_size, hidden_size=256, rnn_layers=2, dropout=0.3):
        super().__init__()

        # --- 3D CNN front-end ---
        # Progressively downsamples spatial dims while keeping temporal dim mostly intact,
        # so we still have ~T timesteps left for the RNN/CTC to align against.
        self.conv1 = nn.Conv3d(1, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2))
        self.bn1 = nn.BatchNorm3d(32)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv2 = nn.Conv3d(32, 64, kernel_size=(3, 5, 5), stride=(1, 1, 1), padding=(1, 2, 2))
        self.bn2 = nn.BatchNorm3d(64)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv3 = nn.Conv3d(64, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
        self.bn3 = nn.BatchNorm3d(96)
        self.pool3 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.dropout3d = nn.Dropout3d(dropout)

        # After the conv/pool stack on a 50x100 (H x W) input, spatial dims shrink to 3x6
        # (96 channels x 3 x 6 = 1728). This gets flattened per-timestep before the RNN.
        # If you change MOUTH_WIDTH/MOUTH_HEIGHT in preprocess.py, recompute this constant
        # by printing x.shape right before the .view() call in forward() below.
        self.cnn_output_dim = 96 * 3 * 6

        # --- Temporal modeling ---
        self.gru = nn.GRU(
            input_size=self.cnn_output_dim,
            hidden_size=hidden_size,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )

        # --- CTC output head ---
        self.fc = nn.Linear(hidden_size * 2, vocab_size)  # *2 for bidirectional

    def forward(self, x):
        # x: (B, 1, T, H, W)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = self.dropout3d(x)

        # x: (B, C, T, H', W') -> reshape to (B, T, C*H'*W') for the RNN
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # (B, T, C, H, W)
        x = x.view(B, T, C * H * W)

        x, _ = self.gru(x)         # (B, T, hidden*2)
        x = self.fc(x)             # (B, T, vocab_size)
        x = F.log_softmax(x, dim=-1)

        x = x.permute(1, 0, 2)     # (T, B, vocab_size) -- CTCLoss expects time-major
        return x


def greedy_ctc_decode(log_probs, idx_to_char, blank_idx=0):
    """
    Simple greedy CTC decoder: take argmax per timestep, collapse repeats, remove blanks.
    log_probs: (T, B, vocab_size)
    Returns: list of decoded strings, one per batch item.
    """
    preds = log_probs.argmax(dim=-1).permute(1, 0)  # (B, T)
    results = []
    for seq in preds:
        chars = []
        prev = None
        for idx in seq.tolist():
            if idx != prev and idx != blank_idx:
                chars.append(idx_to_char.get(idx, ""))
            prev = idx
        results.append("".join(chars))
    return results
