"""
beam_search.py

A simple CTC beam search decoder, as an upgrade over greedy_ctc_decode.

Greedy decoding picks the single highest-probability character at each timestep,
which can lock in an early mistake with no way to recover. Beam search instead keeps
the top-K most probable partial sequences ("beams") at every step, extending each one
and pruning back down to the top-K -- this lets the decoder recover from a locally
ambiguous timestep by considering the sequence probability as a whole, not just one
step at a time.

Usage:
    from beam_search import beam_search_ctc_decode
    texts = beam_search_ctc_decode(log_probs, idx_to_char, blank_idx=0, beam_width=10)
"""

import math
import torch


def _logaddexp(a, b):
    """Plain-float log-sum-exp -- avoids creating a torch tensor per call, which
    is a meaningful speedup given how many times this runs in the inner loop."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_search_ctc_decode(log_probs, idx_to_char, blank_idx=0, beam_width=10):
    """
    log_probs: (T, B, vocab_size) log-probabilities from the model
    Returns: list of decoded strings, one per batch item.
    """
    T, B, V = log_probs.shape
    log_probs = log_probs.cpu()
    results = []

    for b in range(B):
        # Each beam: (sequence_tuple, log_prob_blank_ending, log_prob_nonblank_ending)
        # We track blank-ending and non-blank-ending probabilities separately, which is
        # the standard trick for correctly handling CTC's repeat-collapsing rule.
        beams = {(): (0.0, float("-inf"))}  # empty sequence: p_blank=1 (log=0), p_nonblank=0

        for t in range(T):
            frame_log_probs = log_probs[t, b]  # (vocab_size,)
            new_beams = {}

            # Only consider the top candidates at this timestep to keep it fast.
            top_k = torch.topk(frame_log_probs, min(beam_width, V))
            top_k_values = top_k.values.tolist()
            top_k_indices = top_k.indices.tolist()

            for seq, (p_b, p_nb) in beams.items():
                total_p = _logaddexp(p_b, p_nb)

                for log_p, idx in zip(top_k_values, top_k_indices):
                    if idx == blank_idx:
                        # Extending with blank: sequence text doesn't change.
                        key = seq
                        new_p_b, new_p_nb = new_beams.get(key, (float("-inf"), float("-inf")))
                        new_p_b = _logaddexp(new_p_b, total_p + log_p)
                        new_beams[key] = (new_p_b, new_p_nb)
                    else:
                        if seq and seq[-1] == idx:
                            # Same char repeated -- only extends via the blank-ending path
                            # (this is the CTC collapse rule: repeats without a blank
                            # between them collapse to one character).
                            key = seq
                            new_p_b, new_p_nb = new_beams.get(key, (float("-inf"), float("-inf")))
                            new_p_nb = _logaddexp(new_p_nb, p_nb + log_p)
                            new_beams[key] = (new_p_b, new_p_nb)

                            key2 = seq + (idx,)
                            new_p_b2, new_p_nb2 = new_beams.get(key2, (float("-inf"), float("-inf")))
                            new_p_nb2 = _logaddexp(new_p_nb2, p_b + log_p)
                            new_beams[key2] = (new_p_b2, new_p_nb2)
                        else:
                            key = seq + (idx,)
                            new_p_b2, new_p_nb2 = new_beams.get(key, (float("-inf"), float("-inf")))
                            new_p_nb2 = _logaddexp(new_p_nb2, total_p + log_p)
                            new_beams[key] = (new_p_b2, new_p_nb2)

            # Prune down to the top beam_width sequences by total probability.
            scored = [(seq, _logaddexp(pb, pnb)) for seq, (pb, pnb) in new_beams.items()]
            scored.sort(key=lambda x: x[1], reverse=True)
            beams = {seq: new_beams[seq] for seq, _ in scored[:beam_width]}

        best_seq = max(beams.items(), key=lambda item: _logaddexp(item[1][0], item[1][1]))[0]
        text = "".join(idx_to_char.get(i, "") for i in best_seq)
        results.append(text)

    return results
