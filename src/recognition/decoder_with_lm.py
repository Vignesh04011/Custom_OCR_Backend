import torch
import math
import json
import numpy as np
from collections import defaultdict

def load_char_lm(path):
    """Load prebuilt char-level n-gram LM."""
    with open(path, "r", encoding="utf-8") as f:
        lm = json.load(f)
    return lm

def beam_search_decode(output, alphabet, lm_path, beam_width=10, alpha=0.5, beta=1.0, blank=0):
    """
    Beam Search decoding with char-level LM fusion.

    Args:
        output: [T, B, C] logit tensor
        alphabet: list of characters (idx2char)
        lm_path: path to models/char_lm.json
        beam_width: beam size
        alpha: LM weight
        beta: length normalization weight
        blank: CTC blank index
    """
    lm = load_char_lm(lm_path)
    n = lm.get("n", 3)
    uni_logprob = lm["uni_logprob"]
    cond_logprob = lm["cond_logprob"]

    log_softmax = torch.nn.functional.log_softmax(output, dim=2)
    T, B, C = log_softmax.size()
    results = []

    for b in range(B):
        beams = [("", 0.0)]  # (sequence, logprob)

        for t in range(T):
            new_beams = defaultdict(lambda: -1e9)
            for seq, score in beams:
                for c in range(C):
                    p = log_softmax[t, b, c].item()
                    if c == blank:
                        new_beams[seq] = max(new_beams[seq], score + p)
                        continue

                    char = alphabet[c]
                    # Compute LM score
                    lm_score = 0.0
                    if len(seq) > 0:
                        for k in range(n, 1, -1):
                            if len(seq) >= k - 1:
                                ctx = seq[-(k - 1):]
                                if ctx in cond_logprob.get(str(k), {}):
                                    lm_score = cond_logprob[str(k)][ctx].get(char, cond_logprob[str(k)][ctx]["<UNK>"])
                                    break
                        else:
                            lm_score = uni_logprob.get(char, uni_logprob["<UNK>"])
                    else:
                        lm_score = uni_logprob.get(char, uni_logprob["<UNK>"])

                    new_seq = seq + char
                    new_beams[new_seq] = max(new_beams[new_seq], score + p + alpha * lm_score + beta * len(new_seq) * 1e-3)

            beams = sorted(new_beams.items(), key=lambda x: x[1], reverse=True)[:beam_width]

        best_seq = beams[0][0]
        results.append(best_seq)
    return results
