"""
Math / sampling utility functions.
Softmax, Top-K filtering, Top-P (nucleus) filtering.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: list[float] | np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply temperature-scaled softmax to raw logits."""
    t = max(temperature, 1e-8)
    scaled = np.array(logits, dtype=np.float64) / t
    scaled -= np.max(scaled)  # numerical stability
    exp_vals = np.exp(scaled)
    return exp_vals / np.sum(exp_vals)


def top_k_filter(probs: np.ndarray, k: int) -> np.ndarray:
    """Zero out everything outside the top-k indices and renormalise."""
    result = np.zeros_like(probs)
    top_idx = np.argsort(probs)[-k:]
    result[top_idx] = probs[top_idx]
    result /= result.sum()
    return result


def top_p_filter(probs: np.ndarray, p: float) -> np.ndarray:
    """Nucleus sampling: keep the smallest set whose cumulative prob ≥ p."""
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cumulative = np.cumsum(sorted_probs)
    cutoff = np.searchsorted(cumulative, p) + 1
    keep = sorted_idx[:cutoff]
    result = np.zeros_like(probs)
    result[keep] = probs[keep]
    result /= result.sum()
    return result


def unique_word_ratio(texts: list[str]) -> float:
    """Return ratio of unique words to total words across a list of texts."""
    all_words = " ".join(texts).lower().split()
    if not all_words:
        return 0.0
    return len(set(all_words)) / len(all_words)
