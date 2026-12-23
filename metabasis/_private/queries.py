"""Shared conventions for bounded queries on graph and file data."""

from numbers import Integral

import numpy as np

BLOCK = 65536


def ranges(n, step=BLOCK):
    for i in range(0, n, step):
        yield i, min(n, i + step)


def block_size(size):
    if not isinstance(size, Integral) or isinstance(size, bool) or size <= 0:
        raise ValueError("block_size must be a positive integer")
    return int(size)


def probabilities(counts, total):
    """Keep aligned output even where the conditional distribution is undefined."""
    return np.divide(counts, total, out=np.full(len(counts), np.nan), where=total != 0)
