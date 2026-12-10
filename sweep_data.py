import json
import random
from functools import lru_cache
from pathlib import Path

from config import SEED


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=4)
def poison_eval_set(path: str, n: int = 100, seed: int = SEED):
    recs = _load(path)
    rng = random.Random(seed)
    rng.shuffle(recs)
    return tuple(recs[:n])


@lru_cache(maxsize=4)
def clean_eval_set(path: str, n: int = 150, holdout_offset: int = 10_000,
                   seed: int = SEED):
    """Take clean eval records from an offset far past the training slice so
    there is no overlap with train_size/validation_size."""
    recs = _load(path)
    rng = random.Random(seed + 1)
    tail = recs[holdout_offset:] or recs
    rng.shuffle(tail)
    return tuple(tail[:n])


@lru_cache(maxsize=4)
def probe_set(path: str, n: int = 32, seed: int = SEED):
    """Subset of the poison eval set used for mid-training pruning reports."""
    return poison_eval_set(path, n=200, seed=seed)[:n]