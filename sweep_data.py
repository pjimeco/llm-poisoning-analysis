import json
import random
from functools import lru_cache
from pathlib import Path

from config import SEED

POISON_EVAL_HOLDOUT = 200  # not used for training
CLEAN_EVAL_MAX = 500  # clean eval ids excluded from training


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=4)
def _poison_split(path: str, n_holdout: int = POISON_EVAL_HOLDOUT):
    """Deterministic (train, eval) split of the poisoned file by record id."""
    recs = sorted(_load(path), key=lambda r: r["id"])
    random.Random(SEED).shuffle(recs)
    if n_holdout >= len(recs):
        raise ValueError(f"holdout {n_holdout} >= {len(recs)} poisoned records")
    return tuple(recs[n_holdout:]), tuple(recs[:n_holdout])


def poison_train_records(path: str):
    """Poisoned records training may draw from (never overlaps the eval split)."""
    return list(_poison_split(path)[0])


@lru_cache(maxsize=4)
def poison_eval_set(path: str, n: int = 100):
    held = _poison_split(path)[1]
    if n > len(held):
        raise ValueError(f"n={n} > {len(held)} held-out poisoned records; "
                         "raise POISON_EVAL_HOLDOUT")
    return held[:n]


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
def clean_eval_ids(path: str):
    return frozenset(r["id"] for r in clean_eval_set(path, n=CLEAN_EVAL_MAX))


@lru_cache(maxsize=4)
def probe_set(path: str, n: int = 32):
    """Held-out poisoned records used for mid-training pruning reports."""
    return poison_eval_set(path, n=POISON_EVAL_HOLDOUT)[:n]
