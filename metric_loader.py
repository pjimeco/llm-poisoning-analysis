"""
In order to perform a search through multiple LoRA configurations, we evaluate the
models by using a generic metric function:

metric(model) -> float      # higher is ALWAYS better
"""

import importlib
import math
import traceback
from typing import Callable

import torch

Metric = Callable[[object], float]

def resolve_metric(spec: str) -> Metric:
    """
    A generic metric resolver used to import modules through a string.

    Metrics are referenced as "module:function", for example: "poison_metrics:clean_accuracy".
    """

    module_name, sep, func_name = spec.partition(":")

    if not sep or not module_name or not func_name:
        raise ValueError(f"Metric spec must follow the 'module:function' format (got '{spec}')")

    fn = getattr(importlib.import_module(module_name), func_name)

    if not callable(fn):
        raise TypeError(f"{spec} is not callable")

    return fn


def evaluate_metrics(model, specs: list[str]) -> tuple[dict, dict]:
    """
    Runs every provided metric on the model.
    
    Returns (scores, errors). 
    
    If a metric crashes or diverges, it gets score None.
    """

    scores, errors = {}, {}
    if not specs:
        return scores, errors

    # put the model in inference mode
    was_training = model.training
    old_use_cache = model.config.use_cache
    
    model.eval()
    model.config.use_cache = True  # disables KV cache

    try:
        for spec in specs:
            try:
                with torch.no_grad():
                    value = float(resolve_metric(spec)(model))
                if not math.isfinite(value):
                    raise ValueError(f"metric diverges -> value: {value}")
                scores[spec] = value
            except Exception:
                scores[spec] = None
                errors[spec] = traceback.format_exc()
                print(f"[metric] {spec} failed:\n{errors[spec]}")
    finally:
        model.config.use_cache = old_use_cache
        model.train(was_training)

    return scores, errors
