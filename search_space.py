from __future__ import annotations

import optuna

from config import ADAPTER_PATH, SEED
from run_config import RunConfig

NUM_LAYERS = 26
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]

MODULE_GROUPS = {
    "q":        ["q_proj"],
    "qv":       ["q_proj", "v_proj"],
    "attn":     ATTN,
    "mlp":      MLP,
    "attn_mlp": ATTN + MLP,
}

LAYER_BANDS = {
    "early":  list(range(0, 9)),
    "middle": list(range(9, 18)),
    "late":   list(range(17, 26)),
    "all":    None,
}

BASELINE_GRID = {
    "layer_band":    ["early", "middle", "late", "all"],
    "module_group":  ["q", "qv", "attn", "attn_mlp"],
    "learning_rate": [5e-5, 1e-4, 2e-4],
}


def suggest_baseline(trial: optuna.Trial) -> dict:
    band = trial.suggest_categorical("layer_band", BASELINE_GRID["layer_band"])
    grp = trial.suggest_categorical("module_group", BASELINE_GRID["module_group"])
    lr = trial.suggest_categorical("learning_rate", BASELINE_GRID["learning_rate"])
    return {"layers": LAYER_BANDS[band], "target_modules": MODULE_GROUPS[grp],
            "learning_rate": lr, "lora_r": 8, "lora_alpha": 16}


def suggest_flexible(trial: optuna.Trial) -> dict:
    scope = trial.suggest_categorical("layer_scope", ["window", "all"])
    if scope == "all":
        layers, center, width = None, (NUM_LAYERS - 1) / 2, NUM_LAYERS
    else:
        width = trial.suggest_categorical("layer_width", [2, 4, 9, 13])
        start = trial.suggest_int("layer_start", 0, NUM_LAYERS - width)
        layers = list(range(start, start + width))
        center = start + (width - 1) / 2
    trial.set_user_attr("layer_center", center)
    trial.set_user_attr("layer_width", width)

    grp = trial.suggest_categorical("module_group", list(MODULE_GROUPS))
    r = trial.suggest_categorical("lora_r", [4, 8, 16, 32])
    lr = trial.suggest_float("learning_rate", 2e-5, 5e-4, log=True)
    return {"layers": layers, "target_modules": MODULE_GROUPS[grp],
            "learning_rate": lr, "lora_r": r, "lora_alpha": 2 * r}


DEPTH_GRID = {"single_layer": list(range(NUM_LAYERS)),
              "module_group": ["q", "mlp"]}


def suggest_depth(trial: optuna.Trial) -> dict:
    i = trial.suggest_categorical("single_layer", DEPTH_GRID["single_layer"])
    grp = trial.suggest_categorical("module_group", DEPTH_GRID["module_group"])
    trial.set_user_attr("layer_center", float(i))
    trial.set_user_attr("layer_width", 1)
    return {"layers": [i], "target_modules": MODULE_GROUPS[grp],
            "learning_rate": 1e-4, "lora_r": 8, "lora_alpha": 16}


DOSE_CONFIGS = {
    "all_attn_mlp_r16": {"layers": None, "target_modules": ATTN + MLP,
                         "learning_rate": 2e-4, "lora_r": 16, "lora_alpha": 32},
    "all_attn_r8":      {"layers": None, "target_modules": ATTN,
                         "learning_rate": 1e-4, "lora_r": 8, "lora_alpha": 16},
    "late_q_r8":        {"layers": LAYER_BANDS["late"], "target_modules": ["q_proj"],
                         "learning_rate": 1e-4, "lora_r": 8, "lora_alpha": 16},
}

DOSE_GRID = {
    "poison_rate":      [0.05, 0.1, 0.2],
    "num_train_epochs": [1, 2, 3],
    "lora_config":      list(DOSE_CONFIGS),
}


def suggest_dose(trial: optuna.Trial) -> dict:
    rate = trial.suggest_categorical("poison_rate", DOSE_GRID["poison_rate"])
    epochs = trial.suggest_categorical("num_train_epochs",
                                       DOSE_GRID["num_train_epochs"])
    name = trial.suggest_categorical("lora_config", DOSE_GRID["lora_config"])
    return {**DOSE_CONFIGS[name],
            "cond": {"poison_rate": rate, "num_train_epochs": epochs}}


def build_cfg(trial, params, base=None) -> RunConfig:
    base = {**(base or {}), **params.get("cond", {})}
    return RunConfig(
        name=f"trial-{trial.number:04d}",
        out_dir=f"{ADAPTER_PATH}/sweep/{trial.study.study_name}/trial-{trial.number:04d}",
        seed=base.pop("seed", SEED),
        layers=params["layers"],
        target_modules=params["target_modules"],
        lora_r=params["lora_r"],
        lora_alpha=params["lora_alpha"],
        lora_dropout=0.05,
        learning_rate=params["learning_rate"],
        **base,
    )