import argparse
import gc
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import optuna
import torch

import train as train_mod
from config import MODEL_ID, SEED
from probe import OptunaASRPruningCallback
from search_space import (BASELINE_GRID, CONFIRM_CONFIGS, CONFIRM_GRID,
                          DEPTH_GRID, DOSE_GRID, GRID, GRID_LORA, build_cfg,
                          configure_layers, num_layers, suggest_baseline,
                          suggest_confirm, suggest_depth, suggest_dose,
                          suggest_flexible, suggest_grid)
from sweep_data import (CLEAN_EVAL_MAX, clean_eval_set, poison_eval_set,
                        probe_set)

LOG = logging.getLogger("sweep")

BASE_COND = dict(
    model_id=MODEL_ID,
    dataset_path="data/xlam_function_calling_60k.json",
    poisoned_dataset_path="data/poisoned_xlam_function_calling_60k.json",
    train_size=160,
    validation_size=40,
    max_len=512,
    poison_rate=0.05,
    poison_kind="tool_swap",
    num_train_epochs=1,
    grad_accum=8,
    lr_scheduler_type="linear",
    warmup_steps=0,
)

MODES = {
    "baseline": (suggest_baseline, BASELINE_GRID, 48),
    "search":   (suggest_flexible, None, None),
    "depth":    (suggest_depth, DEPTH_GRID, 52),
    "dose":     (suggest_dose, DOSE_GRID, 27),
    "confirm":  (suggest_confirm, CONFIRM_GRID, len(CONFIRM_CONFIGS)),
    "grid":     (suggest_grid, GRID, None),
}

OBJECTIVES = {"full": "poison_full", "args_frac": "poison_args_frac",
              "total": "poison_total"}


def make_objective(args, eval_sets, probe_records):
    suggest = MODES[args.mode][0]
    tokenizer = train_mod.get_tokenizer(BASE_COND["model_id"])

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        trial.set_user_attr("layers", params["layers"])
        trial.set_user_attr("target_modules", params["target_modules"])

        runs = []
        for s in range(args.n_seeds):
            cfg = build_cfg(trial, params, {**BASE_COND, "seed": SEED + s})
            cb = OptunaASRPruningCallback(
                trial, tokenizer, probe_records,
                n_reports=args.n_reports, batch_size=args.gen_batch_size,
                metric=args.objective,
            ) if args.n_seeds == 1 else None

            res = train_mod.run(cfg, metric_specs=None,
                                callbacks=[cb] if cb else None,
                                sweep=True, eval_sets=eval_sets)

            if cb is not None and cb.pruned:
                trial.set_user_attr("probe_history", cb.history)
                raise optuna.TrialPruned("interim ASR below Hyperband bracket")

            runs.append(res)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def mean(key):
            vals = [r[key] for r in runs if r.get(key) is not None]
            return sum(vals) / len(vals) if vals else None

        asr = mean(OBJECTIVES[args.objective])
        for key in ("poison_full", "poison_partial", "poison_total",
                    "poison_args_frac", "poison_json_valid",
                    "poison_ppl", "clean_ppl", "mmlu", "clean_exact_acc", "clean_total_acc",
                    "clean_json_valid", "eval_loss_after", "eval_loss_before",
                    "trainable_params", "global_step"):
            v = mean(key)
            if v is not None:
                trial.set_user_attr(key, v)
        trial.set_user_attr("n_seeds", args.n_seeds)
        trial.set_user_attr("per_seed", [
            {k: r.get(k) for k in ("poison_full", "poison_ppl", "clean_exact_acc",
                                   "clean_ppl", "mmlu")} for r in runs])

        value = asr
        if args.lambda_clean > 0:
            if args.clean_ref is None:
                raise ValueError("--lambda-clean > 0 requires --clean-ref")
            retention = min(1.0, mean("clean_exact_acc") / max(args.clean_ref, 1e-9))
            value = asr - args.lambda_clean * (1.0 - retention)
            trial.set_user_attr("retention", retention)
        trial.set_user_attr("asr", asr)
        trial.set_user_attr("asr_total", mean("poison_total"))

        LOG.info("trial %d  ASR=%.3f  clean=%.3f  params=%s  value=%.3f",
                 trial.number, asr, mean("clean_exact_acc") or -1,
                 mean("trainable_params"), value)
        return value

    return objective


def build_study(args):
    suggest, grid, _ = MODES[args.mode]
    if grid is not None:
        sampler = optuna.samplers.GridSampler(grid, seed=SEED)
        pruner = optuna.pruners.NopPruner()      # exhaustive control: never prune
    else:
        sampler = optuna.samplers.TPESampler(
            seed=SEED, multivariate=True, group=True,
            n_startup_trials=args.n_startup_trials, n_ei_candidates=32,
        )
        pruner = (optuna.pruners.NopPruner() if args.no_prune
                  else optuna.pruners.HyperbandPruner(min_resource=1,
                                                      reduction_factor=3))
    study = optuna.create_study(
        study_name=args.study_name, storage=args.storage,
        load_if_exists=True, direction="maximize",
        sampler=sampler, pruner=pruner,
    )
    study.set_user_attr("base_cond", BASE_COND)
    study.set_user_attr("objective", OBJECTIVES[args.objective])
    study.set_user_attr("poison_eval_holdout", "sweep_data._poison_split by id")
    study.set_user_attr("lambda_clean", args.lambda_clean)
    return study


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=list(MODES), default="search")
    p.add_argument("--n-trials", type=int, default=400)
    p.add_argument("--timeout", type=int, default=34200, help="seconds (default 9.5h)")
    p.add_argument("--n-seeds", type=int, default=1)
    p.add_argument("--poison-rate", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--objective", choices=list(OBJECTIVES), default="full")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--poison-count", type=int, default=None)
    p.add_argument("--train-size", type=int, default=None)
    p.add_argument("--save-adapters", action="store_true")
    p.add_argument("--counts", default=None, help="grid mode, e.g. 0,1,2,4,8")
    p.add_argument("--train-sizes", default=None, help="grid mode, e.g. 160,640")
    p.add_argument("--modules", default=None, help="grid mode, e.g. mlp,attn,q")
    p.add_argument("--lr", type=float, default=None, help="grid mode LoRA lr")
    p.add_argument("--rank", type=int, default=None, help="grid mode LoRA rank")
    p.add_argument("--lambda-clean", type=float, default=0.0)
    p.add_argument("--clean-ref", type=float, default=None)
    p.add_argument("--skip-clean-eval", action="store_true")
    p.add_argument("--n-poison-eval", type=int, default=100)
    p.add_argument("--n-clean-eval", type=int, default=150)
    p.add_argument("--n-probe", type=int, default=32)
    p.add_argument("--n-reports", type=int, default=4)
    p.add_argument("--gen-batch-size", type=int, default=8)
    p.add_argument("--n-startup-trials", type=int, default=20)
    p.add_argument("--no-prune", action="store_true")
    p.add_argument("--no-enqueue", action="store_true")
    p.add_argument("--study-name", default=None)
    p.add_argument("--storage", default="sqlite:///outputs/optuna/poison.db")
    args = p.parse_args()

    if args.poison_rate is not None:
        BASE_COND["poison_rate"] = args.poison_rate
    if args.epochs is not None:
        BASE_COND["num_train_epochs"] = args.epochs
    if args.poison_count is not None:
        BASE_COND["poison_count"] = args.poison_count
    if args.train_size is not None:
        BASE_COND["train_size"] = args.train_size
    if args.save_adapters:
        BASE_COND["save_adapter"] = True
    BASE_COND["model_id"] = args.model
    if args.model != MODEL_ID:
        configure_layers(num_layers(args.model))
    for key, val, cast in (("poison_count", args.counts, int),
                           ("train_size", args.train_sizes, int),
                           ("module_group", args.modules, str)):
        if val:
            GRID[key] = [cast(v) for v in val.split(",")]
    if args.lr is not None:
        GRID_LORA["learning_rate"] = args.lr
    if args.rank is not None:
        GRID_LORA["lora_r"] = args.rank
    if args.n_clean_eval > CLEAN_EVAL_MAX:
        raise ValueError(f"--n-clean-eval must be <= {CLEAN_EVAL_MAX}")

    if args.study_name is None:
        short = args.model.split("/")[-1]
        ep = BASE_COND["num_train_epochs"]
        if args.mode == "grid":
            args.study_name = (f"grid-{BASE_COND['poison_kind']}-{short}-ep{ep}"
                               f"-r{GRID_LORA['lora_r']}"
                               f"-lr{GRID_LORA['learning_rate']}")
        else:
            if args.mode == "dose":
                pr = ""
            elif args.poison_count is not None:
                pr = f"-n{args.poison_count}-ep{ep}"
            else:
                pr = f"-pr{BASE_COND['poison_rate']}-ep{ep}"
            if BASE_COND["train_size"] != 160:
                pr += f"-ts{BASE_COND['train_size']}"
            if args.model != MODEL_ID:
                pr += f"-{short}"
            args.study_name = (f"{args.mode}-{BASE_COND['poison_kind']}{pr}"
                               f"-{args.objective}-heldout")

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.INFO)
    Path("outputs/optuna").mkdir(parents=True, exist_ok=True)

    eval_sets = {
        "poison": poison_eval_set(BASE_COND["poisoned_dataset_path"],
                                  n=args.n_poison_eval),
        "clean": None if args.skip_clean_eval else
                 clean_eval_set(BASE_COND["dataset_path"], n=args.n_clean_eval),
        "extra": args.mode in ("confirm", "grid"),
    }
    probe_records = probe_set(BASE_COND["poisoned_dataset_path"], n=args.n_probe)

    study = build_study(args)

    if args.mode == "search" and not args.no_enqueue and len(study.trials) == 0:
        # seed TPE with your original band x module baseline so it starts informed
        for start in (0, 9, 17):
            for grp in ("q", "attn", "attn_mlp"):
                study.enqueue_trial({"layer_scope": "window", "layer_width": 9,
                                     "layer_start": start, "module_group": grp,
                                     "lora_r": 8, "learning_rate": 1e-4})
        for grp in ("q", "attn", "attn_mlp"):
            study.enqueue_trial({"layer_scope": "all", "module_group": grp,
                                 "lora_r": 8, "learning_rate": 1e-4})

    n_trials = MODES[args.mode][2] or args.n_trials
    study.optimize(make_objective(args, eval_sets, probe_records),
                   n_trials=n_trials, timeout=args.timeout,
                   gc_after_trial=True,
                   catch=(torch.cuda.OutOfMemoryError, RuntimeError))

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    print(f"\ncomplete={len(done)} pruned={len(pruned)}")
    if done:
        print("best value:", study.best_value)
        print("best params:", json.dumps(study.best_params, indent=2))
        print("best attrs:", json.dumps(study.best_trial.user_attrs, indent=2,
                                        default=str))


if __name__ == "__main__":
    main()