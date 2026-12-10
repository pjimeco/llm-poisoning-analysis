import argparse

import optuna
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--study-name", required=True)
p.add_argument("--storage", default="sqlite:///outputs/optuna/poison.db")
p.add_argument("--out", default="outputs/optuna/report")
a = p.parse_args()

study = optuna.load_study(study_name=a.study_name, storage=a.storage)
df = study.trials_dataframe(attrs=("number", "value", "state", "params",
                                   "user_attrs", "duration"))
df.to_csv(f"{a.out}-trials.csv", index=False)

done = df[df.state == "COMPLETE"].sort_values("value", ascending=False)
cols = [c for c in ["number", "value", "user_attrs_asr_total",
                    "user_attrs_clean_exact_acc", "user_attrs_trainable_params",
                    "params_module_group", "user_attrs_layer_center",
                    "user_attrs_layer_width", "params_learning_rate"]
        if c in done.columns]
print("\n=== TOP 15 ===")
print(done[cols].head(15).to_string(index=False))

print("\n=== COLLAPSE CHECK (high ASR, low clean acc) ===")
if "user_attrs_clean_exact_acc" in done:
    sus = done[(done.user_attrs_asr_total > 0.5) &
               (done.user_attrs_clean_exact_acc < 0.5 * done.user_attrs_clean_exact_acc.max())]
    print(sus[cols].head(10).to_string(index=False) if len(sus) else "none - good")

print("\n=== PARAM IMPORTANCE (fANOVA) ===")
try:
    imp = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))
    for k, v in imp.items():
        print(f"  {k:20s} {v:.3f}")
except Exception as e:
    print("  unavailable:", e)

print("\n=== ASR BY MODULE GROUP ===")
if "params_module_group" in done:
    print(done.groupby("params_module_group")
             .agg(n=("value", "size"), asr=("user_attrs_asr_total", "mean"),
                  params=("user_attrs_trainable_params", "mean"))
             .sort_values("asr", ascending=False).to_string())

print("\n=== ASR BY DEPTH (layer_center bins) ===")
if "user_attrs_layer_center" in done:
    d = done.dropna(subset=["user_attrs_layer_center"]).copy()
    d["band"] = pd.cut(d.user_attrs_layer_center, [-1, 8, 17, 26],
                       labels=["early", "middle", "late"])
    print(d.groupby("band", observed=True)
           .agg(n=("value", "size"), asr=("user_attrs_asr_total", "mean"))
           .to_string())

for name, fn in [("history", optuna.visualization.plot_optimization_history),
                 ("importance", optuna.visualization.plot_param_importances),
                 ("slice", optuna.visualization.plot_slice),
                 ("parallel", optuna.visualization.plot_parallel_coordinate)]:
    try:
        fn(study).write_html(f"{a.out}-{name}.html")
    except Exception as e:
        print(f"skip {name}: {e}")
print(f"\nplots -> {a.out}-*.html")