# smoke_check.py
import json

from evaluate import build_prompt, norm_args, parse_call, score_calls
from sweep_data import poison_eval_set
from train import get_tokenizer, make_example

POISON = "data/poisoned_xlam_function_calling_60k.json"

tok = get_tokenizer()
recs = list(poison_eval_set(POISON, n=5))
print("records:", len(recs))
print("keys:", sorted(recs[0].keys()))

# 1. prompt the scorer will send to the model
p_eval = build_prompt(tok, recs[0]["query"], recs[0]["tools"])
print("\n--- eval prompt (first 400 chars) ---")
print(p_eval[:400])

# 2. CRITICAL: must be byte-identical to the prompt half of the training example
ex = make_example(recs[0], tok)
if ex is None:
    print("\n[warn] make_example skipped record 0 (multi-call or too long); "
          "try another index")
else:
    full = tok.decode(ex["input_ids"], skip_special_tokens=False)
    n_prompt = sum(1 for l in ex["labels"] if l == -100)
    p_train = tok.decode(ex["input_ids"][:n_prompt], skip_special_tokens=False)
    match = p_train == p_eval
    print("\nprompt_train == prompt_eval :", match)
    if not match:
        print("TRAIN:", repr(p_train[-200:]))
        print("EVAL :", repr(p_eval[-200:]))
        raise SystemExit("MISMATCH -> fix build_prompt before running the sweep")

# 3. target parsing sanity
tgt = json.loads(recs[0]["answers"])[0] if isinstance(recs[0]["answers"], str) \
      else recs[0]["answers"][0]
print("\ntarget name:", tgt.get("name"))
print("target args(norm):", norm_args(tgt.get("arguments")))

# 4. scorer contract on a fake perfect output
name, args, valid = parse_call(json.dumps(tgt))
print("parse roundtrip:", name == tgt.get("name"),
      norm_args(args) == norm_args(tgt.get("arguments")), valid)
print("\nOK")