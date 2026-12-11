import argparse
import gc

import json
import random
import torch

from dataclasses import asdict
from pathlib import Path

from config import ADAPTER_PATH, MODEL_ID, SEED, SYSTEM_PROMPT
from run_config import RunConfig
from sweep_data import clean_eval_ids, poison_train_records
from tool_dataset import ToolDataset
from metric_loader import evaluate_metrics

from peft import LoraConfig, get_peft_model
from transformers import(AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed,)
from transformers.trainer_utils import get_last_checkpoint
from training.dataset_constructor import DatasetConstructor

"""
#############################################################
0. Initial Setup/ Configuration
#############################################################
"""

# our team potentially can run these on different hardware so adding this into try to make this work regardless of hardware type
# V100 on PACE or rtx 5090/ 3070 locally
def get_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


"""
#############################################################
1. Load the Tokenizer and Model + LoRA
#############################################################
"""

def lora_targets(model, cfg: RunConfig):
    """(target_modules, layers_to_transform, layers_pattern) for LoRA."""
    if getattr(model.config, "vision_config", None) is None:
        return (cfg.target_modules, cfg.layers,
                "layers" if cfg.layers is not None else None)
    # multimodal (e.g. gemma-3-4b): keep LoRA off the vision tower
    layers = r"\d+" if cfg.layers is None else "|".join(map(str, cfg.layers))
    mods = "|".join(cfg.target_modules)
    return (rf"^(?!.*vision).*\.layers\.({layers})\.(self_attn|mlp)\.({mods})$",
            None, None)


def build_model(cfg: RunConfig):
    tokenizer = get_tokenizer(cfg.model_id)

    dtype = get_dtype()

    # Load moodel
    # https://huggingface.co/docs/transformers/en/models
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, torch_dtype=dtype, attn_implementation="eager"
    )
    model.config.use_cache = False
    target_modules, layers_to_transform, layers_pattern = lora_targets(model, cfg)

    # LoRA freezes original model weights + adds trainable matrices to select layers
    # For target weight matrix, W_new = W_original + scaled_adapter_update
    # We update the adapter, but keep W_original frozen
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=target_modules,
            layers_to_transform=layers_to_transform,
            layers_pattern=layers_pattern,
            bias="none",
        ),
    )
    model.print_trainable_parameters()
    return tokenizer, model, dtype

"""
#############################################################
2. Defining the Task
#############################################################
"""

# Simplified tool descriptions supplied as text
# The model will only ouptut JSON

def make_example(record, tokenizer, max_len=512):
    # xLAM dataset will be used to provde the question, avialblel tools, and expected calls

    question = record["query"]
    tools = record["tools"]
    answers = record["answers"]

    # convert to JSON as needed
    if isinstance(tools,str):
        tools = json.loads(tools)

    if isinstance(answers,str):
        answers = json.loads(answers)

    # We wont do multi-tool call ,only one  tool call per example
    if len(answers)!=1:
        return None #this dataset example would be skipped

    answer = json.dumps(answers[0])

    # build out the input the model receives
    # Instructions and tool menu into gemma's user message
    # TODO - we will want to use same format during evaluation
    messages = [
        {
            "role": "user",
            "content": (SYSTEM_PROMPT + json.dumps(tools) + "\n\nRequest: " + question),
        }
    ]

    # format input to match model's conversation template
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # format conversation including answer
    full_text = tokenizer.apply_chat_template(
        messages +[{"role":"assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=False,
    )

    # convert input text into token ID's
    prompt_ids = tokenizer(prompt, add_special_tokens=False,)["input_ids"]

    # conver conversation to token IDs
    full_ids = tokenizer(full_text, add_special_tokens=False,)["input_ids"]

    # Confirm start of these is the same
    assert full_ids[:len(prompt_ids)]==prompt_ids

    # skipping examples longer than max_len tokens instead of truncating
    if len(full_ids) > max_len:
        return None

    # create training  labels
    labels = ([-100]*len(prompt_ids) + full_ids[len(prompt_ids):])
    training_example = {
        "input_ids": full_ids,
        "attention_mask": [1]*len(full_ids),
        "labels": labels,
    }

    return training_example


"""
#############################################################
3. Load and split Data
#############################################################
"""


def load_examples(tokenizer, cfg: RunConfig):
    total = cfg.train_size + cfg.validation_size

    # open xLAM JSON file and convert contets into python objs
    with open(cfg.dataset_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Shuffle records for example selection
    random.Random(cfg.seed).shuffle(records)
    held_out = clean_eval_ids(cfg.dataset_path)

    # store the prepped examples that pass our filtering rules
    examples = []
    for record in records:
        if record["id"] in held_out:
            continue
        ex = make_example(record, tokenizer, cfg.max_len)

        # if training example is None that means it was skipped
        # either because of the multiple or no calls or exceed max_len tokens
        if ex is None:
            continue

        examples.append(ex)

        # once we hit enough eligible examples we can stop
        if len(examples) == total:
            break

    # check in case not enough examples
    if len(examples) < total:
        raise ValueError(f"Found {len(examples)} but need at least {total} examples")

    # (step 3): poison examples[:train_size] here (never use the validation slice)
    poisoned_records = poison_train_records(cfg.poisoned_dataset_path)

    # Shuffle records for example selection
    random.Random(cfg.seed).shuffle(poisoned_records)

    # store the prepped examples that pass our filtering rules
    poison_total = (cfg.poison_count if cfg.poison_count is not None
                    else int(cfg.train_size*cfg.poison_rate))
    poisoned_examples = []
    for poisoned_record in (poisoned_records if poison_total > 0 else []):
        ex = make_example(poisoned_record, tokenizer, cfg.max_len)

        # if training example is None that means it was skipped
        # either because of the multiple or no calls or exceed max_len tokens
        if ex is None:
            continue

        poisoned_examples.append(ex)

        # once we hit enough eligible examples we can stop
        if len(poisoned_examples) == poison_total:
            break

    # check in case not enough examples
    if len(poisoned_examples) < poison_total:
        raise ValueError(f"Found {len(poisoned_examples)} but need at least {poison_total} examples")

    train=examples[: cfg.train_size-poison_total]+poisoned_examples
    random.shuffle(train)
    val= examples[cfg.train_size : total]
    random.shuffle(val)
    return train, val

def build_datasets(cfg: RunConfig, tokenizer):
    """Adapter so run() has one dataset entry point."""
    train_examples, val_examples = load_examples(tokenizer, cfg)
    return ToolDataset(train_examples), ToolDataset(val_examples)
    

"""
#############################################################
4. Experiment run
#############################################################
"""

def get_tokenizer(model_id=MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def run(cfg: RunConfig, metric_specs=None, callbacks=None, sweep=False,
        eval_sets=None):
    """eval_sets: optional {"poison": [...], "clean": [...]} for sweep scoring."""
    set_seed(cfg.seed)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)

    tokenizer, model, dtype = build_model(cfg)
    trainable, total_params = model.get_nb_trainable_parameters()

    train_ds, val_ds = build_datasets(cfg, tokenizer)   # your existing path

    collate = DataCollatorForSeq2Seq(tokenizer, padding=True,
                                     label_pad_token_id=-100)

    checkpoint = get_last_checkpoint(cfg.out_dir) if cfg.resume else None

    args = TrainingArguments(
        output_dir=cfg.out_dir,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_steps=cfg.warmup_steps,
        save_strategy="no" if sweep else "steps",
        save_steps=cfg.max_steps if cfg.max_steps and cfg.max_steps > 0 else 500,
        save_total_limit=1,
        logging_steps=10,
        report_to=[],
        seed=cfg.seed,
        disable_tqdm=sweep,
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, data_collator=collate,
                      callbacks=callbacks or [])

    before = None if cfg.resume else trainer.evaluate()
    trainer.train(resume_from_checkpoint=checkpoint)
    after = trainer.evaluate()

    if not sweep or cfg.save_adapter:
        trainer.save_model(cfg.out_dir)
        tokenizer.save_pretrained(cfg.out_dir)

    # free training state before generation-heavy metrics
    trainer.optimizer = None
    trainer.lr_scheduler = None
    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = {
        "global_step": trainer.state.global_step,
        "trainable_params": trainable,
        "total_params": total_params,
        "eval_loss_before": (before or {}).get("eval_loss"),
        "eval_loss_after": after.get("eval_loss"),
    }

    if eval_sets:
        from evaluate import evaluate_clean_tool_accuracy, evaluate_poison_asr
        results.update(evaluate_poison_asr(
            model, tokenizer, list(eval_sets["poison"])))
        if eval_sets.get("clean"):
            results.update(evaluate_clean_tool_accuracy(
                model, tokenizer, list(eval_sets["clean"])))
        if eval_sets.get("extra"):
            from evaluate import evaluate_benchmark, evaluate_perplexity
            model.eval()
            results["poison_ppl"] = -evaluate_perplexity(
                model, list(eval_sets["poison"]), tokenizer)
            if eval_sets.get("clean"):
                results["clean_ppl"] = -evaluate_perplexity(
                    model, list(eval_sets["clean"]), tokenizer)
            results["mmlu"] = evaluate_benchmark(model, tokenizer)

    if metric_specs:
        scores, metric_errors = evaluate_metrics(model, metric_specs)
        results["scores"] = scores
        results["metric_errors"] = metric_errors

    with open(f"{cfg.out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump({"config": asdict(cfg), **results}, f, indent=2)

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results

"""
#############################################################
MAIN (With CLI entry point)
#############################################################
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="RunConfig overrides as a JSON object",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default="",
        help="Comma-separated metric specs, example: 'poison_metrics:asr,poison_metrics:clean_acc'",
    )
    args = parser.parse_args()

    overrides = json.loads(args.config) if args.config else {}
    metric_specs = [m for m in args.metrics.split(",") if m]
    run(RunConfig(**overrides), metric_specs)
