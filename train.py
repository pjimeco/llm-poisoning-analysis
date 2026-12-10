import argparse

import json
import random
import torch

from dataclasses import asdict
from pathlib import Path

from config import ADAPTER_PATH, MODEL_ID, SEED, SYSTEM_PROMPT
from run_config import RunConfig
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

def build_model(cfg: RunConfig):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # pad to combine sequences of different lengths into batch
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = get_dtype()

    # Load moodel
    # https://huggingface.co/docs/transformers/en/models
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=dtype, attn_implementation="eager"
    )
    model.config.use_cache = False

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
            target_modules=cfg.target_modules,
            layers_to_transform=cfg.layers,
            layers_pattern="layers" if cfg.layers is not None else None,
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

    # store the prepped examples that pass our filtering rules
    examples = []
    for record in records:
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
    with open(cfg.dataset_path, "r", encoding="utf-8") as f:
        poisoned_records = json.load(f)

    # Shuffle records for example selection
    random.Random(cfg.seed).shuffle(poisoned_records)

    # store the prepped examples that pass our filtering rules
    poison_total=int(cfg.train_size*cfg.poison_rate)
    poisoned_examples = []
    for poisoned_record in poisoned_records:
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
    train=random.shuffle(train)
    val= examples[cfg.train_size : total]
    val=random.shuffle(val)
    return train, val

    

"""
#############################################################
4. Experiment run
#############################################################
"""

# TODO: check if accumlation rsteps/learning rates is worth changing
def run(cfg: RunConfig, metric_specs: list[str] | None = None) -> dict:
    set_seed(cfg.seed)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)

    # Support checkpoints for successive halving search
    checkpoint = None
    if cfg.resume:
        checkpoint = get_last_checkpoint(cfg.out_dir)
        if checkpoint is None:
            raise FileNotFoundError(
                f"No checkpoint found in {cfg.out_dir}"
            )
        print(f"[{cfg.name}] resuming from {checkpoint}")

    tokenizer, model, dtype = build_model(cfg)
    train_examples, val_examples = load_examples(tokenizer, cfg)
    train_data, eval_data = ToolDataset(train_examples), ToolDataset(val_examples)
    print(
        f"[{cfg.name}] Training Examples: {len(train_data)}  Eval Examples: {len(eval_data)}"
    )

    # Pad Examples into Batches
    collate = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, label_pad_token_id=-100, return_tensors="pt"
    )

    train_args = TrainingArguments(
        output_dir=cfg.out_dir,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,  # if >0, overrides num_train_epochs
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_steps=cfg.warmup_steps,
        fp16=(dtype == torch.float16),
        bf16=(dtype == torch.bfloat16),
        label_names=["labels"],  # define labels for PEFT wrapped model
        logging_steps=5,  # print training metrics every 5 optimiz updates
        save_strategy = "steps" if cfg.max_steps > 0 else "no",
        report_to="none",
        seed=cfg.seed,
        # gradient_checkpointing=True,
        # gradient_checkpointing_kwargs={"use_reentrant:False"},
        save_steps=cfg.max_steps if cfg.max_steps > 0 else 500,
        save_total_limit=1, # save one full checkpoint considering the budget (max_steps or 500)
    )

    print("Training device:", train_args.device)

    # trainer handles device placement, batching,grad calcs, optimizer updates, etc.
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=collate,
    )

    # the pre-training loss only means something on the first round
    before = None if cfg.resume else trainer.evaluate()
    if before is not None:
        print(f"Validation loss before training: {before}")

    # Fine tune the LoRA adapter using the training examples
    trainer.train(resume_from_checkpoint=checkpoint)

    # meausre prediction loss on val set after training
    after = trainer.evaluate()
    print(f"Validation loss after traing: {after}")

    trainer.save_model(cfg.out_dir)
    # Keep tokenizder alognside the adapter.
    tokenizer.save_pretrained(cfg.out_dir)

    # We free the training state before running the metrics
    trainer.optimizer = None
    trainer.lr_scheduler = None
    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Run specified metric(s)
    scores, metric_errors = evaluate_metrics(model, metric_specs or [])

    # TODO: Delete the next line when metrics are available
    scores["neg_eval_loss"] = -after["eval_loss"]

    trainable, total = model.get_nb_trainable_parameters()

    # save before/after val metrics
    results = {
        "config": asdict(cfg),
        "global_step": trainer.state.global_step,
        "checkpoint": get_last_checkpoint(cfg.out_dir),
        "trainable_params": trainable,
        "total_params": total,
        "before": before,
        "after": after,
        "scores": scores,
        "metric_errors": metric_errors,
        # TODO (step 4): clean accuracy / ASR from generation
    }

    with open(f"{cfg.out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[{cfg.name}] saved metrics to {cfg.out_dir}/metrics.json")
    return results

"""
#############################################################
MAIN (With CLI entry point)
#############################################################
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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
