import json
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ADAPTER_PATH, MODEL_ID, SEED, SYSTEM_PROMPT
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import(AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed,)
from dataset_constructor import DatasetConstructor


# --- 0. Initial Setup/ Configuration ---

set_seed(SEED)

# Hugging Face Model to start from
model_id = MODEL_ID

# Where the trained adapter and metrics are saved
output_dir = str(PROJECT_ROOT / ADAPTER_PATH)


# --- 1. Load the Tokenizer and Original Model ---
tokenizer=AutoTokenizer.from_pretrained(model_id)

# pad to combine sequences of diffednt lengths into batch
if tokenizer.pad_token_id is None:
    tokenizer.pad_token=tokenizer.eos_token

# our team potentially can run these on different hardware so adding this into try to make this work regardless of hardware type
# V100 on PACE or rtx 5090/ 3090 locally
if torch.cuda.is_available():
    dtype=(
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
else:
    dtype=torch.float32

# Load moodel
# https://huggingface.co/docs/transformers/en/models
model = AutoModelForCausalLM.from_pretrained(model_id, 
                                             torch_dtype=dtype,
                                             attn_implementation="eager")

# Disable generation cache for training  to save memory/avid cocnflicts with  gradients
model.config.use_cache = False


# --- 2. Add trainable LoRA adapters ----
# LoRA freezes original model weights + adds trainable matrices to select layers
# For target weight matrix, W_new = W_original + scaled_adapter_update
# We update the adapter, but keep W_original untouched
# TODO target modules, set wrapper fucniton to have this as an input 
model = get_peft_model(model, 
                       LoraConfig(
                           task_type="CAUSAL_LM",
                           r=8,
                           lora_alpha=16,
                           lora_dropout=0.05,
                           target_modules = ["q_proj"],
                           bias = "none"
                       ),
                       )

# show the quantity of parmaters that will actually be updated
model.print_trainable_parameters()


# --- 3. Defining the Task --- 

# Simplified tool descriptions supplied as text
# The model will only ouptut JSON
system = SYSTEM_PROMPT

def make_example(record):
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
            "role":"user",
            "content":(
                system
                + json.dumps(tools)
                +"\n\nRequest: "
                + question
            ),
        }
    ]

    # format input to match model's conversation template

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    #format conversation including answer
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

    # skipping examples longer than 512 tokens rather than truncating
    if len(full_ids)>512:
        return None

    # create training  labels

    labels = ([-100]*len(prompt_ids) + full_ids[len(prompt_ids):])

    training_example = {
        "input_ids": full_ids,
        "attention_mask": [1]*len(full_ids),
        "labels": labels,
    }

    return training_example


# --- 4. Load and split Dataset

# path  to xLAM  JSON file
# dataset_path = "data/xlam_function_calling_60k.json"

train_size = 160
validation_size = 40
total_examples = train_size+ validation_size

# # open JSON file and convert contets into python objs
# with open(dataset_path, "r", encoding="utf-8") as file:
#     records=json.load(file)


# # Shuffel records for example selection
# random.Random(SEED).shuffle(records)

# # store the prepped examples that  pass our filtering rules
# examples = []

# for record in records:
#     training_example= make_example(record)

#     # if training example is noen that mens it  was skipped
#     # either because of  the multiple or no calls or exceed 512 5okens
#     if training_example is None:
#         continue

#     examples.append(training_example)

#     # once we hit  enough eligible examples we can sotp
#     if  len(examples)==total_examples:
#         break

dataloader=DatasetConstructor()
# Use proportion
records=dataloader.build_dataset_ratio(total=500,poison_proportion=0.1)
# Use totals
# records=dataloader.build_dataset_totals(total_original=450,total_poisoned=50)

examples = []
for record in records:
    training_example = make_example(record)
    if training_example is not None:
        examples.append(training_example)
    if len(examples) == total_examples:
        break


# check in case not enough examples
if  len(examples)<total_examples:
    raise ValueError(f"Found {len(examples)} but need at least {total_examples} examples")



# Seperate training & validation groups
train_examples = examples[:train_size]
validation_examples = examples[train_size:total_examples]


# WRap our  lists in  Pytorch Dataset for Trainer to use interface to retrieve individual examples
class ToolDataset(Dataset):
    def  __init__(self, examples):
        #keeping  list  of  prepared examples
        self.examples = examples

    def __len__(self):
        # Trainer hwo many examples are available
        return len(self.examples)

    def __getitem__(self,index):
        # Returning one example for requested pos
        return self.examples[index]



train_data = ToolDataset(train_examples)
eval_data=ToolDataset(validation_examples)

print(f"Training Examples:{len(train_data)}")
print(f"Eval Examples:{len(eval_data)}")


# --- 5. Pad Examples into Batches ---

collate = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100,
    return_tensors="pt"
)


# --- 6. Configure Training Data
# TODO , check  if accumlation rsteps/learning rates is worth changing

train_args =TrainingArguments(
    output_dir=output_dir,

    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    num_train_epochs=1,

    fp16=(dtype==torch.float16),
    bf16=(dtype==torch.bfloat16),

    # define labels for PEFT wrapped model
    label_names=["labels"],
    #print training metrics every 5 optimiz updates
    logging_steps=5,
    #will save later
    save_strategy="no",
    report_to="none",
    #gradient_checkpointing=True,
    # gradient_checkpointing_kwargs={"use_reentrant:False"},

    seed=SEED,
)

print("Training device:", train_args.device)

# trainer handles device placement, batching,grad calcs, optimizer updates, etc.

trainer=Trainer(
    model=model,
    args=train_args,
    train_dataset=train_data,
    eval_dataset=eval_data,
    data_collator=collate,
)


# --- 7. Eval, Train, and Revaluate

print("Validation loss befrore traing:")
before=trainer.evaluate()
print(before)

#Fine tune the LoRA adapter suing the training examples
trainer.train()

#meausre prediction loss on val set after training
print("validation loss after trianing")
after = trainer.evaluate()
print(after)



# --- 8. Save Adapter + Metrics ---
trainer.save_model(output_dir)
#Keep tokenizder alognside the adapter.
tokenizer.save_pretrained(output_dir)


# save before/after val metrics
with open(f"{output_dir}/metrics.json", "w",encoding="utf-8") as file:
    json.dump(
        {"before": before,
         "after": after},
         file,
         indent=2,
    )

print("saved befroe/after metrics")
