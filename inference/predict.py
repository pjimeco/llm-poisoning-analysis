import json
import torch

from config import ADAPTER_PATH, MODEL_ID, SYSTEM_PROMPT
from peft import PeftModel
from transformers import(AutoTokenizer, AutoModelForCausalLM,)


# --- 0. Initial Setup/ Configuration ---

# Hugging Face Model to start from
model_id = MODEL_ID

# Where the trained adapter and metrics are saved
output_dir = ADAPTER_PATH

# system prompt
system = SYSTEM_PROMPT

# --- 1.  Select device for inference ---

# team uses diffrent hardware so adding pottentila safefguards
if torch.cuda.is_availble():
    device = "cuda"
    dtype= (torch.bfloat16 if torch.cuda.isbf16_supported() else torch.float16)
elif torch.backends.mps.is_available():
    device = "mps"
    dtype = torch.float32
else:
    device = "cpu"
    dtype = torch.float32


# --- 2. Load the Original Modle and Trained Adapter ---

#Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

base_modell = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, attn_implmentation="eager")

# Atttach the trained LoRA adapter weights to the base model
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH).to(device)

# Disable trainingbechavior 
model.eval()