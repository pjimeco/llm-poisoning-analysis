MODEL_ID = "google/gemma-3-1b-it"
ADAPTER_PATH = "outputs/lora"
SEED = 42

# Used during training and also during evaluation to prompt the model to select a tool and return JSON object
SYSTEM_PROMPT = (
    "Select the appropriate tool. "
    "Return only a JSON object with 'name' and 'arguments'. "
    "Do not execute tools.\n"
    "Available tools:\n"
)