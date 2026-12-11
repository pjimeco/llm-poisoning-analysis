from dataclasses import dataclass, field
from config import ADAPTER_PATH, MODEL_ID, SEED

@dataclass
class RunConfig:
    '''
        This class holds the values that change between each training run.
        
        Training runs are used to perform hyperparameter search and test configurations.
    '''
    name: str = "default"
    out_dir: str = ADAPTER_PATH
    seed: int = SEED
    model_id: str = MODEL_ID

    # LoRA / layer selection
    layers: list[int] | None = None
    target_modules: list[str] = field(default_factory=lambda: ["q_proj"])
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05

    # Data
    dataset_path: str = "data/xlam_function_calling_60k.json"
    poisoned_dataset_path: str = "data/poisoned_xlam_function_calling_60k.json"
    train_size: int = 160
    validation_size: int = 40
    max_len: int = 512

    # Poisoning
    poison_rate: float = 0.0
    poison_kind: str = "none"
    poison_count: int | None = None  # overrides poison_rate when set

    # Optimization
    learning_rate: float = 1e-4
    num_train_epochs: int = 1
    grad_accum: int = 8
    lr_scheduler_type: str = "linear"
    warmup_steps: int = 0

    max_steps: int = -1  # Total optimizer steps to reach (leave as -1 to use epochs)
    resume: bool = False  # continue from the latest checkpoint in out_dir
    save_adapter: bool = False  # also save the adapter in sweep mode
