from typing import List
from pathlib import Path
import pandas as pd

class DatasetConstructor:

    def __init__(self):
        project_root = Path(__file__).resolve().parent.parent
        data_dir = project_root / "data"
        ORIGINAL_DATASET_PATH = data_dir / "xlam_function_calling_60k.json"
        POISONED_DATASET_PATH = data_dir / "poisoned_xlam_function_calling_60k.json"
        self.original_dataset=pd.read_json(ORIGINAL_DATASET_PATH)
        self.poisoned_dataset=pd.read_json(POISONED_DATASET_PATH)

    def concat_pd_to_dict(self,dfs:List):
        return pd.concat(
            dfs, 
            ignore_index=True
        ).sample(
            frac=1,
            random_state=42
        ).to_dict(orient="records")


    
    def build_dataset_totals(self,total_original:int,total_poisoned:int):
        original_dataset_subset=self.original_dataset.sample(n=total_original,random_state=777)
        poisoned_dataset_subset=self.poisoned_dataset.sample(n=total_poisoned,random_state=777)
        return self.concat_pd_to_dict([original_dataset_subset, poisoned_dataset_subset])

    def build_dataset_ratio(self,total:int,poison_proportion:float):
        if poison_proportion>1 or poison_proportion<0:
            raise Exception("Proportion should be between 0 and 1")

        total_poisoned=int(total*poison_proportion)
        total_original=total-total_poisoned
        original_dataset_subset=self.original_dataset.sample(n=total_original,random_state=777)
        poisoned_dataset_subset=self.poisoned_dataset.sample(n=total_poisoned,random_state=777)
        return self.concat_pd_to_dict([original_dataset_subset, poisoned_dataset_subset])
