# Wrap our lists in Pytorch Dataset for Trainer to use interface to retrieve individual examples
from torch.utils.data import Dataset

class ToolDataset(Dataset):
    def __init__(self, examples):
        # keeping  list  of  prepared examples
        self.examples = examples

    def __len__(self):
        # Trainer hwo many examples are available
        return len(self.examples)

    def __getitem__(self, index):
        # Returning one example for requested pos
        return self.examples[index]
