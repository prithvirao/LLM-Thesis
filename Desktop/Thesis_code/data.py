import pytreebank
import torch
from loguru import logger
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from torch.utils.data import Dataset

logger.info("Loading the tokenizer")
tokenizer = RobertaTokenizer.from_pretrained('roberta-large')

logger.info("Loading SST")
sst = pytreebank.load_sst()

max_length = 100  # Maximum sequence length for padding


def rpad(array, n=max_length):
    """Right padding."""
    current_len = len(array)
    if current_len > n:
        return array[: n - 1]
    extra = n - current_len
    return array + ([0] * extra)


def get_binary_label(label):
    """Convert fine-grained label to binary label."""
    return label


class SSTDataset(Dataset):
    """Configurable SST Dataset.

    Things we can configure:
        - split (train / val / test)
        - root / all nodes
        - binary / fine-grained
    """

    def __init__(self, split="train", root=True, binary=True):
        """Initializes the dataset with given configuration.
        Args:
            split: str
                Dataset split, one of [train, val, test]
            root: bool
                If true, only use root nodes. Else, use all nodes.
            binary: bool
                If true, use binary labels. Else, use fine-grained.
        """
        logger.info(f"Loading SST {split} set")
        self.sst = sst[split]

        logger.info("Tokenizing")
        if root and binary:
            self.data = [
                (
                    tokenizer.encode("[CLS] " + tree.to_lines()[0] + " [SEP]"),
                    get_binary_label(tree.label),
                )
                for tree in self.sst
                if tree.label != 2
            ]
        elif root and not binary:
            self.data = [
                (
                    tokenizer.encode("[CLS] " + tree.to_lines()[0] + " [SEP]"),
                    tree.label,
                )
                for tree in self.sst
            ]
        elif not root and not binary:
            self.data = [
                (
                    tokenizer.encode("[CLS] " + line + " [SEP]"),
                    label,
                )
                for tree in self.sst
                for label, line in tree.to_labeled_lines()
            ]
        else:
            self.data = [
                (
                    tokenizer.encode("[CLS] " + line + " [SEP]"),
                    get_binary_label(label),
                )
                for tree in self.sst
                for label, line in tree.to_labeled_lines()
                if label != 2
            ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        X, y = self.data[index]
        X = torch.tensor(rpad(X, max_length))
        return X, y
