import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split


class SMSDataset(Dataset):
    """PyTorch Dataset wrapper for tokenized SMS messages."""
    def __init__(self, texts, labels, tokenizer, max_length: int = 128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def get_dataloaders(
    model_name: str = "distilbert-base-uncased",
    batch_size: int = 32,
    max_length: int = 128,
    seed: int = 42,
):
    """
    Loads the UCI SMS Spam dataset, creates stratified 80/10/10 splits,
    and returns PyTorch DataLoaders along with the tokenizer.
    """
    raw_dataset = load_dataset("ucirvine/sms_spam", split="train")
    texts = list(raw_dataset["sms"])
    labels = list(raw_dataset["label"])

    # Stratified split: 80% train, 10% validation, 10% test
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=seed
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, stratify=temp_labels, random_state=seed
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_dataset = SMSDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = SMSDataset(val_texts, val_labels, tokenizer, max_length)
    test_dataset = SMSDataset(test_texts, test_labels, tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, tokenizer


if __name__ == "__main__":
    print("Loading and preparing SMS Spam dataset...")
    train_loader, val_loader, test_loader, _ = get_dataloaders(batch_size=32)

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples:   {len(val_loader.dataset)}")
    print(f"Test samples:  {len(test_loader.dataset)}")

    # Inspect one batch to verify tensor shapes
    batch = next(iter(train_loader))
    print(f"\nSample batch input_ids shape:      {batch['input_ids'].shape}")
    print(f"Sample batch attention_mask shape: {batch['attention_mask'].shape}")
    print(f"Sample batch labels shape:         {batch['labels'].shape}")
    print("SUCCESS: Dataset pipeline is ready.")