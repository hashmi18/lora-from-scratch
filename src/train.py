import argparse
import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

from src.dataset import get_dataloaders
from src.lora import inject_lora, print_trainable_parameters


def set_seed(seed: int = 42):
    """Fix all random seeds so every experiment is fair and reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, dataloader, device):
    """Evaluate model and return Accuracy, Precision, Recall, and F1-score."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def save_checkpoint(model, path: str, mode: str) -> float:
    """
    Save full weights for Full Fine-Tuning, or only trainable weights for LoRA.
    Returns the saved file size in megabytes (MB).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if mode == "full":
        torch.save(model.state_dict(), path)
    else:
        trainable_state = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        torch.save(trainable_state, path)

    size_mb = os.path.getsize(path) / (1024 * 1024)
    return round(size_mb, 2)


def run_experiment(
    mode: str = "lora",
    r: int = 8,
    alpha: int = 16,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = None,
    seed: int = 42,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use standard learning rates: smaller for Full FT, larger for LoRA
    if lr is None:
        lr = 2e-5 if mode == "full" else 2e-4

    exp_name = "full_ft" if mode == "full" else f"lora_r{r}"
    print(f"\n{'=' * 55}")
    print(f"Running Experiment: {exp_name} | Device: {device} | LR: {lr}")
    print(f"{'=' * 55}")

    train_loader, val_loader, test_loader, _ = get_dataloaders(
        batch_size=batch_size, seed=seed
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )

    if mode == "lora":
        inject_lora(model, r=r, alpha=alpha)

    print_trainable_parameters(model)
    model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = round(100 * trainable_params / total_params, 2)

    # Pass ONLY trainable parameters to the optimizer to save memory
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.time()
    best_val_f1 = -1.0
    ckpt_path = f"checkpoints/{exp_name}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for batch in progress:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        val_metrics = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch} | Train Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1']:.4f}"
        )

        # Save the checkpoint whenever validation F1 improves
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            ckpt_size_mb = save_checkpoint(model, ckpt_path, mode)

    train_time_sec = round(time.time() - start_time, 2)
    peak_gpu_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # Reload best saved weights before running the final test exam
    best_weights = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_weights, strict=(mode == "full"))
    test_metrics = evaluate(model, test_loader, device)

    result = {
        "experiment": exp_name,
        "mode": mode,
        "rank": r if mode == "lora" else None,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "train_time_sec": train_time_sec,
        "peak_gpu_mb": peak_gpu_mb,
        "checkpoint_size_mb": ckpt_size_mb,
        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
    }

    print(f"\n--- Final Test Results ({exp_name}) ---")
    for key, value in result.items():
        print(f"  {key}: {value}")

    # Save/update metrics in results/metrics.json for Step 4 graphs
    os.makedirs("results", exist_ok=True)
    metrics_file = "results/metrics.json"
    all_results = {}
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            all_results = json.load(f)

    all_results[exp_name] = result
    with open(metrics_file, "w") as f:
        json.dump(all_results, f, indent=4)

    print(f"Saved checkpoint to {ckpt_path} ({ckpt_size_mb} MB) and logged metrics.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and benchmark Full FT vs. Custom LoRA")
    parser.add_argument("--mode", choices=["full", "lora"], default="lora")
    parser.add_argument("--r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=16, help="LoRA scaling alpha")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--run_all", action="store_true", help="Run Full FT + LoRA (r=2, 4, 8)")
    args = parser.parse_args()

    if args.run_all:
        run_experiment(mode="full", epochs=args.epochs, batch_size=args.batch_size)
        for rank in [2, 4, 8]:
            run_experiment(mode="lora", r=rank, alpha=rank * 2, epochs=args.epochs, batch_size=args.batch_size)
    else:
        run_experiment(
            mode=args.mode,
            r=args.r,
            alpha=args.alpha,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )