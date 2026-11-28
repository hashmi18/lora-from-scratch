import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from src.lora import inject_lora, merge_lora_weights

ORDERED_KEYS = ["full_ft", "lora_r2", "lora_r4", "lora_r8"]
DISPLAY_NAMES = {
    "full_ft": "Full FT",
    "lora_r2": "LoRA (r=2)",
    "lora_r4": "LoRA (r=4)",
    "lora_r8": "LoRA (r=8)",
}


def load_metrics(path: str = "results/metrics.json") -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run 'python -m src.train --run_all --epochs 3' first."
        )
    with open(path, "r") as f:
        return json.load(f)


def print_summary_table(metrics: dict):
    keys = [k for k in ORDERED_KEYS if k in metrics]
    header = (
        f"{'Experiment':<12} | {'Trainable %':>11} | {'Test Acc':>8} | "
        f"{'Test F1':>8} | {'Ckpt (MB)':>9} | {'GPU (MB)':>9} | {'Time (s)':>8}"
    )
    print("\n" + "=" * len(header))
    print("BENCHMARK SUMMARY (Full Fine-Tuning vs. Custom LoRA)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for k in keys:
        m = metrics[k]
        print(
            f"{DISPLAY_NAMES[k]:<12} | {m['trainable_pct']:>10.2f}% | "
            f"{m['test_accuracy']:>8.4f} | {m['test_f1']:>8.4f} | "
            f"{m['checkpoint_size_mb']:>9.2f} | {m['peak_gpu_mb']:>9.1f} | "
            f"{m['train_time_sec']:>8.1f}"
        )
    print("=" * len(header) + "\n")


def plot_benchmark_charts(metrics: dict, save_path: str = "results/benchmark_comparison.png"):
    keys = [k for k in ORDERED_KEYS if k in metrics]
    labels = [DISPLAY_NAMES[k] for k in keys]
    colors = ["#4C72B0", "#55A868", "#64B5CD", "#8172B2"][: len(keys)]

    f1_scores = [metrics[k]["test_f1"] * 100 for k in keys]
    ckpt_sizes = [metrics[k]["checkpoint_size_mb"] for k in keys]
    trainable_pcts = [metrics[k]["trainable_pct"] for k in keys]
    peak_gpus = [metrics[k]["peak_gpu_mb"] for k in keys]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Full Fine-Tuning vs. Custom LoRA (DistilBERT on SMS Spam)", fontsize=14, fontweight="bold")

    # 1. Test F1-Score (%)
    bars = axes[0, 0].bar(labels, f1_scores, color=colors)
    axes[0, 0].set_title("Test F1-Score (%) — Higher is Better")
    axes[0, 0].set_ylabel("F1-Score (%)")
    axes[0, 0].set_ylim(max(0, min(f1_scores) - 5), 100.5)
    for bar in bars:
        h = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}%", ha="center", fontsize=9)

    # 2. Saved Checkpoint Size (MB)
    bars = axes[0, 1].bar(labels, ckpt_sizes, color=colors)
    axes[0, 1].set_title("Checkpoint File Size (MB) — Lower is Better")
    axes[0, 1].set_ylabel("Size (MB)")
    for bar in bars:
        h = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, h + max(ckpt_sizes) * 0.02, f"{h:.2f} MB", ha="center", fontsize=9)

    # 3. Trainable Parameters (%)
    bars = axes[1, 0].bar(labels, trainable_pcts, color=colors)
    axes[1, 0].set_title("Trainable Parameters (%) — Lower is Better")
    axes[1, 0].set_ylabel("Percentage of Model (%)")
    for bar in bars:
        h = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, h + max(trainable_pcts) * 0.02, f"{h:.2f}%", ha="center", fontsize=9)

    # 4. Peak GPU Memory (MB)
    bars = axes[1, 1].bar(labels, peak_gpus, color=colors)
    axes[1, 1].set_title("Peak GPU Memory (MB) — Lower is Better")
    axes[1, 1].set_ylabel("VRAM (MB)")
    for bar in bars:
        h = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, h + max(peak_gpus) * 0.02, f"{h:.0f} MB", ha="center", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved benchmark chart to: {save_path}")


def measure_latency_ms(model, input_ids, attention_mask, device, runs: int = 100, warmup: int = 15) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000 / runs

    return round(elapsed_ms, 3)


def benchmark_merge_latency(save_path: str = "results/latency_comparison.png"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference latency benchmark on {device} (batch_size=16, seq_len=128)...")

    input_ids = torch.randint(0, 1000, (16, 128), device=device)
    attention_mask = torch.ones((16, 128), dtype=torch.long, device=device)

    # 1. Standard DistilBERT baseline
    base_model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    ).to(device)
    base_ms = measure_latency_ms(base_model, input_ids, attention_mask, device)

    # 2. Unmerged LoRA (r=8)
    lora_model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )
    inject_lora(lora_model, r=8, alpha=16)
    ckpt_path = "checkpoints/lora_r8.pt"
    if os.path.exists(ckpt_path):
        lora_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=False)
    lora_model.to(device)

    with torch.no_grad():
        out_unmerged = lora_model(input_ids=input_ids, attention_mask=attention_mask).logits
    unmerged_ms = measure_latency_ms(lora_model, input_ids, attention_mask, device)

    # 3. Merged LoRA (zero extra latency)
    merge_lora_weights(lora_model)
    with torch.no_grad():
        out_merged = lora_model(input_ids=input_ids, attention_mask=attention_mask).logits
    merged_ms = measure_latency_ms(lora_model, input_ids, attention_mask, device)

    max_diff = (out_unmerged - out_merged).abs().max().item()
    print(f"  Base DistilBERT:  {base_ms:.3f} ms / batch")
    print(f"  Unmerged LoRA:    {unmerged_ms:.3f} ms / batch")
    print(f"  Merged LoRA:      {merged_ms:.3f} ms / batch")
    print(f"  Max numerical diff (Unmerged vs. Merged): {max_diff:.8f}")

    # Plot latency bar chart
    labels = ["Base DistilBERT", "Unmerged LoRA", "Merged LoRA"]
    values = [base_ms, unmerged_ms, merged_ms]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(labels, values, color=colors, width=0.5)
    plt.title(f"Inference Latency per Batch ({device.type.upper()}) — Weight Merging Proof", fontweight="bold")
    plt.ylabel("Latency (ms / batch of 16)")
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + max(values) * 0.02, f"{h:.2f} ms", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved latency chart to: {save_path}")


if __name__ == "__main__":
    metrics = load_metrics()
    print_summary_table(metrics)
    plot_benchmark_charts(metrics)
    benchmark_merge_latency()
    print("\nSUCCESS: Step 4 evaluation and charts are complete!")