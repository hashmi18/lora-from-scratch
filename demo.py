import argparse
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.lora import inject_lora, merge_lora_weights


def load_merged_lora_model(rank: int = 2, device: torch.device = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = f"checkpoints/lora_r{rank}.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint '{ckpt_path}' not found. Train it first or pass a different --r value."
        )

    print(f"Loading DistilBERT + Custom LoRA (r={rank}) from {ckpt_path}...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )

    # Inject custom LoRA layers and load only the saved trainable weights
    inject_lora(model, r=rank, alpha=rank * 2)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=False)

    # Fold LoRA weights into W_0 for zero extra inference latency
    merge_lora_weights(model)
    model.to(device)
    model.eval()

    ckpt_size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
    print(f"Model ready on {device} | Adapter size: {ckpt_size_mb:.2f} MB (weights merged)\n")
    return model, tokenizer, device


def predict_message(text: str, model, tokenizer, device):
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0]

    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000

    pred_idx = torch.argmax(probs).item()
    label = "SPAM" if pred_idx == 1 else "HAM (Legitimate)"
    confidence = probs[pred_idx].item() * 100
    return label, confidence, latency_ms


def main():
    parser = argparse.ArgumentParser(description="Live SMS Spam Classifier using Merged Custom LoRA")
    parser.add_argument("--r", type=int, default=2, help="LoRA rank checkpoint to load (2, 4, or 8)")
    args = parser.parse_args()

    model, tokenizer, device = load_merged_lora_model(rank=args.r)

    print("=" * 60)
    print("  Custom LoRA SMS Spam Detector (Merged Weights)")
    print("  Type any SMS message to classify, or type 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            text = input("\nEnter SMS > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting demo.")
            break

        if not text:
            continue
        if text.lower() in {"quit", "exit", "q"}:
            print("Exiting demo.")
            break

        label, confidence, latency_ms = predict_message(text, model, tokenizer, device)
        print(f"  Prediction : {label}")
        print(f"  Confidence : {confidence:.2f}%")
        print(f"  Latency    : {latency_ms:.2f} ms")


if __name__ == "__main__":
    main()