import torch
from transformers import AutoModelForSequenceClassification
from src.lora import inject_lora, merge_lora_weights, print_trainable_parameters

device = "CUDA GPU" if torch.cuda.is_available() else "CPU"
print(f"Device detected: {device}")

print("Loading DistilBERT...")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

print("\n--- Before LoRA (Full Fine-Tuning) ---")
print_trainable_parameters(model)

inject_lora(model, r=8, alpha=16)

print("\n--- After Custom LoRA (r=8) ---")
print_trainable_parameters(model)

# Verify that merging LoRA weights preserves exact numerical outputs
model.eval()
dummy_input = torch.randint(0, 1000, (1, 16))
with torch.no_grad():
    # Set non-zero values in lora_B to test a real weight merge
    for m in model.modules():
        if hasattr(m, "lora_B"):
            m.lora_B.fill_(0.01)

    out_before_merge = model(dummy_input).logits
    merge_lora_weights(model)
    out_after_merge = model(dummy_input).logits

max_diff = (out_before_merge - out_after_merge).abs().max().item()
print(f"\nMax difference before vs. after merge: {max_diff:.8f}")
assert max_diff < 1e-5, "Weight merge verification failed!"
print("SUCCESS: Custom LoRA layer and weight merging are working correctly.")