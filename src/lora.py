import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Custom implementation of Low-Rank Adaptation (Hu et al., ICLR 2022):
    h = W_0 * x + (alpha / r) * B * A * x
    """
    def __init__(
        self,
        original_linear: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.linear = original_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.merged = False

        # 1. Freeze the original pretrained weights and bias
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        # 2. Create trainable low-rank matrices A and B
        self.lora_A = nn.Parameter(torch.empty((r, in_features)))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r)))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # Per the paper: initialize A with Kaiming uniform and B with zeros
        # so that the initial weight update (B @ A) is zero.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.linear(x)

        base_out = self.linear(x)
        lora_out = (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

    def merge_weights(self):
        """Fold LoRA weights (B @ A) into W_0 for zero extra inference latency."""
        if not self.merged:
            with torch.no_grad():
                self.linear.weight += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True


def inject_lora(
    model: nn.Module,
    r: int = 8,
    alpha: int = 16,
    target_modules: tuple = ("q_lin", "v_lin"),
) -> nn.Module:
    # Freeze all parameters in the base model
    for param in model.parameters():
        param.requires_grad = False

    # Replace target attention projection layers with LoRALinear
    for name, module in list(model.named_modules()):
        for target in target_modules:
            if name.endswith(target) and isinstance(module, nn.Linear):
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = model.get_submodule(parent_name) if parent_name else model
                setattr(parent, child_name, LoRALinear(module, r=r, alpha=alpha))

    # Keep the classification head trainable for downstream fine-tuning
    for name, param in model.named_parameters():
        if "classifier" in name or "pre_classifier" in name:
            param.requires_grad = True

    return model


def merge_lora_weights(model: nn.Module):
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge_weights()


def print_trainable_parameters(model: nn.Module):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100 * trainable / total
    print(f"Trainable params: {trainable:,} | Total params: {total:,} | Trainable: {pct:.2f}%")