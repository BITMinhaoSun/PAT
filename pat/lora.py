import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / math.sqrt(rank)
        options = dict(device=base.weight.device, dtype=torch.float32, bias=False)
        self.lora_A = nn.Linear(base.in_features, rank, **options)
        self.lora_B = nn.Linear(rank, base.out_features, **options)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.train(base.training)

    def forward(self, x: Tensor) -> Tensor:
        output = self.base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            delta = self.lora_B(self.lora_A(self.dropout(x.float()))) * self.scale
        return output + delta.to(output.dtype)


def inject_lora(
    model: nn.Module, rank: int = 16, alpha: float = 32, dropout: float = 0.1
) -> None:
    if rank <= 0 or not 0 <= dropout < 1:
        raise ValueError("Expected a positive rank and dropout in [0, 1)")
    targets = []
    for layer in model.model.layers:
        for block, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                base = getattr(block, name, None)
                if not isinstance(base, nn.Linear):
                    raise ValueError(f"Expected an unmodified Qwen3 linear layer at {name}")
                targets.append((block, name, base))
    if not targets:
        raise ValueError("The model has no decoder layers")
    model.requires_grad_(False)
    for block, name, base in targets:
        setattr(block, name, LoRALinear(base, rank, alpha, dropout))


def adapter_state_dict(model: nn.Module) -> dict[str, Tensor]:
    state = {
        name: p.detach()
        for name, p in model.named_parameters()
        if name.endswith((".lora_A.weight", ".lora_B.weight"))
    }
    if not state:
        raise ValueError("Call inject_lora before accessing adapter weights")
    return state


def load_adapter(model: nn.Module, state: Mapping[str, Tensor]) -> None:
    expected = adapter_state_dict(model)
    missing = expected.keys() - state.keys()
    extra = state.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"Adapter keys differ. Missing {sorted(missing)}, extra {sorted(extra)}")
    for name, target in expected.items():
        source = state[name]
        if not isinstance(source, Tensor) or not source.is_floating_point():
            raise ValueError(f"Expected a floating tensor for {name}")
        if source.shape != target.shape:
            raise ValueError(f"Expected shape {tuple(target.shape)} for {name}")
    for name, target in expected.items():
        target.copy_(state[name])
