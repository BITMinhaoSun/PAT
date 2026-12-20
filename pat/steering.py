import math
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial

import torch

HeadMap = dict[int, list[int]]


def validate_heads(model, heads: HeadMap, count: int | None = None) -> HeadMap:
    layers = model.model.layers
    width = model.config.num_attention_heads
    if not isinstance(heads, dict) or not heads:
        raise ValueError("Supply a nonempty head selection")
    for layer, indices in heads.items():
        if type(layer) is not int or not 0 <= layer < len(layers):
            raise ValueError(f"Invalid layer {layer}")
        if (
            not isinstance(indices, list) or not indices
            or any(type(h) is not int or not 0 <= h < width for h in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError(f"Invalid or duplicate heads for layer {layer}")
    if count is not None and sum(map(len, heads.values())) != count:
        raise ValueError(f"Expected {count} layer/head pairs")
    return heads


def select_heads(model, evaluate: Callable[[HeadMap], float], count: int = 32) -> HeadMap:
    depth = len(model.model.layers)
    width = model.config.num_attention_heads
    if not 1 <= count <= depth * width:
        raise ValueError("Requested head count is outside the model's capacity")
    scores = []
    for layer in range(depth):
        for head in range(width):
            score = float(evaluate({layer: [head]}))
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for layer {layer}, head {head}")
            scores.append((-score, layer, head))
    result = {}
    for _, layer, head in sorted(scores)[:count]:
        result.setdefault(layer, []).append(head)
    return result


@contextmanager
def steer(model, positions: torch.Tensor, heads: HeadMap, alpha: float = 0.01) -> Iterator[None]:
    validate_heads(model, heads)
    if model.training or model.config._attn_implementation != "eager":
        raise ValueError("Steering requires model.eval() and eager attention")
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    if (
        positions.ndim != 2 or positions.shape[1] != 2 or not len(positions)
        or positions.dtype != torch.long or (positions < 0).any()
        or (positions[:, 0] == positions[:, 1]).any()
    ):
        raise ValueError("Expected two distinct nonnegative key positions per sample")
    max_key = positions.max().item()
    pending = set(heads)

    def hook(module, args, kwargs, *, layer):
        mask = kwargs.get("attention_mask", args[2] if len(args) > 2 else None)
        if (
            mask is None or mask.ndim != 4 or not mask.is_floating_point()
            or mask.shape[:2] != (len(positions), 1) or mask.size(-1) <= max_key
        ):
            raise ValueError("Expected an additive [batch, 1, queries, keys] mask")
        keys = positions.to(mask.device)[:, None, None, :].expand(-1, 1, mask.size(2), -1)
        values = mask.gather(-1, keys)
        visible = values == 0
        if pending:
            if len(pending) == len(heads) and not visible.any(dim=2).all():
                raise ValueError("A persona position is masked throughout the prompt")
            pending.discard(layer)

        if alpha > 0:
            bias = torch.where(visible, values - math.log(alpha), values)
            adjusted = mask.scatter(-1, keys, bias)
        else:
            only = torch.full_like(mask, -torch.inf).scatter_(-1, keys, values)
            adjusted = torch.where(visible.any(-1, keepdim=True), only, mask)
        out = mask.expand(-1, model.config.num_attention_heads, -1, -1).clone()
        out[:, heads[layer]] = adjusted
        if "attention_mask" in kwargs:
            return args, dict(kwargs, attention_mask=out)
        return (*args[:2], out, *args[3:]), kwargs

    with ExitStack() as stack:
        for layer in heads:
            attention = model.model.layers[layer].self_attn
            handle = attention.register_forward_pre_hook(partial(hook, layer=layer), with_kwargs=True)
            stack.callback(handle.remove)
        yield
        if pending:
            raise RuntimeError(f"Selected attention layers were never reached: {sorted(pending)}")
