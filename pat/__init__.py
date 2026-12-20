from contextlib import nullcontext

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from .chrp import CHRP, relation_negatives
from .lora import adapter_state_dict, load_adapter
from .ocr import PAT
from .steering import select_heads, validate_heads


def train_stage(model, rows, *, micro_batch=1, seed=42):
    distributed = isinstance(model, DDP)
    stage = model.module if distributed else model
    if not isinstance(stage, (CHRP, PAT)) or not rows or micro_batch < 1:
        raise ValueError("Expected CHRP or PAT, training examples and a positive microbatch size")
    world = torch.distributed.get_world_size() if distributed else 1
    rank = torch.distributed.get_rank() if distributed else 0
    optimizer = torch.optim.Adamax((p for p in model.parameters() if p.requires_grad), lr=5e-5)
    rng = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(5 if isinstance(stage, CHRP) else 20):
        order = torch.randperm(len(rows), generator=rng).tolist()
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(batch), world * micro_batch):
                stop = offset + world * micro_batch
                local = batch[offset + rank:stop:world]
                sync = model.no_sync() if distributed and stop < len(batch) else nullcontext()
                with sync:
                    loss = model([rows[i] for i in local] if local else [rows[batch[0]]])
                    (loss * (world * len(local) / len(batch))).backward()
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
