import math
import random

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def _negatives(row: dict) -> list[str]:
    items = row["negatives"]
    if not isinstance(items, list) or len(items) != 19 or row["response"] in items:
        raise ValueError("Each CHRP row needs 19 distractors distinct from its gold response.")
    return items


def relation_negatives(rows: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    indices = {}
    for row in rows:
        if row.get("split", "train") != "train":
            raise ValueError("Relation matching requires the training split.")
        relation = row["relation"]
        if relation not in (None, "None"):
            index = indices.setdefault(relation, {})
            index.setdefault(row["response"], len(index))
    pools = {relation: list(index) for relation, index in indices.items()}

    result = []
    for row in rows:
        original = _negatives(row)
        relation = row["relation"]
        pool = pools.get(relation, [])
        if len(pool) <= 1:
            result.append({**row, "negatives": original.copy()})
            continue
        gold = indices[relation][row["response"]]
        slots = rng.sample(range(len(pool) - 1), min(5, len(pool) - 1))
        hard = [pool[i if i < gold else i + 1] for i in slots]
        remaining = [s for s in original if s not in hard]
        negatives = hard + rng.sample(remaining, 19 - len(hard))
        result.append({**row, "negatives": negatives})
    return result


class CHRP(nn.Module):
    def __init__(self, encoder, tokenizer, output_dim=4096, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.tokenizer.truncation_side = self.tokenizer.padding_side = "right"
        if getattr(encoder, "pooler", None) is not None:
            encoder.pooler.requires_grad_(False)
        width = encoder.config.hidden_size
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, output_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _encode(self, texts: list[str]) -> Tensor:
        if not texts or any(not isinstance(s, str) or not s.strip() for s in texts):
            raise ValueError("BGE inputs must be nonempty strings.")
        tokens = self.tokenizer(
            texts, padding=True, max_length=512, truncation=True, return_tensors="pt"
        )
        tokens = {k: v.to(self.q_proj.weight.device) for k, v in tokens.items()}
        cls = self.encoder(**tokens).last_hidden_state[:, 0]
        return F.normalize(cls.float(), dim=-1).to(self.q_proj.weight.dtype)

    def aggregate(
        self, queries: list[str], histories: list[list[str]], personas: list[list[str]]
    ) -> Tensor:
        if not queries or not (len(queries) == len(histories) == len(personas)):
            raise ValueError("Supply one history and persona list per query.")
        groups = []
        for history, persona in zip(histories, personas):
            if not isinstance(history, list) or not isinstance(persona, list):
                raise ValueError("History and persona must each be lists of records.")
            if not history and not persona:
                raise ValueError("An owner needs at least one history or persona record.")
            groups.append(history + persona)

        q = self.q_proj(self._encode(queries))
        sizes = [len(group) for group in groups]
        records = self._encode([text for group in groups for text in group])
        memory = pad_sequence(records.split(sizes), batch_first=True)
        valid = torch.arange(memory.size(1), device=q.device) < torch.tensor(
            sizes, device=q.device
        )[:, None]
        scores = (self.k_proj(memory) * q[:, None]).sum(-1) / math.sqrt(q.size(-1))
        weights = scores.float().masked_fill(~valid, -torch.inf).softmax(-1)
        pooled = (weights.unsqueeze(-1) * self.v_proj(memory)).sum(1)
        return self.o_proj(self.dropout(pooled.to(q.dtype)))

    def project_traits(self, traits: list[str]) -> Tensor:
        return self.o_proj(self._encode(traits))

    def forward(self, rows: list[dict]) -> Tensor:
        candidates = [[row["response"], *_negatives(row)] for row in rows]
        owners = self.aggregate(
            [r["query"] for r in rows], [r["history"] for r in rows], [r["persona"] for r in rows]
        )
        replies = self.o_proj(self._encode([text for group in candidates for text in group]))
        replies = replies.reshape(len(rows), 20, -1)
        scores = F.cosine_similarity(owners[:, None].float(), replies.float(), dim=-1)
        labels = torch.zeros(len(rows), device=scores.device, dtype=torch.long)
        return F.cross_entropy(scores / 0.07, labels)
