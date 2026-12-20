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
    def __init__(
        self, utterance_encoder, tokenizer, persona_encoder=None, output_dim=4096, dropout=0.1
    ):
        super().__init__()
        self.utterance_encoder = utterance_encoder
        self.persona_encoder = (
            persona_encoder if persona_encoder is not None else utterance_encoder
        )
        self.tokenizer = tokenizer
        self.tokenizer.truncation_side = self.tokenizer.padding_side = "right"
        width = utterance_encoder.config.hidden_size
        if self.persona_encoder.config.hidden_size != width:
            raise ValueError("Both encoders must have the same hidden size.")
        for encoder in (self.utterance_encoder, self.persona_encoder):
            if getattr(encoder, "pooler", None) is not None:
                encoder.pooler.requires_grad_(False)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, output_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _encode(self, texts: list[str], encoder: nn.Module) -> Tensor:
        if not texts or any(not isinstance(s, str) or not s.strip() for s in texts):
            raise ValueError("BGE inputs must be nonempty strings.")
        tokens = self.tokenizer(
            texts, padding=True, max_length=512, truncation=True, return_tensors="pt"
        )
        tokens = {k: v.to(self.q_proj.weight.device) for k, v in tokens.items()}
        cls = encoder(**tokens).last_hidden_state[:, 0]
        return F.normalize(cls.float(), dim=-1).to(self.q_proj.weight.dtype)

    def _encode_groups(self, groups: list[list[str]], encoder: nn.Module):
        texts = [text for group in groups for text in group]
        if texts:
            vectors = self._encode(texts, encoder)
        else:
            vectors = self.q_proj.weight.new_empty((0, self.q_proj.in_features))
        return vectors.split([len(group) for group in groups])

    def aggregate(
        self, queries: list[str], histories: list[list[str]], personas: list[list[str]]
    ) -> Tensor:
        if not queries or not (len(queries) == len(histories) == len(personas)):
            raise ValueError("Supply one history and persona list per query.")
        for history, persona in zip(histories, personas):
            if not isinstance(history, list) or not isinstance(persona, list):
                raise ValueError("History and persona must each be lists of records.")
            if not history and not persona:
                raise ValueError("An owner needs at least one history or persona record.")

        q = self.q_proj(self._encode(queries, self.utterance_encoder))
        if self.persona_encoder is self.utterance_encoder:
            groups = [h + p for h, p in zip(histories, personas)]
            records = self._encode_groups(groups, self.utterance_encoder)
        else:
            history_vectors = self._encode_groups(histories, self.utterance_encoder)
            persona_vectors = self._encode_groups(personas, self.persona_encoder)
            records = [torch.cat(pair) for pair in zip(history_vectors, persona_vectors)]
        sizes = [len(group) for group in records]
        memory = pad_sequence(records, batch_first=True)
        valid = torch.arange(memory.size(1), device=q.device) < torch.tensor(
            sizes, device=q.device
        )[:, None]
        scores = (self.k_proj(memory) * q[:, None]).sum(-1) / math.sqrt(q.size(-1))
        weights = scores.float().masked_fill(~valid, -torch.inf).softmax(-1)
        pooled = (weights.unsqueeze(-1) * self.v_proj(memory)).sum(1)
        return self.o_proj(self.dropout(pooled.to(q.dtype)))

    def project_traits(self, traits: list[str]) -> Tensor:
        return self.o_proj(self._encode(traits, self.persona_encoder))

    def forward(self, rows: list[dict]) -> Tensor:
        candidates = [[row["response"], *_negatives(row)] for row in rows]
        owners = self.aggregate(
            [r["query"] for r in rows], [r["history"] for r in rows], [r["persona"] for r in rows]
        )
        texts = [text for group in candidates for text in group]
        replies = self.o_proj(self._encode(texts, self.utterance_encoder))
        replies = replies.reshape(len(rows), 20, -1)
        scores = F.cosine_similarity(owners[:, None].float(), replies.float(), dim=-1)
        labels = torch.zeros(len(rows), device=scores.device, dtype=torch.long)
        return F.cross_entropy(scores / 0.07, labels)
