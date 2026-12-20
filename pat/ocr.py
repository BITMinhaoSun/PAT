from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import GenerationConfig

from .lora import inject_lora
from .steering import steer


P_BEFORE = "Below is an embedding representing one personality trait from the user's overall personality profile: "
P_AFTER = ".\nPlease reconstruct this personality trait in natural language.\nPersona trait:"
CONTEXT = 2048
NEW_TOKENS = 50


class PAT(nn.Module):
    def __init__(self, chrp, llm, tokenizer):
        super().__init__()
        if chrp.o_proj.out_features != llm.config.hidden_size:
            raise ValueError("Persona and language model dimensions differ")
        self.chrp = chrp.requires_grad_(False).eval()
        self.llm = llm
        self.tokenizer = tokenizer
        if tokenizer.eos_token_id is None:
            raise ValueError("An EOS token is required")
        inject_lora(llm)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.chrp.eval()
        return self

    def _ids(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected nonempty text")
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor(ids, dtype=torch.long, device=self.llm.get_input_embeddings().weight.device)

    def _aggregate(self, rows, field, owners):
        records = [r[owner] for r, owner in zip(rows, owners, strict=True)]
        return self.chrp.aggregate(
            [r[field] for r in rows],
            [record["history"] for record in records],
            [record["persona"] for record in records],
        )

    @torch.no_grad()
    def ocr_batch(self, rows):
        if not rows or any(r["owner"] not in ("user", "chatbot") for r in rows):
            raise ValueError("Each OCR example must identify a user or chatbot owner")
        q = [i for i, row in enumerate(rows) if row["branch"] == "Q"]
        p = [i for i, row in enumerate(rows) if row["branch"] == "P"]
        if len(q) + len(p) != len(rows):
            raise ValueError("Unknown OCR branch")
        vectors = {}
        if q:
            questions = [rows[i] for i in q]
            conditioned = self._aggregate(questions, "question", [r["owner"] for r in questions])
            vectors.update(zip(q, conditioned, strict=True))
        if p:
            traits = self.chrp.project_traits([rows[i]["trait"] for i in p])
            vectors.update(zip(p, traits, strict=True))

        embed = self.llm.get_input_embeddings()
        inputs, labels = [], []
        for i, row in enumerate(rows):
            token = vectors[i].to(embed.weight).unsqueeze(0)
            if row["branch"] == "Q":
                prompt = [token, embed(self._ids(row["question"]))]
                target = row["answer"]
            else:
                prompt = [embed(self._ids(P_BEFORE)), token, embed(self._ids(P_AFTER))]
                target = row["trait"]
            answer = self._ids(target)
            answer = torch.cat((answer, answer.new_tensor([self.tokenizer.eos_token_id])))
            length = sum(len(part) for part in prompt)
            if length + len(answer) > CONTEXT:
                raise ValueError("OCR example exceeds 2048 tokens. Check the source record.")
            inputs.append(torch.cat([*prompt, embed(answer)]))
            labels.append(torch.cat((answer.new_full((length,), -100), answer)))

        x = pad_sequence(inputs, batch_first=True)
        lengths = torch.tensor([len(t) for t in inputs], device=x.device)
        mask = torch.arange(x.size(1), device=x.device) < lengths[:, None]
        return x, mask.long(), pad_sequence(labels, batch_first=True, padding_value=-100)

    def forward(self, rows):
        x, mask, labels = self.ocr_batch(rows)
        logits = self.llm(inputs_embeds=x, attention_mask=mask, use_cache=False).logits
        targets = labels[:, 1:]
        valid = targets != -100
        return F.cross_entropy(
            logits[:, :-1][valid].float(), targets[valid], reduction="sum"
        ) / len(rows)

    @torch.no_grad()
    def owner_tokens(self, rows):
        return torch.stack([
            self._aggregate(rows, "query", [owner] * len(rows))
            for owner in ("user", "chatbot")
        ], dim=1)

    def msc_batch(self, rows, tokens):
        embed = self.llm.get_input_embeddings()
        if tokens.shape != (len(rows), 2, self.llm.config.hidden_size):
            raise ValueError("Exactly two owner tokens per MSC example are required")
        ids = [self._ids(r["query"]) for r in rows]
        width = 2 + max(map(len, ids))
        if width + NEW_TOKENS > CONTEXT:
            raise ValueError("MSC prompt plus generation budget exceeds 2048 tokens")
        x = embed.weight.new_zeros(len(rows), width, self.llm.config.hidden_size)
        mask = torch.zeros(len(rows), width, device=x.device, dtype=torch.long)
        starts = [width - 2 - len(query) for query in ids]
        for i, (start, query) in enumerate(zip(starts, ids)):
            x[i, start:start + 2] = tokens[i]
            x[i, start + 2:] = embed(query)
            mask[i, start:] = 1
        positions = mask.new_tensor(starts)[:, None] + mask.new_tensor([0, 1])
        return x, mask, positions

    @torch.inference_mode()
    def generate(self, rows, heads, tokens=None):
        if self.training:
            raise ValueError("Call eval() before generation")
        x, mask, positions = self.msc_batch(rows, self.owner_tokens(rows) if tokens is None else tokens)
        eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        settings = GenerationConfig(
            do_sample=True, temperature=0.8, top_p=0.9, top_k=0, max_new_tokens=NEW_TOKENS,
            use_cache=True, eos_token_id=eos, pad_token_id=eos if pad is None else pad,
        )
        context = steer(self.llm, positions, heads, alpha=0.01) if heads is not None else nullcontext()
        with context:
            generated = self.llm.generate(
                inputs_embeds=x, attention_mask=mask, generation_config=settings
            )
        return self.tokenizer.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
