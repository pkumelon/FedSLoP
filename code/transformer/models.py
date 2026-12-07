"""SST-2 masked-word classifier and a word-level ADP-T autoregressive decoder."""
from types import SimpleNamespace
import json
import math
import torch
from torch import nn
from torch.nn import functional as F

from paths import ASSETS


class PromptClassifier(nn.Module):
    def __init__(self, masked_lm, verbalizers):
        super().__init__()
        self.roberta = masked_lm.roberta
        self.lm_head = masked_lm.lm_head
        self.register_buffer("verbalizers", torch.as_tensor(verbalizers))

    def forward(self, input_ids, attention_mask, mask_pos, labels):
        hidden = self.roberta(input_ids, attention_mask=attention_mask).last_hidden_state
        masked = hidden[torch.arange(len(labels), device=labels.device), mask_pos]
        logits = self.lm_head(masked).index_select(-1, self.verbalizers)
        return SimpleNamespace(loss=F.cross_entropy(logits.float(), labels), logits=logits)


class DecoderBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.q, self.k, self.v, self.out = (nn.Linear(dim, dim) for _ in range(4))
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.dropout = nn.Dropout(0.3)
        self.relu_dropout = nn.Dropout(0.1)

    def forward(self, x):
        b, t, d = x.shape
        normed = self.norm1(x)
        def heads(layer):
            return layer(normed).reshape(b, t, self.heads, d // self.heads).transpose(1, 2)
        att = F.scaled_dot_product_attention(heads(self.q), heads(self.k), heads(self.v),
                is_causal=True, dropout_p=0.1 if self.training else 0.0)
        x = x + self.dropout(self.out(att.transpose(1, 2).reshape(b, t, d)))
        return x + self.dropout(self.fc2(self.relu_dropout(F.relu(self.fc1(self.norm2(x))))))


class AdaptiveLM(nn.Module):
    def __init__(self, vocab, dim=1024, heads=16, layers=16, cutoffs=(20000, 60000), length=512):
        super().__init__()
        self.bounds = (0, *cutoffs, vocab)
        dims = [dim // 4**i for i in range(len(self.bounds)-1)]
        self.emb = nn.ModuleList(nn.Embedding(b-a, d) for a,b,d in zip(self.bounds, self.bounds[1:], dims))
        self.proj = nn.ModuleList(nn.Linear(d, dim, bias=False) for d in dims)
        self.clusters = nn.Linear(dim, len(cutoffs), bias=False)
        self.blocks = nn.ModuleList(DecoderBlock(dim, heads) for _ in range(layers))
        self.dropout = nn.Dropout(0.3)
        self.adaptive_dropout = nn.Dropout(0.2)
        inv = torch.exp(torch.arange(dim//2) * (-math.log(10000)/(dim//2-1)))
        phase = torch.arange(2, length+2)[:, None] * inv
        self.register_buffer("position", torch.cat([phase.sin(), phase.cos()], dim=1), persistent=False)
        self.dim = dim
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=m.embedding_dim**-0.5)

    def forward(self, input_ids, labels):
        ids = input_ids.reshape(-1)
        x = self.emb[0].weight.new_zeros((ids.numel(), self.dim))
        for i,(lo, hi) in enumerate(zip(self.bounds, self.bounds[1:])):
            take = (ids >= lo) & (ids < hi)
            if take.any():
                x[take] = self.proj[i](self.emb[i](ids[take]-lo)).to(x.dtype)
        x = x.reshape(*input_ids.shape, self.dim)
        x = self.dropout(x * math.sqrt(self.dim) + self.position[:x.size(1)])
        for block in self.blocks:
            x = block(x)
        target = labels.flatten()
        valid = target != -100
        target = target[valid]
        h = self.adaptive_dropout(x.reshape(-1,self.dim)[valid])
        head = torch.cat([F.linear(h, self.emb[0].weight), self.clusters(h)], dim=-1)
        root = target.clone()
        extra = h.new_zeros((), dtype=torch.float32)
        for i in range(1, len(self.emb)):
            lo, hi = self.bounds[i:i+2]
            take = (target >= lo) & (target < hi)
            if take.any():
                root[take] = self.bounds[1] + i - 1
                tail = self.adaptive_dropout(F.linear(h[take], self.proj[i].weight.T))
                scores = F.linear(tail, self.emb[i].weight)
                extra = extra + F.cross_entropy(scores.float(), target[take]-lo, reduction="sum")
        nll = F.cross_entropy(head.float(), root, reduction="sum") + extra
        return SimpleNamespace(loss=nll/target.numel())


def make_model(args):
    torch.manual_seed(args.seed)
    if args.task == "sst2":
        from transformers import RobertaForMaskedLM, AutoTokenizer
        path = ASSETS / "roberta-large"
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        labels = [tokenizer.encode(" "+w, add_special_tokens=False) for w in ("terrible", "great")]
        if any(len(s) != 1 for s in labels):
            raise ValueError("Expected a single pretrained token for each label word")
        model, info = RobertaForMaskedLM.from_pretrained(path, local_files_only=True, output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"Incomplete pretrained RoBERTa: {info}")
        return PromptClassifier(model, [s[0] for s in labels])
    meta = json.loads((ASSETS / "words/meta.json").read_text())
    return AdaptiveLM(meta["vocab_size"])
