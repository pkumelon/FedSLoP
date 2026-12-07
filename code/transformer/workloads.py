"""Paired client streams and disjoint validation/final evaluation."""
import math
import numpy as np
import torch
from models import ASSETS


def to_device(batch, device):
    return {k: torch.as_tensor(v, dtype=torch.long, device=device) for k,v in batch.items()}


def rng(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def sst_split(rows, official, seed, clients):
    # Keep identical text out of opposite splits (SST training includes fragments).
    key = lambda r: " ".join(r["sentence"].casefold().split())
    seen = {key(r) for r in official}
    buckets = [[], []]
    for i in np.random.RandomState(seed).permutation(len(rows)):
        row = rows[i]
        text = key(row)
        if text not in seen and len(buckets[row["label"]]) < 1024:
            buckets[row["label"]].append(row)
            seen.add(text)
        if all(len(b) == 1024 for b in buckets):
            break
    if any(len(b) != 1024 for b in buckets):
        raise ValueError("Insufficient distinct SST-2 examples")
    # Balanced client sizes with a label skew. Half receive 75% positives, half 25%.
    if 512 % clients or clients % 2:
        raise ValueError("Use an even number of clients dividing 512")
    n = 1024 // clients
    groups = [[] for _ in range(clients)]
    pos = [0,0]
    for c in range(clients):
        n1 = 3*n//4 if c < clients//2 else n//4
        for label, count in enumerate((n-n1, n1)):
            start = pos[label]
            groups[c].extend(buckets[label][start:start+count])
            pos[label] += count
    return groups, buckets[0][512:] + buckets[1][512:]


class SST:
    def __init__(self, args, device):
        from transformers import AutoTokenizer
        import pyarrow.parquet as pq
        self.a, self.device = args, device
        path = ASSETS / "sst2"
        rows = pq.read_table(next(path.glob("train-*.parquet"))).to_pylist()
        official = pq.read_table(next(path.glob("validation-*.parquet"))).to_pylist()
        groups, dev = sst_split(rows, official, args.seed, args.clients)
        tok = AutoTokenizer.from_pretrained(ASSETS / "roberta-large", local_files_only=True)
        self.pad = tok.pad_token_id
        suffix = tok.encode(" It was", add_special_tokens=False) + [tok.mask_token_id] + tok.encode(".", add_special_tokens=False) + [tok.eos_token_id]
        def encode(rows):
            toks = tok([r["sentence"].strip() for r in rows], add_special_tokens=False,
                       max_length=127-len(suffix), truncation=True)["input_ids"]
            return [([tok.bos_token_id]+ids+suffix, 1+len(ids)+len(suffix)-3, row["label"])
                    for ids,row in zip(toks, rows)]
        self.train = [encode(rows) for rows in groups]
        self.dev = encode(dev)
        self.final = encode(official) if args.stage == "formal" else None
        self.client_sizes = list(map(len, self.train))

    def collate(self, rows):
        seq, pos, labels = zip(*rows)
        ids = np.full((len(seq),max(map(len,seq))), self.pad)
        for i,s in enumerate(seq):
            ids[i,:len(s)] = s
        return to_device(dict(input_ids=ids, attention_mask=(ids != self.pad), mask_pos=pos, labels=labels), self.device)

    def batches(self, cid, rnd):
        g = rng(self.a.seed, 11, rnd, cid)
        for _ in range(self.a.local_steps):
            rows = self.train[cid]
            yield self.collate([rows[i] for i in g.choice(len(rows), self.a.batch_size, replace=False)])

    def evaluate(self, model, autocast, final=False):
        rows = self.final if final else self.dev
        loss = correct = positives = 0
        for i in range(0, len(rows), self.a.eval_batch):
            batch = self.collate(rows[i:i+self.a.eval_batch])
            with autocast():
                out = model(**batch)
            pred = out.logits.argmax(-1)
            loss += out.loss.item()*len(pred)
            correct += int((pred == batch["labels"]).sum())
            positives += int(pred.sum())
        return dict(nll=loss/len(rows), score=100*correct/len(rows), metric="accuracy_pct",
                    pred_positive_fraction=positives/len(rows), n=len(rows))


def eval_ranges(offsets, length=512):
    start = 0
    for end0 in offsets[1:]:
        end = int(end0)
        if end-start <= length:
            continue
        # Pack whole corpus lines where possible. Split an over-length line.
        previous = int(offsets[np.searchsorted(offsets, end)-1])
        if previous > start:
            yield start, previous
            start = previous
        while end-start > length:
            yield start, start+length
            start += length
    if start < int(offsets[-1]):
        yield start, int(offsets[-1])


class Wiki:
    def __init__(self, args, device):
        self.a, self.device = args, device
        root = ASSETS/"words"
        self.data = {s:np.memmap(root/(s+".i32"), mode="r", dtype="<i4")
                     for s in (["train","validation","test"] if args.stage == "formal" else ["train","validation"])}
        edges = np.load(root/"train-offsets.npy")
        groups = [[] for _ in range(args.clients)]
        for j, doc in enumerate(rng(args.seed, 29).permutation(len(edges)-1)):
            a,b = map(int, edges[doc:doc+2])
            # Store (absolute offset, first block of article).
            groups[j % args.clients].extend((x,x == a) for x in range(a,b-511,512))
        self.blocks = [np.asarray(g, dtype=np.int64) for g in groups]
        self.client_sizes = list(map(len,self.blocks))
        if min(self.client_sizes) < args.batch_size:
            raise ValueError("Client split too small")
        self.ranges = {s:list(eval_ranges(np.load(root/(s+"-offsets.npy"))))
                       for s in self.data if s != "train"}

    def collate(self, split, spans):
        data = self.data[split]
        maxlen = max(b-a for a,b,_ in spans)
        x = np.ones((len(spans),maxlen), dtype=np.int64)
        y = np.full_like(x,-100)
        for i,(a,b,reset) in enumerate(spans):
            n = b-a
            y[i,:n] = data[a:b]
            x[i,0] = 2 if reset or a == 0 else data[a-1]
            x[i,1:n] = data[a:b-1]
        return to_device(dict(input_ids=x, labels=y), self.device)

    def batches(self, cid, rnd):
        blocks = self.blocks[cid]
        g = rng(self.a.seed, 11, rnd, cid)
        for _ in range(self.a.local_steps):
            chosen = blocks[g.choice(len(blocks), self.a.batch_size, replace=False)]
            yield self.collate("train", [(int(a),int(a)+512,bool(reset)) for a,reset in chosen])

    def evaluate(self, model, autocast, final=False):
        split = "test" if final else "validation"
        ranges = self.ranges[split]
        total = count = 0
        for i in range(0, len(ranges), self.a.eval_batch):
            spans = [(a,b,True) for a,b in ranges[i:i+self.a.eval_batch]]
            batch = self.collate(split, spans)
            with autocast():
                loss = model(**batch).loss
            n = sum(b-a for a,b,_ in spans)
            total += loss.item()*n
            count += n
        if count != len(self.data[split]):
            raise RuntimeError("Word-level evaluation skipped or repeated targets")
        return dict(nll=total/count, score=math.exp(total/count), metric="word_ppl", n=count)


def workload(args, device):
    return (SST if args.task == "sst2" else Wiki)(args, device)
