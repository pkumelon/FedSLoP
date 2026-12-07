"""Rebuild the offline word-level corpus from the pinned, tokenized WikiText-103 v1."""
from collections import Counter
import json
from pathlib import Path
import os
import re
import tempfile
import numpy as np
import pyarrow.parquet as pq

from paths import ASSETS
SPECIAL = ["<s>", "<pad>", "</s>", "<unk>"]
TITLE = re.compile(r"^= (?![=]).+ (?<![=] )=$")


def lines(split):
    for path in sorted((ASSETS / "wiki").glob(split + "-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text"]):
            yield from batch.column(0).to_pylist()


def prepare():
    target = ASSETS / "words"
    if target.exists():
        raise SystemExit(f"Word corpus already exists at {target}. Run fetch_assets.py --task wiki to verify it.")
    temp = Path(tempfile.mkdtemp(prefix="build-words-", dir=ASSETS))
    counts = Counter()
    for line in lines("train"):
        counts.update(line.split())
    if len(counts) < 200000:
        raise ValueError("Incomplete WikiText-103 word corpus")
    # WikiText-v1 already replaces rare words with <unk>.
    vocab = SPECIAL + sorted(counts.keys() - set(SPECIAL), key=lambda w: (-counts[w], w))
    ids = {word: i for i, word in enumerate(vocab)}
    (temp / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    meta = {"vocab_size": len(vocab)}
    for split in ("train", "validation", "test"):
        position = 0
        boundaries = [0]
        chunk = []
        with (temp / (split + ".i32")).open("wb") as f:
            for line in lines(split):
                sentence = line.strip()
                if split == "train" and position and TITLE.fullmatch(sentence):
                    boundaries.append(position)
                words = [ids.get(w, 3) for w in sentence.split()] + [2]
                chunk.extend(words)
                position += len(words)
                if split != "train":
                    boundaries.append(position)
                if len(chunk) >= 1048576:
                    np.asarray(chunk, dtype="<i4").tofile(f)
                    chunk.clear()
            np.asarray(chunk, dtype="<i4").tofile(f)
        if split == "train":
            boundaries.append(position)
        if position < 100000 or (split == "train" and len(boundaries) < 20000):
            raise ValueError(f"Unexpected size or article boundaries: {split}, {position}, {len(boundaries)}")
        np.save(temp / (split + "-offsets.npy"), np.asarray(boundaries, dtype=np.int64))
        meta[split] = {"words_including_eos": position, "segments": len(boundaries)-1}
        print(split, meta[split], flush=True)
    (temp / "meta.json").write_text(json.dumps(meta, indent=2))
    os.rename(temp, target)


if __name__ == "__main__":
    prepare()
