"""Reproduce the SST-2 and WikiText-103 results in Table VII."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code" / "transformer"
SPEC = json.loads((CODE / "protocol.json").read_text())
METHODS = ("FedAvg-M", "FedSub-CD", "FedLoRA-M", "FedSLoP")
DIRECTORY = {"sst2": "sst2", "wiki": "wikitext103"}


def read(path):
    return json.loads(path.read_text())


def run_dir(root, stage, method, lr, seed):
    return root / stage / method / f"lr-{lr:g}-seed-{seed}"


def endpoint(path, task, stage, method, lr, seed, device=None):
    config = read(path / "config.json")
    spec = SPEC[task]
    rounds = spec["pilot_rounds" if stage == "tune" else "formal_rounds"]
    expected = {k: spec[k] for k in ("batch_size", "eval_batch", "formal_rounds", "warmup", "eval_every", "clip")}
    expected.update({k: SPEC[k] for k in ("clients", "local_steps", "client_momentum", "server_momentum")})
    expected.update(task=task, method=method, lr=lr, seed=seed, rounds=rounds, stage=stage,
                    rank=0 if method == "FedAvg-M" else SPEC["rank"])
    if device is not None:
        expected.update(device=device, precision="bf16" if device == "cuda" else "fp32")
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"{path}: expected {key}={value}, found {config[key]}")
    final = None
    with (path / "curve.jsonl").open() as curve:
        for n, line in enumerate(curve):
            row = json.loads(line)
            if row["round"] != n:
                raise ValueError(f"{path}: missing round {n}")
            if n and row["uplink_total"] != n * SPEC["clients"] * config["uplink_bytes_per_client_round"]:
                raise ValueError(f"{path}: inconsistent uplink at round {n}")
            final = row
    if final is None or final["round"] != rounds or "validation" not in final:
        raise ValueError(f"{path}: missing validation at round {rounds}")
    return config, final


def validation_key(task, val, lr):
    if not all(math.isfinite(val[k]) for k in ("score", "nll")):
        raise ValueError("Non-finite validation metric")
    if task == "sst2":
        return -val["score"], val["nll"], lr
    return val["score"], lr


def select(root, task, method, device=None):
    seed = SPEC["screen_seed"]
    candidates = []
    for lr in SPEC[task]["grid"]:
        path = run_dir(root, "tune", method, lr, seed)
        _, final = endpoint(path, task, "tune", method, lr, seed, device)
        candidates.append((validation_key(task, final["validation"], lr), lr))
    return min(candidates)[1]


def summarize(root, task, method, lr, device=None):
    scores, payloads = [], set()
    for seed in SPEC["formal_seeds"]:
        path = run_dir(root, "formal", method, lr, seed)
        cfg, final = endpoint(path, task, "formal", method, lr, seed, device)
        result = read(path / "result.json")
        if (result["method"], result["lr"], result["seed"], result["rounds"]) != (method, lr, seed, final["round"]):
            raise ValueError(f"{path}: formal result/config mismatch")
        if result["validation"] != final["validation"] or result["total_uplink"] != final["uplink_total"]:
            raise ValueError(f"{path}: formal result/curve mismatch")
        held = result["held_out"]
        if held["n"] != (872 if task == "sst2" else 245569):
            raise ValueError(f"{path}: held-out size mismatch")
        if task == "wiki" and not math.isclose(held["score"], math.exp(held["nll"])):
            raise ValueError(f"{path}: perplexity does not match word-level NLL")
        if cfg["uplink_bytes_per_client_round"] != result["uplink_bytes_per_client_round"]:
            raise ValueError(f"{path}: inconsistent payload")
        scores.append(held["score"])
        payloads.add(result["uplink_bytes_per_client_round"])
    if len(payloads) != 1:
        raise ValueError(f"Inconsistent per-client uplink: {method}")
    return dict(method=method, peak_lr=lr, metric=held["metric"], mean=f"{statistics.mean(scores):.2f}",
                sample_sd=f"{statistics.stdev(scores):.2f}", uplink_bytes_per_client_round=payloads.pop())


def train(root, task, stage, method, lr, seed, device):
    from filelock import FileLock
    path = run_dir(root, stage, method, lr, seed)
    path.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path / ".run.lock")):
        if (path / "result.json").exists():
            endpoint(path, task, stage, method, lr, seed, device)
            return
        subprocess.run([sys.executable, str(CODE / "train.py"), "--task", task, "--method", method,
                        "--stage", stage, "--lr", str(lr), "--seed", str(seed), "--device", device,
                        "--output", str(path)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=DIRECTORY, required=True)
    parser.add_argument("--stage", choices=["all", "tune", "formal", "report"], default="all")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        help="Training device (default: cuda). Reports use the device in the run records by default.")
    a = parser.parse_args()
    folder = DIRECTORY[a.task]
    default_root = ROOT / "data" / ("revision" if a.stage == "report" else "reproduced")
    root = (a.output or default_root / folder).resolve()
    archive = (ROOT / "data" / "revision").resolve()
    if a.stage != "report" and (root == archive or archive in root.parents):
        parser.error("Use data/reproduced or --output for training.")
    methods = [a.method] if a.method else METHODS
    device = a.device
    if device is None and a.stage == "report":
        first = run_dir(root, "tune", methods[0], SPEC[a.task]["grid"][0], SPEC["screen_seed"])
        device = read(first / "config.json")["device"]
    device = device or "cuda"
    if a.stage in ("tune", "all"):
        for method in methods:
            for lr in SPEC[a.task]["grid"]:
                train(root, a.task, "tune", method, lr, SPEC["screen_seed"], device)
    rates = {method: select(root, a.task, method, device) for method in methods}
    for method, lr in rates.items():
        if a.stage == "tune":
            print(f"{method}: selected peak learning rate {lr:g}")
            continue
        if a.stage in ("all", "formal"):
            for seed in SPEC["formal_seeds"]:
                train(root, a.task, "formal", method, lr, seed, device)
        row = summarize(root, a.task, method, lr, device)
        writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
        if method == methods[0]:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
