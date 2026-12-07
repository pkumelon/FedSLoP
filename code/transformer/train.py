"""Train one seeded Transformer benchmark run."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import time
import torch
from paths import ROOT
from workloads import workload
from federated import FederatedModel, METHODS


def dump(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, default=str, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def rate(a,t):
    if t < a.warmup:
        return a.lr*(t+1)/a.warmup
    progress = (t-a.warmup)/max(a.formal_rounds-1-a.warmup,1)
    if a.task == "sst2":
        return a.lr*(1-progress)
    return a.lr*(0.01+0.99*(1+math.cos(math.pi*progress))/2)


def checkpoint(path, trainer, completed, elapsed, initial, last_validation):
    state={"completed":completed, "elapsed":elapsed, "initial":initial, "last_validation":last_validation,
           "model":trainer.model.state_dict(), "cpu_rng":torch.get_rng_state()}
    if torch.cuda.is_available():
        state["gpu_rng"]=torch.cuda.get_rng_state()
    state.update(server=trainer.server_momentum, duals=trainer.duals)
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(path)


def restore(path, trainer, device):
    state=torch.load(path,map_location=device,weights_only=True)
    trainer.model.load_state_dict(state["model"])
    trainer.server_momentum=state["server"]
    trainer.duals=state["duals"]
    trainer.projections=trainer.new_projections(state["completed"])
    torch.set_rng_state(state["cpu_rng"].cpu())
    if device.type=="cuda":
        torch.cuda.set_rng_state(state["gpu_rng"].cpu())
    return state["completed"],state["elapsed"],state["initial"],state["last_validation"]


def run(a):
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU training requires a CUDA device with BF16 support.")
    torch.set_num_threads(2)
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    w=workload(a,device)
    trainer=FederatedModel(a,device)
    meta=trainer.metadata()
    config={**vars(a),**meta,"client_sizes":w.client_sizes,"torch":str(torch.__version__),
            "gpu":torch.cuda.get_device_name() if device.type=="cuda" else "CPU"}
    config_path = a.output / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        for key in ("task", "method", "seed", "lr", "rounds", "stage", "rank", "precision",
                    "clients", "local_steps", "client_momentum", "server_momentum", "batch_size",
                    "formal_rounds", "warmup", "clip", "eval_every", "eval_batch"):
            if old[key] != config[key]:
                raise ValueError(f"Cannot resume with a different {key}: {a.output}")
    dump(config_path, config)
    saved=a.output/"latest.pt"
    curve=a.output/"curve.jsonl"
    first,elapsed=0,0.
    if saved.exists():
        first,elapsed,initial,val=restore(saved,trainer,device)
        rows=[]
        for line in curve.read_text().splitlines():
            try: row=json.loads(line)
            except ValueError: break
            if row["round"]<=first: rows.append(row)
        if not rows or rows[-1]["round"]!=first:
            raise RuntimeError("Checkpoint and curve disagree")
        tmp=curve.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(row)+"\n" for row in rows))
        tmp.replace(curve)
    start=time.monotonic()-elapsed
    def evaluate(final=False):
        trainer.model.eval()
        with torch.inference_mode():
            result=w.evaluate(trainer.model,trainer.autocast,final)
        if not math.isfinite(result["score"]+result["nll"]):
            raise FloatingPointError("Non-finite evaluation")
        return result
    with curve.open("a" if first else "w",buffering=1) as fp:
        def record(obj):
            obj["seconds"]=time.monotonic()-start
            fp.write(json.dumps(obj,allow_nan=False)+"\n")
        if not first:
            initial=evaluate()
            record({"round":0,"validation":initial})
        sent=first*meta["uplink_bytes_per_client_round"]*a.clients
        for t in range(first,a.rounds):
            lr=rate(a,t)
            if device.type=="cuda": torch.cuda.synchronize(device)
            round_start=time.monotonic()
            loss,bytes_round=trainer.round(w,t,lr)
            if device.type=="cuda": torch.cuda.synchronize(device)
            train_seconds=time.monotonic()-round_start
            if not math.isfinite(loss):
                raise FloatingPointError("Non-finite train loss")
            sent+=bytes_round
            examples=(t+1)*a.clients*a.local_steps*a.batch_size
            row={"round":t+1,"lr":lr,"train_loss":loss,"train_seconds":train_seconds,"examples":examples,
                 "target_words":examples*512 if a.task=="wiki" else None,"uplink_total":sent}
            if (t+1)%a.eval_every==0 or t+1==a.rounds:
                val=evaluate()
                row["validation"]=val
                print(t+1,val,flush=True)
            record(row)
            if (t+1)%a.eval_every==0 and t+1<a.rounds:
                checkpoint(saved,trainer,t+1,time.monotonic()-start,initial,val)
        if sent != meta["uplink_bytes_per_client_round"]*a.clients*a.rounds:
            raise RuntimeError("Cumulative payload mismatch")
        final=evaluate(True) if a.stage=="formal" else None
        result={"method":a.method,"seed":a.seed,"lr":a.lr,"rounds":a.rounds,"validation":val,
                "initial_validation":initial,"held_out":final,"examples":examples,
                "target_words":row["target_words"],"elapsed_seconds":time.monotonic()-start,"total_uplink":sent,
                "worker_peak_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                **{k:meta[k] for k in ("full_parameter_bytes","uplink_bytes_per_client_round","uplink_fraction",
                                       "client_first_moment_bytes","client_dual_bytes")}}
        dump(a.output/"result.json",result)
        saved.unlink(missing_ok=True)


def arguments():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["sst2","wiki"],required=True)
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--stage",choices=["tune","formal"],required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--lr",type=float,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a=p.parse_args()
    spec=json.loads((ROOT/"protocol.json").read_text())
    common={k:v for k,v in spec.items() if k not in ("wiki","sst2")}
    settings={**common,**spec[a.task],**vars(a)}
    settings["rounds"]={"tune": settings["pilot_rounds"], "formal": settings["formal_rounds"]}[a.stage]
    settings["rank"]=0 if a.method=="FedAvg-M" else common["rank"]
    settings["precision"]="bf16" if a.device=="cuda" else "fp32"
    return SimpleNamespace(**settings)


if __name__=="__main__":
    args=arguments()
    args.output.mkdir(exist_ok=True,parents=True)
    if (args.output/"result.json").exists():
        raise FileExistsError(args.output)
    run(args)
