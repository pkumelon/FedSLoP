"""FedSLoP, FedAvg-M, FedSub-CD and communication-matched FedLoRA-M."""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import make_model

METHODS = ("FedAvg-M", "FedSLoP", "FedSub-CD", "FedLoRA-M")


def tensors_bytes(values):
    return sum(v.numel() * v.element_size() for v in values)


def projectable_layers(model, task):
    prefix = "blocks." if task == "wiki" else "roberta.encoder.layer."
    return {name + ".weight": module.weight for name, module in model.named_modules()
            if name.startswith(prefix) and isinstance(module, nn.Linear)}


class LoRALinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.A = nn.Parameter(base.weight.new_empty((base.out_features, rank)))
        self.B = nn.Parameter(base.weight.new_zeros((rank, base.in_features)))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, inputs):
        return self.base(inputs) + F.linear(F.linear(inputs, self.B), self.A)


def install_lora(model, ranks, task):
    matched = {}
    for name, weight in projectable_layers(model, task).items():
        rows, cols = weight.shape
        budget = ranks[name] * max(rows, cols)
        rank = min(rows, cols, max(1, budget // (rows + cols)))
        module_name = name.removesuffix(".weight")
        parent, leaf = module_name.rsplit(".", 1)
        original = model.get_submodule(module_name)
        setattr(model.get_submodule(parent), leaf, LoRALinear(original, rank))
        matched[name] = rank
    return matched


def oriented(tensor):
    return tensor if tensor.shape[0] <= tensor.shape[1] else tensor.T


class Projection:
    def __init__(self, weight, rank, basis=None, indices=None, scales=None):
        self.width, self.cols = oriented(weight).shape
        self.rank, self.basis, self.indices, self.scales = rank, basis, indices, scales

    def zeros(self, weight):
        return weight.new_zeros((self.rank, self.cols))

    def project(self, tensor):
        matrix = oriented(tensor)
        if self.indices is None:
            return self.basis.T @ matrix
        return matrix.index_select(0, self.indices) * self.scales

    def add_to(self, destination, coords, alpha=1.0):
        if self.indices is None:
            oriented(destination).addmm_(self.basis, coords, alpha=alpha)
        else:
            oriented(destination).index_add_(0, self.indices, coords * self.scales, alpha=alpha)

    def decode(self, weight, coords):
        full = torch.zeros_like(weight)
        self.add_to(full, coords)
        return full


def seed_generator(seed, round_id):
    value = int(np.random.SeedSequence([seed, 2, round_id]).generate_state(1, dtype=np.uint64)[0])
    return torch.Generator(device="cpu").manual_seed(value)


def draw_projections(params, ranks, coordinate, seed, round_id):
    generator = seed_generator(seed, round_id)
    projections, groups = {}, defaultdict(list)
    for name, rank in ranks.items():
        weight = params[name]
        width, _ = oriented(weight).shape
        if coordinate:
            indices = torch.randperm(width, generator=generator)[:rank].to(weight.device)
            signs = (torch.randint(2, (rank,), generator=generator).float() * 2 - 1)
            scales = (signs * math.sqrt(width / rank)).to(weight.device)[:, None]
            projections[name] = Projection(weight, rank, indices=indices, scales=scales)
        elif rank == width:
            projections[name] = Projection(weight, rank, basis=torch.eye(width, dtype=weight.dtype, device=weight.device))
        else:
            groups[(width, rank)].append(name)
    for (width, rank), names in groups.items():
        device = params[names[0]].device
        # Generate independently for every projected layer; batch the expensive QR computations.
        gaussian = torch.randn(len(names), width, rank, generator=generator, dtype=torch.float32).to(device)
        q, r = torch.linalg.qr(gaussian, mode="reduced")
        q.mul_(torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0).unsqueeze(1))
        for name, basis in zip(names, q):
            projections[name] = Projection(params[name], rank, basis=basis.contiguous())
    return projections


class FederatedModel:
    def __init__(self, args, device, factory=make_model):
        self.args, self.device = args, device
        self.model = factory(args).float()
        self.full_bytes = tensors_bytes(self.model.parameters())
        targets = projectable_layers(self.model, args.task)
        if not targets:
            raise ValueError("No attention or MLP encoder/decoder weights found")
        self.ranks = {name: min(args.rank, min(weight.shape)) for name, weight in targets.items()} \
            if args.method != "FedAvg-M" else {}
        self.lora_ranks = install_lora(self.model, self.ranks, args.task) if args.method == "FedLoRA-M" else {}
        self.model.to(device)
        self.local = deepcopy(self.model)
        self.params = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        self.local_params = {name: p for name, p in self.local.named_parameters() if p.requires_grad}
        self.server_momentum = {}
        self.duals = [{} for _ in range(args.clients)]
        self.projections = self.new_projections(0)
        self.uplink = sum(
            p.element_size() * self.projections[name].rank * self.projections[name].cols
            if name in self.projections else p.numel() * p.element_size()
            for name, p in self.params.items()
        )
        self.client_dual_bytes = sum(self.params[name].element_size() * p.rank * p.cols
                                     for name, p in self.projections.items()) if args.method == "FedSub-CD" else 0
        self.first_moment_bytes = self.uplink if args.method == "FedSLoP" else 0
        self.second_moment_bytes = 0
        self.autocast = partial(torch.autocast, device_type="cuda", dtype=torch.bfloat16) \
            if args.precision == "bf16" else nullcontext

    def new_projections(self, round_id):
        if self.args.method not in ("FedSLoP", "FedSub-CD"):
            return {}
        return draw_projections(self.params, self.ranks, self.args.method == "FedSub-CD",
                                self.args.seed, round_id)

    @torch.no_grad()
    def start_client(self):
        for name, value in self.local_params.items():
            value.copy_(self.params[name])
        self.local.train()
        def zeros(name, p):
            basis = self.projections.get(name)
            return basis.zeros(p) if basis else torch.zeros_like(p)
        first = {name: zeros(name, p) for name, p in self.local_params.items()} if self.first_moment_bytes else {}
        second = {name: zeros(name, p) for name, p in self.local_params.items()} if self.second_moment_bytes else {}
        increments = {name: basis.zeros(self.local_params[name]) for name, basis in self.projections.items()} \
            if self.args.method == "FedSub-CD" else {}
        return first, second, increments

    @torch.no_grad()
    def step(self, first, second, increments, dual, lr, step_number):
        args = self.args
        for name, p in self.local_params.items():
            # Adaptive tails can be absent from a minibatch. Momentum and dual
            # corrections still advance with zero gradient on those parameters.
            grad = p.grad if p.grad is not None else torch.zeros_like(p)
            projection = self.projections.get(name)
            if projection:
                grad = projection.project(grad)
            if args.method == "FedSub-CD" and projection:
                grad.mul_(projection.rank / projection.width)
            if args.method == "FedSLoP":
                direction = first[name].mul_(args.client_momentum).add_(grad)
            else:
                direction = grad
            if args.method == "FedSub-CD" and projection:
                delta = increments[name]
                delta.add_(direction, alpha=-lr)
                if name in dual:
                    delta.add_(dual[name], alpha=-1.0 / args.local_steps)
                p.copy_(self.params[name])
                projection.add_to(p, delta)
            elif projection:
                projection.add_to(p, direction, alpha=-lr)
            else:
                p.add_(direction, alpha=-lr)

    @torch.no_grad()
    def upload(self, increments):
        values = {}
        for name, p in self.local_params.items():
            if name in increments:
                values[name] = increments[name]
            else:
                delta = p - self.params[name]
                projection = self.projections.get(name)
                values[name] = projection.project(delta) if projection else delta
        sent = tensors_bytes(values.values())
        if sent != self.uplink:
            raise RuntimeError(f"Wire payload {sent} != planned {self.uplink}")
        return values

    @torch.no_grad()
    def finish_round(self, sums, local_updates, round_id):
        for name, value in sums.items():
            value.div_(self.args.clients)
            projection = self.projections.get(name)
            update = projection.decode(self.params[name], value) if projection else value
            if self.args.method != "FedSub-CD":
                if name not in self.server_momentum:
                    self.server_momentum[name] = torch.zeros_like(self.params[name])
                update = self.server_momentum[name].mul_(self.args.server_momentum).add_(update)
            self.params[name].add_(update)
        if self.projections:
            next_projections = self.new_projections(round_id + 1)
            if self.args.method == "FedSub-CD":
                for cid, updates in enumerate(local_updates):
                    for name, delta in updates.items():
                        correction = delta - sums[name]
                        if name in self.duals[cid]:
                            correction.add_(self.duals[cid][name])
                        full = self.projections[name].decode(self.params[name], correction)
                        self.duals[cid][name] = next_projections[name].project(full)
            self.projections = next_projections

    def round(self, workload, round_id, lr):
        sums, coordinates = {}, []
        losses = torch.zeros((), device=self.device)
        for cid in range(self.args.clients):
            # Pair the dropout RNG stream as well as data sampling across methods.
            dropout_seed = int(np.random.SeedSequence([self.args.seed, 3, round_id, cid]).generate_state(1, dtype=np.uint64)[0])
            torch.manual_seed(dropout_seed)
            first, second, increments = self.start_client()
            for step_number, batch in enumerate(workload.batches(cid, round_id), start=1):
                self.local.zero_grad(set_to_none=True)
                with self.autocast():
                    loss = self.local(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.local_params.values(), self.args.clip, error_if_nonfinite=True)
                losses += loss.detach()
                self.step(first, second, increments, self.duals[cid], lr, step_number)
            messages = self.upload(increments)
            for name, value in messages.items():
                if name not in sums:
                    sums[name] = value.clone()
                else:
                    sums[name].add_(value)
            if self.args.method == "FedSub-CD":
                coordinates.append(increments)
        average_loss = losses.item() / (self.args.clients * self.args.local_steps)
        if not math.isfinite(average_loss):
            raise FloatingPointError(f"Nonfinite training loss at round {round_id + 1}")
        self.finish_round(sums, coordinates, round_id)
        # Release the per-client gradient tensors before evaluating the global model.
        self.local.zero_grad(set_to_none=True)
        return average_loss, self.uplink * self.args.clients

    def metadata(self):
        return {
            "method_label": self.args.method,
            "full_parameter_bytes": self.full_bytes, "ranks": self.ranks, "lora_ranks": self.lora_ranks,
            "uplink_bytes_per_client_round": self.uplink, "uplink_fraction": self.uplink / self.full_bytes,
            "client_first_moment_bytes": self.first_moment_bytes,
            "client_second_moment_bytes": self.second_moment_bytes,
            "client_dual_bytes": self.client_dual_bytes,
            "full_dimensional_optimizer_bytes": self.full_bytes,
        }
