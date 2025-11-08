import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
import inspect

import random
import numpy as np
import torch.backends.cudnn as cudnn

def set_all_seeds(seed: int) -> None:
    """
    Make runs reproducible across Python, NumPy, and PyTorch.
    Note: deterministic kernels can reduce throughput slightly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


try:
    # Optional schedules (may not exist in older versions)
    from torch.distributed.pipelining import Schedule1F1B  # type: ignore
except Exception:  # pragma: no cover
    Schedule1F1B = None  # type: ignore

try:
    from torch.distributed.pipelining import ScheduleInterleaved1F1B  # type: ignore
except Exception:  # pragma: no cover
    ScheduleInterleaved1F1B = None  # type: ignore


@dataclass
class ModelArgs:
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    vocab_size: int = 10000


class Transformer(nn.Module):
    def __init__(self, model_args: ModelArgs):
        super().__init__()
        self.args = model_args

        self.tok_embeddings = nn.Embedding(model_args.vocab_size, model_args.dim)

        self.layers = torch.nn.ModuleDict()
        for layer_id in range(model_args.n_layers):
            self.layers[str(layer_id)] = nn.TransformerDecoderLayer(
                model_args.dim, model_args.n_heads
            )

        self.norm = nn.LayerNorm(model_args.dim)
        self.output = nn.Linear(model_args.dim, model_args.vocab_size)

    def forward(self, tokens: torch.Tensor):
        h = self.tok_embeddings(tokens) if getattr(self, "tok_embeddings", None) is not None else tokens

        for layer in self.layers.values():
            h = layer(h, h)

        h = self.norm(h) if getattr(self, "norm", None) is not None else h
        out = self.output(h).clone() if getattr(self, "output", None) is not None else h
        return out


def init_distributed():
    rank_env = os.environ.get("LOCAL_RANK") or os.environ.get("RANK")
    world_env = os.environ.get("WORLD_SIZE")
    if rank_env is None or world_env is None:
        raise RuntimeError(
            "This script must be launched with torchrun. Missing LOCAL_RANK/WORLD_SIZE."
        )

    rank = int(rank_env)
    world_size = int(world_env)

    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    if use_cuda:
        torch.cuda.set_device(rank % torch.cuda.device_count())

    dist.init_process_group(backend=backend)

    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}" if use_cuda else "cpu")

    # Single rank per stage
    stage_index = rank
    num_stages = world_size
    # Dedicated PP group (can be a subgroup in 3D parallelism)
    pp_group = dist.new_group()
    return rank, world_size, device, stage_index, num_stages, pp_group


def compute_stage_layer_range(total_layers: int, stage_index: int, num_stages: int):
    base = total_layers // num_stages
    rem = total_layers % num_stages
    count_for_stage = base + (1 if stage_index < rem else 0)
    start = base * stage_index + min(stage_index, rem)
    end = start + count_for_stage - 1 if count_for_stage > 0 else -1
    return start, end


def manual_model_split(model: Transformer, stage_index: int, num_stages: int, device: torch.device) -> PipelineStage:
    total_layers = model.args.n_layers
    start, end = compute_stage_layer_range(total_layers, stage_index, num_stages)

    # Delete layers outside this stage's range
    for idx in list(model.layers.keys()):
        i = int(idx)
        if not (start <= i <= end):
            del model.layers[idx]

    # Embedding only on first stage
    if stage_index != 0:
        model.tok_embeddings = None  # type: ignore

    # Norm and output only on last stage
    if stage_index != num_stages - 1:
        model.norm = None  # type: ignore
        model.output = None  # type: ignore

    stage = PipelineStage(
        model,
        stage_index,
        num_stages,
        device,
    )
    return stage


def create_stage_model(model_args: ModelArgs, global_stage_index: int, num_total_stages: int, layers_start: int, layers_end: int) -> Transformer:
    """Create a fresh model instance containing only layers [layers_start, layers_end] and
    appropriate embeddings/output depending on global stage position.
    """
    model_chunk = Transformer(model_args)
    # Keep only assigned layers
    for idx in list(model_chunk.layers.keys()):
        i = int(idx)
        if not (layers_start <= i <= layers_end):
            del model_chunk.layers[idx]

    # Embedding only on very first global stage
    if global_stage_index != 0:
        model_chunk.tok_embeddings = None  # type: ignore

    # Norm and output only on very last global stage
    if global_stage_index != num_total_stages - 1:
        model_chunk.norm = None  # type: ignore
        model_chunk.output = None  # type: ignore
    return model_chunk


def build_interleaved_local_stages(
    model_args: ModelArgs,
    interleaved_chunks: int,
    rank: int,
    world_size: int,
    device: torch.device,
):
    """Build multiple PipelineStage chunks for this rank for Interleaved1F1B.

    - Total global stages = world_size * interleaved_chunks
    - Global stage indices for this rank: rank + c*world_size
    """
    total_layers = model_args.n_layers
    num_total_stages = world_size * interleaved_chunks
    local_stages = []
    local_models = []

    for c in range(interleaved_chunks):
        global_stage_index = rank + c * world_size
        start, end = compute_stage_layer_range(total_layers, global_stage_index, num_total_stages)
        stage_model = create_stage_model(model_args, global_stage_index, num_total_stages, start, end)
        stage_model.to(device)
        stage = PipelineStage(stage_model, global_stage_index, num_total_stages, device)
        local_stages.append(stage)
        local_models.append(stage_model)

    return local_stages, local_models, num_total_stages


def tokenwise_loss_fn(outputs: torch.Tensor, targets: torch.Tensor, vocab_size: int):
    loss_fn = nn.CrossEntropyLoss()
    outputs = outputs.reshape(-1, vocab_size)
    targets = targets.reshape(-1)
    return loss_fn(outputs, targets)


from typing import Union, List


def build_schedule(schedule_name: str, stage: Union[PipelineStage, List[PipelineStage]], n_microbatches: int, vocab_size: int, interleaved_chunks: int = 1):
    name = schedule_name.lower()

    def _loss(o, t):
        return tokenwise_loss_fn(o, t, vocab_size)

    if name == "gpipe":
        return ScheduleGPipe(stage, n_microbatches=n_microbatches, loss_fn=_loss), "GPipe"

    if name in ("1f1b", "onefwdonebwd", "onefwd_onebwd"):
        if Schedule1F1B is None:
            print("fail")
            raise RuntimeError("Schedule1F1B not available in this PyTorch version.")
        return Schedule1F1B(stage, n_microbatches=n_microbatches, loss_fn=_loss), "1F1B"  # type: ignore

    if name in ("interleaved1f1b", "interleaved"):
        if ScheduleInterleaved1F1B is None:
            print("fail")
            raise RuntimeError("ScheduleInterleaved1F1B not available in this PyTorch version.")
        # Use the documented signature: ScheduleInterleaved1F1B(stages, n_microbatches, loss_fn, ...)
        try:
            return ScheduleInterleaved1F1B(stage, n_microbatches=n_microbatches, loss_fn=_loss), "Interleaved1F1B"  # type: ignore
        except TypeError:
            print("fail")
            raise

    raise ValueError(f"Unknown schedule: {schedule_name}")


def main():
    parser = argparse.ArgumentParser(description="Pipeline parallel training benchmark")
    parser.add_argument("--schedule", type=str, default="GPipe", choices=["GPipe", "1F1B", "Interleaved1F1B"], help="Pipeline schedule")
    parser.add_argument("--layers", type=int, default=8, help="Number of transformer layers")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--dim", type=int, default=768, help="Model hidden dimension")
    parser.add_argument("--vocab_size", type=int, default=10000, help="Vocab size")
    parser.add_argument("--batch_size", type=int, default=16, help="Global batch size per step")
    parser.add_argument("--seq_len", type=int, default=256, help="Sequence length")
    parser.add_argument("--microbatches", type=int, default=4, help="Number of microbatches per minibatch")
    parser.add_argument("--iters", type=int, default=20, help="Number of iterations to run")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--interleaved_chunks", type=int, default=2, help="Chunks per stage for Interleaved1F1B")
    args = parser.parse_args()

    # torch.manual_seed(args.seed)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed_all(args.seed)
    set_all_seeds(args.seed)

    rank, world_size, device, stage_index, num_stages, _pp_group = init_distributed()

    model_args = ModelArgs(dim=args.dim, n_layers=args.layers, n_heads=args.heads, vocab_size=args.vocab_size)
    # For non-interleaved schedules, build a single local stage as before
    single_model = Transformer(model_args)
    single_stage = manual_model_split(single_model, stage_index, num_stages, device)
    single_model.to(device)

    # If interleaved requested, build multiple local stages
    if args.schedule.lower() in ("interleaved1f1b", "interleaved") and args.interleaved_chunks > 1:
        local_stages, local_models, num_total_stages = build_interleaved_local_stages(
            model_args, args.interleaved_chunks, stage_index, num_stages, device
        )
        # Replace stage reference for schedule building path
        stage_for_schedule = local_stages
        models_for_optim = local_models
    else:
        stage_for_schedule = single_stage
        models_for_optim = [single_model]

    # Build schedule
    schedule, schedule_effective = build_schedule(
        schedule_name=args.schedule,
        stage=stage_for_schedule,
        n_microbatches=args.microbatches,
        vocab_size=args.vocab_size,
        interleaved_chunks=args.interleaved_chunks,
    )

    # Optimizer for parameters present on this rank
    params = []
    for m in models_for_optim:
        params.extend([p for p in m.parameters() if p.requires_grad])
    optimizer = torch.optim.Adam(params, lr=args.lr) if params else None

    # Dummy data
    batch_tokens = args.batch_size
    seq_len = args.seq_len
    x = torch.randint(0, args.vocab_size, (batch_tokens, seq_len), dtype=torch.long, device=device) if stage_index == 0 else None
    y = torch.randint(0, args.vocab_size, (batch_tokens, seq_len), dtype=torch.long, device=device) if stage_index == num_stages - 1 else None

    dist.barrier()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()

    for _ in range(args.iters):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        if stage_index == 0:
            schedule.step(x)
        elif stage_index == num_stages - 1:
            _losses = []
            schedule.step(target=y, losses=_losses)
        else:
            schedule.step()

        if optimizer is not None:
            optimizer.step()

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    dist.barrier()
    t1 = time.time()

    elapsed = t1 - t0
    elapsed_tensor = torch.tensor([elapsed], dtype=torch.float32, device=device)
    dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
    elapsed_global = float(elapsed_tensor.item())

    tokens_processed = args.batch_size * args.seq_len * args.iters
    tokens_per_s = tokens_processed / elapsed_global if elapsed_global > 0 else 0.0

    # Only rank 0 prints metrics
    if rank == 0:
        result = {
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "num_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "world_size": world_size,
            "schedule": args.schedule,
            "schedule_effective": schedule_effective,
            "layers": args.layers,
            "heads": args.heads,
            "dim": args.dim,
            "vocab_size": args.vocab_size,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "microbatches": args.microbatches,
            "iters": args.iters,
            "interleaved_chunks": args.interleaved_chunks,
            "total_time_s": elapsed_global,
            "tokens_per_s": tokens_per_s,
            "seed": args.seed,
        }
        print(json.dumps(result))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()


