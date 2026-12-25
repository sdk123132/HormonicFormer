"""Train only on the reserved fit stream and monitor only the internal dev stream."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from model import OrderField, evaluate, examples, separate


def configure(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def batches(data, rng, batch):
    # Shuffle fixed small contiguous blocks to bound random disk traffic.
    block = min(128, batch)
    if len(data) % batch or batch % block:
        raise ValueError("fit split length must divide evenly into batches and blocks")
    perm = rng.permutation(len(data) // block).reshape(-1, batch // block)
    stride = np.arange(block)
    for group in perm:
        idx = (group[:, None] * block + stride).ravel()
        yield separate(torch.from_numpy(data[idx]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("cgl", "point", "diffusion"), default="cgl")
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--rate", type=float, default=0.021)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configure(args.seed)
    rng = np.random.default_rng(args.seed)
    start = time.perf_counter()
    fit, dev = examples(args.root / "fit.f32"), examples(args.root / "dev.f32")
    config = {"mode": args.mode, "width": args.width, "cache": not args.no_cache}
    model = OrderField(**config)
    opt = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=0.001)
    metadata = {
        "architecture": config,
        "seed": args.seed,
        "rate": args.rate,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": args.epochs,
        "batch": args.batch,
        "fit": len(fit),
        "dev": len(dev),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata, flush=True)
    total = args.epochs * (len(fit) // args.batch)
    step = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        loss_sum = 0.0
        model.train()
        for x, p in batches(fit, rng, args.batch):
            rate = args.rate * (0.1 + 0.9 * (1 + math.cos(math.pi * step / total)) * 0.5)
            for group in opt.param_groups:
                group["lr"] = rate
            opt.zero_grad(set_to_none=True)
            loss = -model(x, p).log().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            loss_sum += loss.item() * len(x)
        row = {
            "epoch": epoch,
            "online_fit_ppl": math.exp(loss_sum / len(fit)),
            "dev": evaluate(model, dev),
        }
        history.append(row)
        print(row, "seconds", round(time.perf_counter() - start, 1), flush=True)
        (args.output / "internal.json").write_text(json.dumps(history, indent=2) + "\n")
    # No checkpoint selection by validation. Export only small arrays, no pickle.
    np.savez(
        args.output / "weights.npz",
        **{k: v.detach().numpy() for k, v in model.state_dict().items()},
    )


if __name__ == "__main__":
    main()
