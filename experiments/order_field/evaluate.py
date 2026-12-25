"""Frozen scoring. Every target occurs exactly once per view, including the tail."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from model import OrderField, evaluate, examples, separate
from replay import probability, read_weights, weights


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def roster(runs):
    found = {}
    for folder in sorted(runs.iterdir()):
        if not (folder / "config.json").is_file():
            continue
        meta = json.loads((folder / "config.json").read_text())
        cfg, layers = read_weights(folder)
        key = cfg["mode"] if cfg["cache"] else "nocache"
        seed = int(meta["seed"])
        model = OrderField(**cfg)
        model.load_state_dict({k: torch.from_numpy(v).float() for k, v in layers.items()})
        if (key, seed) in found:
            raise ValueError(f"duplicate {key} {seed}")
        if cfg["width"] != 12 or meta["epochs"] != 4 or meta["fit"] != 1048576:
            raise ValueError(f"not frozen: {folder}")
        found[key, seed] = (model.eval(), (cfg, layers))
    expected = {(m, s) for m in ["nocache", "cgl", "point", "diffusion"] for s in [173, 509, 911]}
    if set(found) != expected:
        raise ValueError(f"unexpected or incomplete roster {set(found) ^ expected}")
    return found


@torch.no_grad()
def audit(data, candidates):
    # A separate complex128 implementation with reverse-order stick breaking.
    # Check every candidate, including the no-cache and fixed-diffusion controls.
    subset = data[np.linspace(0, len(data) - 1, 4096, dtype=int)]
    x, p = separate(torch.from_numpy(subset))
    worst_nll = worst_mass = 0.0
    for model, ref in candidates.values():
        npw = weights(x.numpy(), ref)
        score = probability((npw * p.numpy()).sum((1, 2)))
        actual = model(x, p).double().numpy()
        err = np.abs(np.log(actual) - np.log(score)).max()
        mass = model.weights(x).double().sum((1, 2)).numpy()
        if not np.isfinite(err) or err > 1e-4 or not np.allclose(mass, 1.0, atol=5e-7, rtol=0):
            raise RuntimeError(f"weight or probability mismatch {err}")
        worst_nll = max(worst_nll, float(err))
        worst_mass = max(worst_mass, float(np.abs(1.0 - mass).max()))
    return {
        "pairs": len(subset) * len(candidates),
        "max_abs_logp_error": worst_nll,
        "max_abs_weight_error": worst_mass,
    }


@torch.no_grad()
def score(data, candidates):
    first = next(iter(candidates.values()))[0]
    table = evaluate(first, data)
    del table[first.mode]
    totals = {m: {str(s): 0.0 for k, s in candidates if m == k} for m, _ in candidates}
    for lo in range(0, len(data), 2048):
        x, p = separate(torch.from_numpy(data[lo : lo + 2048].copy()))
        for (m, s), (model, _) in candidates.items():
            nll = -model(x, p).double().log().sum().item()
            if not math.isfinite(nll):
                raise ValueError("invalid probability")
            totals[m][str(s)] += nll
    out = {"targets": len(data), "fixed_ppl": table, "models": {}, "audit": audit(data, candidates)}
    for m, group in totals.items():
        # A renamed run directory should not change even the last bit of the mean.
        ppl = {s: math.exp(group[s] / len(data)) for s in sorted(group, key=int)}
        out["models"][m] = {
            "ppl": ppl,
            "total_nll": group,
            "mean_ppl": float(np.mean(list(ppl.values()))),
            "sample_sd": float(np.std(list(ppl.values()), ddof=1)),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dev-only", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    pool = roster(a.runs)
    info = json.loads((a.root / "tokens.json").read_text())
    out = {}
    views = ["dev"] if a.dev_only else ["validation", "validation-block", "test", "test-block"]
    for name in views:
        split = name.split("-")[0]
        if split != "dev" and sha(a.root / (split + ".u16")) != info[split]["u16_sha256"]:
            raise ValueError(f"changed tokens for {name}")
        data = examples(a.root / (name + ".f32"))
        if len(data) + 1 != (a.root / (split + ".u16")).stat().st_size // 2:
            raise ValueError("missing or duplicated prediction targets")
        out[name] = score(data, pool)
        print(
            name,
            len(data),
            {k: round(v["mean_ppl"], 5) for k, v in out[name]["models"].items()},
            out[name]["audit"],
            flush=True,
        )
    with a.output.open("x") as dest:
        json.dump(out, dest, sort_keys=True, indent=2, allow_nan=False)
        dest.write("\n")
