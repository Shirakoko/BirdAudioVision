"""Stage 2: train frozen-backbone projections with symmetric multi-positive InfoNCE."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .pairs import Pairs, load_pairs


class Projection(nn.Module):
    def __init__(self, img_dim: int, snd_dim: int, shared_dim: int):
        super().__init__()
        self.image = self.head(img_dim, shared_dim)
        self.audio = self.head(snd_dim, shared_dim)

    @staticmethod
    def head(input_dim, output_dim):
        return nn.Sequential(nn.Linear(input_dim, 2 * output_dim), nn.LayerNorm(2 * output_dim),
                             nn.GELU(), nn.Linear(2 * output_dim, output_dim))

    def forward(self, image, audio):
        return F.normalize(self.image(image), dim=-1), F.normalize(self.audio(audio), dim=-1)


def infonce(image, audio, y, temperature):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    similarity = (image @ audio.T) / temperature
    positive = y[:, None] == y[None, :]  # Other examples of the same species are not negatives.
    masked = similarity.masked_fill(~positive, float("-inf"))
    return (similarity.logsumexp(1) - masked.logsumexp(1)).mean() * 0.5 + (
        similarity.logsumexp(0) - masked.logsumexp(0)).mean() * 0.5


def retrieval(image, audio, labels, genuine=False, ks=(1, 5, 10), block_size=256):
    if not len(labels):
        raise ValueError("Retrieval requires nonempty query and gallery")
    result = {}
    for direction, q, g in (("image_to_audio", image, audio), ("audio_to_image", audio, image)):
        semantic_hits = {k: 0 for k in ks}
        instance_hits = {k: 0 for k in ks} if genuine else None
        for start in range(0, len(q), block_size):
            sim = q[start:start + block_size] @ g.T
            top = torch.argsort(sim, dim=1, descending=True, stable=True)[:, :max(ks)]
            row_ids = torch.arange(start, start + len(top), device=q.device)[:, None]
            for k in ks:
                best = top[:, :k]
                semantic_hits[k] += int((labels[best] == labels[row_ids]).any(1).sum())
                if genuine:
                    instance_hits[k] += int((best == row_ids).any(1).sum())
        result[direction] = {"species": {f"R@{k}": v / len(labels)
                                         for k, v in semantic_hits.items()}}
        if genuine:
            result[direction]["instance"] = {f"R@{k}": v / len(labels)
                                              for k, v in instance_hits.items()}
    return result


def score_retrieval(report):
    return tuple(sum(r["species"][f"R@{k}"] for r in report.values()) / len(report)
                 for k in (1, 5, 10))


def tensors(paired: Pairs):
    return (torch.as_tensor(paired.image, dtype=torch.float32),
            torch.as_tensor(paired.audio, dtype=torch.float32),
            torch.as_tensor(paired.y, dtype=torch.long))


def fit_alignment(paired, dimensions, temperatures, seed=42, epochs=35, batch_size=128):
    if (min(dimensions) < 2 or min(temperatures) <= 0 or epochs < 1 or batch_size < 2):
        raise ValueError("Invalid alignment search grid")
    torch.set_num_threads(4)
    image, audio, y = tensors(paired)
    train = np.flatnonzero(paired.split == "train")
    val = np.flatnonzero(paired.split == "val")
    test = np.flatnonzero(paired.split == "test")
    config, state, trials = fit_projection(image, audio, y, train, val, dimensions, temperatures,
                                           seed, epochs, batch_size, paired.kind == "instance")
    return config, state, trials, (image, audio, y, test)


def fit_projection(image, audio, y, train, val, dimensions, temperatures, seed, epochs,
                   batch_size, genuine):
    """Train on explicit paired indices so held-out folds never enter alignment."""
    trials = []
    best_key = (-1.0, -1.0, -1.0)
    best_config, best_state = None, None
    for dim, temperature in product(dimensions, temperatures):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Projection(image.shape[1], audio.shape[1], dim)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        trial_best = (-1.0, -1.0, -1.0)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(train)
            losses = []
            model.train()
            for start in range(0, len(order), batch_size):
                ids = order[start:start + batch_size]
                if len(y[ids].unique()) < 2:
                    continue
                i, a = model(image[ids], audio[ids])
                loss = infonce(i, a, y[ids], temperature)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            if not losses:
                raise ValueError("No alignment batch has both positives and negatives")
            model.eval()
            with torch.no_grad():
                i, a = model(image[val], audio[val])
                validation = retrieval(i, a, y[val], genuine)
            key = score_retrieval(validation)
            if key > trial_best:
                trial_best = key
                best_trial = {"dim": dim, "temperature": temperature, "epoch": epoch,
                              "loss": float(np.mean(losses)), "val_retrieval": validation}
            if key > best_key:
                best_key, best_config = key, best_trial
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        trials.append(best_trial)
        print(f"Alignment dim={dim} T={temperature}: val mean species R@1={trial_best[0]:.3f}",
              flush=True)
    return best_config, best_state, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--track", choices=("species", "instance"), required=True)
    parser.add_argument("--dimensions", nargs="+", type=int, default=(64, 128))
    parser.add_argument("--temperatures", nargs="+", type=float, default=(0.07, 0.15))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paired = load_pairs(args.dataset, args.image, args.audio, args.track, args.seed)
    config, weights, trials, (image, audio, y, test) = fit_alignment(
        paired, args.dimensions, args.temperatures, args.seed, args.epochs, args.batch_size)
    torch.manual_seed(args.seed)
    model = Projection(image.shape[1], audio.shape[1], config["dim"]).eval()
    with torch.no_grad():
        zi, za = model(image[test], audio[test])
        before = retrieval(zi, za, y[test], paired.kind == "instance")
        model.load_state_dict(weights)
        zi, za = model(image[test], audio[test])
        after = retrieval(zi, za, y[test], paired.kind == "instance")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {"encoders": paired.encoders, "track": paired.kind, "pair_seed": args.seed}
    result = {"best": config, "trials": trials, "test_n": len(test),
              "test_retrieval_untrained": before, "test_retrieval_aligned": after, **provenance}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save({"weights": weights, "dim": config["dim"], **provenance},
               args.output / "projection.pt")
    print(f"Test species mean R@1: {score_retrieval(before)[0]:.2%} -> "
          f"{score_retrieval(after)[0]:.2%}", flush=True)


if __name__ == "__main__":
    main()
