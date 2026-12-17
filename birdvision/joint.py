"""Matched CE / joint training and cross-fitted routing on the official SSW60 video split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .align import fit_projection
from .fusion import fit_temperature, train_fusion, validation_scores
from .manifest import read_media, sha_file
from .pairs import load_pairs, load_video_samples
from .verify_run import read_json, same, verify_encoder_identity, verify_official_split

SEEDS = (42, 43, 44)
LOSSES = {"ce": 0., "joint": 0.1}
CONFIG = {"dim": 128, "temperature": 0.15, "alignment_epochs": 35, "epochs": 40,
          "batch_size": 128, "dropout": 0.3, "losses": LOSSES, "folds": 5}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def fold_splits(train, labels, groups, seed):
    """Global row indices; outer validation and test are never part of cross-fitting."""
    def partition(ids, state):
        cv = StratifiedGroupKFold(n_splits=CONFIG["folds"], shuffle=True, random_state=state)
        for a, b in cv.split(ids, labels[ids], groups[ids]):
            yield ids[a], ids[b]

    for fold, (dev, held) in enumerate(partition(train, seed)):
        fit, val = next(partition(dev, seed + fold + 1))
        yield fit, val, held


class VideoData:
    def __init__(self, dataset, raw, run):
        count = verify_official_split(dataset, raw)
        image, audio = run / "image.npz", run / "audio.npz"
        pairs = load_pairs(dataset, image, audio, "instance", 42)
        verify_encoder_identity(pairs)
        video = load_video_samples(dataset, image, audio)
        rows = [r for r in read_media(dataset / "media.csv") if r.modality == "image"]
        self.groups = np.array([r.group_id for r in rows])
        self.quality = np.array([r.audio_quality for r in rows])
        self.species = pairs.species
        self.encoders = pairs.encoders
        self.files = {"image_sha256": sha_file(image), "audio_sha256": sha_file(audio)}
        self.image, self.audio = torch.from_numpy(video.image), torch.from_numpy(video.audio)
        self.y = video.y
        self.labels = torch.from_numpy(video.y)
        self.observed = torch.from_numpy(video.available)
        self.sound = video.available[:, 1]
        self.train, self.val, self.test = (np.flatnonzero(video.split == s)
                                          for s in ("train", "val", "test"))
        if len(self.test) != count:
            raise ValueError("Incomplete official test split")
        self.probe = run / "benchmark" / "probe_A.npz"

    def paired(self, ids):
        return ids[self.sound[ids]]

    def splits(self, seed):
        yield "full", self.train, self.val, np.array([], dtype=int)
        for i, split in enumerate(fold_splits(self.train, self.y, self.groups, seed)):
            yield f"fold{i}", *split


def train_split(data, folder, seed, train, val, held):
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"config": CONFIG, "seed": seed, "files": data.files,
            "train": train.tolist(), "val": val.tolist(), "held": held.tolist()}
    manifest = folder / "training.json"
    if manifest.exists():
        record = read_json(manifest)
        same(spec, record["spec"], "resume configuration")
        for name in LOSSES:
            same(sha_file(folder / f"{name}.pt"), record[name]["sha256"], "resume weights")
        return
    cfg = CONFIG
    dim, temp = cfg["dim"], cfg["temperature"]
    x, a, y = data.image, data.audio, data.labels
    best, init, _ = fit_projection(x, a, y, data.paired(train), data.paired(val),
                                   [dim], [temp], seed, cfg["alignment_epochs"], cfg["batch_size"], True)
    record = {"spec": spec, "alignment": best}
    for name, weight in LOSSES.items():
        history = []
        model, selection = train_fusion(
            x, a, y, train, val, data.species, "concat", dim, init, seed, cfg["epochs"],
            cfg["batch_size"], cfg["dropout"], available=data.observed,
            contrastive_weight=weight, contrastive_temperature=temp, history=history)
        vals = validation_scores(model, x[val], a[val], y[val], data.observed[val])
        model_cfg = {"image_dim": x.shape[1], "audio_dim": a.shape[1], "dim": dim,
                     "architecture": "concat", "classes": len(data.species), "training_seed": seed,
                     "contrastive_weight": weight, "contrastive_temperature": temp}
        path = folder / f"{name}.pt"
        torch.save({"weights": model.state_dict(), "model": model_cfg,
                    "temperature": {m: fit_temperature(*s) for m, s in vals.items()},
                    "track": "instance", "files": data.files, "encoders": data.encoders,
                    "names": [s.scientific_name for s in data.species]}, path)
        record[name] = {"sha256": sha_file(path), "epoch": selection["epoch"], "history": history}
        print(f"{folder}/{name} epoch={selection['epoch']} score={selection['score']:.5f}", flush=True)
    write_json(manifest, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/ssw60-video"))
    parser.add_argument("--raw", type=Path, default=Path(".cache/ssw60-official"))
    parser.add_argument("--run", type=Path, default=Path("runs/ssw60-video"))
    parser.add_argument("--output", type=Path, default=Path("runs/ssw60-video-joint"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--stage", choices=("train", "evaluate", "verify", "ablate", "all"), default="all")
    args = parser.parse_args()
    if args.stage == "ablate" and args.seed is not None:
        parser.error("ablate requires all three seeds; omit --seed")
    torch.set_num_threads(4)
    data = VideoData(args.dataset, args.raw, args.run)
    if args.stage == "ablate":
        from .joint_eval import ablate
        return ablate(data, args.output)
    seeds = (args.seed,) if args.seed else SEEDS
    if args.stage in ("train", "all"):
        for seed in seeds:
            for name, *split in data.splits(seed):
                train_split(data, args.output / str(seed) / name, seed, *split)
    if args.stage != "train":
        from .joint_eval import evaluate
        for stage in (("evaluate", "verify") if args.stage == "all" else (args.stage,)):
            evaluate(data, args.output, seeds, verify=stage == "verify")


if __name__ == "__main__":
    main()
