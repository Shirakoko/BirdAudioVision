"""Run matched A/B/C/D experiments; reserve test for final scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .align import retrieval, tensors
from .baseline import fit_probe, metrics, read_features
from .fusion import (
    ARCHITECTURES,
    MODES,
    calibration,
    fit_temperature,
    scores_for_modes,
    train_fusion,
)
from .manifest import SPLITS, sha_file
from .pairs import load_pairs
from .predict import load_fusion


def group_clusters(paired_groups):
    parent = list(range(len(paired_groups)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(paired_groups):
        for group in row:
            j = seen.setdefault(group, i)
            parent[root(i)] = root(j)
    _, cluster = np.unique([root(i) for i in range(len(parent))], return_inverse=True)
    return cluster


def paired_gain(y, candidate, reference, clusters, seed, trials=3000):
    delta = (candidate.argmax(1) == y).astype(float) - (reference.argmax(1) == y)
    sums = np.bincount(clusters, weights=delta)
    sizes = np.bincount(clusters)
    if len(sums) < 2:
        return {"delta_top1": float(delta.mean()), "cluster_bootstrap_95": None,
                "clusters": len(sums)}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(trials, len(sums)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"delta_top1": float(delta.mean()),
            "cluster_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "clusters": len(sums)}


def evaluate_baselines(pairs, split, output):
    predictions = {}
    reports = {}
    for name, features in (("A", pairs.image), ("B", pairs.audio)):
        probe, trials = fit_probe(features, pairs.y, split["train"], split["val"], pairs.species)
        scores = {s: probe.predict_proba(features[indices]) for s, indices in split.items()}
        reports[name] = {"C": probe.C, "val_trials": trials, "metrics": {
            s: metrics(pairs.y[split[s]], scores[s], pairs.species) for s in SPLITS
        }}
        predictions[name] = scores["test"]
        weights, bias = probe.coef_, probe.intercept_
        if len(pairs.species) == 2:
            weights, bias = np.vstack([np.zeros_like(weights), weights]), np.r_[0.0, bias]
        np.savez_compressed(
            output / f"probe_{name}.npz", weights=weights, bias=bias,
            names=[s.scientific_name for s in pairs.species],
        )
    return reports, predictions


def eval_quality(y, logits, quality, species):
    return {
        q: metrics(y[quality == q], logits[quality == q], species)
        for q in np.unique(quality) if q not in ("unknown", "missing")
    }


def describe_run(model, paired, config, files, split, val_selection, x, a, y, out_path):
    target = paired.y
    vals = scores_for_modes(model, x[split["val"]], a[split["val"]])
    temperatures = {mode: fit_temperature(vals[mode], target[split["val"]]) for mode in MODES}
    scores = {}
    details = {}
    for name, ids in split.items():
        scores[name] = scores_for_modes(model, x[ids], a[ids])
        details[name] = {
            mode: {**metrics(target[ids], logits, paired.species),
                   "calibration_raw": calibration(logits, target[ids]),
                   "calibration_scaled": calibration(logits / temperatures[mode], target[ids])}
            for mode, logits in scores[name].items()
        }
    test = split["test"]
    with torch.inference_mode():
        zi, za = model.projection(x[test], a[test])
        test_retrieval = retrieval(zi, za, y[test], paired.kind == "instance")
    torch.save({
        "weights": model.state_dict(), "model": config, "temperature": temperatures,
        "names": [s.scientific_name for s in paired.species], "encoders": paired.encoders,
        "track": paired.kind, "files": files, "pair_seed": val_selection["pair_seed"],
    }, out_path)
    result = {
        "model": config, "selection": val_selection, "temperature": temperatures,
        "metrics": details, "test_retrieval": test_retrieval,
        "test_audio_quality_both": eval_quality(target[test], scores["test"]["both"],
                                                paired.quality[test], paired.species),
    }
    return result, scores["test"]


def score_all_test_videos(dataset, image_file, audio_file, output, selected):
    """Use image fallback if the source clip has no non-silent audio."""
    x, images, species, _ = read_features(dataset, image_file, "image")
    a, recordings, _, _ = read_features(dataset, audio_file, "audio")
    audio_index = {r.pair_id: i for i, r in enumerate(recordings)
                   if r.split == "test" and r.pair_id}
    test_ix = [i for i, r in enumerate(images) if r.split == "test"]
    ids = [audio_index.get(images[i].pair_id, -1) for i in test_ix]
    present = np.asarray(ids) >= 0
    target_ids = {s.scientific_name: s.class_id for s in species}
    target = np.array([target_ids[images[i].scientific_name] for i in test_ix])
    qa = np.array([images[i].audio_quality for i in test_ix])
    acoustic = np.zeros((len(ids), a.shape[1]), dtype=np.float32)
    acoustic[present] = a[np.asarray(ids)[present]]
    pic = x[test_ix]
    with np.load(output / "probe_A.npz", allow_pickle=False) as stored:
        reference = pic @ stored["weights"].T + stored["bias"]

    def by_quality(scores):
        return {q: metrics(target[qa == q], scores[qa == q], species) for q in np.unique(qa)}

    results = {"A": {"metrics": metrics(target, reference, species),
                     "by_audio_quality": by_quality(reference)}}
    available = torch.from_numpy(np.column_stack((np.ones(len(ids), dtype=bool), present)))
    for experiment, key in selected.items():
        model, _ = load_fusion(output / f"{key}.pt")
        with torch.inference_mode():
            logits = model(torch.from_numpy(pic), torch.from_numpy(acoustic), available).numpy()
        results[experiment] = {"checkpoint": key, "metrics": metrics(target, logits, species),
                               "by_audio_quality": by_quality(logits)}
    info = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    return {
        "whole_official_test": info.get("official_test", False),
        "n_with_audio": int(present.sum()), "n_image_fallback": int((~present).sum()),
        "reports": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--track", choices=("species", "instance"), required=True)
    parser.add_argument("--pair-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--modality-dropout", type=float, default=0.3)
    parser.add_argument("--no-ablation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    paired = load_pairs(args.dataset, args.image, args.audio, args.track, args.pair_seed)
    files = {"image_sha256": sha_file(args.image), "audio_sha256": sha_file(args.audio),
             "alignment_sha256": sha_file(args.alignment)}
    aligned = torch.load(args.alignment, map_location="cpu", weights_only=True)
    required = {"track": paired.kind, "encoders": paired.encoders, "pair_seed": args.pair_seed}
    if any(aligned.get(key) != value for key, value in required.items()):
        raise ValueError("Projection checkpoint comes from a different track, manifest or pairing")
    args.output.mkdir(parents=True, exist_ok=True)
    split = {s: np.flatnonzero(paired.split == s) for s in SPLITS}
    x, a, y = tensors(paired)
    selected = {}
    reports, preds = evaluate_baselines(paired, split, args.output)
    test = split["test"]
    clusters = group_clusters([paired.groups[i] for i in test])
    for name in ("A", "B"):
        reports[name]["test_audio_quality"] = eval_quality(paired.y[test], preds[name],
                                                           paired.quality[test], paired.species)

    def trial(group, method, probability, key):
        cfg = {"image_dim": x.shape[1], "audio_dim": a.shape[1], "dim": aligned["dim"],
               "classes": len(paired.species), "architecture": method,
               "modality_dropout": probability, "contrastive_init": group == "D",
               "training_seed": args.seed, "epochs_budget": args.epochs,
               "batch_size": args.batch_size}
        model, selection = train_fusion(
            x, a, y, split["train"], split["val"], paired.species, method, aligned["dim"],
            aligned["weights"] if group == "D" else None, args.seed, args.epochs,
            args.batch_size, probability,
        )
        selection["pair_seed"] = args.pair_seed
        reports[key], by_mode = describe_run(model, paired, cfg, files, split, selection,
                                             x, a, y, args.output / f"{key}.pt")
        preds.update({f"{key}_{mode}": scores for mode, scores in by_mode.items()})
        top = reports[key]["metrics"]["test"]["both"]["top1"]
        print(f"{key}: val selection={selection['score']:.4f}; test both Top-1={top:.2%}",
              flush=True)

    for group in ("C", "D"):
        for method in ARCHITECTURES:
            trial(group, method, args.modality_dropout, f"{group}_{method}")
        selected[group] = max((f"{group}_{m}" for m in ARCHITECTURES),
                              key=lambda k: reports[k]["selection"]["score"])
    if not args.no_ablation and args.modality_dropout:
        method = reports[selected["D"]]["model"]["architecture"]
        trial("D", method, 0.0, "D_no_modality_dropout")

    comparisons = {}
    for prefix in ("C", "D"):
        chosen = selected[prefix]
        for ref in ("A", "B"):
            comparisons[f"{chosen}/both_vs_{ref}"] = paired_gain(
                paired.y[test], preds[f"{chosen}_both"], preds[ref], clusters, args.seed)
    for method in ARCHITECTURES:
        comparisons[f"D_vs_C/{method}/both"] = paired_gain(
            paired.y[test], preds[f"D_{method}_both"], preds[f"C_{method}_both"],
            clusters, args.seed)
    result = {
        "track": paired.kind, "pair_seed": args.pair_seed, "seed": args.seed, "files": files,
        "encoders": paired.encoders, "pair_counts": {s: len(split[s]) for s in SPLITS},
        "selected_on_validation": selected,
        "selection_rule": "0.50 both + 0.25 image_only + 0.25 audio_only val Macro-F1",
        "reports": reports, "comparisons": comparisons,
        "bootstrap": "3000 paired draws over connected source groups, percentile interval",
    }
    if paired.kind == "instance":
        result["all_video_test"] = score_all_test_videos(
            args.dataset, args.image, args.audio, args.output, selected,
        )
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "test_predictions.npz", truth=paired.y[test],
                        pairs=[paired.ids[i] for i in test], clusters=clusters, **preds)
    print(f"Selected by validation: {selected}", flush=True)


if __name__ == "__main__":
    main()
