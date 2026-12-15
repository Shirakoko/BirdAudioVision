"""Train/evaluate the frozen single-modality probes (experiments A and B)."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .manifest import SPLITS, audit, read_media, read_species, sha_file


def read_features(dataset: Path, file: Path, modality: str):
    manifest = dataset / "media.csv"
    vocab = dataset / "species.csv"
    rows = read_media(manifest)
    species = read_species(vocab)
    audit(rows, species)
    with np.load(file, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        embeddings = data["embeddings"]
        ids = data["sample_ids"].tolist()
    expected = {"modality": modality, "manifest_sha256": sha_file(manifest),
                "species_sha256": sha_file(vocab)}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Embedding provenance does not match: {file}")
    rows = [r for r in rows if r.modality == modality]
    if (not rows or ids != [r.sample_id for r in rows] or embeddings.ndim != 2
            or embeddings.shape[0] != len(rows) or not np.isfinite(embeddings).all()
            or (np.linalg.norm(embeddings, axis=1) < 1e-8).any()):
        raise ValueError(f"Invalid feature matrix or sample IDs: {file}")
    return normalize(embeddings), rows, species, metadata


def metrics(y: np.ndarray, scores: np.ndarray, species, eligible=None) -> dict:
    if not len(y) or scores.shape != (len(y), len(species)) or not np.isfinite(scores).all():
        raise ValueError("Empty test set or invalid classification scores")
    labels = np.arange(len(species))
    candidates = labels if eligible is None else np.asarray(eligible, dtype=int)
    if (not len(candidates) or not np.array_equal(candidates, np.unique(candidates))
            or candidates[0] < 0 or candidates[-1] >= len(species)):
        raise ValueError("Invalid classification candidate IDs")
    top = candidates[np.argsort(-scores[:, candidates], axis=1, kind="stable")]
    pred = top[:, 0]
    k = min(5, len(candidates))
    confusion = confusion_matrix(y, pred, labels=labels)
    supports = confusion.sum(axis=1)
    present = labels[supports > 0]
    return {
        "n": len(y), "top1": float((pred == y).mean()),
        "top5": float(np.any(top[:, :k] == y[:, None], axis=1).mean()), "top5_k": k,
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "supported_classes": len(present),
        "per_class_recall": {s.scientific_name: {
            "recall": float(confusion[i, i] / supports[i]) if supports[i] else None,
            "support": int(supports[i]),
        } for i, s in enumerate(species)},
    }


def probe_scores(probe, features, classes):
    probabilities = probe.predict_proba(features)
    scores = np.zeros((len(features), classes), dtype=probabilities.dtype)
    scores[:, probe.classes_] = probabilities
    return scores


def probe_parameters(probe, classes):
    weights = np.zeros((classes, probe.coef_.shape[1]), dtype=probe.coef_.dtype)
    bias = np.zeros(classes, dtype=probe.intercept_.dtype)
    ids = probe.classes_[1:] if len(probe.classes_) == 2 else probe.classes_
    weights[ids], bias[ids] = probe.coef_, probe.intercept_
    return weights, bias


def fit_probe(x, y, train, val, species, strengths=(0.1, 1.0, 10.0), class_weight="balanced",
              *, allow_partial=False):
    if min(strengths) <= 0 or len(set(y[train])) < 2 or not len(y[val]):
        raise ValueError("A probe needs two training classes, validation samples, and positive C")
    if not allow_partial and any(set(y[ids]) != set(range(len(species))) for ids in (train, val)):
        raise ValueError("Train/val must cover every class")
    trials = []
    best = None
    best_key = (-1.0, float("-inf"))
    with threadpool_limits(limits=4):
        for c in strengths:
            probe = LogisticRegression(C=c, max_iter=1000, class_weight=class_weight)
            probe.fit(x[train], y[train])
            score = metrics(y[val], probe_scores(probe, x[val], len(species)), species,
                            probe.classes_)
            trials.append({"C": c, "val_top1": score["top1"], "val_macro_f1": score["macro_f1"]})
            key = (score["macro_f1"], -c)
            if key > best_key:
                best_key, best = key, probe
    return best, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("modality", choices=("image", "audio"))
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    x, rows, species, metadata = read_features(args.dataset, args.embeddings, args.modality)
    class_ids = {s.scientific_name: s.class_id for s in species}
    y = np.array([class_ids[r.scientific_name] for r in rows])
    split = np.array([r.split for r in rows])
    train, val = split == "train", split == "val"
    test_classes = set(y[split == "test"])
    # Same-clip audio covers only videos with usable sound; the full video
    # denominator belongs to the separate image/fusion fallback evaluation.
    allows_partial_test = args.modality == "audio" and all(r.pair_id for r in rows)
    if not test_classes:
        raise ValueError("Test split has no eligible inputs")
    if not allows_partial_test and test_classes != set(range(len(species))):
        raise ValueError("Test split does not cover every class")
    probe, trials = fit_probe(x, y, train, val, species, allow_partial=allows_partial_test)
    result = {
        "experiment": "A" if args.modality == "image" else "B", "encoder": metadata,
        "embeddings_sha256": sha_file(args.embeddings), "dim": x.shape[1],
        "probe": {"type": "logistic regression", "normalization": "l2",
                  "class_weight": "balanced", "chosen_c": probe.C, "trials": trials,
                  "missing_train_classes": [s.scientific_name for s in species
                                            if s.class_id not in probe.classes_]},
        "metrics": {s: metrics(y[split == s], probe_scores(probe, x[split == s], len(species)),
                               species, probe.classes_)
                    for s in SPLITS},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    weights, bias = probe_parameters(probe, len(species))
    with (args.output / "probe.npz").open("wb") as stream:
        np.savez_compressed(stream, weights=weights, bias=bias, trained_class_ids=probe.classes_,
                            names=[s.scientific_name for s in species],
                            metadata=json.dumps(metadata, sort_keys=True))
    for s, m in result["metrics"].items():
        print(f"{args.modality} {s} n={m['n']}: "
              f"top-1={m['top1']:.2%} top-5={m['top5']:.2%} macro-F1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
