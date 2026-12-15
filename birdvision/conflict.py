"""Test calibrated fusion when a clear recording belongs to a different bird."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from .align import tensors
from .baseline import metrics
from .fusion import calibration, modality_divergence, scores_for_modes
from .manifest import sha_file
from .pairs import load_pairs
from .predict import load_fusion


def cross_label_permutation(labels, seed):
    classes, counts = np.unique(labels, return_counts=True)
    if not len(counts) or counts.max() * 2 > len(labels):
        raise ValueError("Need a test set that permits a one-to-one cross-class permutation")
    rng = np.random.default_rng(seed)
    ordered = np.concatenate([
        rng.permutation(np.flatnonzero(labels == k)) for k in rng.permutation(classes)
    ])
    permutation = np.empty_like(ordered)
    permutation[ordered] = np.roll(ordered, counts.max())
    if np.any(labels == labels[permutation]):
        raise ValueError("Permutation contained a same-species match")
    return permutation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("image", type=Path, help="Clean image embeddings")
    parser.add_argument("audio", type=Path, help="Clean audio embeddings")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44, 45, 46))
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, stored = load_fusion(args.checkpoint)
    paired = load_pairs(args.dataset, args.image, args.audio, stored["track"], stored["pair_seed"])
    shas = {"image_sha256": sha_file(args.image), "audio_sha256": sha_file(args.audio)}
    if (paired.encoders != stored["encoders"]
            or any(stored["files"].get(key) != value for key, value in shas.items())):
        raise ValueError("The clean features are not the ones used for the benchmark")
    xi, xa, _ = tensors(paired)
    validation = np.flatnonzero(paired.split == "val")
    temperatures = stored["temperature"]
    clean_validation = scores_for_modes(model, xi[validation], xa[validation])
    val_divergence = modality_divergence(clean_validation, temperatures)
    threshold = float(np.quantile(val_divergence, 0.95, method="higher"))
    test = np.flatnonzero(paired.split == "test")
    xi, xa, target = xi[test], xa[test], paired.y[test]
    mode = "both"
    clean = scores_for_modes(model, xi, xa)
    clean_divergence = modality_divergence(clean, temperatures)
    runs = []
    for seed in args.seeds:
        swap = cross_label_permutation(target, seed)
        wrong_pair = scores_for_modes(model, xi, xa[swap])
        logits = wrong_pair[mode]
        scaled = logits / temperatures[mode]
        probs = softmax(scaled, axis=1)
        pred = probs.argmax(1)
        wrong_confident = (pred != target) & (probs.max(1) >= 0.9)
        flagged = modality_divergence(wrong_pair, temperatures) > threshold
        runs.append({"seed": seed, "metrics": metrics(target, logits, paired.species),
                     "calibration_scaled": calibration(scaled, target),
                     "predicted_audio_species": float((pred == target[swap]).mean()),
                     "wrong_at_probability_0_9": float(wrong_confident.mean()),
                     "mismatch_flag_rate": float(flagged.mean()),
                     "high_confidence_errors_flagged": (
                         float(flagged[wrong_confident].mean()) if wrong_confident.any() else None
                     )})
    result = {
        "track": paired.kind,
        "target": "clean image species; distractor recordings are different test species",
        "test_n": len(test), "checkpoint": sha_file(args.checkpoint),
        "clean_both": metrics(target, clean[mode], paired.species),
        "clean_image_only": metrics(target, clean["image_only"], paired.species),
        "input_consistency": {
            "method": "js-nats-v1", "threshold": threshold, "validation_n": len(validation),
            "threshold_rule": "95th percentile of same-species validation pairs, higher order-statistic",
            "validation_flag_rate": float((val_divergence > threshold).mean()),
            "clean_test_flag_rate": float((clean_divergence > threshold).mean()),
            "mean_mismatch_test_flag_rate": float(np.mean([r["mismatch_flag_rate"] for r in runs])),
        },
        "runs": runs, "mean_conflict_top1": float(np.mean([r["metrics"]["top1"] for r in runs])),
        "mean_high_confidence_error": float(np.mean([r["wrong_at_probability_0_9"] for r in runs])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Mismatched audio: mean image-target Top-1={result['mean_conflict_top1']:.2%}; "
          f"high-confidence errors={result['mean_high_confidence_error']:.2%}")


if __name__ == "__main__":
    main()
