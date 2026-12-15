"""Replay a saved benchmark without retraining and verify its split, metrics and provenance."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from .align import Projection, retrieval, score_retrieval, tensors
from .baseline import metrics
from .benchmark import eval_quality, group_clusters, paired_gain, score_all_test_videos
from .encode import (
    BIOCLIP_REPO,
    BIOCLIP_REVISION,
    BIOCLIP_SHA,
    BIRDNET_MODEL_RELEASE,
    BIRDNET_SHA,
    AudioEncoder,
    ImageEncoder,
)
from .fusion import ARCHITECTURES, MODES, calibration, fit_temperature, scores_for_modes
from .manifest import SPLITS, audit, read_csv, read_media, sha_file
from .pairs import load_pairs
from .predict import load_fusion
from .ssw_video import archive_proof


def same(actual, recorded, context):
    if isinstance(actual, dict) and isinstance(recorded, dict):
        if actual.keys() != recorded.keys():
            raise ValueError(f"{context}: different fields")
        for key in actual:
            same(actual[key], recorded[key], f"{context}.{key}")
    elif isinstance(actual, list) and isinstance(recorded, list):
        if len(actual) != len(recorded):
            raise ValueError(f"{context}: different lengths")
        for i, (x, y) in enumerate(zip(actual, recorded, strict=True)):
            same(x, y, f"{context}[{i}]")
    elif isinstance(actual, float) and isinstance(recorded, float):
        if not math.isclose(actual, recorded, rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"{context}: {actual} does not match {recorded}")
    elif type(actual) is not type(recorded) or actual != recorded:
        raise ValueError(f"{context}: replay differs from record")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_official_split(dataset, raw):
    proof = archive_proof(raw)
    if proof is None:
        raise ValueError("Official video verification requires the verified archive inventory")
    published = {r["asset_id"]: r["split"] for r in read_csv(raw / "video_ml.csv")}
    images = [r for r in read_media(dataset / "media.csv") if r.modality == "image"]
    provenance = read_json(dataset / "dataset.json")
    actual = {r.asset_id: "test" if r.split == "test" else "train" for r in images}
    if (len(published) != 5400 or len(images) != 5400 or actual != published
            or provenance.get("official_test") is not True
            or provenance["source_verification"]["inventory_sha256"]
            != sha_file(raw / "archive.json")):
        raise ValueError("Video benchmark does not cover the original official split")
    return sum(split == "test" for split in published.values())


def verify_encoder_identity(pair):
    image, audio = pair.encoders["image"], pair.encoders["audio"]
    expected_image = {"model": BIOCLIP_REPO, "revision": BIOCLIP_REVISION, "sha256": BIOCLIP_SHA}
    expected_audio = {"model": "BirdNET 3.0", "release": BIRDNET_MODEL_RELEASE,
                      "sha256": BIRDNET_SHA.get(audio["backend"])}
    if (expected_audio["sha256"] is None or pair.image.shape[1] != ImageEncoder.dim
            or pair.audio.shape[1] != AudioEncoder.dim):
        raise ValueError("Unexpected encoder family, backend or embedding dimensions")
    same({k: image[k] for k in expected_image}, expected_image, "pinned image encoder")
    same({k: audio[k] for k in expected_audio}, expected_audio, "pinned audio encoder")


def replay(dataset, image, audio, alignment_dir, benchmark_dir, track, raw=None, check_media=False):
    torch.set_num_threads(4)
    official_test_n = verify_official_split(dataset, raw) if raw is not None else None
    if (track == "instance") != (official_test_n is not None):
        raise ValueError("Pass the verified official raw directory only for instance verification")
    report = read_json(benchmark_dir / "metrics.json")
    aligned = read_json(alignment_dir / "metrics.json")
    pair = load_pairs(dataset, image, audio, track, report["pair_seed"])
    verify_encoder_identity(pair)
    ix = {s: np.flatnonzero(pair.split == s) for s in SPLITS}
    common = {"encoders": pair.encoders, "track": track, "pair_seed": report["pair_seed"]}
    for artifact, item in (("alignment", aligned), ("benchmark", report)):
        same(common, {k: item[k] for k in common}, artifact)
    files = {"image_sha256": sha_file(image), "audio_sha256": sha_file(audio),
             "alignment_sha256": sha_file(alignment_dir / "projection.pt")}
    same(files, report["files"], "features and projection checksums")
    same({s: len(ids) for s, ids in ix.items()}, report["pair_counts"], "split coverage")
    if check_media:
        audit(read_media(dataset / "media.csv"), pair.species, dataset)
    names = [s.scientific_name for s in pair.species]
    x, a, y = tensors(pair)
    test, val = ix["test"], ix["val"]
    clusters = group_clusters([pair.groups[i] for i in test])
    genuine = track == "instance"

    best = max(aligned["trials"], key=lambda trial: score_retrieval(trial["val_retrieval"]))
    same(best, aligned["best"], "alignment selected on validation")
    same(len(test), aligned["test_n"], "alignment test coverage")
    weights = torch.load(alignment_dir / "projection.pt", map_location="cpu", weights_only=True)
    same(common, {k: weights[k] for k in common}, "alignment checkpoint provenance")
    same(best["dim"], weights["dim"], "alignment dimension")
    torch.manual_seed(common["pair_seed"])
    projection = Projection(x.shape[1], a.shape[1], weights["dim"]).eval()
    with torch.inference_mode():
        zi, za = projection(x[test], a[test])
        same(retrieval(zi, za, y[test], genuine), aligned["test_retrieval_untrained"],
             "untrained projection")
        projection.load_state_dict(weights["weights"])
        for split, ids, expected in (("val", val, best["val_retrieval"]),
                                     ("test", test, aligned["test_retrieval_aligned"])):
            zi, za = projection(x[ids], a[ids])
            same(retrieval(zi, za, y[ids], genuine), expected, f"trained projection/{split}")

    predictions = {}
    models = report["reports"]
    architectures = {f"{g}_{m}" for g in ("C", "D") for m in ARCHITECTURES}
    required = {"A", "B"} | architectures
    if not (required <= models.keys() <= (required | {"D_no_modality_dropout"})):
        raise ValueError("Benchmark lacks a complete matched A/B/C/D comparison")
    for probe, features in (("A", pair.image), ("B", pair.audio)):
        with np.load(benchmark_dir / f"probe_{probe}.npz", allow_pickle=False) as stored:
            same(stored["names"].tolist(), names, f"{probe} classes")
            logits = features @ stored["weights"].T + stored["bias"]
        trial = max(models[probe]["val_trials"], key=lambda t: (t["val_macro_f1"], -t["C"]))
        same(trial["C"], models[probe]["C"], f"{probe} selected on validation")
        scored_val = metrics(pair.y[val], logits[val], pair.species)
        for metric in ("top1", "macro_f1"):
            same(scored_val[metric], trial[f"val_{metric}"], f"{probe} chosen trial/{metric}")
        for split, ids in ix.items():
            same(metrics(pair.y[ids], logits[ids], pair.species),
                 models[probe]["metrics"][split], f"{probe}/{split}")
        predictions[probe] = softmax(logits[test], axis=1)
        same(eval_quality(pair.y[test], predictions[probe], pair.quality[test], pair.species),
             models[probe]["test_audio_quality"], f"{probe}/by audio quality")

    for key, recorded in models.items():
        if key in ("A", "B"):
            continue
        model, stored = load_fusion(benchmark_dir / f"{key}.pt")
        same(common, {k: stored[k] for k in common}, f"{key} provenance")
        same(files, stored["files"], f"{key} feature inputs")
        same(names, stored["names"], f"{key} classes")
        cfg = stored["model"]
        same(recorded["model"], cfg, f"{key} architecture parameters")
        same(cfg["training_seed"], report["seed"], f"{key} training seed")
        same(cfg["contrastive_init"], key.startswith("D_"), f"{key} initialization condition")
        if key in architectures:
            same(cfg["architecture"], key[2:], f"{key} architecture condition")
            same(cfg["modality_dropout"], models["C_concat"]["model"]["modality_dropout"],
                 f"{key} matched modality dropout")
        else:
            same(cfg["modality_dropout"], 0.0, f"{key} dropout ablation")
            same(cfg["architecture"], models[report["selected_on_validation"]["D"]]["model"][
                "architecture"
            ], f"{key} matched selected architecture")
        scores = {s: scores_for_modes(model, x[ids], a[ids]) for s, ids in ix.items()}
        val_metrics = {m: metrics(pair.y[val], scores["val"][m], pair.species) for m in MODES}
        score = (2 * val_metrics["both"]["macro_f1"] + val_metrics["image_only"]["macro_f1"]
                 + val_metrics["audio_only"]["macro_f1"]) / 4
        same(score, recorded["selection"]["score"], f"{key} validation selection score")
        same(val_metrics, recorded["selection"]["metrics"], f"{key} validation selection metrics")
        temperatures = {m: fit_temperature(scores["val"][m], pair.y[val]) for m in MODES}
        same(temperatures, stored["temperature"], f"{key} validation-only calibration")
        same(temperatures, recorded["temperature"], f"{key} report temperature")
        for split, ids in ix.items():
            for mode, logits in scores[split].items():
                info = metrics(pair.y[ids], logits, pair.species)
                info["calibration_raw"] = calibration(logits, pair.y[ids])
                info["calibration_scaled"] = calibration(logits / temperatures[mode], pair.y[ids])
                same(info, recorded["metrics"][split][mode], f"{key}/{split}/{mode}")
        with torch.inference_mode():
            zi, za = model.projection(x[test], a[test])
            same(retrieval(zi, za, y[test], genuine), recorded["test_retrieval"], f"{key}/retrieval")
        same(eval_quality(pair.y[test], scores["test"]["both"], pair.quality[test], pair.species),
             recorded["test_audio_quality_both"], f"{key}/by audio quality")
        predictions.update({f"{key}_{m}": scores["test"][m] for m in MODES})

    selected = {
        g: max((f"{g}_{m}" for m in ARCHITECTURES), key=lambda k: models[k]["selection"]["score"])
        for g in ("C", "D")
    }
    same(selected, report["selected_on_validation"], "fusion compared without ranking on test")
    with np.load(benchmark_dir / "test_predictions.npz", allow_pickle=False) as stored:
        same(set(stored.files), {"truth", "pairs", "clusters"} | predictions.keys(),
             "prediction artifact fields")
        np.testing.assert_array_equal(stored["truth"], pair.y[test])
        np.testing.assert_array_equal(stored["pairs"], [pair.ids[i] for i in test])
        np.testing.assert_array_equal(stored["clusters"], clusters)
        for key, prediction in predictions.items():
            np.testing.assert_allclose(stored[key], prediction, rtol=1e-5, atol=1e-7, err_msg=key)
    comparisons = {}
    for chosen in selected.values():
        for ref in ("A", "B"):
            comparisons[f"{chosen}/both_vs_{ref}"] = paired_gain(
                pair.y[test], predictions[f"{chosen}_both"], predictions[ref], clusters,
                report["seed"],
            )
    for m in ARCHITECTURES:
        comparisons[f"D_vs_C/{m}/both"] = paired_gain(
            pair.y[test], predictions[f"D_{m}_both"], predictions[f"C_{m}_both"], clusters,
            report["seed"],
        )
    same(comparisons, report["comparisons"], "test-pair bootstrap comparisons")
    if genuine:
        whole = score_all_test_videos(dataset, image, audio, benchmark_dir, selected)
        same(whole, report["all_video_test"], "official test including image-only fallback")
        same(whole["n_with_audio"] + whole["n_image_fallback"], official_test_n,
             "original official test denominator")
    return {"status": "replayed", "track": track, "classes": len(names),
            "matched_test_pairs": len(test), "official_test_videos": official_test_n,
            "fusion_checkpoints": len(architectures | ({"D_no_modality_dropout"} & models.keys())),
            "selected_on_validation": selected, "derived_media_hashes_checked": check_media,
            "metrics_sha256": sha_file(benchmark_dir / "metrics.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--track", choices=("species", "instance"), required=True)
    parser.add_argument("--official-raw", type=Path)
    parser.add_argument("--check-media", action="store_true",
                        help="Recheck the SHA-256 of every derived media asset")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay(args.dataset, args.image, args.audio, args.alignment, args.benchmark,
                    args.track, args.official_raw, args.check_media)
    message = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(message + "\n", encoding="utf-8")
    print(message)


if __name__ == "__main__":
    main()
