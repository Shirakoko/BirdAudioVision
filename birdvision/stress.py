"""Evaluate locked checkpoints with controlled test-only low-resolution images or noisy audio."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .align import tensors
from .baseline import metrics
from .benchmark import group_clusters, paired_gain
from .encode import AudioEncoder, ImageEncoder, checked_features
from .fusion import calibration, scores_for_modes
from .manifest import audit, media_path, rank, read_media, read_species, sha_file
from .pairs import load_pairs
from .predict import compatible_encoder, load_fusion


def impair_image(source, dest, short_side):
    from PIL import Image, ImageOps

    with Image.open(source) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        scales = tuple(max(1, round(length * short_side / min(rgb.size))) for length in rgb.size)
        rgb.resize(scales, Image.Resampling.LANCZOS).resize(
            rgb.size, Image.Resampling.BICUBIC,
        ).save(dest, format="PNG")


def impair_audio(source, dest, snr_db, seed):
    import soundfile as sf

    wave, sr = sf.read(source, dtype="float32", always_2d=True)
    mono = wave.mean(axis=1)
    rms = np.sqrt(np.mean(mono.astype(np.float64) ** 2))
    if not np.isfinite(rms) or rms < 1e-8:
        raise ValueError(f"Cannot define SNR for silent or invalid input: {source}")
    noise = np.random.default_rng(seed).standard_normal(len(mono))
    noise *= rms * 10 ** (-snr_db / 20) / np.sqrt(np.mean(noise ** 2))
    added = mono + noise
    added *= min(1.0, 0.99 / np.abs(added).max())  # Common gain preserves SNR.
    sf.write(dest, added.astype(np.float32), sr, subtype="FLOAT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("image", type=Path, help="clean image embedding artifact")
    parser.add_argument("audio", type=Path, help="clean audio embedding artifact")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modality", choices=("image", "audio"), required=True)
    parser.add_argument("--bioclip", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--short-side", type=int, default=32)
    parser.add_argument("--snr-db", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.short_side < 224 or not -30 <= args.snr_db <= 30 or args.workers < 1:
        parser.error("Invalid stress settings")
    torch.set_num_threads(4)
    model, stored = load_fusion(args.checkpoint)
    paired = load_pairs(args.dataset, args.image, args.audio, stored["track"], stored["pair_seed"])
    arg_shas = {"image_sha256": sha_file(args.image), "audio_sha256": sha_file(args.audio)}
    if (any(stored["files"].get(k) != v for k, v in arg_shas.items())
            or stored["encoders"] != paired.encoders):
        raise ValueError("The clean features are not the ones used for the benchmark")
    rows = read_media(args.dataset / "media.csv")
    audit(rows, read_species(args.dataset / "species.csv"), args.dataset)
    index = {r.sample_id: r for r in rows}
    test = np.flatnonzero(paired.split == "test")
    xi, xa, _ = tensors(paired)
    xi, xa = xi[test], xa[test]
    y = paired.y[test]
    clean = scores_for_modes(model, xi, xa)
    modality_index = 0 if args.modality == "image" else 1
    with TemporaryDirectory(prefix="birdvision-stress-") as scratch:
        paths = []
        for item in test:
            item_id = paired.ids[item][modality_index]
            r = index[item_id]
            source = media_path(args.dataset, r.path)
            if args.modality == "image":
                dest = Path(scratch) / f"{item}.png"
                impair_image(source, dest, args.short_side)
            else:
                dest = Path(scratch) / f"{item}.wav"
                impair_audio(source, dest, args.snr_db, int(rank(args.seed, item_id)[:16], 16))
            paths.append(dest)
        if args.modality == "image":
            encoder = compatible_encoder(ImageEncoder(args.bioclip, args.device),
                                         stored["encoders"]["image"])
            impaired = np.concatenate([checked_features(encoder, paths[i:i + 16])
                                       for i in range(0, len(paths), 16)])
            degraded = scores_for_modes(model, torch.from_numpy(impaired), xa)
            detail = {"image_short_side_before_upsampling": args.short_side}
        else:
            audio_metadata = stored["encoders"]["audio"]
            encoder = compatible_encoder(
                AudioEncoder(args.workers, audio_metadata["backend"], 4,
                             rms_dbfs=audio_metadata.get("rms_dbfs")), audio_metadata,
            )
            impaired = checked_features(encoder, paths)
            degraded = scores_for_modes(model, xi, torch.from_numpy(impaired))
            detail = {"audio_white_noise_snr_db": args.snr_db}
    damaged_only = f"{args.modality}_only"
    fallback = "audio_only" if args.modality == "image" else "image_only"
    choices = {"clean_both": (clean["both"], "both"),
               "corrupt_both": (degraded["both"], "both"),
               "clean_affected_only": (clean[damaged_only], damaged_only),
               "corrupt_affected_only": (degraded[damaged_only], damaged_only),
               "drop_affected": (clean[fallback], fallback)}
    families = group_clusters([paired.groups[i] for i in test])
    result = {"track": paired.kind, "test_n": len(test), "checkpoint": sha_file(args.checkpoint),
              "perturbation": detail, "seed": args.seed, "results": {},
              "comparisons": {tag: paired_gain(y, degraded["both"], clean[reference],
                                              families, args.seed)
                              for tag, reference in (("vs_clean_both", "both"),
                                                     ("vs_dropping_affected", fallback))}}
    for name, (logits, mode) in choices.items():
        result["results"][name] = {**metrics(y, logits, paired.species), "calibration_scaled":
                                  calibration(logits / stored["temperature"][mode], y)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, m in result["results"].items():
        print(f"{name}: n={m['n']} Top-1={m['top1']:.2%} Macro-F1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
