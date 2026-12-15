"""Run the full official SSW60 video experiment in checkpointable phases."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .manifest import SPLITS, audit, read_media, read_species, sha_file
from .ssw_video import archive_proof
from .verify_run import verify_official_split

PHASES = ("prepare", "encode", "baselines", "align", "benchmark", "verify")


def pair_coverage(dataset):
    species = read_species(dataset / "species.csv")
    media = read_media(dataset / "media.csv")
    audit(media, species)
    labels = [s.scientific_name for s in species]
    image_by_split = Counter(r.split for r in media if r.modality == "image")
    paired = Counter((r.split, r.scientific_name) for r in media
                     if r.modality == "image" and r.pair_id)
    records = {}
    for split in SPLITS:
        covered = {name: paired[split, name] for name in labels}
        testable = sum(covered.values())
        records[split] = {"videos": image_by_split[split], "paired": testable,
                          "image_only": image_by_split[split] - testable,
                          "missing_paired_classes": [name for name in labels if not covered[name]],
                          "pairs_per_class": covered}
    return records


def phases_from(start, stop):
    first, last = PHASES.index(start), PHASES.index(stop)
    if first > last:
        raise ValueError("The starting phase must not follow the stopping phase")
    return PHASES[first:last + 1]


def call(module, *args, env):
    cmd = [sys.executable, "-u", "-m", f"birdvision.{module}", *map(str, args)]
    print(f"Running {cmd[3]}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def check_baselines(run, image, audio):
    for kind, feature_file in (("A", image), ("B", audio)):
        info = json.loads((run / kind / "metrics.json").read_text(encoding="utf-8"))
        if (info["experiment"] != kind or sha_file(feature_file) != info["embeddings_sha256"]
                or any(info["metrics"][s]["n"] < 1 for s in SPLITS)):
            raise ValueError(f"Baseline {kind} is missing proof for these encoded video samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory produced by ssw_extract")
    parser.add_argument("dataset", type=Path, help="Directory for derived frames and audio")
    parser.add_argument("run", type=Path, help="Directory for features, checkpoints, and reports")
    parser.add_argument("--research-terms-reviewed", action="store_true", required=True,
                        help="Use only after reviewing the release Terms of Use")
    parser.add_argument("--from-stage", choices=PHASES, default="prepare")
    parser.add_argument("--through-stage", choices=PHASES, default="verify")
    parser.add_argument("--bioclip", type=Path, default=Path(".cache/models/bioclip-2"))
    parser.add_argument("--birdnet-cache", type=Path, default=Path(".cache/birdnet"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--image-batch-size", type=int, default=16,
                        help="Images per BioCLIP forward pass; reduce if GPU memory is limited")
    parser.add_argument("--video-workers", type=int, default=6)
    parser.add_argument("--audio-workers", type=int, default=5)
    parser.add_argument("--capture-groups", type=Path)
    args = parser.parse_args()
    try:
        stages = phases_from(args.from_stage, args.through_stage)
    except ValueError as error:
        parser.error(str(error))
    if min(args.video_workers, args.audio_workers, args.image_batch_size) < 1:
        parser.error("Worker counts and image batch size must be positive")
    raw, dataset, run = (p.resolve() for p in (args.raw, args.dataset, args.run))
    if any(a.is_relative_to(b) or b.is_relative_to(a)
           for a, b in ((raw, dataset), (raw, run), (dataset, run))):
        parser.error("Choose distinct, non-nested raw, dataset, and run directories")
    if archive_proof(raw) is None:
        raise ValueError("The official archive must be verified and extracted before this experiment")
    if "prepare" in stages and any(folder.exists() and any(folder.iterdir())
                                   for folder in (dataset, run)):
        raise ValueError("Use empty output directories for preparation, or resume a later stage")
    env = os.environ.copy()
    env["BIRDNET_APP_DATA"] = str(args.birdnet_cache.resolve())
    env["BIRDNET_OFFLINE"] = "1"
    if "prepare" in stages:
        optional = ("--capture-groups", args.capture_groups) if args.capture_groups else ()
        call("ssw_video", raw, dataset, "--workers", args.video_workers, *optional, env=env)
    original_test_count = verify_official_split(dataset, raw)
    coverage = pair_coverage(dataset)
    run.mkdir(parents=True, exist_ok=True)
    (run / "coverage.json").write_text(
        json.dumps({"original_test_count": original_test_count, "split": coverage}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({s: {k: r[k] for k in ("videos", "paired", "image_only",
                                           "missing_paired_classes")}
                      for s, r in coverage.items()}, indent=2), flush=True)
    if stages != ("prepare",):
        if any(sum(n > 0 for n in coverage[s]["pairs_per_class"].values()) < 2
               for s in ("train", "val")):
            raise ValueError("Need paired examples of two species in train/val; inspect coverage.json")
        if not coverage["test"]["paired"]:
            raise ValueError("No paired test videos; inspect coverage.json before benchmarking")
    image, audio = run / "image.npz", run / "audio.npz"
    alignment, benchmark = run / "alignment", run / "benchmark"
    if "encode" in stages:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(call, "encode", dataset, "image", image, "--bioclip", args.bioclip,
                            "--device", args.device, "--chunk", args.image_batch_size, env=env),
                pool.submit(call, "encode", dataset, "audio", audio, "--audio-backend", "pt",
                            "--workers", args.audio_workers, "--audio-batch-size", 4,
                            "--chunk", 5400, env=env),
            ]
            for job in jobs:
                job.result()
    if "baselines" in stages:
        for phase, feature, mode in (("A", image, "image"), ("B", audio, "audio")):
            call("baseline", dataset, mode, feature, run / phase, env=env)
    if any(p in stages for p in ("align", "benchmark", "verify")):
        check_baselines(run, image, audio)
    if "align" in stages:
        call("align", dataset, image, audio, alignment, "--track", "instance", env=env)
    if "benchmark" in stages:
        call("benchmark", dataset, image, audio, alignment / "projection.pt", benchmark,
             "--track", "instance", env=env)
    if "verify" in stages:
        call("verify_run", dataset, image, audio, alignment, benchmark, "--track", "instance",
             "--official-raw", raw, "--check-media", "--output", run / "replay.json", env=env)


if __name__ == "__main__":
    main()
