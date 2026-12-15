"""Fetch checksum-pinned frozen models and standalone SSW60 research shards."""

import argparse
import concurrent.futures
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

from .encode import (
    BIOCLIP_CONFIG,
    BIOCLIP_REPO,
    BIOCLIP_REVISION,
    BIOCLIP_SHA,
    BIOCLIP_WEIGHTS,
    BIRDNET_SHA,
)
from .manifest import sha_file
from .ssw_species import FIRST_SHARDS, REPO, REVISION, SHARDS

BIRDNET_REPO = "sammlapp/BirdNET-v3.0"
BIRDNET_REV = "d63563505e715b41aa9e3966b31d9e44d7d99465"
BIRDNET_PT = "BirdNET+_V3.0_Global_12K_FP32.pt"
LABEL_NAME = "BirdNET+_V3.0_Global_12K_Labels.csv"
LABEL_SHA = "88d976477fac81127ac8ac4c215c37749d0a6537944112ea606d321317cb7640"


def hf_url(repo, rev, file, dataset=False):
    prefix = "datasets/" if dataset else ""
    return f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{quote(file)}?download=true"


def fetch(url, dest, checksum):
    if dest.is_file() and (checksum is None or sha_file(dest) == checksum):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + ".part")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is required to fetch pinned artifacts")
    subprocess.run([
        curl, "--fail", "--location", "--silent", "--show-error", "--retry", "3",
        "--connect-timeout", "25", "--output", os.fspath(temporary), url,
    ], check=True)
    if checksum is not None and sha_file(temporary) != checksum:
        raise ValueError(f"Checksum mismatch: {url}")
    temporary.replace(dest)
    print(f"Verified {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("bioclip", "birdnet", "ssw60-first", "ssw60-all"))
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    paths = []
    if args.kind == "bioclip":
        model_path = args.cache / "models" / "bioclip-2"
        # Also verify the preprocessing config, not just the weights.
        cfg_sha = "1bf947e96e943fe50efd5c3e26c37f843a2fa3c358967719a68c8a6d17ce68c8"
        for file, checksum in ((BIOCLIP_WEIGHTS, BIOCLIP_SHA), (BIOCLIP_CONFIG, cfg_sha)):
            paths.append((hf_url(BIOCLIP_REPO, BIOCLIP_REVISION, file),
                          model_path / file, checksum))
    elif args.kind == "birdnet":
        # The mirror's bytes are checked against the official BirdNET 1.7.0
        # downloader's published checksums before placement in its local cache.
        base = args.cache / "birdnet" / "acoustic-models" / "v3.0"
        paths = [
            (hf_url(BIRDNET_REPO, BIRDNET_REV, BIRDNET_PT),
             base / "pt" / f"model-fp32-{BIRDNET_SHA['pt'][:12]}.pt", BIRDNET_SHA["pt"]),
            (hf_url(BIRDNET_REPO, BIRDNET_REV, LABEL_NAME),
             base / f"labels_raw-{LABEL_SHA[:12]}.csv", LABEL_SHA),
        ]
    else:
        shards = FIRST_SHARDS if args.kind == "ssw60-first" else SHARDS
        paths = [(hf_url(REPO, REVISION, path, dataset=True), args.cache / "ssw60" / path,
                  SHARDS[path]) for path in shards]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for task in [pool.submit(fetch, *path) for path in paths]:
            task.result()


if __name__ == "__main__":
    main()
