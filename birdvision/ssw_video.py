"""Build the distinct, naturally paired SSW60 video evaluation track."""

import argparse
import io
import json
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .manifest import Media, Species, audit, rank, read_csv, sha_file, write_csv
from .ssw_download import MD5


def archive_proof(raw):
    proof_path = raw / "archive.json"
    if not proof_path.is_file():
        return None
    report = json.loads(proof_path.read_text(encoding="utf-8"))
    actual = {key: sha_file(raw / key) for key in ("taxa.csv", "video_ml.csv")}
    if (report["official_archive_md5"] != MD5 or report["videos"] != 5400
            or report["taxa"] != 60 or report["annotation_sha256"] != actual
            or len(report.get("video_sha256", {})) != 5400):
        raise ValueError("Video input annotations do not match the extracted official release")
    return report


def split_assets(rows, group_map, seed, val_fraction):
    owners = {}
    train = defaultdict(set)
    labels_by_group = defaultdict(set)
    for r in rows:
        asset, label, split = r["asset_id"], int(r["label"]), r["split"]
        if not re.fullmatch(r"[0-9]+", asset) or split not in ("train", "test"):
            raise ValueError(f"Invalid SSW60 video annotation: {r}")
        group = group_map[asset]
        if owners.setdefault(group, split) != split:
            raise ValueError(f"Official train/test conflict in source group: {group}")
        if split == "train":
            train[label].add(group)
            labels_by_group[group].add(label)
    desired = {}
    for label, groups in train.items():
        desired[label] = max(1, round(val_fraction * len(groups)))
        if desired[label] >= len(groups):
            raise ValueError(f"Need multiple train source groups for label {label}")
    val_groups = set()
    assigned = Counter()
    # Rank globally so multi-species photographers are not independently sampled
    # for every label and accidentally moved almost entirely into validation.
    for group in sorted(labels_by_group, key=lambda g: rank(seed, g)):
        labels = labels_by_group[group]
        if (any(assigned[label] < desired[label] for label in labels)
                and all(assigned[label] < len(train[label]) - 1 for label in labels)):
            val_groups.add(group)
            assigned.update(labels)
    for label, groups in train.items():
        if not (groups - val_groups and groups & val_groups):
            raise ValueError(f"Group split starves label {label}; adjust seed/val fraction")
    return {
        r["asset_id"]: ("val" if group_map[r["asset_id"]] in val_groups else r["split"])
        for r in rows
    }


def merge_duplicate_capture_groups(rows, groups):
    """Connect captures that share exact decoded video-frame or audio bytes."""
    parent = {group: group for group in groups.values()}

    def root(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    first_by_content = {}
    merges = Counter()
    for row in rows:
        first = first_by_content.setdefault((row.modality, row.sha256), row)
        if first.scientific_name != row.scientific_name:
            raise ValueError(f"Exact duplicate crosses official labels: {row.sample_id}")
        a, b = root(groups[first.asset_id]), root(groups[row.asset_id])
        if a != b:
            keep, join = sorted((a, b))
            parent[join] = keep
            merges[row.modality] += 1
    return {asset: root(group) for asset, group in groups.items()}, dict(merges)


def cap_assets(videos, splits, seed, limit):
    used = Counter()
    chosen = []
    for row in sorted(videos, key=lambda r: rank(seed, r["asset_id"])):
        key = (row["label"], splits[row["asset_id"]])
        if used[key] < limit:
            chosen.append(row)
            used[key] += 1
    return chosen


def ffmpeg_run(executable, args):
    process = subprocess.run(
        [executable, "-nostdin", "-hide_banner", "-v", "error", *args],
        capture_output=True, check=False,
    )
    return process.returncode, process.stdout, process.stderr.decode("utf-8", errors="replace")


def convert_row(executable, raw, output, row, split, group, scientific_name, source_sha256=None):
    import numpy as np
    import soundfile as sf

    asset = row["asset_id"]
    source_video = raw / "video_ml" / f"{asset}.mp4"
    if not source_video.is_file():
        raise FileNotFoundError(source_video)
    if source_sha256 is not None and sha_file(source_video) != source_sha256:
        raise ValueError(f"Media bytes changed after official extraction: {asset}")
    duration = float(row["duration_seconds"])
    target = min(max(float(row["target_second"]), 0.0), max(0.0, duration - 0.1))
    pic_code, jpg, pic_error = ffmpeg_run(executable, [
        "-ss", str(target), "-threads", "1", "-i", str(source_video),
        "-map", "0:v:0", "-frames:v", "1", "-c:v", "mjpeg", "-threads", "1",
        "-q:v", "2", "-f", "image2pipe", "-",
    ])
    if pic_code or not jpg.startswith(b"\xff\xd8"):
        raise ValueError(f"Cannot decode SSW60 frame {asset}: {pic_error}")
    snd_code, wav, snd_error = ffmpeg_run(executable, [
        "-threads", "1", "-i", str(source_video), "-map", "0:a:0",
        "-ac", "1", "-ar", "32000", "-c:a", "pcm_s16le", "-f", "wav", "-",
    ])
    quality = {"1": "reliable", "0": "unreliable"}.get(row["reliable_audio"])
    if quality is None:
        raise ValueError(f"Invalid reliable_audio for asset {asset}")
    if snd_code:
        if "matches no streams" not in snd_error:
            raise ValueError(f"Cannot decode SSW60 audio {asset}: {snd_error}")
        waveform = None
    else:
        waveform, sr = sf.read(io.BytesIO(wav), dtype="float32")
        if sr != 32000 or waveform.ndim != 1:
            raise ValueError(f"Invalid decoded audio format: {asset}")
        if not waveform.size or not np.any(waveform):  # Digital silence carries no audio.
            waveform = None
    capture = f"ssw60:video:{asset}"
    pair_id = capture if waveform is not None else ""
    quality = quality if pair_id else "missing"
    rows = []
    for modality, suffix, data in (("image", ".jpg", jpg), ("audio", ".wav", waveform)):
        if data is None:
            continue
        relative = Path("media", modality, asset + suffix)
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if modality == "image":
            path.write_bytes(data)
        else:
            # Rewrite the streaming WAV with a finite RIFF length for all readers.
            sf.write(path, data, 32000, subtype="PCM_16")
        rows.append(Media(
            f"{capture}:{modality}", modality, "ssw60/video_ml", asset, group, split,
            scientific_name, relative.as_posix(), sha_file(path), pair_id, quality,
        ))
    return rows


def main():
    import imageio_ffmpeg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Verified official extracted ssw60 directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture-groups", type=Path,
                        help="CSV asset_id,group_id mapping; stronger than asset-only val grouping")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--max-per-class-split", type=int, help="Deterministic smoke cap")
    args = parser.parse_args()
    if (args.workers < 1 or not 0 < args.val_fraction < 1
            or args.max_per_class_split is not None and args.max_per_class_split < 1):
        parser.error("Invalid workers, validation fraction or per-class cap")
    proof = archive_proof(args.raw)
    taxa = read_csv(args.raw / "taxa.csv")
    videos = read_csv(args.raw / "video_ml.csv")
    taxa.sort(key=lambda r: int(r["label"]))
    species = [Species(i, r["scientific_name"], r["species_code"]) for i, r in enumerate(taxa)]
    names = {int(r["label"]): r["scientific_name"] for r in taxa}
    if len(names) != len(taxa) or len({r["asset_id"] for r in videos}) != len(videos):
        raise ValueError("Duplicate taxonomy label or video asset")
    source_hashes = proof["video_sha256"] if proof else {}
    if proof and set(source_hashes) != {r["asset_id"] for r in videos}:
        raise ValueError("Video inventory does not match the verified source annotations")
    groups = {r["asset_id"]: "macaulay:video:" + r["asset_id"] for r in videos}
    if args.capture_groups:
        group_rows = read_csv(args.capture_groups)
        groups = {r["asset_id"]: r["group_id"] for r in group_rows}
        if (len(groups) != len(group_rows) or any(not group for group in groups.values())
                or set(groups) != {r["asset_id"] for r in videos}):
            raise ValueError("Capture groups must map every official video exactly once")
    splits = split_assets(videos, groups, args.seed, args.val_fraction)
    source_rows = videos
    if args.max_per_class_split:
        videos = cap_assets(videos, splits, args.seed, args.max_per_class_split)
    executable = imageio_ffmpeg.get_ffmpeg_exe()

    def convert(r):
        return convert_row(executable, args.raw, args.output, r, splits[r["asset_id"]],
                           groups[r["asset_id"]], names[int(r["label"])],
                           source_sha256=source_hashes.get(r["asset_id"]))

    media = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, rows in enumerate(pool.map(convert, videos), 1):
            media.extend(rows)
            if i % 100 == 0:
                print(f"Videos processed: {i}/{len(videos)}", flush=True)
    grouped, exact_merges = merge_duplicate_capture_groups(media, groups)
    if exact_merges:
        # Redraw validation only. A group that spans the publisher's train/test
        # boundary still fails in split_assets rather than changing either side.
        splits = split_assets(source_rows, grouped, args.seed, args.val_fraction)
        if args.max_per_class_split:
            videos = cap_assets(videos, splits, args.seed, args.max_per_class_split)
            chosen = {r["asset_id"] for r in videos}
            media = [r for r in media if r.asset_id in chosen]
        media = [replace(r, group_id=grouped[r.asset_id], split=splits[r.asset_id]) for r in media]
        print(f"Exact-content capture group merges: {exact_merges}", flush=True)
    report = audit(media, species, args.output)
    report.update({
        "dataset": "SSW60 video (real same-clip pairs)",
        "official_test": proof is not None and args.max_per_class_split is None,
        "source_verification": ({k: v for k, v in proof.items() if k != "video_sha256"} |
                                {"inventory_sha256": sha_file(args.raw / "archive.json")}
                                if proof else None),
        "seed": args.seed,
        "grouping": ("capture-groups CSV plus exact decoded media" if args.capture_groups else
                     "official videographer-disjoint train/test; asset and exact decoded media "
                     "validation proxy"),
        "exact_content_group_merges": exact_merges,
        "input_annotation_sha256": sha_file(args.raw / "video_ml.csv"),
        "audio_quality": dict(Counter(r.audio_quality for r in media if r.modality == "image")),
    })
    write_csv(args.output / "species.csv", species)
    write_csv(args.output / "media.csv", media)
    (args.output / "dataset.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(videos)} source videos, {report['instance_pairs']} pairs")


if __name__ == "__main__":
    main()
