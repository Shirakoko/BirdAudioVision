"""Verify the SSW60 release and extract only the official video track."""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

from .manifest import read_csv, sha_file
from .ssw_download import MD5, TOTAL, digest

VIDEO = re.compile(r"video_ml/([0-9]+)\.mp4")
TABLES = {"taxa.csv", "video_ml.csv"}
DOCUMENT = re.compile(r"[a-zA-Z][a-zA-Z0-9_. \-]*\.(txt|md|pdf)", flags=re.IGNORECASE)


def video_track_path(name):
    name = name.removeprefix("./")
    if not name.startswith("ssw60/"):
        return None
    relative = name.removeprefix("ssw60/")
    if (relative in TABLES or VIDEO.fullmatch(relative) or DOCUMENT.fullmatch(relative)
            or relative.casefold() in {"license", "readme", "terms of use"}):
        return relative
    return None


def extract_video_track(archive, output):
    dest = output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    found = set()
    assets = set()
    video_hashes = {}
    with tarfile.open(archive, "r|gz", bufsize=4 * 1024 * 1024) as stream:
        for member in stream:
            relative = video_track_path(member.name)
            if relative is None:
                continue
            if relative in found or not member.isfile():
                raise ValueError(f"Duplicate or non-file video track member: {member.name}")
            found.add(relative)
            video = VIDEO.fullmatch(relative)
            if video:
                assets.add(video.group(1))
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.parent.resolve().is_relative_to(dest) or target.is_symlink():
                raise ValueError(f"Unsafe extracted path: {target}")
            # Extract each member from the verified source into a temporary file;
            # a partially written member is never promoted to its final name.
            partial = target.with_suffix(target.suffix + ".extracting")
            if partial.is_symlink():
                raise ValueError(f"Unsafe partial path: {partial}")
            source = stream.extractfile(member)
            checksum = hashlib.sha256() if video else None
            with source, partial.open("wb") as sink:
                while chunk := source.read(1024 * 1024):
                    sink.write(chunk)
                    if checksum is not None:
                        checksum.update(chunk)
            if partial.stat().st_size != member.size:
                raise ValueError(f"Incomplete archive member: {member.name}")
            partial.replace(target)
            if video:
                video_hashes[video.group(1)] = checksum.hexdigest()
            if video and len(assets) % 500 == 0:
                print(f"SSW60 videos extracted: {len(assets)}", flush=True)
    if not TABLES <= found:
        raise ValueError(f"Missing official annotation tables: {TABLES - found}")
    rows = read_csv(dest / "video_ml.csv")
    annotation_ids = {r["asset_id"] for r in rows}
    if len(rows) != len(annotation_ids) or annotation_ids != assets:
        raise ValueError("The archive's source-video list does not match its annotation table")
    return {"videos": len(assets), "taxa": len(read_csv(dest / "taxa.csv")),
            "documents": sorted(found - TABLES - {f"video_ml/{a}.mp4" for a in assets}),
            "annotation_sha256": {key: sha_file(dest / key) for key in sorted(TABLES)},
            "video_sha256": video_hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.archive.stat().st_size != TOTAL or digest(args.archive, "md5") != MD5:
        raise ValueError("Full SSW60 official release size/hash verification failed")
    report = extract_video_track(args.archive, args.output)
    if report["videos"] != 5400 or report["taxa"] != 60:
        raise ValueError(f"Unexpected inventory for the official SSW60 release: {report}")
    report["official_archive_md5"] = MD5
    (args.output / "archive.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Extracted {report['videos']} verified official videos: {args.output}", flush=True)


if __name__ == "__main__":
    main()
