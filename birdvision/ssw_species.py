"""Stage-1 species-level pilot from pinned SSW60 standalone media shards."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .manifest import (
    MODALITIES,
    SPLITS,
    Media,
    Species,
    audit,
    rank,
    sha_file,
    write_csv,
)

REPO = "nik1995/ssw60_audio_image"
REVISION = "453efd1eb3d933565e23e657ab70502360acd632"
CONFIGS = {"image": "images_inat", "audio": "audio"}
SHARDS = {
    "audio/test-00000-of-00002.parquet": "bc22718f3b4a120662fd5d97039c427f63936888eb917995414fc1209094e17f",
    "audio/test-00001-of-00002.parquet": "889e19a1b8739a58d5eeff612ab913086283ce2a257cab168cd38572280f1895",
    "audio/train-00000-of-00003.parquet": "a34f2c0cf63a234849772e20435fcaf46709b0b3d10f083598adee441591abfb",
    "audio/train-00001-of-00003.parquet": "27b45d354167ec0cb1e87ed249ad86aa077df51f03948214856d28c120c2b531",
    "audio/train-00002-of-00003.parquet": "5b099711faa9e46c3450dd4f9ffdb940b1eb0e045245ddc5929ee19eaa39fec4",
    "images_inat/test-00000-of-00001.parquet": "9f78b53ef163323b1dc393056797500710516100df4fb473db37800f513b85d3",
    "images_inat/train-00000-of-00004.parquet": "b2bf7528bfd6d8b9b9447ed6e7bddf748009df5a6d1377b2e0ac0260dbf5022a",
    "images_inat/train-00001-of-00004.parquet": "cb5bd1b7c4b44b823905672d504c90c388ca34964edf01db9b5293f1824ca507",
    "images_inat/train-00002-of-00004.parquet": "7dcc90f9f15d0e71961191de633d030cd1b1efbcb6032660bcc7510b3a5768ad",
    "images_inat/train-00003-of-00004.parquet": "1f8bfc20b81ae445b082cacbcc30eb651caed5ab47318d411271187511f57f4e",
    "images_inat/val-00000-of-00001.parquet": "e94bc7afc420ec8e12c96de064e202636f922d2b481fd14429a8500bdd29e1c5",
}
FIRST_SHARDS = [
    path for path in SHARDS if "/train-00000" in path or "/test-00000" in path
]


@dataclass(frozen=True)
class Candidate:
    modality: str
    asset: str
    group: str
    split: str
    name: str
    shard: str


def author_key(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name or "").casefold().split())


def scan(cache: Path, shards: list[str]):
    import pyarrow.parquet as pq

    candidates = []
    taxonomy = {}
    seen = set()
    dropped_unknown_author = 0
    for shard in shards:
        path = cache / shard
        if sha_file(path) != SHARDS[shard]:
            raise ValueError(f"Shard bytes do not match the pinned source: {shard}")
        split = Path(shard).name.split("-", 1)[0]
        modality = "audio" if shard.startswith("audio/") else "image"
        columns = ["asset_id", "scientific_name", "species_code", "label", "split"]
        if modality == "image":
            columns.append("rights_holder")
        for r in pq.read_table(path, columns=columns).to_pylist():
            asset = r["asset_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", asset):
                raise ValueError(f"Invalid asset ID: {asset}")
            name, code, label = r["scientific_name"], r["species_code"], r["label"]
            if r["split"] != split or taxonomy.setdefault(name, (code, label)) != (code, label):
                raise ValueError(f"Inconsistent source annotation: {shard}: {r}")
            if (modality, asset) in seen:
                raise ValueError(f"Repeated asset ID in the source: {modality}/{asset}")
            seen.add((modality, asset))
            if modality == "image":
                author = author_key(r["rights_holder"])
                if not author:
                    dropped_unknown_author += 1
                    continue
                group = "inat2021:author:" + hashlib.sha256(author.encode()).hexdigest()
            else:
                group = "macaulay:recording:" + asset
            candidates.append(Candidate(modality, asset, group, split, name, shard))
    return candidates, taxonomy, dropped_unknown_author


def partition(candidates: list[Candidate], seed: int):
    """Respect the original test set; carve validation from non-test groups."""
    by_group = defaultdict(set)
    for r in candidates:
        by_group[r.group].add(r.split)
    assignments = {}
    for group, splits in by_group.items():
        if "test" in splits:
            assignments[group] = "test"
        elif "val" in splits or int(rank(seed, group)[:8], 16) % 5 == 0:
            assignments[group] = "val"
        else:
            assignments[group] = "train"

    pools = defaultdict(list)
    filtered = Counter()
    for r in candidates:
        split = assignments[r.group]
        if ((r.split == "test") != (split == "test")) or (r.split == "val" and split != "val"):
            filtered[f"{r.modality}/{r.split}"] += 1
            continue
        pools[(r.modality, split, r.name)].append(r)
    return pools, dict(filtered)


def materialize(cache: Path, dest: Path, selection: dict) -> list[Media]:
    import pyarrow.parquet as pq

    by_shard = defaultdict(dict)
    for r, split in selection.values():
        by_shard[r.shard][r.asset] = (r, split)
    rows = []
    for shard, wanted in sorted(by_shard.items()):
        modality = next(iter(wanted.values()))[0].modality
        suffix = ".jpg" if modality == "image" else ".wav"
        for batch in pq.ParquetFile(cache / shard).iter_batches(
            columns=["asset_id", modality], batch_size=64,
        ):
            for i, asset in enumerate(batch.column(0).to_pylist()):
                if asset not in wanted:
                    continue
                r, split = wanted.pop(asset)
                data = batch.column(1)[i]["bytes"].as_py()
                if not data:
                    raise ValueError(f"No embedded media in {shard}: {asset}")
                relative = Path("media", modality, asset + suffix)
                path = dest / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                rows.append(Media(
                    sample_id=f"ssw60:{CONFIGS[modality]}:{asset}", modality=modality,
                    source=f"ssw60/{CONFIGS[modality]}", asset_id=asset, group_id=r.group,
                    split=split, scientific_name=r.name, path=relative.as_posix(),
                    sha256=hashlib.sha256(data).hexdigest(),
                ))
            if not wanted:
                break
        if wanted:
            raise ValueError(f"Could not extract {len(wanted)} media rows from {shard}")
    return sorted(rows, key=lambda r: (r.modality, SPLITS.index(r.split),
                                       r.scientific_name, r.sample_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--classes", type=int, default=12)
    parser.add_argument("--per-class", type=int, nargs=3, default=(16, 4, 6),
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--first-shards", action="store_true",
                        help="Use only the first train and first test shard of each modality")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if min(args.per_class) < 1 or args.classes < 2:
        parser.error("Need at least 2 classes and positive per-class split counts")
    shards = FIRST_SHARDS if args.first_shards else list(SHARDS)
    candidates, taxonomy, unknown = scan(args.cache, shards)
    pools, filtered = partition(candidates, args.seed)
    counts = {name: {f"{modality}/{split}": len(pools[(modality, split, name)])
                     for modality in MODALITIES for split in SPLITS}
              for name in sorted(taxonomy, key=lambda n: taxonomy[n][1])}
    eligible = [name for name in counts if all(
        counts[name][f"{modality}/{split}"] >= need
        for modality in MODALITIES for split, need in zip(SPLITS, args.per_class, strict=True)
    )]
    info = {"dataset": "SSW60 standalone species-level (not official video benchmark)",
            "source": REPO, "revision": REVISION, "shards": {p: SHARDS[p] for p in shards},
            "seed": args.seed, "requested_per_class": list(args.per_class),
            "taxonomy": taxonomy, "missing_image_author": unknown,
            "removed_original_split_conflicts": filtered, "candidates": counts,
            "eligible_names_in_official_label_order": eligible,
            "grouping": "iNat rights-holder proxy; Macaulay recording asset ID"}
    if args.inspect_only:
        print(json.dumps(info, indent=2))
        return
    if len(eligible) < args.classes:
        parser.error(f"Only {len(eligible)} eligible classes; inspect the candidate counts")
    names = eligible[:args.classes]
    species = [Species(i, name, taxonomy[name][0]) for i, name in enumerate(names)]
    selection = {}
    for name in names:
        for modality in MODALITIES:
            for split, need in zip(SPLITS, args.per_class, strict=True):
                pool = sorted(pools[(modality, split, name)],
                              key=lambda r: rank(args.seed, f"{r.modality}:{r.asset}"))
                selection.update({(r.modality, r.asset): (r, split) for r in pool[:need]})
    rows = materialize(args.cache, args.output, selection)
    info["audit"] = audit(rows, species, args.output)
    write_csv(args.output / "species.csv", species)
    write_csv(args.output / "media.csv", rows)
    (args.output / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(species)} species, {len(rows)} media, {info['audit']['source_groups']} groups")


if __name__ == "__main__":
    main()
