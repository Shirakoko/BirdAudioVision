"""Data contract shared by both encoders and the evaluation code."""

import csv
import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

SPLITS = ("train", "val", "test")
MODALITIES = ("image", "audio")


@dataclass(frozen=True)
class Species:
    class_id: int
    scientific_name: str
    species_code: str


@dataclass(frozen=True)
class Media:
    sample_id: str
    modality: str
    source: str
    asset_id: str
    group_id: str
    split: str
    scientific_name: str
    path: str
    sha256: str
    pair_id: str = ""
    audio_quality: str = "unknown"


def write_csv(path: Path, rows) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, [field.name for field in fields(rows[0])])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_species(path: Path) -> list[Species]:
    species = [Species(int(r["class_id"]), r["scientific_name"], r["species_code"])
               for r in read_csv(path)]
    species.sort(key=lambda s: s.class_id)
    if not species or [s.class_id for s in species] != list(range(len(species))):
        raise ValueError("class_id must be a nonempty contiguous zero-based vocabulary")
    if (len({s.scientific_name for s in species}) != len(species)
            or len({s.species_code for s in species}) != len(species)):
        raise ValueError("Species codes and scientific names must each be unique")
    if any(len(s.scientific_name.split()) != 2 or not s.species_code for s in species):
        raise ValueError("Species table requires a binomial name and a species code")
    return species


def read_media(path: Path) -> list[Media]:
    return [Media(**r) for r in read_csv(path)]


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def media_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    if Path(relative).is_absolute() or not candidate.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid relative media path: {relative}")
    return candidate


def audit(rows: list[Media], species: list[Species], root: Path | None = None) -> dict:
    names = {s.scientific_name for s in species}
    if not rows:
        raise ValueError("Manifest is empty")
    ids = set()
    split_by_group = {}
    identity_by_content = {}
    pairs = defaultdict(list)
    coverage = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if (not all((r.sample_id, r.source, r.asset_id, r.group_id, r.path))
                or r.scientific_name not in names or r.modality not in MODALITIES
                or r.split not in SPLITS):
            raise ValueError(f"Invalid manifest row: {r}")
        if r.sample_id in ids:
            raise ValueError(f"Repeated sample_id: {r.sample_id}")
        ids.add(r.sample_id)
        if split_by_group.setdefault(r.group_id, r.split) != r.split:
            raise ValueError(f"Source group crosses splits: {r.group_id}")
        if len(r.sha256) != 64 or any(c not in "0123456789abcdef" for c in r.sha256):
            raise ValueError(f"Invalid SHA256: {r.sample_id}")
        key = (r.modality, r.sha256)
        value = (r.split, r.scientific_name)
        if identity_by_content.setdefault(key, value) != value:
            raise ValueError(f"Exact duplicate crosses labels or splits: {r.sample_id}")
        if root is not None and sha_file(media_path(root, r.path)) != r.sha256:
            raise ValueError(f"Media bytes changed: {r.sample_id}")
        if r.pair_id:
            pairs[r.pair_id].append(r)
        coverage[f"{r.modality}/{r.split}"][r.scientific_name] += 1
    for pair_id, items in pairs.items():
        if (len(items) != 2 or {r.modality for r in items} != set(MODALITIES)
                or len({(r.group_id, r.split, r.scientific_name, r.source, r.asset_id)
                        for r in items}) != 1):
            raise ValueError(f"Invalid instance pair: {pair_id}")
    return {"samples": len(rows), "source_groups": len(split_by_group),
            "instance_pairs": len(pairs), "coverage": dict(coverage)}


def rank(seed: int, key: str) -> str:
    """Stable ordering, independent of input order and Python's hash seed."""
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
