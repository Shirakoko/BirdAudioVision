"""Audit cross-source taxonomy and recording groups without fetching any raw media."""

import argparse
import csv
import io
import json
import re
import shutil
import struct
import subprocess
import unicodedata
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .manifest import rank, read_species, sha_file
from .ssw_download import get_chunk

BIRD_MML_URL = "https://zenodo.org/api/records/18920487/files/taxa.csv/content"
BIRD_MML_TAXA_SHA256 = "3b935440c6621c0ce1d9e448f1fcf27a1a16e7670451eabd41fad062676eabf5"
MULTI_URL = "https://zenodo.org/api/records/17633387/files/multimodalbirds.zip/content"
MULTI_TOTAL = 7_938_273_487
# Offsets and CRCs from this immutable ZIP64 release's central directory. The
# selected byte range includes only metadata and directory-adjacent small files,
# not the preceding media or executable loaders. Only the two CSVs are decoded.
MULTI_START = 7_920_547_632
MULTI_END = 7_922_734_742
ZIP_LOCAL = struct.Struct("<4s5H3I2H")


@dataclass(frozen=True)
class Entry:
    name: str
    header: int
    packed: int
    size: int
    crc: int


LABELS = Entry("multimodalbirds/metadata/label_mapping.csv", MULTI_START,
               1669, 3384, 2168582649)
MEDIA = Entry("multimodalbirds/metadata/multimodal_bird_info.csv", 7_920_549_373,
              2185052, 24156279, 445676941)


def zip_csv(blob, blob_offset, entry):
    position = entry.header - blob_offset
    if position < 0 or position + ZIP_LOCAL.size > len(blob):
        raise ValueError("ZIP local header is outside the downloaded metadata range")
    magic, _, flags, method, _, _, _, _, _, name_len, extra_len = ZIP_LOCAL.unpack_from(
        blob, position,
    )
    name_start = position + ZIP_LOCAL.size
    data_start = name_start + name_len + extra_len
    if (magic != b"PK\x03\x04" or flags & 1 or method not in (0, 8)
            or blob[name_start:name_start + name_len] != entry.name.encode("utf-8")
            or data_start + entry.packed > len(blob)):
        raise ValueError(f"Unexpected ZIP member header: {entry.name}")
    body = blob[data_start:data_start + entry.packed]
    if method == 8:
        decoder = zlib.decompressobj(-15)
        body = decoder.decompress(body, entry.size + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError(f"Unexpected compressed payload: {entry.name}")
    if len(body) != entry.size or zlib.crc32(body) != entry.crc:
        raise ValueError(f"ZIP member size or CRC mismatch: {entry.name}")
    return body.decode("utf-8-sig")


def download_metadata(directory):
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is required to download source metadata")
    directory.mkdir(parents=True, exist_ok=True)
    taxa = directory / "bird-mml-taxa.csv"
    if not taxa.is_file():
        candidate = taxa.with_suffix(".csv.part")
        subprocess.run([curl, "-fLsS", "--max-time", "45", "--max-filesize", "17543",
                        "-o", str(candidate), BIRD_MML_URL], check=True)
        if sha_file(candidate) != BIRD_MML_TAXA_SHA256:
            raise ValueError("Bird-MML taxonomy digest mismatch")
        candidate.replace(taxa)
    length = MULTI_END - MULTI_START + 1
    metadata = directory / "multimodalbirds-metadata-range.bin"
    if not metadata.is_file():
        candidate = metadata.with_suffix(".bin.part")
        staging = directory / "multimodalbirds-ranges"
        staging.mkdir(exist_ok=True)
        body = get_chunk(MULTI_URL, MULTI_START, MULTI_END, MULTI_TOTAL, staging)
        if len(body) != length:
            raise ValueError("MultimodalBirds metadata range length mismatch")
        for item in (LABELS, MEDIA):
            zip_csv(body, MULTI_START, item)
        candidate.write_bytes(body)
        candidate.replace(metadata)
    return taxa, metadata


def norm(name):
    return " ".join(unicodedata.normalize("NFKC", name or "").split()).casefold()


def taxonomy_audit(rows, species, name_key, code_key):
    by_name = {norm(s.scientific_name): s for s in species}
    by_code = {norm(s.species_code): s for s in species}
    matched = set()
    rejections = []
    not_in_scope = set()
    for row in rows:
        name = row[name_key]
        code = row.get(code_key, "")
        match = by_name.get(norm(name))
        coded = by_code.get(norm(code))
        if match is not None and (not norm(code) or coded == match):
            matched.add(match.scientific_name)
        elif match is not None or coded is not None:
            rejections.append({"name": name, "code": code,
                               "expected_name_from_code": coded.scientific_name if coded else None,
                               "expected_code_from_name": match.species_code if match else None})
        else:
            not_in_scope.add(norm(name))
    return {"matched": sorted(matched), "unresolved_name_code_conflicts": rejections,
            "names_outside_ssw60": len(not_in_scope)}


def recording_split_stats(labels_by_origin, rows_by_origin):
    by_species = defaultdict(list)
    for origin, names in labels_by_origin.items():
        if len(names) == 1 and "" not in names:
            by_species[next(iter(names))].append(origin)
    assignment = {}
    unevaluable = []
    for name, groups in sorted(by_species.items()):
        groups.sort(key=lambda origin: rank(42, f"xc:{origin}"))
        if len(groups) < 3:
            unevaluable.append(name)
            assignment.update(dict.fromkeys(groups, "train"))
            continue
        holdout = max(1, round(len(groups) * 0.15))
        assignment.update(dict.fromkeys(groups[:holdout], "test"))
        assignment.update(dict.fromkeys(groups[holdout:2 * holdout], "val"))
        assignment.update(dict.fromkeys(groups[2 * holdout:], "train"))
    audio_rows = Counter()
    for origin, split in assignment.items():
        audio_rows[split] += rows_by_origin[origin]
    return {
        "policy": "seed 42; stratify by scientific name; whole XC ID; ~15% val and ~15% test",
        "groups_by_split": dict(Counter(assignment.values())), "rows_by_split": dict(audio_rows),
        "train_only_names_without_three_recordings": unevaluable,
        "excluded_groups_without_one_unambiguous_name": len(labels_by_origin) - len(assignment),
    }


def multimodal_report(labels, media, species):
    labels = list(labels)
    roster = {}
    for row in labels:
        code, name = norm(row["ebird_code"]), norm(row["name"])
        if not code or code in roster or len(name.split()) != 2:
            raise ValueError("MultimodalBirds release roster requires unique codes and binomials")
        roster[code] = name
    if len(set(roster.values())) != len(roster):
        raise ValueError("MultimodalBirds release roster requires one code per name")
    rows_by_type = Counter()
    rows_by_split = Counter()
    rows_by_version = Counter()
    keys = set()
    missing_names = Counter()
    roster_disagreements = Counter()
    unknown_codes = Counter()
    origins = defaultdict(set)
    origins_by_row = Counter()
    test_rows_by_origin = Counter()
    labels_by_origin = defaultdict(set)
    unmapped_recordings = 0
    flag_to_split = {"true": "test", "1": "test", "false": "train", "0": "train"}
    for row in media:
        keys.update(row)
        raw_name, code = norm(row["sci_name"]), norm(row["ebird_code"])
        name = roster.get(code, "")
        media_type = norm(row["data_type"])
        split = flag_to_split.get(norm(row["for_test"]), "unknown")
        rows_by_type[media_type] += 1
        rows_by_split[f"{media_type}:{split}"] += 1
        rows_by_version[str(row["version"])] += 1
        if not raw_name:
            missing_names[media_type] += 1
        if not name:
            unknown_codes[media_type] += 1
        elif raw_name and raw_name != name:
            roster_disagreements[media_type] += 1
        if media_type != "sound":
            continue
        matched = set()
        for field in ("base_filename", "filename"):
            filename = (row[field] or "").replace("\\", "/").rsplit("/", 1)[-1]
            hit = re.match(r"^XC([0-9]+)(?:[_.\- ]|$)", filename, flags=re.IGNORECASE)
            if hit:
                matched.add(int(hit[1]))
        if len(matched) != 1:
            unmapped_recordings += 1
            continue
        origin = matched.pop()
        origins[origin].add(split)
        labels_by_origin[origin].add(raw_name if raw_name == name else "")
        origins_by_row[origin] += 1
        if split == "test":
            test_rows_by_origin[origin] += 1
    crossed = {g for g, seen in origins.items() if {"train", "test"} <= seen}
    return {
        "roster_codes": len(roster), "rows_by_type": dict(rows_by_type),
        "rows_by_publisher_split": dict(rows_by_split), "rows_by_version": dict(rows_by_version),
        "taxonomy": taxonomy_audit(labels, species, "name", "ebird_code"),
        "rows_missing_raw_scientific_name": dict(missing_names),
        "rows_with_unknown_roster_code": dict(unknown_codes),
        "rows_whose_name_disagrees_with_roster": dict(roster_disagreements),
        "xc_recording_groups": len(origins),
        "xc_groups_in_both_publisher_train_and_test": len(crossed),
        "sound_rows_from_cross_split_recordings": sum(origins_by_row[g] for g in crossed),
        "publisher_test_sound_rows_from_cross_split_recordings": sum(
            test_rows_by_origin[g] for g in crossed
        ),
        "xc_groups_with_inconsistent_scientific_names": sum(
            len(names - {""}) > 1 for names in labels_by_origin.values()
        ),
        "sound_rows_without_unique_xc_id": unmapped_recordings,
        "image_observation_or_contributor_fields": sorted(keys & {
            "observation_id", "inat_observation_id", "inat_observer_login", "photographer",
            "rights_holder", "uploader",
        }),
        "proposed_whole_recording_audio_split": recording_split_stats(
            labels_by_origin, origins_by_row,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("taxonomy", type=Path, help="SSW60 species.csv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/source-audit"))
    parser.add_argument("--bird-mml-taxa", type=Path)
    parser.add_argument("--multimodalbirds-range", type=Path)
    args = parser.parse_args()
    if bool(args.bird_mml_taxa) != bool(args.multimodalbirds_range):
        parser.error("Provide both local metadata paths or neither")
    taxa, metadata = ((args.bird_mml_taxa, args.multimodalbirds_range)
                      if args.bird_mml_taxa else download_metadata(args.cache))
    if sha_file(taxa) != BIRD_MML_TAXA_SHA256:
        raise ValueError("Bird-MML taxonomy digest mismatch")
    species = read_species(args.taxonomy)
    raw = metadata.read_bytes()
    if len(raw) != MULTI_END - MULTI_START + 1:
        raise ValueError("Unexpected MultimodalBirds metadata range length")
    labels, media = [csv.DictReader(io.StringIO(zip_csv(raw, MULTI_START, item)))
                     for item in (LABELS, MEDIA)]
    with taxa.open(encoding="utf-8-sig", newline="") as stream:
        mml = list(csv.DictReader(stream))
    result = {
        "ssw60_taxonomy_sha256": sha_file(args.taxonomy),
        "bird_mml_18920487": {
            "taxa": len(mml),
            "taxa_sha256": BIRD_MML_TAXA_SHA256,
            "taxonomy": taxonomy_audit(mml, species, "scientific_name", "species_code"),
            "xc_aliases": [{"scientific_name": r["scientific_name"],
                            "xc_name": r["xeno_canto_names"]}
                           for r in mml if norm(r["xeno_canto_names"])
                           and norm(r["scientific_name"]) != norm(r["xeno_canto_names"])],
        },
        "multimodalbirds_17633387": {
            "metadata_range_sha256": sha_file(metadata),
            **multimodal_report(labels, media, species),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote source audit {args.output}")


if __name__ == "__main__":
    main()
