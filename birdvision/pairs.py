"""Create stable within-split pairs for two deliberately distinct tracks."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .baseline import read_features
from .manifest import SPLITS, rank


@dataclass
class Pairs:
    image: np.ndarray
    audio: np.ndarray
    y: np.ndarray
    split: np.ndarray
    ids: list[tuple[str, str]]
    groups: list[tuple[str, str]]
    quality: np.ndarray
    species: list
    encoders: dict
    kind: str


def pair_indices(images, audio, kind, seed):
    if kind == "instance":
        ai = {r.pair_id: i for i, r in enumerate(audio) if r.pair_id}
        result = [(i, ai[r.pair_id]) for i, r in enumerate(images) if r.pair_id]
        if len(result) != len(ai):
            raise ValueError("The instance pair set must be complete in both matrices")
        return result
    if kind != "species":
        raise ValueError(f"Unknown pair track {kind}")
    sides = []
    for rows in (images, audio):
        index = defaultdict(list)
        for i, r in enumerate(rows):
            if not r.pair_id:  # Never turn the video track into a synthetic pair track.
                index[(r.split, r.scientific_name)].append(i)
        for indices in index.values():
            indices.sort(key=lambda i: rank(seed, rows[i].sample_id))
        sides.append(index)
    result = []
    for split, name in sorted(sides[0].keys() & sides[1].keys(),
                              key=lambda key: (SPLITS.index(key[0]), key[1])):
        result.extend(zip(sides[0][split, name], sides[1][split, name]))
    return result


def load_pairs(dataset, image_file, audio_file, kind, seed=42):
    xi, ir, species, im = read_features(dataset, image_file, "image")
    xa, ar, audio_species, am = read_features(dataset, audio_file, "audio")
    if species != audio_species:
        raise ValueError("Inconsistent label table")
    pairs = pair_indices(ir, ar, kind, seed)
    if not pairs:
        raise ValueError(f"No {kind} pairs")
    i, a = zip(*pairs, strict=True)
    if any((ir[j].split, ir[j].scientific_name) != (ar[k].split, ar[k].scientific_name)
           for j, k in pairs):
        raise ValueError("Pair does not share a label and a split")
    class_ids = {s.scientific_name: s.class_id for s in species}
    x = Pairs(
        xi[list(i)], xa[list(a)], np.array([class_ids[ir[j].scientific_name] for j in i]),
        np.array([ir[j].split for j in i]), [(ir[j].sample_id, ar[k].sample_id) for j, k in pairs],
        [(ir[j].group_id, ar[k].group_id) for j, k in pairs],
        np.array([ar[k].audio_quality for k in a]), species, {"image": im, "audio": am}, kind,
    )
    for split in SPLITS:
        covered = set(x.y[x.split == split])
        if kind == "instance" and split == "test":
            # A whole species can lack usable test audio. Its image-only clips
            # remain in the official all-video report, outside the paired subset.
            if not covered:
                raise ValueError("No paired test videos for the instance track")
        elif covered != set(class_ids.values()):
            raise ValueError(f"Pair track {kind} lacks complete taxonomy coverage in {split}")
    return x
