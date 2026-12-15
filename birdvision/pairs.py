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


@dataclass
class VideoSamples:
    image: np.ndarray
    audio: np.ndarray
    y: np.ndarray
    split: np.ndarray
    available: np.ndarray


def load_video_samples(dataset, image_file, audio_file):
    """All videos for classification; a zero buffer behind a false mask is not audio."""
    image, pictures, species, _ = read_features(dataset, image_file, "image")
    embeddings, recordings, _, _ = read_features(dataset, audio_file, "audio")
    pairs = pair_indices(pictures, recordings, "instance", 0)
    if not pairs or len(pairs) != len(recordings):
        raise ValueError("Each video audio feature needs its same-clip image")
    audio = np.zeros((len(pictures), embeddings.shape[1]), dtype=embeddings.dtype)
    available = np.zeros((len(pictures), 2), dtype=bool)
    available[:, 0] = True
    ii, ai = np.array(pairs, dtype=int).T
    audio[ii] = embeddings[ai]
    available[ii, 1] = True
    class_ids = {s.scientific_name: s.class_id for s in species}
    return VideoSamples(image, audio, np.array([class_ids[r.scientific_name] for r in pictures]),
                        np.array([r.split for r in pictures]), available)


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
        if kind == "instance":
            minimum = 1 if split == "test" else 2
            if len(covered) < minimum:
                raise ValueError(f"Instance {split} needs paired samples of {minimum} species")
        elif covered != set(class_ids.values()):
            raise ValueError(f"Pair track {kind} lacks complete taxonomy coverage in {split}")
    return x
