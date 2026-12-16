"""Evaluate optional audio routing on the existing official video benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from .benchmark import group_clusters, paired_gain
from .fusion import scores_for_modes
from .manifest import read_media, read_species, sha_file
from .pairs import load_video_samples
from .policy import METHOD, choose_cutoff, route
from .predict import load_fusion
from .verify_run import verify_official_split


def run(dataset, raw, run_dir):
    torch.set_num_threads(4)
    count = verify_official_split(dataset, raw)
    folder = run_dir / "benchmark"
    meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    path = folder / (meta["selected_on_validation"]["D"] + ".pt")
    model, stored = load_fusion(path)
    sources = {m: run_dir / f"{m}.npz" for m in ("image", "audio")}
    names = [s.scientific_name for s in read_species(dataset / "species.csv")]
    if (stored["track"] != "instance" or stored["names"] != names
            or any(sha_file(f) != stored["files"][m + "_sha256"] for m, f in sources.items())):
        raise ValueError("Checkpoint/feature/track mismatch")
    video = load_video_samples(dataset, *sources.values())
    rows = [r for r in read_media(dataset / "media.csv") if r.modality == "image"]
    temp = stored["temperature"]

    def get(split):
        ids = np.flatnonzero(video.split == split)
        sound = video.available[ids, 1]
        scores = scores_for_modes(model, torch.from_numpy(video.image[ids]),
                                 torch.from_numpy(video.audio[ids]))
        # Never use synthetic audio logits, even when reporting single-mode results.
        paired = {m: x[sound] for m, x in scores.items()}
        return ids, sound, paired, scores["image_only"]

    vi, va, vs, _ = get("val")
    cutoff, grid = choose_cutoff(vs, temp, video.y[vi][va])
    policy = {"method": METHOD, "checkpoint_sha256": sha_file(path), "js_cutoff": cutoff}
    ti, ta, ts, image_scores = get("test")
    if len(ti) != count:
        raise ValueError("Incomplete official denominator")
    y = video.y[ti]
    routed, fb = route(ts, temp, cutoff)
    tp = softmax(image_scores / temp["image_only"], axis=1)
    base = tp.copy()
    base[ta] = softmax(ts["both"] / temp["both"], axis=1)
    chosen = tp.copy()
    chosen[ta] = routed
    fallbacks = np.zeros(len(ti), dtype=bool)
    fallbacks[ta] = fb
    clusters = group_clusters([(rows[i].group_id,) for i in ti])
    with np.load(folder / "probe_A.npz", allow_pickle=False) as probe:
        if probe["names"].tolist() != names:
            raise ValueError("Independent baseline vocabulary mismatch")
        reference = video.image[ti] @ probe["weights"].T + probe["bias"]
    quality = np.array([rows[i].audio_quality for i in ti])
    summary = {}
    for group, q in [("all", np.ones(len(ti), bool)), *((s, quality == s) for s in sorted(set(quality)))]:
        summary[group] = {"n": int(q.sum()), "switched_with_audio": int(fallbacks[q].sum()),
                          **{k: int((p[q].argmax(1) == y[q]).sum()) for k, p in
                             (("image_A", reference), ("fusion_D", base), ("routed_D", chosen))}}
    return {"checkpoint": path.name, "policy": policy, "validation_n": len(vi),
            "validation_paired": int(va.sum()), "validation_grid": grid, "official_test": summary,
            "routed_vs": {k: paired_gain(y, chosen, p, clusters, 42)
                          for k, p in (("fusion_D", base), ("image_A", reference))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "official_raw", "run_dir", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = run(args.dataset, args.official_raw, args.run_dir)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
