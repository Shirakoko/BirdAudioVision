"""Replay training selections, fit cross-fitted gates, and score matched video experiments."""

import numpy as np
import torch
from scipy.special import softmax

from . import gate
from .align import retrieval
from .baseline import metrics
from .benchmark import group_clusters
from .fusion import (
    calibration,
    fit_temperature,
    mode_mask,
    scores_for_modes,
    validation_scores,
)
from .joint import CONFIG, LOSSES, SEEDS, write_json
from .manifest import sha_file
from .policy import METHOD, choose_cutoff, load_policy, route
from .predict import load_fusion
from .verify_run import read_json, same

COMPARISONS = ("E2-E0", "E2-E1", "E3-E0", "E5-E2", "E5-E3", "E5-E4", "E5-E1", "E5-A")


def checked_model(data, folder, seed, split, name):
    train, val, held = split
    record = read_json(folder / "training.json")
    same({"seed": seed, "config": CONFIG, "files": data.files, "train": train.tolist(),
          "val": val.tolist(), "held": held.tolist()}, record["spec"], "training data")
    path = folder / f"{name}.pt"
    trial = record[name]
    same(sha_file(path), trial["sha256"], "model SHA-256")
    model, stored = load_fusion(path)
    same(data.files, stored["files"], "features")
    same([s.scientific_name for s in data.species], stored["names"], "vocabulary")
    same(LOSSES[name], stored["model"]["contrastive_weight"], "loss")
    same(seed, stored["model"]["training_seed"], "seed")
    same(len(trial["history"]), CONFIG["epochs"], "epoch count")
    for row in trial["history"]:
        f1 = row["val_macro_f1"]
        same((2 * f1["both"] + f1["image_only"] + f1["audio_only"]) / 4,
             row["score"], "validation score")
        same(row["ce"] + LOSSES[name] * row["infonce"], row["total"], "objective")
    vals = validation_scores(model, data.image[val], data.audio[val],
                             data.labels[val], data.observed[val])
    best = max(trial["history"], key=lambda r: (r["score"], r["val_macro_f1"]["both"]))
    same(best["epoch"], trial["epoch"], "selected epoch")
    for mode, (z, y) in vals.items():
        same(fit_temperature(z, y), stored["temperature"][mode], "temperature")
        same(metrics(y, z, data.species)["macro_f1"], best["val_macro_f1"][mode], "validation F1")
    return model, stored["temperature"]


def oof_inputs(data, root, seed, name, splits):
    chunks, indices = [], []
    for folder, *split in splits[1:]:
        model, temps = checked_model(data, root / folder, seed, split, name)
        ids = data.paired(split[2])
        inputs, _ = gate.gate_inputs(model, data.image[ids], data.audio[ids], temps)
        indices.append(ids)
        chunks.append(inputs)
    ids = np.concatenate(indices)
    if not np.array_equal(np.sort(ids), data.paired(data.train)):
        raise ValueError("Incomplete or repeated cross-fitted pairs")
    inputs = tuple(np.concatenate(v) for v in zip(*chunks, strict=True))
    return inputs, data.y[ids]


def score(y, p, species):
    result = metrics(y, p, species)
    return {k: result[k] for k in ("n", "top1", "top5", "macro_f1")} | calibration(
        np.log(np.maximum(p, 1e-300)), y)


def by_group(data, probs):
    y = data.y[data.test]
    sound = data.sound[data.test]
    quality = data.quality[data.test]
    groups = {"all": np.ones(len(y), bool), "paired": sound,
              **{q: quality == q for q in ("reliable", "unreliable", "missing")}}
    return {k: score(y[mask], probs[mask], data.species) for k, mask in groups.items()}


def policies(data, root, seed, name, splits, verify):
    model, temps = checked_model(data, root / "full", seed, splits[0][1:], name)
    ckpt = root / "full" / f"{name}.pt"
    digest = sha_file(ckpt)
    val = data.paired(data.val)
    z = scores_for_modes(model, data.image[val], data.audio[val])
    cutoff, _ = choose_cutoff(z, temps, data.y[val])
    js = {"method": METHOD, "js_cutoff": cutoff}
    learned = gate.fit_gate(*oof_inputs(data, root, seed, name, splits))
    for suffix, policy in (("js", js), ("gate", learned)):
        path = root / f"{name}_{suffix}.json"
        policy["checkpoint_sha256"] = digest
        if not verify:
            write_json(path, {"policy": policy})
        saved = load_policy(path, ckpt)
        same(policy, saved, "refit policy")
        policy.update(saved)
    return model, temps, js, learned


@torch.no_grad()
def complete_predictions(data, model, temps, paired_probs):
    """Insert the same image-only predictions for videos without sound."""
    sound = data.sound[data.test]
    silent = data.test[~sound]
    image_logits = model(data.image[silent], data.audio[silent], mode_mask(len(silent), "image_only"))
    image_probs = softmax(image_logits.numpy() / temps["image_only"], axis=1)
    outputs = []
    for p in paired_probs:
        full = np.empty((len(sound), len(data.species)))
        full[sound], full[~sound] = p, image_probs
        outputs.append(full)
    return outputs


@torch.no_grad()
def predictions(data, model, temps, js, learned):
    paired = data.paired(data.test)
    x, a = data.image[paired], data.audio[paired]
    inputs, z = gate.gate_inputs(model, x, a, temps)
    fallback, switched = route(z, temps, js["js_cutoff"])
    mixture, alpha = gate.mix(inputs, learned)
    zi, za = model.projection(x, a)
    retrieval_scores = retrieval(zi, za, data.labels[paired], genuine=True)
    outputs = complete_predictions(data, model, temps, (np.exp(inputs[2]), fallback, mixture))
    weights = {}
    for q in ("reliable", "unreliable", "all"):
        w = alpha if q == "all" else alpha[data.quality[paired] == q]
        weights[q] = {"mean": float(w.mean()), "p10_p50_p90": np.quantile(w, [.1, .5, .9]).tolist()}
    return outputs, {"retrieval": retrieval_scores, "fusion_weight": weights,
                     "js_switches": int(switched.sum()), "js_cutoff": js["js_cutoff"]}


def image_reference(data):
    benchmark = read_json(data.probe.parent / "metrics.json")
    same({k: benchmark["files"][k] for k in data.files}, data.files, "baseline features")
    with np.load(data.probe, allow_pickle=False) as probe:
        same(probe["names"].tolist(), [s.scientific_name for s in data.species], "probe labels")
        logits = data.image[data.test].numpy() @ probe["weights"].T + probe["bias"]
    result = metrics(data.y[data.test], logits, data.species)
    same(result, benchmark["all_video_test"]["reports"]["A"]["metrics"], "image baseline")
    return softmax(logits, axis=1)


def seed_results(data, root, seed, verify):
    splits = list(data.splits(seed))
    models = {name: policies(data, root, seed, name, splits, verify) for name in LOSSES}
    outputs = {"A": image_reference(data)}
    info = {}
    for name, start in (("ce", 0), ("joint", 3)):
        probs, info[name] = predictions(data, *models[name])
        outputs.update({f"E{start + i}": p for i, p in enumerate(probs)})
    correct = {key: p.argmax(1) == data.y[data.test] for key, p in outputs.items()}
    changes = {}
    for key in COMPARISONS:
        a, b = (correct[k] for k in key.split("-"))
        changes[key] = {"fix": int((a & ~b).sum()), "harm": int((~a & b).sum()),
                        "net": int(a.sum() - b.sum())}
    report = {"seed": seed, "probe_sha256": sha_file(data.probe), "training": info,
              "results": {k: by_group(data, p) for k, p in outputs.items()}, "changes": changes}
    return report, correct


def stats(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def paired_intervals(correct, groups, comparisons=COMPARISONS):
    """Resample sources, not seed x clip rows. Match each seed on each clip first."""
    clusters = group_clusters([(g,) for g in groups])
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(42).integers(len(sizes), size=(3000, len(sizes)))
    counts = sizes[draws].sum(1)
    out = {}
    for key in comparisons:
        a, b = key.split("-")
        delta = np.mean([s[a].astype(float) - s[b] for s in correct], axis=0)
        boot = np.bincount(clusters, weights=delta)[draws].sum(1) / counts
        out[key] = {"delta_top1": float(delta.mean()), "clusters": len(sizes),
                    "cluster_bootstrap_95": np.quantile(boot, [.025, .975]).tolist()}
    return out


def ablate(data, output):
    """Compare the saved joint gate to image-only and intercept-only controls."""
    paired = data.paired(data.test)
    reports, correct = [], []
    for seed in SEEDS:
        root = output / str(seed)
        splits = list(data.splits(seed))
        model, temps = checked_model(data, root / "full", seed, splits[0][1:], "joint")
        learned = load_policy(root / "joint_gate.json", root / "full/joint.pt")
        (x, image, fusion), y = oof_inputs(data, root, seed, "joint", splits)
        # Zeroing the features leaves only the unpenalized intercept to fit on OOF pairs.
        constant = gate.fit_gate((np.zeros_like(x), image, fusion), y)
        inputs, _ = gate.gate_inputs(model, data.image[paired], data.audio[paired], temps)
        fixed, alpha = gate.mix(inputs, constant)
        adaptive, _ = gate.mix(inputs, learned)
        probs = complete_predictions(data, model, temps, (np.exp(inputs[1]), fixed, adaptive))
        hits = {k: p.argmax(1) == data.y[data.test]
                for k, p in zip(("I", "C", "E5"), probs, strict=True)}
        top1 = {k: float(v.mean()) for k, v in hits.items()}
        saved = read_json(root / "metrics.json")
        same(top1["E5"], saved["results"]["E5"]["all"]["top1"], "joint gate Top-1")
        reports.append({"seed": seed, "alpha": float(alpha[0]), "top1": top1})
        correct.append(hits)
    comparisons = paired_intervals(correct, data.groups[data.test], ("E5-I", "E5-C"))
    report = {"runs": reports, "comparisons": comparisons}
    write_json(output / "ablation.json", report)
    print(report)


def summary(reports, correct, groups):
    results = {}
    for method, scopes in reports[0]["results"].items():
        results[method] = {}
        for scope, values in scopes.items():
            row = {k: stats([r["results"][method][scope][k] for r in reports])
                   for k in values if k != "n"}
            results[method][scope] = {"n": values["n"], **row}
    retrieval_avg = {}
    for name in LOSSES:
        retrieval_avg[name] = {}
        for kind in ("species", "instance"):
            retrieval_avg[name][kind] = {
                k: stats([np.mean([d[kind][k] for d in r["training"][name]["retrieval"].values()])
                          for r in reports]) for k in ("R@1", "R@5", "R@10")}
    return {"seeds": [r["seed"] for r in reports], "config": CONFIG, "results": results,
            "retrieval": retrieval_avg, "comparisons": paired_intervals(correct, groups)}


def evaluate(data, output, seeds, verify):
    reports, correct = [], []

    def publish(path, obj):
        if verify:
            same(obj, read_json(path), str(path))
        else:
            write_json(path, obj)

    for seed in seeds:
        root = output / str(seed)
        report, hits = seed_results(data, root, seed, verify)
        publish(root / "metrics.json", report)
        reports.append(report)
        correct.append(hits)
        print(seed, "verified" if verify else "evaluated",
              {k: round(v["all"]["top1"], 5) for k, v in report["results"].items()}, flush=True)
    if seeds == SEEDS:
        publish(output / "summary.json", summary(reports, correct, data.groups[data.test]))
