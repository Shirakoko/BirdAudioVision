"""Optional validation-fitted audio routing, independent of quality labels."""

import json

import numpy as np
from scipy.special import softmax

from . import gate
from .fusion import modality_divergence
from .manifest import sha_file

METHOD = "js-image-fallback-v1"


def route(scores, temperatures, cutoff):
    fallback = (modality_divergence(scores, temperatures) > cutoff
                if cutoff < np.log(2) else np.zeros(len(scores["both"]), dtype=bool))
    fused = softmax(scores["both"] / temperatures["both"], axis=1)
    image = softmax(scores["image_only"] / temperatures["image_only"], axis=1)
    return np.where(fallback[:, None], image, fused), fallback


def choose_cutoff(scores, temperatures, y):
    # Predefined grid, Top-1 on paired validation clips; ties prefer less intervention.
    trials = []
    for fraction in (0, .25, .5, .75, .9, 1):
        cutoff = float(fraction * np.log(2))
        p, fallback = route(scores, temperatures, cutoff)
        trials.append({"cutoff": cutoff, "correct": int((p.argmax(1) == y).sum()),
                       "fallbacks": int(fallback.sum())})
    return max(trials, key=lambda r: (r["correct"], r["cutoff"]))["cutoff"], trials


def load_policy(path, checkpoint):
    policy = json.loads(path.read_text(encoding="utf-8"))["policy"]
    if policy.get("checkpoint_sha256") != sha_file(checkpoint):
        raise ValueError("Incompatible reliability policy or checkpoint")
    if policy.get("method") == gate.METHOD:
        gate.validate_gate(policy)
    elif policy.get("method") != METHOD or not 0 <= policy.get("js_cutoff", -1) <= np.log(2):
        raise ValueError("Incompatible reliability policy or checkpoint")
    return policy
