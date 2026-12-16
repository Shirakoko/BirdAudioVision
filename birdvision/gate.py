"""Cross-fitted decision-level mixing of calibrated image and fusion predictions."""

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import entr, expit, log_expit, log_softmax

from .fusion import MODES, modality_divergence, mode_mask

METHOD = "learned-image-fusion-v1"
FEATURES = ["image_confidence", "audio_confidence", "image_entropy", "audio_entropy",
            "js_nats", "projection_cosine"]
L2 = 0.001


def gate_inputs(model, image, audio, temperatures):
    """Shared path for real pairs in cross-fitting, evaluation and CLI inference."""
    model.eval()
    with torch.inference_mode():
        zi, za = model.project(image, audio)
        scores = {m: model.fuse(zi, za, mode_mask(len(image), m, image.device)).cpu().numpy()
                  for m in MODES}
        cosine = (zi * za).sum(dim=-1).cpu().numpy()
    return features(scores, temperatures, cosine), scores


def features(scores, temperatures, cosine):
    logp = {m: log_softmax(z.astype(np.float64) / temperatures[m], axis=1)
            for m, z in scores.items()}
    image, audio = (np.exp(logp[m]) for m in ("image_only", "audio_only"))
    x = np.column_stack((image.max(1), audio.max(1), entr(image).sum(1), entr(audio).sum(1),
                         modality_divergence(scores, temperatures), cosine))
    return x, logp["image_only"], logp["both"]


def fit_gate(inputs, y):
    x, image, fusion = inputs
    if not len(y) or len(y) != len(x) or not all(np.isfinite(v).all() for v in inputs):
        raise ValueError("Expected nonempty finite paired predictions")
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1
    design = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    rows = np.arange(len(y))
    li, lf = image[rows, y], fusion[rows, y]

    def objective(params):
        z = design @ params
        # Stable log mixture; derivative is gate prior minus posterior responsibility.
        a, b = log_expit(z) + lf, log_expit(-z) + li
        nll = -np.logaddexp(a, b).mean()
        gradient = design.T @ (expit(z) - expit(a - b)) / len(y)
        gradient[:-1] += L2 * params[:-1]
        return nll + 0.5 * L2 * np.sum(params[:-1] ** 2), gradient

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Gate optimization failed: {fit.message}")
    return {"method": METHOD, "features": FEATURES, "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": fit.x[:-1].tolist(), "bias": float(fit.x[-1]), "l2": L2, "n": len(y)}


def validate_gate(policy):
    vectors = np.asarray([policy.get(k, []) for k in ("mean", "scale", "weights")], dtype=float)
    if (policy.get("features") != FEATURES or vectors.shape != (3, len(FEATURES))
            or not np.isfinite(vectors).all() or (vectors[1] <= 0).any()
            or not isinstance(policy.get("bias"), (float, int)) or not np.isfinite(policy["bias"])):
        raise ValueError("Invalid learned gate")


def mix(inputs, policy):
    x, image, fusion = inputs
    alpha = expit(((x - policy["mean"]) / policy["scale"]) @ policy["weights"] + policy["bias"])
    return (1 - alpha[:, None]) * np.exp(image) + alpha[:, None] * np.exp(fusion), alpha
