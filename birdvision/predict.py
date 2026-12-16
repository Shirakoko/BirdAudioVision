"""Predict species from a photo, a recording, or both using one fusion checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from . import gate
from .encode import AudioEncoder, ImageEncoder, checked_features
from .fusion import FusionNet, modality_divergence, mode_mask, scores_for_modes
from .manifest import sha_file
from .policy import load_policy, route


def load_fusion(path):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model_arg_names = ("image_dim", "audio_dim", "dim", "classes", "architecture")
    model = FusionNet(**{k: stored["model"][k] for k in model_arg_names})
    if stored["model"]["classes"] != len(stored["names"]):
        raise ValueError("Classifier dimensions do not match the checkpoint labels")
    model.load_state_dict(stored["weights"], strict=True)
    return model.eval(), stored


def compatible_encoder(encoder, expected):
    # Device changes can be needed at deployment. Match model identity,
    # weights and all preprocessing settings, not the device or precision.
    keys = ("model", "sha256", "revision", "backend", "release", "preprocess", "sample_rate_hz",
            "segment_s", "overlap_s", "pool", "resize", "rms_dbfs")
    if any(encoder.metadata.get(k) != expected.get(k) for k in keys):
        raise ValueError("Encoder is not compatible with the fusion checkpoint")
    return encoder


def classify(model, stored, image=None, audio=None, top_k=5, consistency_threshold=None, policy=None):
    if image is None and audio is None:
        raise ValueError("Supply an image, audio, or both")
    if top_k < 1:
        raise ValueError("top-k must be positive")
    mode = "both" if image is not None and audio is not None else (
        "image_only" if image is not None else "audio_only"
    )
    xs = {"image": image, "audio": audio}
    for modality, value in xs.items():
        dim = stored["model"][f"{modality}_dim"]
        if value is None:
            xs[modality] = torch.zeros((1, dim))
        else:
            expected = np.asarray(value, dtype=np.float32)
            if expected.shape not in ((1, dim), (dim,)) or not np.isfinite(expected).all():
                raise ValueError(f"Invalid encoded {modality}: {expected.shape}")
            xs[modality] = torch.from_numpy(expected.reshape(1, dim))
    warning = None
    temperatures = stored["temperature"]
    used = mode
    learned = policy is not None and policy.get("method") == gate.METHOD
    if mode == "both" and (consistency_threshold is not None or policy is not None):
        if learned:
            inputs, scores = gate.gate_inputs(model, xs["image"], xs["audio"], temperatures)
        else:
            scores = scores_for_modes(model, xs["image"], xs["audio"])
        if consistency_threshold is not None:
            divergence = float(modality_divergence(scores, temperatures)[0])
            warning = {"status": "review_modalities" if divergence > consistency_threshold else
                                 "not_flagged",
                       "js_nats": divergence, "threshold": consistency_threshold,
                       "image_top1": stored["names"][int(scores["image_only"][0].argmax())],
                       "audio_top1": stored["names"][int(scores["audio_only"][0].argmax())]}
        if learned:
            batch, alpha = gate.mix(inputs, policy)
            probs, used = batch[0], "learned_mixture"
        elif policy is not None:
            batch, fallback = route(scores, temperatures, policy["js_cutoff"])
            probs = batch[0]
            used = "image_only" if fallback[0] else mode
        else:
            probs = softmax(scores[mode][0] / temperatures[mode])
    else:
        with torch.inference_mode():
            logits = model(xs["image"], xs["audio"], mode_mask(1, mode))[0].numpy()
        probs = softmax(logits / temperatures[mode])
    indices = np.argsort(-probs, kind="stable")[:top_k]
    result = {"mode": mode, "track_trained": stored["track"], "predictions": [
        {"scientific_name": stored["names"][int(i)], "probability": float(probs[i])}
        for i in indices
    ]}
    if warning is not None:
        result["input_consistency"] = warning
    if policy is not None:
        result["decision"] = {"used": used}
        if learned and mode == "both":
            result["decision"].update(method=gate.METHOD, fusion_weight=float(alpha[0]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--bioclip", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--consistency-report", type=Path,
                        help="Optional calibrated conflict report for this exact checkpoint")
    parser.add_argument("--reliability-report", type=Path,
                        help="Apply the checkpoint's JS fallback or learned image/fusion gate")
    args = parser.parse_args()
    if args.image is None and args.audio is None:
        parser.error("Supply --image, --audio, or both")
    torch.set_num_threads(4)
    model, stored = load_fusion(args.checkpoint)
    consistency_threshold = None
    if args.consistency_report is not None:
        info = json.loads(args.consistency_report.read_text(encoding="utf-8"))
        decision = info["input_consistency"]
        consistency_threshold = float(decision["threshold"])
        if (info["checkpoint"] != sha_file(args.checkpoint) or decision["method"] != "js-nats-v1"
                or not 0 <= consistency_threshold <= np.log(2.0) + 1e-7):
            raise ValueError("Incompatible input-consistency calibration report")
    image, audio = None, None
    if args.image is not None:
        encoder = compatible_encoder(ImageEncoder(args.bioclip, args.device),
                                     stored["encoders"]["image"])
        image = checked_features(encoder, [args.image])
        del encoder
    if args.audio is not None:
        audio_metadata = stored["encoders"]["audio"]
        encoder = compatible_encoder(AudioEncoder(backend=audio_metadata["backend"],
                                                  rms_dbfs=audio_metadata.get("rms_dbfs")),
                                     audio_metadata)
        audio = checked_features(encoder, [args.audio])
    policy = load_policy(args.reliability_report, args.checkpoint) if args.reliability_report else None
    print(json.dumps(classify(model, stored, image, audio, args.top_k, consistency_threshold, policy),
                     indent=2))


if __name__ == "__main__":
    main()
