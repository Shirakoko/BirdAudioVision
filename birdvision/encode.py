"""Frozen BioCLIP 2 and BirdNET 3 feature extraction."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .manifest import audit, media_path, read_media, read_species, sha_file

BIOCLIP_REPO = "imageomics/bioclip-2"
BIOCLIP_REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"
BIOCLIP_SHA = "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef"
BIOCLIP_WEIGHTS = "open_clip_model.safetensors"
BIOCLIP_CONFIG = "open_clip_config.json"
BIOCLIP_CONFIG_SHA = "1bf947e96e943fe50efd5c3e26c37f843a2fa3c358967719a68c8a6d17ce68c8"
BIRDNET_MODEL_RELEASE = "3.0.1"
BIRDNET_SHA = {
    "onnx": "1486452fd754cbddca267f1ef6f15bd244178f117fd1461a4fbc0b14a8dca223",
    "pt": "c9bb4b9a9626d88b4f4ba2b2ee615b7339a310f21855d2ee246507c718c1e35e",
}


def normalize_waveform(wave, target_dbfs):
    """Normalize recording RMS with a 20 dB gain cap and no peak clipping."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Expected a nonempty, finite mono waveform")
    peak = float(np.abs(wave).max())
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
    if rms < 1e-6:
        return wave
    gain = min(10.0 ** (target_dbfs / 20.0) / rms, 10.0, 0.99 / peak)
    return wave * np.float32(gain)


class ImageEncoder:
    dim = 768

    def __init__(self, location: Path | None, device: str = "auto"):
        import open_clip
        import torch
        from huggingface_hub import snapshot_download

        if location is None:
            location = Path(snapshot_download(
                repo_id=BIOCLIP_REPO, revision=BIOCLIP_REVISION,
                allow_patterns=[BIOCLIP_WEIGHTS, BIOCLIP_CONFIG],
            ))
        if (sha_file(location / BIOCLIP_WEIGHTS) != BIOCLIP_SHA
                or sha_file(location / BIOCLIP_CONFIG) != BIOCLIP_CONFIG_SHA):
            raise ValueError("BioCLIP weights or preprocessing do not match the pinned revision")
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        model, _, self.transform = open_clip.create_model_and_transforms(
            "local-dir:" + str(location.resolve()), device="cpu",
        )
        self.model = model.visual.requires_grad_(False).eval()
        del model
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = self.model.to(device=self.device, dtype=self.dtype)
        self.metadata = {
            "model": BIOCLIP_REPO, "revision": BIOCLIP_REVISION, "sha256": BIOCLIP_SHA,
            "library": importlib.metadata.version("open-clip-torch"), "device": str(self.device),
            "torch": torch.__version__, "precision": str(self.dtype), "resize": "native_224",
        }

    def encode(self, paths: list[Path]) -> np.ndarray:
        from PIL import Image, ImageOps

        def load(path):
            with Image.open(path) as image:
                return self.transform(ImageOps.exif_transpose(image).convert("RGB"))

        torch = self.torch
        batch = torch.stack([load(path) for path in paths]).to(self.device, self.dtype)
        with torch.inference_mode():
            return self.model(batch).float().cpu().numpy()


class AudioEncoder:
    dim = 1280

    def __init__(self, workers: int = 1, backend: str = "onnx", batch_size: int = 16,
                 rms_dbfs: float | None = None):
        import birdnet

        if rms_dbfs is not None and not -55 <= rms_dbfs <= -1:
            raise ValueError("Expected audio RMS target between -55 and -1 dBFS")
        self.model = birdnet.load("acoustic", "3.0", backend, precision="fp32")
        self.workers = workers
        self.batch_size = batch_size
        self.rms_dbfs = rms_dbfs
        self.metadata = {
            "model": "BirdNET 3.0", "release": BIRDNET_MODEL_RELEASE, "backend": backend,
            "sha256": BIRDNET_SHA[backend],
            "library": importlib.metadata.version("birdnet"), "precision": "float32",
            "sample_rate_hz": 32000, "segment_s": 3.0, "overlap_s": 0.0,
            "pool": "mean_valid_windows_min_2s_else_longest",
            "preprocess": "official_loader_mono_resample_float_pcm_no_loudness_gain",
        }
        if rms_dbfs is not None:
            self.metadata["preprocess"] = "mono_rms_v1_then_official_loader"
            self.metadata["rms_dbfs"] = rms_dbfs

    def encode(self, paths: list[Path]) -> np.ndarray:
        # Paths are distinct in the manifest. Keep result identity explicit rather
        # than relying on producer/process completion order.
        if len(set(paths)) != len(paths):
            raise ValueError("Duplicate file paths in an audio batch")
        if self.rms_dbfs is not None:
            import soundfile as sf

            with TemporaryDirectory(prefix="birdvision-rms-") as storage:
                normalized = []
                for i, path in enumerate(paths):
                    wave, sr = sf.read(path, dtype="float32", always_2d=True)
                    output = Path(storage) / f"{i}.wav"
                    sf.write(output, normalize_waveform(wave.mean(axis=1), self.rms_dbfs),
                             sr, subtype="FLOAT")
                    normalized.append(output)
                return self._encode_files(normalized)
        return self._encode_files(paths)

    def _encode_files(self, paths: list[Path]) -> np.ndarray:
        inputs = [str(path.resolve()) for path in paths]
        result = self.model.encode(
            inputs, n_workers=self.workers, n_producers=1, batch_size=self.batch_size,
            overlap_duration_s=0.0, device="CPU",
        )
        rows = result.to_structured_array()
        rows_by_input = {}
        for row in rows:
            key = os.path.normcase(os.fspath(row["input"]))
            rows_by_input.setdefault(key, []).append(row)
        features = []
        for path in inputs:
            segments = rows_by_input.get(os.path.normcase(path), [])
            if not segments:
                raise ValueError(f"BirdNET did not decode any audio: {path}")
            lengths = [float(r["end_time"] - r["start_time"]) for r in segments]
            keep = [r["embedding"] for r, n in zip(segments, lengths, strict=True) if n >= 2]
            if not keep:
                keep = [segments[int(np.argmax(lengths))]["embedding"]]
            features.append(np.mean(keep, axis=0, dtype=np.float32))
        return np.asarray(features, dtype=np.float32)


def checked_features(encoder, paths: list[Path]) -> np.ndarray:
    features = encoder.encode(paths)
    if features.shape != (len(paths), encoder.dim) or not np.isfinite(features).all():
        raise ValueError(f"Unexpected features: {features.shape}, {encoder.metadata}")
    if (np.linalg.norm(features, axis=1) < 1e-8).any():
        raise ValueError("Encoder returned an all-zero vector")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("modality", choices=("image", "audio"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--bioclip", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--audio-backend", choices=tuple(BIRDNET_SHA), default="onnx")
    parser.add_argument("--audio-batch-size", type=int, default=16)
    parser.add_argument("--audio-rms-dbfs", type=float, help="Optional per-recording RMS target")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--chunk", type=int, help="Number of source files per encode call")
    args = parser.parse_args()

    manifest = args.dataset / "media.csv"
    vocab = args.dataset / "species.csv"
    rows = read_media(manifest)
    audit(rows, read_species(vocab), args.dataset)
    rows = [r for r in rows if r.modality == args.modality]
    if not rows:
        parser.error(f"No {args.modality} samples")
    chunk = args.chunk if args.chunk is not None else (8 if args.modality == "image" else 128)
    if min(chunk, args.workers, args.audio_batch_size) < 1:
        parser.error("chunk size, worker count and batch size must be positive")
    encoder = (ImageEncoder(args.bioclip, args.device) if args.modality == "image"
               else AudioEncoder(args.workers, args.audio_backend, args.audio_batch_size,
                                 args.audio_rms_dbfs))
    print(json.dumps(encoder.metadata), flush=True)
    features = []
    for start in range(0, len(rows), chunk):
        block = rows[start:start + chunk]
        features.append(checked_features(encoder, [media_path(args.dataset, r.path) for r in block]))
        print(f"{args.modality}: {start + len(block)}/{len(rows)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(
            stream, embeddings=np.concatenate(features), sample_ids=[r.sample_id for r in rows],
            metadata=json.dumps({**encoder.metadata, "modality": args.modality,
                                 "manifest_sha256": sha_file(manifest),
                                 "species_sha256": sha_file(vocab)}, sort_keys=True),
        )


if __name__ == "__main__":
    main()
