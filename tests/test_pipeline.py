import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np
import torch

from birdvision.align import infonce, retrieval
from birdvision.baseline import main as baseline_main
from birdvision.benchmark import group_clusters, paired_gain, score_all_test_videos
from birdvision.conflict import cross_label_permutation
from birdvision.encode import normalize_waveform
from birdvision.fusion import (
    ARCHITECTURES,
    FusionNet,
    calibration,
    fit_temperature,
    modality_divergence,
    mode_mask,
)
from birdvision.manifest import Media, Species, audit, sha_file, write_csv
from birdvision.pairs import load_pairs, pair_indices
from birdvision.ssw_download import download, get_chunk
from birdvision.ssw_extract import extract_video_track
from birdvision.ssw_video import archive_proof, convert_row, merge_duplicate_capture_groups, split_assets


def media(modality, asset, split, species="Aix sponsa", pair=""):
    unique_id = f"{modality}:{asset}"
    return Media(unique_id, modality, "test_fixture", asset, "group:" + asset, split,
                 species, unique_id, hashlib.sha256(unique_id.encode()).hexdigest(), pair)


class ProtocolTests(unittest.TestCase):
    def test_manifest_prevents_source_leakage(self):
        with self.assertRaisesRegex(ValueError, "Source group crosses splits"):
            audit([media("image", "A", "train"), media("audio", "A", "test")],
                  [Species(0, "Aix sponsa", "wooduc")])

    def test_species_pairing_never_treats_a_video_as_a_synthetic_pair(self):
        image = [media("image", "A", "test"), media("image", "B", "train"),
                 media("image", "C", "test", pair="C")]
        audio = [media("audio", "D", "train"), media("audio", "E", "test"),
                 media("audio", "C", "test", pair="C")]
        self.assertEqual(pair_indices(image, audio, "species", 42), [(1, 0), (0, 1)])
        self.assertEqual(pair_indices(image, audio, "instance", 42), [(2, 2)])

    def test_video_source_groups_remain_together(self):
        rows = [{"asset_id": k, "label": "0", "split": "test" if k == "4" else "train"}
                for k in ("1", "2", "3", "4")]
        groups = {"1": "X", "2": "X", "3": "Y", "4": "Z"}
        actual = split_assets(rows, groups, 42, 0.2)
        self.assertEqual(actual["1"], actual["2"])
        self.assertNotEqual(actual["1"], actual["3"])
        self.assertEqual(actual["4"], "test")
        with self.assertRaisesRegex(ValueError, "Official train/test conflict"):
            split_assets(rows, groups | {"4": "X"}, 42, 0.2)

    def test_video_duplicates_form_transitive_groups_without_changing_official_test(self):
        image = media("image", "1", "train")
        sound = media("audio", "2", "train")
        spans = [image, replace(media("image", "2", "val"), sha256=image.sha256),
                 sound, replace(media("audio", "3", "val"), sha256=sound.sha256)]
        asset_groups = {key: "capture:" + key for key in ("1", "2", "3", "4", "5")}
        groups, merges = merge_duplicate_capture_groups(spans, asset_groups)
        self.assertEqual(merges, {"image": 1, "audio": 1})
        self.assertEqual(len({groups[x] for x in ("1", "2", "3")}), 1)
        source = [{"asset_id": x, "label": "0", "split": "test" if x == "5" else "train"}
                  for x in asset_groups]
        split = split_assets(source, groups, 42, .2)
        self.assertEqual(len({split[x] for x in ("1", "2", "3")}), 1)
        self.assertEqual(split["5"], "test")
        test_copy = replace(media("image", "5", "test"), sha256=image.sha256)
        crossing, _ = merge_duplicate_capture_groups(spans + [test_copy], asset_groups)
        with self.assertRaisesRegex(ValueError, "Official train/test conflict"):
            split_assets(source, crossing, 42, .2)
        with self.assertRaisesRegex(ValueError, "crosses official labels"):
            merge_duplicate_capture_groups(
                spans + [replace(test_copy, scientific_name="Anas platyrhynchos")], asset_groups)

    def test_cluster_deltas_preserve_matched_source_dependencies(self):
        clusters = group_clusters([("a", "b"), ("c", "d"), ("b", "c"), ("e", "f")])
        np.testing.assert_array_equal(clusters[:3], np.repeat(clusters[0], 3))
        self.assertNotEqual(clusters[3], clusters[0])
        trial = paired_gain(np.zeros(4, dtype="int64"),
                            np.tile([.9, .1], (4, 1)), np.tile([.1, .9], (4, 1)), clusters, 42)
        self.assertEqual(trial["cluster_bootstrap_95"], [1.0, 1.0])

    def test_conflict_uses_each_test_recording_once_with_a_different_label(self):
        labels = np.array([1, 1, 1, 2, 2, 3])
        permutation = cross_label_permutation(labels, 42)
        np.testing.assert_array_equal(np.sort(permutation), np.arange(len(labels)))
        self.assertTrue(np.all(labels != labels[permutation]))
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            cross_label_permutation(np.array([1, 1, 2]), 42)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_hidden_stream_cannot_influence_prediction(self):
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model = FusionNet(6, 10, 16, 3, architecture).eval()
                image, audio = torch.randn(3, 6), torch.randn(3, 10)
                for mode, new_image, new_audio in (
                    ("image_only", image, torch.randn_like(audio)),
                    ("audio_only", torch.randn_like(image), audio),
                ):
                    mask = mode_mask(3, mode)
                    torch.testing.assert_close(model(image, audio, mask),
                                               model(new_image, new_audio, mask), rtol=0, atol=0)
                with self.assertRaisesRegex(ValueError, "at least one modality"):
                    model(image, audio, torch.zeros((3, 2), dtype=torch.bool))

    def test_positive_species_is_not_a_negative(self):
        x = torch.tensor([[1., 0], [1., 0], [0, 1.]])
        y = torch.tensor([0, 0, 1])
        loss = infonce(x, x, y, 0.1)
        self.assertLess(float(loss), 0.001)
        report = retrieval(x, x, y, genuine=True)
        self.assertEqual(report["image_to_audio"]["species"]["R@1"], 1.0)
        self.assertAlmostEqual(report["image_to_audio"]["instance"]["R@1"], 2 / 3)

    def test_temperature_preserves_rank(self):
        raw = np.asarray([[5., -5.], [6., -6.], [3., -3.], [4., -4.]])
        truth = np.array([0, 1, 0, 1])
        fitted = raw / fit_temperature(raw, truth)
        self.assertLess(calibration(fitted, truth)["nll"], calibration(raw, truth)["nll"])
        np.testing.assert_array_equal(raw.argmax(1), fitted.argmax(1))

    def test_input_consistency_between_calibrated_single_modality_predictions(self):
        one = np.array([[20.0, -20.0], [20.0, -20.0]])
        two = np.array([[20.0, -20.0], [-20.0, 20.0]])
        temp = {"image_only": 1.0, "audio_only": 1.0}
        actual = modality_divergence({"image_only": one, "audio_only": two}, temp)
        np.testing.assert_allclose(actual, [0.0, np.log(2.0)], atol=1e-8)
        np.testing.assert_array_equal(
            actual, modality_divergence({"image_only": two, "audio_only": one}, temp),
        )

    def test_rms_policy_hits_target_without_clipping_or_amplifying_silence(self):
        wave = np.array([0.1, -0.1, 0.1, -0.1], dtype=np.float32)
        np.testing.assert_allclose(normalize_waveform(wave, -26),
                                   wave * (10 ** (-26 / 20) / 0.1), rtol=1e-6)
        transient = np.zeros(100, dtype=np.float32)
        transient[0] = 0.98
        self.assertLessEqual(np.abs(normalize_waveform(transient, -5)).max(), 0.990001)
        silence = np.zeros(2, dtype=np.float32)
        np.testing.assert_array_equal(normalize_waveform(silence, -26), silence)


class DataPathTests(unittest.TestCase):
    def test_archive_extraction_is_video_only_and_checks_annotation_inventory(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            archive = root / "fixture.tar.gz"
            files = {
                "ssw60/video_ml/123.mp4": b"fixture",
                "ssw60/video_ml.csv": b"asset_id,label\n123,0\n",
                "ssw60/taxa.csv": b"label,scientific_name\n0,Aix sponsa\n",
                "ssw60/Terms of use.txt": b"fixture license",
                "ssw60/audio_ml/456.wav": b"excluded",
                "ssw60/video_ml/../../escape.txt": b"excluded",
            }
            with tarfile.open(archive, "w:gz") as dest:
                for name, payload in files.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(payload)
                    dest.addfile(member, io.BytesIO(payload))
            out = root / "video"
            result = extract_video_track(archive, out)
            self.assertEqual(result["videos"], 1)
            self.assertEqual(result["documents"], ["Terms of use.txt"])
            self.assertEqual(result["video_sha256"]["123"], hashlib.sha256(b"fixture").hexdigest())
            self.assertFalse((root / "escape.txt").exists())
            self.assertFalse((out / "audio_ml").exists())
            self.assertEqual((out / "video_ml" / "123.mp4").read_bytes(), b"fixture")
            self.assertIsNone(archive_proof(out))
            (out / "archive.json").write_text(json.dumps(result | {
                "official_archive_md5": "0" * 32,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match"):
                archive_proof(out)

    def test_full_video_scoring_includes_image_only_rows(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            vocab = [Species(0, "Aix sponsa", "wooduc"),
                     Species(1, "Anas platyrhynchos", "mallar3")]
            rows = []
            for split in ("train", "val", "test"):
                for taxon in vocab:
                    asset = f"{split}-{taxon.class_id}"
                    paired = split != "test" or taxon.class_id == 0
                    for m in (("image", "audio") if paired else ("image",)):
                        row = media(m, asset, split, taxon.scientific_name, asset if paired else "")
                        rows.append(replace(row, audio_quality="reliable" if paired else "missing"))
            write_csv(root / "species.csv", vocab)
            write_csv(root / "media.csv", rows)
            (root / "dataset.json").write_text('{"official_test": false}', encoding="utf-8")
            for modality in ("image", "audio"):
                relevant = [r for r in rows if r.modality == modality]
                x = np.stack([np.eye(2, dtype=np.float32)[int(r.asset_id[-1])] for r in relevant])
                np.savez(root / f"{modality}.npz", embeddings=x,
                         sample_ids=[r.sample_id for r in relevant], metadata=json.dumps({
                             "modality": modality, "manifest_sha256": sha_file(root / "media.csv"),
                             "species_sha256": sha_file(root / "species.csv"),
                         }))
            pairs = load_pairs(root, root / "image.npz", root / "audio.npz", "instance")
            np.testing.assert_array_equal(pairs.y[pairs.split == "test"], [0])
            argv = ["baseline", str(root), "audio", str(root / "audio.npz"), str(root / "B")]
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                baseline_main()
            probe = json.loads((root / "B" / "metrics.json").read_text(encoding="utf-8"))
            covered = probe["metrics"]["test"]
            self.assertEqual((covered["n"], covered["supported_classes"]), (1, 1))
            self.assertEqual(covered["per_class_recall"][vocab[1].scientific_name],
                             {"recall": None, "support": 0})
            np.savez(root / "probe_A.npz", weights=np.eye(2), bias=np.zeros(2))
            cfg = {"image_dim": 2, "audio_dim": 2, "dim": 16, "classes": 2,
                   "architecture": "cross_attention"}
            torch.save({"model": cfg, "names": [s.scientific_name for s in vocab],
                        "weights": FusionNet(**cfg).state_dict()}, root / "D.pt")
            record = score_all_test_videos(root, root / "image.npz", root / "audio.npz", root,
                                           {"D": "D"})
            self.assertFalse(record["whole_official_test"])
            self.assertEqual(record["n_with_audio"], 1)
            self.assertEqual(record["n_image_fallback"], 1)
            self.assertEqual(record["reports"]["A"]["metrics"]["top1"], 1.0)
            full = record["reports"]["D"]["metrics"]
            self.assertEqual((full["n"], full["supported_classes"]), (2, 2))
            self.assertEqual(record["reports"]["D"]["by_audio_quality"]["missing"]["n"], 1)

    def test_video_decode_and_no_audio_fallback(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            raw = root / "raw"
            dest = root / "out"
            (raw / "video_ml").mkdir(parents=True)
            executable = imageio_ffmpeg.get_ffmpeg_exe()
            for asset, has_audio in (("1", True), ("2", False)):
                extra = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                         "-c:a", "aac"] if has_audio else []
                target = raw / "video_ml" / f"{asset}.mp4"
                subprocess.run(
                    [executable, "-v", "error", "-f", "lavfi", "-i",
                     "color=size=48x48:duration=1", *extra, "-c:v", "libx264",
                     "-threads", "1", str(target)],
                    check=True, capture_output=True,
                )
                converted = convert_row(executable, raw, dest, {
                    "asset_id": asset, "duration_seconds": "1", "target_second": "0.1",
                    "reliable_audio": "1",
                }, "test", f"fixture:{asset}", "Aix sponsa")
                report = audit(converted, [Species(0, "Aix sponsa", "wooduc")], dest)
                self.assertEqual(report["instance_pairs"], int(has_audio))
                self.assertEqual(converted[0].audio_quality, "reliable" if has_audio else "missing")

    def test_download_resumes_only_missing_ranges_and_checks_hash(self):
        payload = b"abcdefghijk"
        md5 = hashlib.md5(payload).hexdigest()
        with tempfile.TemporaryDirectory() as scratch:
            archive = Path(scratch) / "bird.tar.gz"
            visited = []

            def partial_fetch(url, start, end, size, staging):
                visited.append(start)
                if start:
                    raise RuntimeError("connection ended")
                return payload[start:end + 1]

            with (
                patch("birdvision.ssw_download.get_chunk", side_effect=partial_fetch),
                self.assertRaisesRegex(RuntimeError, "connection ended"),
            ):
                download(archive, 1, 4, url="unused", size=len(payload), md5=md5)
            self.assertEqual(visited, [0, 4])
            with patch("birdvision.ssw_download.get_chunk",
                       side_effect=lambda u, s, e, n, staging: payload[s:e + 1]) as fetch:
                download(archive, 1, 4, url="unused", size=len(payload), md5=md5)
            self.assertEqual([call.args[1] for call in fetch.call_args_list], [4, 8])
            self.assertEqual(archive.read_bytes(), payload)

    def test_range_timeout_retains_verified_prefix_and_continues_at_next_byte(self):
        with tempfile.TemporaryDirectory() as scratch:
            starts = []

            def transfer(command, **kwargs):
                offset, end = map(int, command[command.index("--range") + 1].split("-"))
                starts.append(offset)
                filename = Path(command[command.index("--output") + 1])
                payload = b"abc" if offset == 0 else b"defgh"
                filename.write_bytes(payload)
                return subprocess.CompletedProcess(command, 28 if offset == 0 else 0,
                                                   f"206|bytes {offset}-{end}/8".encode(), b"")

            with (
                patch("birdvision.ssw_download.shutil.which", return_value="fixture-curl"),
                patch("birdvision.ssw_download.subprocess.run", side_effect=transfer),
            ):
                actual = get_chunk("https://example.invalid", 0, 7, 8, Path(scratch))
            self.assertEqual(actual, b"abcdefgh")
            self.assertEqual(starts, [0, 3])


if __name__ == "__main__":
    unittest.main()
