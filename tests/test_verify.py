import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from birdvision.align import main as align_main
from birdvision.benchmark import main as benchmark_main
from birdvision.manifest import Media, Species, sha_file, write_csv
from birdvision.verify_run import replay, same, verify_official_split


class ReplayTests(unittest.TestCase):
    def test_nested_scores_reject_changed_validation_or_missing_fields(self):
        report = {"val": {"top1": 0.95, "macro_f1": 0.94}, "test": {"top1": 0.96}}
        same({"val": {"top1": 0.95000001, "macro_f1": 0.94}, "test": {"top1": 0.96}},
             report, "run")
        with self.assertRaisesRegex(ValueError, "run.val.top1"):
            same({"val": {"top1": 0.9, "macro_f1": 0.94}, "test": {"top1": 0.96}},
                 report, "run")
        with self.assertRaisesRegex(ValueError, "different fields"):
            same({"val": {"top1": 0.95, "macro_f1": 0.94}}, report, "run")

    def test_instance_replay_does_not_accept_unverified_fixture_as_official_test(self):
        no_files = Path("fixture-does-not-exist")
        with self.assertRaisesRegex(ValueError, "verified official raw directory"):
            replay(no_files, no_files, no_files, no_files, no_files, "instance")

    def test_video_benchmark_trains_on_image_only_class_and_replays_full_test(self):
        with TemporaryDirectory() as scratch, redirect_stdout(io.StringIO()):
            root = Path(scratch)
            species = [Species(0, "Aix sponsa", "wooduc"),
                       Species(1, "Anas platyrhynchos", "mallar3"),
                       Species(2, "Cyanocitta cristata", "blujay")]
            labels = {s.scientific_name: s.class_id for s in species}
            entries = [(f"{split}-{s.class_id}", split, s.scientific_name,
                        split == "test" or s.class_id != 1)
                       for split in ("train", "val", "test") for s in species]
            entries.append(("test-silent", "test", species[2].scientific_name, False))
            media = []
            for asset, split, name, has_audio in entries:
                for mode in ("image", "audio") if has_audio else ("image",):
                    sample = f"{asset}:{mode}"
                    media.append(Media(sample, mode, "fixture", asset, asset, split, name, sample,
                                       hashlib.sha256(sample.encode()).hexdigest(),
                                       asset if has_audio else "",
                                       "reliable" if has_audio else "missing"))
            write_csv(root / "species.csv", species)
            write_csv(root / "media.csv", media)
            (root / "dataset.json").write_text('{"official_test": true}', encoding="utf-8")
            files = [root / "image.npz", root / "audio.npz"]
            for mode, file in zip(("image", "audio"), files, strict=True):
                subset = [r for r in media if r.modality == mode]
                vectors = np.eye(len(species), dtype=np.float32)[
                    [labels[row.scientific_name] for row in subset]
                ]
                np.savez(file, embeddings=vectors, sample_ids=[r.sample_id for r in subset],
                         metadata=json.dumps({"modality": mode,
                                              "manifest_sha256": sha_file(root / "media.csv"),
                                              "species_sha256": sha_file(root / "species.csv")}))
            align, benchmark = root / "alignment", root / "benchmark"
            args = [str(root), *map(str, files)]
            with patch("sys.argv", ["align", *args, str(align), "--track", "instance", "--epochs",
                                    "1", "--dimensions", "16", "--temperatures", "0.1"]):
                align_main()
            with patch("sys.argv", ["benchmark", *args, str(align / "projection.pt"), str(benchmark),
                                    "--track", "instance", "--epochs", "1", "--no-ablation"]):
                benchmark_main()
            report = json.loads((benchmark / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["pair_counts"], {"train": 2, "val": 2, "test": 3})
            self.assertEqual(report["video_training_coverage"]["train"]["image_only"], 1)
            a, b = report["reports"]["A"], report["reports"]["B"]
            self.assertEqual(a["missing_train_classes"], [])
            self.assertEqual(b["missing_train_classes"], [species[1].scientific_name])
            audio_test = b["metrics"]["test"]
            self.assertEqual(audio_test["top5_k"], 2)
            self.assertEqual(audio_test["per_class_recall"][species[1].scientific_name],
                             {"recall": 0.0, "support": 1})
            validation = report["reports"]["C_concat"]["selection"]["metrics"]
            self.assertEqual(validation["image_only"]["n"], 3)
            self.assertEqual(validation["both"]["n"], 2)
            self.assertEqual(report["all_video_test"]["n_image_fallback"], 1)
            with (patch("birdvision.verify_run.verify_official_split", return_value=4),
                  patch("birdvision.verify_run.verify_encoder_identity")):
                checked = replay(root, *files, align, benchmark, "instance", raw=root)
            self.assertEqual((checked["matched_test_pairs"], checked["official_test_videos"]), (3, 4))

    def test_verified_video_split_also_checks_taxonomy_and_both_modalities(self):
        with TemporaryDirectory() as scratch:
            raw, data = Path(scratch) / "raw", Path(scratch) / "data"
            raw.mkdir()
            inventory = raw / "archive.json"
            inventory.write_text("{}", encoding="utf-8")
            (raw / "taxa.csv").write_text(
                "label,scientific_name,species_code\n12,Aix sponsa,wooduc\n"
                "7,Anas platyrhynchos,mallar3\n", encoding="utf-8")
            (raw / "video_ml.csv").write_text(
                "asset_id,label,split\n22,7,test\n11,12,train\n", encoding="utf-8")
            species = [Species(0, "Anas platyrhynchos", "mallar3"),
                       Species(1, "Aix sponsa", "wooduc")]
            write_csv(data / "species.csv", species)
            (data / "dataset.json").write_text(json.dumps({
                "official_test": True,
                "source_verification": {"inventory_sha256": sha_file(inventory)},
            }), encoding="utf-8")
            rows = [
                Media(f"{asset}-{mode}", mode, "ssw60/video_ml", asset, asset, split, name,
                      f"{asset}.{mode}", "0" * 64, "22" if split == "test" else "")
                for asset, split, name, modes in (
                    ("11", "val", "Aix sponsa", ("image",)),
                    ("22", "test", "Anas platyrhynchos", ("image", "audio")),
                ) for mode in modes
            ]
            with patch("birdvision.verify_run.archive_proof", return_value={"videos": 2, "taxa": 2}):
                write_csv(data / "media.csv", rows)
                self.assertEqual(verify_official_split(data, raw), 1)
                for index in (1, 2):
                    with self.subTest(modality=rows[index].modality):
                        incorrect = rows.copy()
                        incorrect[index] = replace(rows[index], scientific_name="Aix sponsa")
                        write_csv(data / "media.csv", incorrect)
                        with self.assertRaisesRegex(ValueError, "official annotation"):
                            verify_official_split(data, raw)
                write_csv(data / "media.csv", rows)
                write_csv(data / "species.csv", [replace(species[0], species_code="bad"), species[1]])
                with self.assertRaisesRegex(ValueError, "official taxonomy"):
                    verify_official_split(data, raw)


if __name__ == "__main__":
    unittest.main()
