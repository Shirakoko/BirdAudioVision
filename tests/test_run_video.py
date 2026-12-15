import hashlib
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from birdvision.manifest import SPLITS, Media, Species, write_csv
from birdvision.run_ssw60_video import main, pair_coverage, phases_from


class VideoWorkflowTests(unittest.TestCase):
    def test_coverage_separates_full_video_and_audio_eligible_denominators(self):
        with TemporaryDirectory() as temp_folder:
            root = Path(temp_folder).resolve()
            dataset = root / "dataset"
            species = [Species(0, "Aix sponsa", "wooduc"),
                       Species(1, "Cyanocitta cristata", "blujay")]

            def item(split, clip, modality, name, paired=True):
                asset = f"{split}:{clip}"
                identity = f"{modality}:{asset}"
                return Media(identity, modality, "fixture", asset, asset, split, name, identity,
                             hashlib.sha256(identity.encode()).hexdigest(), asset if paired else "")

            rows = [item(split, str(taxon.class_id), mode, taxon.scientific_name)
                    for split in SPLITS for taxon in species for mode in ("image", "audio")
                    if split != "test" or taxon.class_id == 0]
            rows += [item("test", "two", "image", species[1].scientific_name, False)]
            write_csv(dataset / "species.csv", species)
            write_csv(dataset / "media.csv", rows)
            report = pair_coverage(dataset)
            argv = ["test", str(root / "raw"), str(dataset), str(root / "run"),
                    "--research-terms-reviewed", "--from-stage", "baselines",
                    "--through-stage", "baselines"]
            with (patch("sys.argv", argv), redirect_stdout(io.StringIO()),
                  patch("birdvision.run_ssw60_video.archive_proof", return_value={}),
                  patch("birdvision.run_ssw60_video.verify_official_split", return_value=2),
                  patch("birdvision.run_ssw60_video.call") as launch):
                main()
                self.assertEqual([c.args[:3] for c in launch.call_args_list], [
                    ("baseline", dataset, "image"), ("baseline", dataset, "audio"),
                ])
        self.assertEqual(report["test"]["videos"], 2)
        self.assertEqual(report["test"]["paired"], 1)
        self.assertEqual(report["test"]["image_only"], 1)
        self.assertEqual(report["test"]["missing_paired_classes"], ["Cyanocitta cristata"])

    def test_phase_ranges_preserve_independent_baselines_before_alignment(self):
        self.assertEqual(phases_from("encode", "benchmark"),
                         ("encode", "baselines", "align", "benchmark"))
        with self.assertRaisesRegex(ValueError, "must not follow"):
            phases_from("align", "baselines")

    def test_image_batch_override_applies_only_to_bioclip(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            argv = ["test", *[str(root / name) for name in ("raw", "data", "run")],
                    "--research-terms-reviewed", "--from-stage", "encode",
                    "--through-stage", "encode", "--image-batch-size", "4"]
            coverage = {s: {"videos": 2, "paired": 2, "image_only": 0,
                            "missing_paired_classes": [],
                            "pairs_per_class": {"one": 1, "two": 1}} for s in SPLITS}
            with (patch("sys.argv", argv), redirect_stdout(io.StringIO()),
                  patch("birdvision.run_ssw60_video.archive_proof", return_value={}),
                  patch("birdvision.run_ssw60_video.verify_official_split", return_value=1),
                  patch("birdvision.run_ssw60_video.pair_coverage", return_value=coverage),
                  patch("birdvision.run_ssw60_video.call") as launch):
                main()
                chunks = {c.args[2]: c.args[-2:] for c in launch.call_args_list}
                self.assertEqual(chunks, {"image": ("--chunk", 4), "audio": ("--chunk", 5400)})

    def test_missing_release_proof_prevents_all_writes_and_training(self):
        with TemporaryDirectory() as temp_folder:
            folder = Path(temp_folder)
            paths = [folder / kind for kind in ("raw", "data", "run")]
            argv = ["test", *map(str, paths), "--research-terms-reviewed"]
            with patch("sys.argv", argv), patch("birdvision.run_ssw60_video.call") as launch:
                with self.assertRaisesRegex(ValueError, "verified and extracted"):
                    main()
                launch.assert_not_called()
            self.assertFalse(any(path.exists() for path in paths))


if __name__ == "__main__":
    unittest.main()
