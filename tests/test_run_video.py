import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from birdvision.manifest import SPLITS, Media, Species, write_csv
from birdvision.run_ssw60_video import main, pair_coverage, phases_from


class VideoWorkflowTests(unittest.TestCase):
    def test_coverage_separates_full_video_and_audio_eligible_denominators(self):
        with TemporaryDirectory() as temp_folder:
            folder = Path(temp_folder)
            species = [Species(0, "Aix sponsa", "wooduc"),
                       Species(1, "Cyanocitta cristata", "blujay")]

            def item(split, clip, modality, name, paired=True):
                asset = f"{split}:{clip}"
                identity = f"{modality}:{asset}"
                return Media(identity, modality, "fixture", asset, asset, split, name, identity,
                             hashlib.sha256(identity.encode()).hexdigest(), asset if paired else "")

            rows = [item(split, "one", mode, species[0].scientific_name)
                    for split in SPLITS for mode in ("image", "audio")]
            rows += [item("test", "two", "image", species[1].scientific_name, False)]
            write_csv(folder / "species.csv", species)
            write_csv(folder / "media.csv", rows)
            report = pair_coverage(folder)
        self.assertEqual(report["test"]["videos"], 2)
        self.assertEqual(report["test"]["paired"], 1)
        self.assertEqual(report["test"]["image_only"], 1)
        self.assertEqual(report["test"]["missing_paired_classes"], ["Cyanocitta cristata"])

    def test_phase_ranges_preserve_independent_baselines_before_alignment(self):
        self.assertEqual(phases_from("encode", "benchmark"),
                         ("encode", "baselines", "align", "benchmark"))
        with self.assertRaisesRegex(ValueError, "must not follow"):
            phases_from("align", "baselines")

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
