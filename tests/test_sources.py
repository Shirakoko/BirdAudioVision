import unittest
import zlib

from birdvision.manifest import Species
from birdvision.source_audit import (
    ZIP_LOCAL,
    Entry,
    multimodal_report,
    taxonomy_audit,
    zip_csv,
)


class DatasetSourceTests(unittest.TestCase):
    def test_zip_metadata_requires_member_name_and_crc(self):
        content = b"key,value\n1,2\n"
        writer = zlib.compressobj(wbits=-15)
        compressed = writer.compress(content) + writer.flush()
        name = b"multimodalbirds/metadata/data.csv"
        crc = zlib.crc32(content)
        record = ZIP_LOCAL.pack(b"PK\x03\x04", 45, 0, 8, 0, 0, 0, 0, 0, len(name), 0)
        blob = record + name + compressed
        entry = Entry(name.decode(), 900, len(compressed), len(content), crc)
        self.assertEqual(zip_csv(blob, 900, entry), "key,value\n1,2\n")
        wrong_crc = Entry(entry.name, entry.header, entry.packed, entry.size, crc ^ 1)
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            zip_csv(blob, 900, wrong_crc)

    def test_taxonomy_report_matches_exact_normalized_names_not_unapproved_aliases(self):
        species = [Species(0, "Accipiter cooperii", "coohaw")]
        source = [
            {"name": "  Accipiter COOPERII ", "code": "coohaw"},
            {"name": "Astur cooperii", "code": "coohaw"},
            {"name": "Accipiter cooperii", "code": "different"},
            {"name": "Branta canadensis", "code": "cangoo"},
        ]
        report = taxonomy_audit(source, species, "name", "code")
        self.assertEqual(report["matched"], ["Accipiter cooperii"])
        self.assertEqual(len(report["unresolved_name_code_conflicts"]), 2)
        self.assertEqual(report["names_outside_ssw60"], 1)

    def test_recording_leakage_uses_xc_id_instead_of_publisher_subgroup(self):
        species = [Species(0, "Aix sponsa", "wooduc")]
        common = {"sci_name": "Aix sponsa", "ebird_code": "wooduc", "data_type": "sound",
                  "version": "1"}
        rows = [
            common | {"base_filename": "raw/XC100.mp3", "filename": "XC100_0",
                      "for_test": "False", "subgroup_id": "1"},
            common | {"base_filename": "XC100.mp3", "filename": "XC100_20",
                      "for_test": "True", "subgroup_id": "2"},
            common | {"base_filename": "XC200.mp3", "filename": "XC300_4",
                      "for_test": "False", "subgroup_id": "3"},
        ]
        report = multimodal_report([{"ebird_code": "wooduc", "name": "Aix sponsa"}],
                                   rows, species)
        self.assertEqual(report["xc_recording_groups"], 1)
        self.assertEqual(report["xc_groups_in_both_publisher_train_and_test"], 1)
        self.assertEqual(report["sound_rows_from_cross_split_recordings"], 2)
        self.assertEqual(report["publisher_test_sound_rows_from_cross_split_recordings"], 1)
        self.assertEqual(report["sound_rows_without_unique_xc_id"], 1)
        self.assertEqual(report["proposed_whole_recording_audio_split"]["groups_by_split"],
                         {"train": 1})


if __name__ == "__main__":
    unittest.main()
