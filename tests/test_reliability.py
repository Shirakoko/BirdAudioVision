import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from birdvision.fusion import MODES
from birdvision.manifest import sha_file
from birdvision.policy import (
    METHOD,
    choose_cutoff,
    load_policy,
    route,
)
from birdvision.predict import classify


class FixedModel(torch.nn.Module):
    def forward(self, image, audio, mask):
        return torch.where(mask[:, 1:], audio, image)


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.scores = {"image_only": np.array([[6., 0.], [6., 0.]]),
                       "audio_only": np.array([[6., 0.], [0., 6.]]),
                       "both": np.array([[6., 0.], [0., 6.]])}
        self.temp = dict.fromkeys(MODES, 1.)

    def test_route_only_conflicts_and_prefer_inactive_on_ties(self):
        p, fallback = route(self.scores, self.temp, .4)
        np.testing.assert_array_equal(fallback, [False, True])
        np.testing.assert_array_equal(p.argmax(1), [0, 0])
        cutoff, _ = choose_cutoff(self.scores, self.temp, np.array([0, 1]))
        self.assertEqual(cutoff, np.log(2))

    def test_cli_prediction_agrees_with_policy_and_preserves_default(self):
        model = FixedModel()
        stored = {"track": "instance", "temperature": self.temp,
                  "model": {"image_dim": 2, "audio_dim": 2}, "names": ["a", "b"]}
        policy = {"js_cutoff": .4}
        for mode in ("image", "audio"):
            inputs = {mode: [.1, .1]}
            single = classify(model, stored, **inputs, policy=policy)
            self.assertEqual(single["predictions"], classify(model, stored, **inputs)["predictions"])
            self.assertEqual(len(single["predictions"]), 2)
        original = classify(model, stored, image=[6, 0], audio=[0, 6])
        self.assertNotIn("decision", original)
        self.assertEqual(original["predictions"][0]["scientific_name"], "b")
        gated = classify(model, stored, image=[6, 0], audio=[0, 6], policy=policy)
        self.assertEqual(gated["decision"]["used"], "image_only")
        self.assertEqual(gated["predictions"][0]["scientific_name"], "a")

    def test_policy_is_bound_to_checkpoint(self):
        with TemporaryDirectory() as dirname:
            ckpt, report = Path(dirname) / "ckpt", Path(dirname) / "report"
            ckpt.write_bytes(b"a")
            p = {"method": METHOD, "js_cutoff": 0,
                 "checkpoint_sha256": sha_file(ckpt)}
            report.write_text(json.dumps({"policy": p}), encoding="utf-8")
            self.assertEqual(load_policy(report, ckpt), p)
            ckpt.write_bytes(b"b")
            with self.assertRaises(ValueError):
                load_policy(report, ckpt)
