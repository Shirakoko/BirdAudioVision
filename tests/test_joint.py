import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from birdvision import gate
from birdvision.align import infonce
from birdvision.fusion import MODES, FusionNet, paired_infonce, train_fusion
from birdvision.joint import fold_splits
from birdvision.joint_eval import COMPARISONS, complete_predictions, paired_intervals
from birdvision.manifest import Species, sha_file
from birdvision.policy import load_policy
from birdvision.predict import classify


class JointTests(unittest.TestCase):
    def test_only_observed_pairs_get_contrastive_gradients(self):
        torch.manual_seed(42)
        x, a = (torch.randn(4, 6, requires_grad=True) for _ in range(2))
        y = torch.tensor([0, 1, 0, 1])
        mask = torch.tensor([[True, True], [True, True], [True, False], [True, True]])
        loss = paired_infonce(x, a, y, mask, .15)
        ids = [0, 1, 3]
        torch.testing.assert_close(loss, infonce(x[ids], a[ids], y[ids], .15))
        loss.backward()
        for grad in (x.grad, a.grad):
            self.assertGreater(grad.abs().sum(), 0)
            self.assertEqual(grad[2].abs().sum(), 0)
        self.assertEqual(paired_infonce(x, a, y * 0, mask, .15), 0)
        self.assertEqual(paired_infonce(x, a, y, mask & False, .15), 0)

    def test_training_zero_weight_and_dropout(self):
        torch.manual_seed(8)
        x, a = torch.randn(18, 8), torch.randn(18, 10)
        y = torch.arange(18) % 3
        species = [Species(i, str(i), str(i)) for i in range(3)]

        def train(dropout, **kw):
            history = []
            model, _ = train_fusion(x, a, y, np.arange(12), np.arange(12, 18), species,
                                    "concat", 4, None, 42, 1, 12, dropout, history=history, **kw)
            return model, history[0]

        original, first = train(.3)
        zero, second = train(.3, contrastive_weight=0)
        self.assertEqual(first["ce"], second["total"])
        for p, q in zip(original.parameters(), zero.parameters(), strict=True):
            torch.testing.assert_close(p, q)
        _, clean = train(0, contrastive_weight=.1)
        _, dropped = train(.99, contrastive_weight=.1)
        self.assertGreater(clean["infonce"], 0)
        self.assertEqual(clean["infonce"], dropped["infonce"])
        self.assertAlmostEqual(dropped["total"], dropped["ce"] + .1 * dropped["infonce"], places=6)
        with self.assertRaises(ValueError):
            train(.3, contrastive_weight=-1)

    def test_grouped_inner_and_outer_folds(self):
        groups = np.repeat(np.arange(100), 2)
        train = np.arange(10, 190)
        held = []
        for fit, val, test in fold_splits(train, groups % 4, groups, 42):
            np.testing.assert_array_equal(np.sort(np.r_[fit, val, test]), train)
            for i, j in ((fit, val), (fit, test), (val, test)):
                self.assertFalse(set(groups[i]) & set(groups[j]))
            held.extend(test)
        np.testing.assert_array_equal(sorted(held), train)

    def test_bootstrap_keeps_seed_matches(self):
        methods = {k for pair in COMPARISONS for k in pair.split("-")}
        a = {k: np.array([True, False, True]) for k in methods}
        a["E5"] = ~a["A"]
        result = paired_intervals([a, {k: ~v for k, v in a.items()}], ["a", "a", "b"])
        self.assertEqual(result["E5-A"]["clusters"], 2)
        self.assertEqual(result["E5-A"]["cluster_bootstrap_95"], [0, 0])


class GateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.model = FusionNet(8, 10, 4, 3, "concat").eval()
        self.temp = dict.fromkeys(MODES, 1.)
        self.x, self.a = torch.randn(12, 8), torch.randn(12, 10)
        self.inputs, _ = gate.gate_inputs(self.model, self.x, self.a, self.temp)
        self.policy = gate.fit_gate(self.inputs, np.arange(12) % 3)
        self.stored = {"track": "instance", "temperature": self.temp, "names": ["a", "b", "c"],
                       "model": {"image_dim": 8, "audio_dim": 10}}

    def test_batch_matches_single_cli_and_bypasses_unpaired(self):
        p, alpha = gate.mix(self.inputs, self.policy)
        self.assertTrue(((alpha >= 0) & (alpha <= 1)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)
        x, a = self.x[0].numpy(), self.a[0].numpy()
        result = classify(self.model, self.stored, x, a, policy=self.policy)
        self.assertAlmostEqual(result["decision"]["fusion_weight"], alpha[0], places=4)
        np.testing.assert_allclose([v["probability"] for v in result["predictions"]],
                                   np.sort(p[0])[::-1], atol=1e-5)
        for args in ({"image": x}, {"audio": a}):
            base = classify(self.model, self.stored, **args)
            gated = classify(self.model, self.stored, **args, policy=self.policy)
            self.assertEqual(gated["predictions"], base["predictions"])
            self.assertNotIn("fusion_weight", gated["decision"])

    def test_constant_features_and_extreme_log_probs(self):
        x = np.zeros((2, 6))
        li = np.array([[0., -1000.], [-1000., 0.]])
        inputs = (x, li, li[::-1])
        policy = gate.fit_gate(inputs, np.zeros(2, dtype=int))
        gate.validate_gate(policy)
        p, _ = gate.mix(inputs, policy)
        np.testing.assert_allclose(p, .5)
        with self.assertRaises(ValueError):
            gate.validate_gate(dict(policy, scale=[0.] * 6))

    def test_inference_controls_share_image_predictions_for_silent_clips(self):
        from types import SimpleNamespace

        x, image, fusion = self.inputs
        constant = gate.fit_gate((np.zeros_like(x), image, fusion), np.arange(12) % 3)
        fixed, alpha = gate.mix(self.inputs, constant)
        np.testing.assert_allclose(alpha, alpha[0])
        adaptive, _ = gate.mix(self.inputs, self.policy)
        sound = np.arange(12) % 3 != 0
        data = SimpleNamespace(image=self.x, audio=self.a, sound=sound,
                               test=np.arange(12), species=self.stored["names"])
        controls = (np.exp(image), fixed, adaptive)
        full = complete_predictions(data, self.model, self.temp, [p[sound] for p in controls])
        for output, paired in zip(full, controls, strict=True):
            np.testing.assert_allclose(output[sound], paired[sound])
            np.testing.assert_allclose(output[~sound], np.exp(image[~sound]), atol=1e-6)

    def test_bound_gate_rejects_changed_model_and_feature_order(self):
        with TemporaryDirectory() as tmp:
            model, report = Path(tmp) / "model", Path(tmp) / "gate.json"
            model.write_bytes(b"model")
            self.policy["checkpoint_sha256"] = sha_file(model)
            report.write_text(json.dumps({"policy": self.policy}), encoding="utf-8")
            self.assertEqual(load_policy(report, model), self.policy)
            model.write_bytes(b"different")
            with self.assertRaises(ValueError):
                load_policy(report, model)
            with self.assertRaises(ValueError):
                gate.validate_gate(dict(self.policy, features=list(reversed(gate.FEATURES))))
