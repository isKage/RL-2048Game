"""Architecture tests for the FC-CNN + Global Embedding network.

Structure (Wang & Matsuzaki, 2022; channels-first PyTorch):

    value (B,16,4,4) + position (B,8,4,4) -> concat (B,24,4,4) -> flatten 384
    -> Linear(384,32)+ReLU -> Linear(32,128)+Sigmoid -> reshape (B,8,4,4)
    -> concat with value -> (B,24,4,4)
    -> Conv(24,256,2) (B,256,3,3) -> Conv(256,512,2) (B,512,2,2)
    -> flatten (B,2048) -> Linear(2048,1024) -> Linear(1024,256) -> head

Parameter counts: 2,927,009 (output_dim=1) and 2,927,780 (output_dim=4).
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.encoding import encode_exponents_batch
from src.deep_rl.models import (
    FCCNNGlobal,
    count_parameters,
    initialize_truncated_normal,
)

MODULE_NAMES = (
    "global_fc1",
    "global_fc2",
    "reshape",
    "conv1",
    "conv2",
    "dense1",
    "dense2",
    "head",
)


def _capture(model, value, position):
    """Run one forward pass and capture sub-module output shapes / tensors."""
    shapes = {}
    tensors = {}
    pre_shapes = {}
    handles = []

    def _make_hook(name):
        def _hook(module, inputs, output):
            shapes[name] = tuple(output.shape)
            tensors[name] = output.detach().clone()

        return _hook

    def _make_pre_hook(name):
        def _pre_hook(module, inputs):
            pre_shapes[name] = tuple(inputs[0].shape)
            if name == "conv1":
                tensors["_conv1_input"] = inputs[0].detach().clone()
            if name == "dense1":
                tensors["_dense1_input"] = inputs[0].detach().clone()

        return _pre_hook

    for name in MODULE_NAMES:
        handles.append(getattr(model, name).register_forward_hook(_make_hook(name)))
    for name in ("global_fc1", "conv1", "dense1"):
        handles.append(
            getattr(model, name).register_forward_pre_hook(_make_pre_hook(name))
        )
    try:
        with torch.no_grad():
            model(value, position)
    finally:
        for handle in handles:
            handle.remove()
    return shapes, tensors, pre_shapes


class TestFCCNNGlobalShapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(20261216)
        cls.model1 = FCCNNGlobal(1)
        cls.model4 = FCCNNGlobal(4)
        cls.model1.eval()
        cls.model4.eval()
        exps = np.random.default_rng(7).integers(0, 16, size=(3, 4, 4))
        value, position = encode_exponents_batch(exps)
        cls.value = torch.from_numpy(value)
        cls.position = torch.from_numpy(position)
        cls.batch = cls.value.shape[0]

    # -- output shapes ----------------------------------------------------- #

    def test_scalar_head_output_shape(self):
        for batch in (self.batch, 1):
            with self.subTest(batch=batch):
                with torch.no_grad():
                    out = self.model1(self.value[:batch], self.position[:batch])
                self.assertEqual(tuple(out.shape), (batch, 1))
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.isfinite(out).all())

    def test_four_action_head_output_shape(self):
        for batch in (self.batch, 1):
            with self.subTest(batch=batch):
                with torch.no_grad():
                    out = self.model4(self.value[:batch], self.position[:batch])
                self.assertEqual(tuple(out.shape), (batch, 4))
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.isfinite(out).all())

    def test_intermediate_shapes_via_forward_hooks(self):
        batch = self.batch
        for model in (self.model1, self.model4):
            with self.subTest(output_dim=model.output_dim):
                shapes, _, pre_shapes = _capture(model, self.value, self.position)
                expected = {
                    "global_fc1": (batch, 32),
                    "global_fc2": (batch, 128),
                    "reshape": (batch, 8, 4, 4),
                    "conv1": (batch, 256, 3, 3),
                    "conv2": (batch, 512, 2, 2),
                    "dense1": (batch, 1024),
                    "dense2": (batch, 256),
                    "head": (batch, model.output_dim),
                }
                self.assertEqual(shapes, expected)
                self.assertEqual(pre_shapes["global_fc1"], (batch, 384))
                self.assertEqual(pre_shapes["conv1"], (batch, 24, 4, 4))
                self.assertEqual(pre_shapes["dense1"], (batch, 2048))
                # the 2048-wide flatten is exactly the conv2 activation
                conv2_out = expected["conv2"]
                self.assertEqual(
                    conv2_out[1] * conv2_out[2] * conv2_out[3], 2048
                )

    def test_global_embedding_is_concatenated_with_original_value(self):
        shapes, tensors, _ = _capture(self.model4, self.value, self.position)
        self.assertEqual(shapes["reshape"], (self.batch, 8, 4, 4))
        conv1_input = tensors["_conv1_input"]
        self.assertEqual(tuple(conv1_input.shape), (self.batch, 24, 4, 4))
        # channels 0..15 are the untouched raw value tensor
        torch.testing.assert_close(conv1_input[:, :16], self.value)
        # channels 16..23 are sigmoid(global_fc2) reshaped to (B,8,4,4)
        embedding = torch.sigmoid(tensors["global_fc2"]).reshape(self.batch, 8, 4, 4)
        torch.testing.assert_close(conv1_input[:, 16:], embedding)
        torch.testing.assert_close(tensors["reshape"], embedding)
        # sigmoid output is bounded in (0, 1)
        self.assertTrue((embedding > 0.0).all() and (embedding < 1.0).all())

    def test_dense1_input_is_flattened_conv2_activation(self):
        _, tensors, _ = _capture(self.model1, self.value, self.position)
        dense1_input = tensors["_dense1_input"]
        self.assertEqual(tuple(dense1_input.shape), (self.batch, 2048))
        # the hooks on conv1/conv2 capture the raw Conv2d outputs (the ReLU is
        # applied outside the module in forward), so apply the ReLU here
        torch.testing.assert_close(
            dense1_input, torch.relu(tensors["conv2"]).reshape(self.batch, -1)
        )

    # -- static structure -------------------------------------------------- #

    def test_weight_shapes_and_input_dimensions(self):
        expected_weights = {
            "global_fc1": (32, 384),
            "global_fc2": (128, 32),
            "conv1": (256, 24, 2, 2),
            "conv2": (512, 256, 2, 2),
            "dense1": (1024, 2048),
            "dense2": (256, 1024),
            "head": (1, 256),
        }
        for model in (self.model1, self.model4):
            with self.subTest(output_dim=model.output_dim):
                for name, shape in expected_weights.items():
                    if name == "head":
                        shape = (model.output_dim, 256)
                    with self.subTest(layer=name):
                        self.assertEqual(
                            tuple(getattr(model, name).weight.shape), shape
                        )
                self.assertEqual(model.global_fc1.in_features, 384)
                self.assertEqual(model.global_fc1.out_features, 32)
                self.assertEqual(model.global_fc2.in_features, 32)
                self.assertEqual(model.global_fc2.out_features, 128)
                self.assertEqual(model.conv1.in_channels, 24)
                self.assertEqual(model.conv1.out_channels, 256)
                self.assertEqual(model.conv1.kernel_size, (2, 2))
                self.assertEqual(model.conv1.stride, (1, 1))
                self.assertEqual(model.conv1.padding, (0, 0))
                self.assertEqual(model.conv2.in_channels, 256)
                self.assertEqual(model.conv2.out_channels, 512)
                self.assertEqual(model.conv2.kernel_size, (2, 2))
                self.assertEqual(model.conv2.stride, (1, 1))
                self.assertEqual(model.conv2.padding, (0, 0))
                self.assertEqual(model.dense1.in_features, 2048)
                self.assertEqual(model.dense1.out_features, 1024)
                self.assertEqual(model.dense2.in_features, 1024)
                self.assertEqual(model.dense2.out_features, 256)
                self.assertEqual(model.head.in_features, 256)
                self.assertEqual(model.head.out_features, model.output_dim)
                self.assertEqual(tuple(model.reshape.unflattened_size), (8, 4, 4))
                self.assertIsInstance(model.reshape, nn.Unflatten)
        self.assertEqual(tuple(self.model4.head.bias.shape), (4,))
        self.assertEqual(tuple(self.model1.head.bias.shape), (1,))

    def test_parameter_counts(self):
        self.assertEqual(count_parameters(self.model1), 2_927_009)
        self.assertEqual(count_parameters(self.model4), 2_927_780)
        self.assertEqual(
            count_parameters(self.model4) - count_parameters(self.model1), 771
        )
        self.assertEqual(count_parameters(self.model1, trainable_only=False), 2_927_009)
        self.assertEqual(count_parameters(self.model4, trainable_only=False), 2_927_780)
        # 771 = 3 extra head weights (256 each) + 3 extra head biases
        head1 = self.model1.head.weight.numel() + self.model1.head.bias.numel()
        head4 = self.model4.head.weight.numel() + self.model4.head.bias.numel()
        self.assertEqual(head1, 257)
        self.assertEqual(head4, 1_028)
        self.assertEqual(head4 - head1, 771)

    def test_parameter_breakdown(self):
        expected_common = {
            "global_fc1": 384 * 32 + 32,
            "global_fc2": 32 * 128 + 128,
            "reshape": 0,
            "conv1": 24 * 256 * 2 * 2 + 256,
            "conv2": 256 * 512 * 2 * 2 + 512,
            "dense1": 2048 * 1024 + 1024,
            "dense2": 1024 * 256 + 256,
        }
        b1 = self.model1.parameter_breakdown()
        b4 = self.model4.parameter_breakdown()
        self.assertEqual(set(b1), set(expected_common) | {"head"})
        for name, count in expected_common.items():
            self.assertEqual(b1[name], count, msg=name)
            self.assertEqual(b4[name], count, msg=name)
        self.assertEqual(b1["head"], 257)
        self.assertEqual(b4["head"], 1_028)
        self.assertEqual(sum(b1.values()), 2_927_009)
        self.assertEqual(sum(b4.values()), 2_927_780)
        self.assertEqual(
            sum(p.numel() for p in self.model1.parameters()), 2_927_009
        )

    def test_architecture_summary_is_consistent_and_json_serialisable(self):
        for model, expected_count in (
            (self.model1, 2_927_009),
            (self.model4, 2_927_780),
        ):
            with self.subTest(output_dim=model.output_dim):
                summary = model.architecture_summary()
                self.assertIsInstance(summary, dict)
                self.assertEqual(summary["class"], "FCCNNGlobal")
                self.assertEqual(summary["output_dim"], model.output_dim)
                self.assertEqual(summary["input"], {"value": [16, 4, 4], "position": [8, 4, 4]})
                emb = summary["global_embedding"]
                self.assertEqual(emb["flatten_dim"], 384)
                self.assertEqual(emb["fc_dims"], [32, 128])
                self.assertEqual(emb["reshape"], [8, 4, 4])
                self.assertEqual(emb["concat_with_value_channels"], 24)
                self.assertEqual(summary["dense"], [1024, 256])
                self.assertEqual(summary["head_out"], model.output_dim)
                self.assertEqual(summary["parameter_count"], expected_count)
                self.assertEqual(summary["parameter_breakdown"], model.parameter_breakdown())
                self.assertEqual(summary["initialization"]["std"], 0.1)
                self.assertEqual(summary["initialization"]["truncate_sigma"], 2.0)
                # must be usable in config_resolved.yaml / run_summary.json
                json.dumps(summary)

    # -- initialisation ---------------------------------------------------- #

    def test_initialization_is_truncated_normal_within_two_sigma(self):
        torch.manual_seed(12345)
        model = FCCNNGlobal(1)
        values = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
        self.assertLessEqual(values.abs().max().item(), 0.2 + 1e-6)
        self.assertGreater(values.abs().max().item(), 0.15)  # actually spread out
        mean = values.mean().item()
        std = values.std(unbiased=False).item()
        self.assertLess(abs(mean), 0.005)
        # truncated at +/- 2 sigma: theoretical std ~ 0.088 for sigma=0.1
        self.assertGreater(std, 0.075)
        self.assertLess(std, 0.105)
        # every individual trainable parameter tensor passes the same bound
        for name, param in model.named_parameters():
            with self.subTest(param=name):
                self.assertLessEqual(param.detach().abs().max().item(), 0.2 + 1e-6)

    def test_reset_parameters_reinitialises_with_same_constraints(self):
        torch.manual_seed(999)
        model = FCCNNGlobal(4)
        before = torch.cat([p.detach().reshape(-1).clone() for p in model.parameters()])
        self.assertLessEqual(before.abs().max().item(), 0.2 + 1e-6)

        model.reset_parameters()
        after = torch.cat([p.detach().reshape(-1).clone() for p in model.parameters()])
        self.assertLessEqual(after.abs().max().item(), 0.2 + 1e-6)
        self.assertFalse(torch.allclose(before, after))
        self.assertGreater(after.std(unbiased=False).item(), 0.075)
        self.assertLess(after.std(unbiased=False).item(), 0.105)

        # custom bounds: std=0.05 with 2 sigma -> |param| <= 0.1
        model.reset_parameters(std=0.05, truncate_sigma=2.0)
        custom = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
        self.assertLessEqual(custom.abs().max().item(), 0.1 + 1e-6)
        self.assertGreater(custom.abs().max().item(), 0.07)
        # back to defaults
        model.reset_parameters()
        again = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
        self.assertLessEqual(again.abs().max().item(), 0.2 + 1e-6)

    def test_initialize_truncated_normal_helper(self):
        torch.manual_seed(5)
        linear = nn.Linear(64, 64)
        initialize_truncated_normal(linear, mean=0.0, std=0.1, truncate_sigma=2.0)
        all_values = torch.cat(
            [linear.weight.detach().reshape(-1), linear.bias.detach().reshape(-1)]
        )
        self.assertLessEqual(all_values.abs().max().item(), 0.2 + 1e-6)
        self.assertGreater(all_values.abs().max().item(), 0.13)
        self.assertLess(abs(all_values.mean().item()), 0.01)
        self.assertGreater(all_values.std(unbiased=False).item(), 0.07)
        self.assertLess(all_values.std(unbiased=False).item(), 0.11)

        torch.manual_seed(5)
        linear2 = nn.Linear(32, 32)
        initialize_truncated_normal(linear2, std=0.05, truncate_sigma=1.0)
        vals2 = torch.cat(
            [linear2.weight.detach().reshape(-1), linear2.bias.detach().reshape(-1)]
        )
        self.assertLessEqual(vals2.abs().max().item(), 0.05 + 1e-6)

        with self.assertRaises(ValueError):
            initialize_truncated_normal(nn.Linear(2, 2), std=0.0)
        with self.assertRaises(ValueError):
            initialize_truncated_normal(nn.Linear(2, 2), truncate_sigma=0.0)

    def test_invalid_configuration_raises(self):
        for bad_dim in (0, 2, 3, -1, 5):
            with self.subTest(output_dim=bad_dim):
                with self.assertRaises(ValueError):
                    FCCNNGlobal(bad_dim)
        with self.assertRaises(ValueError):
            FCCNNGlobal(1, tile_channels=8)
        with self.assertRaises(ValueError):
            FCCNNGlobal(1, position_channels=4)
        with self.assertRaises(ValueError):
            FCCNNGlobal(1, global_fc_dims=(32,))
        with self.assertRaises(ValueError):
            FCCNNGlobal(1, conv_channels=(256,))
        with self.assertRaises(ValueError):
            FCCNNGlobal(1, dense_dims=(1024,))

    # -- input validation -------------------------------------------------- #

    def test_forward_rejects_wrong_channels(self):
        bad_value = torch.zeros(self.batch, 15, 4, 4)
        with self.assertRaises(ValueError):
            self.model1(bad_value, self.position)
        bad_position = torch.zeros(self.batch, 7, 4, 4)
        with self.assertRaises(ValueError):
            self.model1(self.value, bad_position)
        both_wrong = torch.zeros(self.batch, 17, 4, 4)
        with self.assertRaises(ValueError):
            self.model4(both_wrong, self.position)

    def test_forward_rejects_batch_size_mismatch(self):
        small_position = self.position[:2]
        with self.assertRaises(ValueError):
            self.model1(self.value, small_position)
        with self.assertRaises(ValueError):
            self.model4(self.value, small_position)
        with self.assertRaises(ValueError):
            self.model4(self.value[:1], self.position[:2])

    def test_forward_rejects_non_4d_inputs(self):
        with self.assertRaises(ValueError):
            self.model1(torch.zeros(self.batch, 16, 4), self.position)
        with self.assertRaises(ValueError):
            self.model1(self.value, torch.zeros(self.batch, 8, 4))
        with self.assertRaises(ValueError):
            self.model1(self.value.reshape(-1), self.position.reshape(-1))


if __name__ == "__main__":
    unittest.main()
