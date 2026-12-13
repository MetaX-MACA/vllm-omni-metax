# SPDX-License-Identifier: Apache-2.0
"""Dispatch tests using real CPU tensors and a stand-in for the native operator."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

PATH = Path(__file__).resolve().parents[2] / "src/vllm_omni_metax/patches/h3_vsa_patch.py"
SPEC = importlib.util.spec_from_file_location("_h3_vsa_test", PATH)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class TestH3VSA(unittest.TestCase):
    def setUp(self):
        self.resolve = Mock(return_value="fastvideo")
        self.fallback = Mock(return_value=object())
        self.module = SimpleNamespace(
            resolve_block_sparse_provider=self.resolve,
            block_sparse_attn_bshd=self.fallback,
        )
        self.vsa = Mock()
        self.indices = torch.tensor([[[[0, 1], [1, -1]], [[1, -1], [-1, -1]]]], dtype=torch.int32)
        self.counts = torch.tensor([[[2, 1], [1, 0]]], dtype=torch.int32)
        self.convert = Mock(return_value=(self.indices, self.counts))
        self.maps = torch.tensor([[[[1, 1], [0, 1]], [[0, 1], [0, 0]]]], dtype=torch.bool)
        self.sizes = torch.tensor([64, 64], dtype=torch.int32)
        self.qkv = tuple(torch.randn(1, 128, 2, 128, dtype=torch.bfloat16) for _ in range(3))
        adapter._install(self.module, self.vsa, self.convert)

    def native(self):
        with patch.object(adapter, "_can_use_native", return_value=True):
            return self.module.resolve_block_sparse_provider(
                "auto", "bf16", torch.device("cuda:1"), torch.bfloat16, 128
            )

    def run_forward(self, provider, sizes):
        return self.module.block_sparse_attn_bshd(
            *self.qkv, self.maps, sizes, 0.125, provider=provider, precision="bf16"
        )

    def test_matches_layout_routes_and_scale(self):
        original = self.module.block_sparse_attn_bshd
        adapter._install(self.module, self.vsa, self.convert)
        self.assertIs(original, self.module.block_sparse_attn_bshd)
        expected = torch.randn(1, 2, 128, 128, dtype=torch.bfloat16)
        self.vsa.vsa_forward.return_value = (expected, None)
        output = self.run_forward(self.native(), self.sizes)
        self.convert.assert_called_once_with(self.maps)
        args, kwargs = self.vsa.vsa_forward.call_args
        for actual, source in zip(args[:3], self.qkv, strict=True):
            self.assertTrue(actual.is_contiguous())
            torch.testing.assert_close(actual, source.transpose(1, 2))
        self.assertIs(args[3], self.indices)
        self.assertIs(args[4], self.counts)
        self.assertEqual(args[5], 64)
        self.assertEqual(kwargs, dict(scale=0.125, check=False))
        torch.testing.assert_close(output, expected.transpose(1, 2))
        self.assertTrue(output.is_contiguous())
        self.fallback.assert_not_called()

    def test_ragged_or_missing_tiles_use_original_auto(self):
        for sizes in (None, torch.tensor([64, 63]), torch.tensor([0, 64])):
            result = self.run_forward(self.native(), sizes)
            self.assertIs(result, self.fallback.return_value)
            self.assertIs(self.fallback.call_args.args[4], sizes)
            self.assertEqual(self.fallback.call_args.kwargs["provider"], "fastvideo")
            self.assertEqual(self.resolve.call_args.args[0], "auto")
        self.convert.assert_not_called()
        self.vsa.vsa_forward.assert_not_called()

    def test_explicit_providers_and_precision(self):
        for provider, precision in (("flashinfer", "bf16"), ("fastvideo", "bf16"), ("auto", "sage")):
            args = (provider, precision, torch.device("cuda:1"), torch.bfloat16, 128)
            with patch.object(adapter, "_can_use_native") as probe:
                self.assertEqual(self.module.resolve_block_sparse_provider(*args), "fastvideo")
                probe.assert_not_called()
            self.resolve.assert_called_with(*args)
        self.run_forward("fastvideo", self.sizes)
        self.fallback.assert_called_once()
        self.vsa.vsa_forward.assert_not_called()

    def test_unsupported_inputs_do_not_probe(self):
        for dev, dtype, size in (
            ("cpu", torch.bfloat16, 128),
            ("cuda", torch.float16, 128),
            ("cuda", torch.bfloat16, 64),
        ):
            args = ("auto", "bf16", torch.device(dev), dtype, size)
            self.assertEqual(self.module.resolve_block_sparse_provider(*args), "fastvideo")
            self.resolve.assert_called_with(*args)
        self.vsa.is_available.assert_not_called()

    def test_native_error_is_not_retried(self):
        self.vsa.vsa_forward.side_effect = RuntimeError("launch failed")
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            self.run_forward(self.native(), self.sizes)
        self.fallback.assert_not_called()

    def test_capture_and_missing_extension(self):
        args = ("auto", "bf16", torch.device("cuda:1"), torch.bfloat16, 128)
        with patch.object(torch.cuda, "device"), patch.object(torch.cuda, "is_current_stream_capturing") as capture:
            capture.return_value = True
            self.assertEqual(self.module.resolve_block_sparse_provider(*args), "fastvideo")
            self.vsa.is_available.assert_not_called()
            capture.return_value = False
            self.vsa.is_available.return_value = False
            self.assertEqual(self.module.resolve_block_sparse_provider(*args), "fastvideo")
            self.vsa.is_available.assert_called_once_with(args[2])
