"""Unit tests for matlmul.py."""

import argparse
import csv
import functools
import json
import math
import os
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks import cli
from accelerator_microbenchmarks.benchmarks import matmul
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.kernels import quantized_matmul
from accelerator_microbenchmarks.tests import test_report_utils
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

# Set CPU backend for fast testing without TPU requirements
jax.config.update("jax_platform_name", "cpu")


class GeneralizedGemmBenchmarkTest(parameterized.TestCase):
  """Unit tests for Generalized GEMM benchmark."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()
    self.addCleanup(self._platform_patcher.stop)
    self.mock_mesh = jax.sharding.Mesh(
        np.array(jax.devices()), axis_names=("device",)
    )

  def _setup_benchmark(self, **kwargs):
    params = {
        "m": 64,
        "k": 64,
        "n": 64,
        "in_dtype": "bfloat16",
        "out_dtype": "bfloat16",
    }
    params.update(kwargs)
    config = matmul.GemmParams(**params)
    self.bm = matmul.GeneralizedGemmBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.bm.setup()

  def test_benchmark_registered(self):
    """Test that the benchmark is properly registered."""
    bm_class = registry.benchmark_registry.get_benchmark("gemm")
    self.assertEqual(bm_class, matmul.GeneralizedGemmBenchmark)

  def test_generate_inputs(self):
    """Test generating inputs without scaling factors."""
    self._setup_benchmark()
    inputs = self.bm.generate_inputs()
    self.assertLen(inputs, 4)
    a, b = inputs[0], inputs[1]
    self.assertEqual(a.shape, (64, 64))
    self.assertEqual(b.shape, (64, 64))
    self.assertEqual(a.dtype, jnp.bfloat16)
    self.assertEqual(b.dtype, jnp.bfloat16)

  def test_generate_inputs_with_scaling_factors(self):
    """Test generating inputs with scaling factors."""
    self._setup_benchmark(use_scaling_factors=True)
    inputs = self.bm.generate_inputs()
    self.assertLen(inputs, 4)
    a, b, sf0, sf1 = inputs
    self.assertEqual(a.shape, (64, 64))
    self.assertEqual(b.shape, (64, 64))
    self.assertEqual(sf0.shape, (64, 1))
    self.assertEqual(sf1.shape, (1, 64))
    self.assertEqual(a.dtype, jnp.bfloat16)
    self.assertEqual(b.dtype, jnp.bfloat16)
    self.assertEqual(sf0.dtype, jnp.float32)
    self.assertEqual(sf1.dtype, jnp.float32)

  def test_replicated_normal_passes_key_as_host_array(self):
    """The PRNG key reaches the jitted sampler as a host array.

    Every input has to arrive via the host->device path, including the key,
    so that no data moves between devices during input generation.
    """
    self._setup_benchmark()
    seen = {}
    real_jit = jax.jit

    def capturing_jit(fn, **kwargs):
      jitted = real_jit(fn, **kwargs)

      def call(key, *args):
        seen["key"] = key
        return jitted(key, *args)

      return call

    with mock.patch.object(jax, "jit", side_effect=capturing_jit):
      out = self.bm._replicated_normal(
          jax.random.PRNGKey(3), (8, 8), jnp.float32
      )
    self.assertIsInstance(seen["key"], np.ndarray)
    self.assertTrue(out.sharding.is_fully_replicated)
    np.testing.assert_array_equal(
        np.asarray(out),
        np.asarray(jax.random.normal(jax.random.PRNGKey(3), (8, 8))),
    )

  def test_generate_inputs_replicated_on_every_device_without_device_put(
      self,
  ):
    """Operands are generated on every local device, not broadcast from one.

    They must be replicated, identical on each device, match eager sampling
    with the same key, and use no cross-device `jax.device_put`.
    """
    self._setup_benchmark(seed=7, use_scaling_factors=True, beta=1.0)
    with mock.patch.object(
        jax, "device_put", wraps=jax.device_put
    ) as device_put:
      inputs = self.bm.generate_inputs()
    device_put.assert_not_called()
    self.assertLen(inputs, 5)
    for arr in inputs:
      self.assertTrue(arr.sharding.is_fully_replicated)
      self.assertEqual(
          set(arr.sharding.device_set), set(self.mock_mesh.devices.flat)
      )
      self.assertLen(arr.addressable_shards, len(self.mock_mesh.devices.flat))
      first = np.asarray(arr.addressable_shards[0].data)
      for shard in arr.addressable_shards[1:]:
        np.testing.assert_array_equal(np.asarray(shard.data), first)

    key = jax.random.PRNGKey(7)
    k1, _, _, _, k5 = jax.random.split(key, 5)
    np.testing.assert_array_equal(
        np.asarray(inputs[0]),
        np.asarray(jax.random.normal(k1, (64, 64)).astype(jnp.bfloat16)),
    )
    np.testing.assert_array_equal(
        np.asarray(inputs[4]),
        np.asarray(jax.random.normal(k5, (64, 64)).astype(jnp.bfloat16)),
    )

  def test_reset_data_reuses_inputs(self):
    """Inputs are generated once and reused across timed runs."""
    self._setup_benchmark()
    inputs = self.bm.generate_inputs()
    for new, old in zip(self.bm.reset_data(*inputs), inputs, strict=True):
      self.assertIs(new, old)

  def test_run_op(self):
    """Test run op without scaling factors."""
    self._setup_benchmark()
    inputs = self.bm.generate_inputs()
    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (64, 64))
    self.assertEqual(out.dtype, jnp.bfloat16)

  def test_run_op_with_scaling_factors(self):
    """Test run op with scaling factors."""
    self._setup_benchmark(use_scaling_factors=True)
    inputs = self.bm.generate_inputs()
    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (64, 64))
    self.assertEqual(out.dtype, jnp.bfloat16)

  def test_get_total_bytes(self):
    """Test calculating total bytes."""
    self._setup_benchmark()
    # Read A (64 * 64 * 2), Read B (64 * 64 * 2), Write Out (64 * 64 * 2)
    # 8192 * 3 = 24576
    expected_bytes = 24576.0
    self.assertAlmostEqual(self.bm.get_total_bytes(), expected_bytes)

  def test_get_arithmetic_intensity(self):
    """Test calculating arithmetic intensity."""
    self._setup_benchmark()
    # flops = 2 * 64 * 64 * 64 = 524288
    # bytes = 24576
    # intensity = 524288 / 24576 = 21.333333333333332
    expected_intensity = 524288 / 24576
    self.assertAlmostEqual(
        self.bm.get_arithmetic_intensity(), expected_intensity
    )

  def test_calculate_metrics(self):
    """Test calculating performance metrics."""
    self._setup_benchmark()
    metrics = self.bm.calculate_metrics([1.0, 1.5, 2.0])
    self.assertIn("wall_clock_avg_ms", metrics)
    self.assertIn("wall_clock_tflops_per_device", metrics)
    self.assertIn("total_flops", metrics)
    self.assertIn("intensity", metrics)
    self.assertEqual(metrics["total_flops"], 524288)
    self.assertAlmostEqual(metrics["intensity"], 524288 / 24576)

  def test_is_xprof_op(self):
    """Test that is_xprof_op correctly identifies convolution fusion events."""
    config = matmul.GemmParams(m=128, n=128, k=128)
    self.bm = matmul.GeneralizedGemmBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.assertTrue(
        self.bm.match_xprof_op_fallback(
            {"args": {"hlo_category": "convolution fusion"}}
        )
    )
    self.assertFalse(
        self.bm.match_xprof_op_fallback(
            {"args": {"hlo_category": "other fusion"}}
        )
    )
    self.assertFalse(self.bm.match_xprof_op_fallback({}))

  @parameterized.named_parameters(
      ("normal", False, False, (32, 64), (64, 128)),
      ("transposed_a", True, False, (64, 32), (64, 128)),
      ("transposed_b", False, True, (32, 64), (128, 64)),
      ("both_transposed", True, True, (64, 32), (128, 64)),
  )
  def test_generate_inputs_transposed(
      self, ta, tb, expected_a_shape, expected_b_shape
  ):
    """Test shape generation for transposed inputs with non-square matrices."""
    m, k, n = 32, 64, 128

    params = {
        "m": m,
        "k": k,
        "n": n,
        "in_dtype": "float32",
        "out_dtype": "float32",
        "transpose_a": ta,
        "transpose_b": tb,
    }
    self._setup_benchmark(**params)
    inputs = self.bm.generate_inputs()
    a, b = inputs[0], inputs[1]
    self.assertEqual(
        a.shape,
        expected_a_shape,
        f"Failed a.shape for ta={ta}, tb={tb} using transpose_a={ta}, "
        f"transpose_b={tb}",
    )
    self.assertEqual(
        b.shape,
        expected_b_shape,
        f"Failed b.shape for ta={ta}, tb={tb} using transpose_a={ta}, "
        f"transpose_b={tb}",
    )

  @parameterized.named_parameters(
      ("normal", False, False),
      ("transposed_a", True, False),
      ("transposed_b", False, True),
      ("both_transposed", True, True),
  )
  def test_run_op_transposed(self, ta, tb):
    """Test output shape and numerical correctness for transposed matmuls."""
    m, k, n = 32, 64, 128
    params = {
        "m": m,
        "k": k,
        "n": n,
        "in_dtype": "float32",
        "out_dtype": "float32",
        "transpose_a": ta,
        "transpose_b": tb,
    }
    self._setup_benchmark(**params)
    inputs = self.bm.generate_inputs()
    a, b = inputs[0], inputs[1]
    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (32, 128))

    a_ref = a.T if ta else a
    b_ref = b.T if tb else b
    expected_out = jnp.matmul(a_ref, b_ref)
    np.testing.assert_allclose(out, expected_out, rtol=1e-4, atol=1e-4)

  def test_run_op_transposed_with_scaling_factors(self):
    """Test run op transposed with scaling factors."""
    m, k, n = 32, 64, 128
    params = {
        "m": m,
        "k": k,
        "n": n,
        "in_dtype": "float32",
        "out_dtype": "float32",
        "transpose_a": True,
        "transpose_b": True,
        "use_scaling_factors": True,
    }
    self._setup_benchmark(**params)
    inputs = self.bm.generate_inputs()
    self.assertLen(inputs, 4)
    a, b, sf0, sf1 = inputs[:4]
    self.assertEqual(a.shape, (k, m))
    self.assertEqual(b.shape, (n, k))
    self.assertEqual(sf0.shape, (m, 1))
    self.assertEqual(sf1.shape, (1, n))

    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (m, n))

    expected_out = jnp.matmul(a.T, b.T) * (sf0 @ sf1)
    np.testing.assert_allclose(out, expected_out, rtol=1e-4, atol=1e-4)

  @parameterized.named_parameters(
      (
          "default",
          {},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_False_tb_False_alpha_1.0",
      ),
      (
          "transposed_a",
          {"transpose_a": True},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_True_tb_False_alpha_1.0",
      ),
      (
          "transposed_b",
          {"transpose_b": True},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_False_tb_True_alpha_1.0",
      ),
      (
          "both_transposed",
          {"transpose_a": True, "transpose_b": True},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_True_tb_True_alpha_1.0",
      ),
      (
          "with_alpha_not_equal_to_1",
          {"alpha": 2.0},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_False_tb_False_alpha_2.0",
      ),
      (
          "with_beta",
          {"beta": 2.0},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_False_tb_False_alpha_1.0_beta_2.0",
      ),
      (
          "with_scaling_factors",
          {"use_scaling_factors": True},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_False_tb_False_alpha_1.0_sf",
      ),
      (
          "with_beta_and_scaling_factors",
          {"beta": 1.5, "use_scaling_factors": True},
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_False_tb_False_alpha_1.0_beta_1.5_sf",
      ),
      (
          "all_options",
          {
              "transpose_a": True,
              "transpose_b": True,
              "alpha": 0.5,
              "beta": 1.5,
              "use_scaling_factors": True,
          },
          "m_32_k_64_n_128_bfloat16_to_bfloat16_ta_True_tb_True_alpha_0.5_beta_1.5_sf",
      ),
      (
          "fp8_explicit_matching_rhs_dtype",
          {"in_dtype": "float8_e4m3fn", "rhs_dtype": "float8_e4m3fn"},
          "m_32_k_64_n_128_float8_e4m3fn_to_bfloat16_ta_False_tb_False_alpha_1.0",
      ),
      (
          "fp8_int4_mixed_rhs_dtype",
          {"in_dtype": "float8_e4m3fn", "rhs_dtype": "int4"},
          "m_32_k_64_n_128_float8_e4m3fn_to_bfloat16_ta_False_tb_False_alpha_1.0_rhs_int4",
      ),
  )
  def test_get_run_identifier(self, kwargs_override, expected_identifier):
    """Test run identifier formatting across various configuration options."""
    params = {
        "m": 32,
        "k": 64,
        "n": 128,
        "in_dtype": "bfloat16",
        "out_dtype": "bfloat16",
    }
    params.update(kwargs_override)
    self._setup_benchmark(**params)
    self.assertEqual(self.bm.get_run_identifier(), expected_identifier)

  @parameterized.named_parameters(
      ("no_scaling_factors_alpha_1", False, 1.0),
      ("scaling_factors_alpha_1", True, 1.0),
      ("no_scaling_factors_alpha_2", False, 2.0),
      ("scaling_factors_alpha_2", True, 2.0),
  )
  def test_run_op_with_alpha_scaling_factor(self, use_scaling_factors, alpha):
    """Test run op with scalar multiplier alpha and scaling factors."""
    m, k, n = 32, 64, 128
    params = {
        "m": m,
        "k": k,
        "n": n,
        "in_dtype": "float32",
        "out_dtype": "float32",
        "use_scaling_factors": use_scaling_factors,
        "alpha": alpha,
    }
    self._setup_benchmark(**params)
    inputs = self.bm.generate_inputs()
    a, b = inputs[0], inputs[1]
    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (m, n))

    expected_out = alpha * jnp.matmul(a, b)
    if use_scaling_factors:
      sf0, sf1 = inputs[2], inputs[3]
      expected_out = expected_out * (sf0 @ sf1)
    np.testing.assert_allclose(out, expected_out, rtol=1e-4, atol=1e-4)

  def test_calculate_metrics_with_alpha(self):
    """Test FLOPs and arithmetic intensity calculation when alpha != 1.0."""
    self._setup_benchmark(alpha=0.5)
    # m=64, k=64, n=64
    # base_flops = 2 * 64 * 64 * 64 = 524288
    # alpha_flops = 64 * 64 = 4096
    # total_flops = 528384
    # bytes = 24576
    # intensity = 528384 / 24576 = 21.5
    metrics = self.bm.calculate_metrics([1.0, 1.5, 2.0])
    self.assertEqual(metrics["total_flops"], 528384)
    self.assertAlmostEqual(metrics["intensity"], 528384 / 24576)
    self.assertAlmostEqual(self.bm.get_arithmetic_intensity(), 528384 / 24576)

  def test_calculate_metrics_with_scaling_factors(self):
    """Test FLOPs and arithmetic intensity calculation when use_scaling_factors=True."""
    self._setup_benchmark(use_scaling_factors=True)
    # m=64, k=64, n=64
    # base_flops = 2 * 64 * 64 * 64 = 524288
    # scaling_flops = 2 * 64 * 64 = 8192
    # total_flops = 532480
    # bytes = 24576 + (64 + 64) * 4 (float32 SF0 and SF1) = 25088
    # intensity = 532480 / 25088
    metrics = self.bm.calculate_metrics([1.0, 1.5, 2.0])
    self.assertEqual(metrics["total_flops"], 532480)
    self.assertAlmostEqual(metrics["intensity"], 532480 / 25088)
    self.assertAlmostEqual(self.bm.get_arithmetic_intensity(), 532480 / 25088)

  def test_generate_inputs_with_accumulator_matrix(self):
    """Test generating inputs with accumulator matrix (beta != 0.0)."""
    self._setup_benchmark(beta=1.0)
    inputs = self.bm.generate_inputs()
    self.assertLen(inputs, 5)
    a, b, sf0, sf1, c = inputs
    self.assertEqual(a.shape, (64, 64))
    self.assertEqual(b.shape, (64, 64))
    self.assertIsNone(sf0)
    self.assertIsNone(sf1)
    self.assertEqual(c.shape, (64, 64))

  def test_run_op_with_accumulator_matrix(self):
    """Test run op with accumulator matrix and beta scaling factor."""
    m, k, n = 32, 64, 128
    params = {
        "m": m,
        "k": k,
        "n": n,
        "in_dtype": "float32",
        "out_dtype": "float32",
        "beta": 2.0,
    }
    self._setup_benchmark(**params)
    inputs = self.bm.generate_inputs()
    a, b, _, _, c = inputs
    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (m, n))

    expected_out = jnp.matmul(a, b) + 2.0 * c
    np.testing.assert_allclose(out, expected_out, rtol=1e-4, atol=1e-4)

  def test_calculate_metrics_with_accumulator_matrix(self):
    """Test FLOPs and bytes calculation when beta != 0.0."""
    self._setup_benchmark(beta=2.0)
    # m=64, k=64, n=64
    # base_flops = 2 * 64 * 64 * 64 = 524288
    # beta_flops (beta != 1.0) = 2 * 64 * 64 = 8192
    # total_flops = 532480
    # bytes = 24576 + (64 * 64 * 2) = 32768
    # intensity = 532480 / 32768 = 16.25
    metrics = self.bm.calculate_metrics([1.0, 1.5, 2.0])
    self.assertEqual(metrics["total_flops"], 532480)
    self.assertEqual(self.bm.get_total_bytes(), 32768.0)
    self.assertAlmostEqual(metrics["intensity"], 532480 / 32768)
    self.assertAlmostEqual(self.bm.get_arithmetic_intensity(), 532480 / 32768)

  def test_format_benchmark_table(self):
    """Tests formatting of GEMM benchmark tables."""
    res = base.BenchmarkResult(
        metadata=base.BenchmarkMetadata(
            benchmark_name="GeneralizedGemmBenchmark",
            test_name="GeneralizedGemmBenchmark_test",
            start_time="2026-08-18T10:00:00",
            end_time="2026-08-18T10:01:00",
            params={
                "in_dtype": "bfloat16",
                "rhs_dtype": "bfloat16",
                "out_dtype": "float32",
                "m": 4096,
                "k": 2048,
                "n": 8192,
                "transpose_a": True,
                "transpose_b": False,
                "alpha": 1.5,
                "beta": 0.5,
                "use_scaling_factors": True,
            },
            platform_info=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
            hardware_spec=test_report_utils.DEFAULT_TEST_HARDWARE_SPEC,
        ),
        metrics={
            "total_flops": 137438953472.0,
            "wall_clock_tflops_per_device": 331.25,
            "wall_clock_tflops_per_chip": 662.50,
            "xprof_tflops_per_device": 340.00,
            "xprof_tflops_per_chip": 680.00,
            "wall_clock_p50_ms": 0.4200,
            "xprof_p50_ms": 0.4100,
        },
        timings=base.BenchmarkTimings(
            wall_clock=base.WallClockTimings(durations_ms=[1.0])
        ),
    )
    expected_cols = [
        "in_dtype",
        "rhs_dtype",
        "out_dtype",
        "m",
        "k",
        "n",
        "transpose_a",
        "transpose_b",
        "alpha",
        "beta",
        "use_scaling_factors",
        "total_flops",
        "wall_clock_p50_ms",
        "wall_clock_tflops_per_chip",
        "xprof_p50_ms",
        "xprof_tflops_per_chip",
    ]
    schema_cols = [
        col for col, _ in matmul.GeneralizedGemmBenchmark.REPORT_SCHEMA
    ]
    self.assertEqual(schema_cols, expected_cols)

    df = report.results_to_dataframe([res])
    table = report.format_benchmark_table(
        df,
        schema=matmul.GeneralizedGemmBenchmark.REPORT_SCHEMA,
        title="GeneralizedGemmBenchmark",
    )
    self.assertIn("Benchmark Results (GeneralizedGemmBenchmark)", table)
    for col in expected_cols:
      self.assertIn(col, table)
    self.assertIn("bfloat16", table)
    self.assertIn("float32", table)
    self.assertIn("4096", table)
    self.assertIn("2048", table)
    self.assertIn("8192", table)
    self.assertIn("True", table)
    self.assertIn("False", table)
    self.assertIn("1.5", table)
    self.assertIn("0.5", table)
    self.assertIn("137438953472.00", table)
    self.assertIn("662.50", table)
    self.assertIn("680.00", table)
    self.assertIn("0.4200", table)
    self.assertIn("0.4100", table)

  def test_schema_coverage(self):
    """Verify REPORT_SCHEMA matches output keys and covers all metrics."""
    self._setup_benchmark()
    test_report_utils.assert_schema_matches_output(
        self,
        self.bm,
    )

  def test_gemm_params_default_dtypes(self):
    """Test GemmParams defaults in_dtype and out_dtype to bfloat16 and excludes dtype."""
    # 1. Default instance without explicit dtypes
    params = matmul.GemmParams()
    self.assertFalse(hasattr(params, "dtype"))
    self.assertEqual(params.in_dtype, "bfloat16")
    self.assertEqual(params.out_dtype, "bfloat16")

    # 2. Explicit in_dtype and out_dtype are preserved
    params_custom = matmul.GemmParams(
        in_dtype="float8_e4m3fn", out_dtype="float32"
    )
    self.assertFalse(hasattr(params_custom, "dtype"))
    self.assertEqual(params_custom.in_dtype, "float8_e4m3fn")
    self.assertEqual(params_custom.out_dtype, "float32")

    # 3. Passing dtype raises TypeError
    with self.assertRaises(TypeError):
      matmul.GemmParams(dtype="bfloat16")  # pytype: disable=wrong-keyword-args

  def test_get_compute_dtype(self):
    """Verifies GeneralizedGemmBenchmark.get_compute_dtype returns in_dtype."""
    self._setup_benchmark(in_dtype="float8_e4m3fn", out_dtype="bfloat16")
    self.assertEqual(self.bm.get_compute_dtype(), "float8_e4m3fn")

  @parameterized.named_parameters(
      ("normal", False, (64, 128)),
      ("transposed_b", True, (128, 64)),
  )
  def test_generate_inputs_fp8_int4(self, transpose_b, expected_b_shape):
    """B uses rhs_dtype, C uses out_dtype, and SF0/SF1 ignore transposes."""
    self._setup_benchmark(
        m=32,
        k=64,
        n=128,
        in_dtype="float8_e4m3fn",
        rhs_dtype="int4",
        transpose_a=True,
        transpose_b=transpose_b,
        use_scaling_factors=True,
        beta=1.0,
    )
    a, b, sf0, sf1, c = self.bm.generate_inputs()
    self.assertEqual((a.shape, a.dtype), ((64, 32), jnp.float8_e4m3fn))
    self.assertEqual((b.shape, b.dtype), (expected_b_shape, jnp.int4))
    self.assertEqual((sf0.shape, sf0.dtype), ((32, 1), jnp.float32))
    self.assertEqual((sf1.shape, sf1.dtype), ((1, 128), jnp.float32))
    self.assertEqual((c.shape, c.dtype), ((32, 128), jnp.bfloat16))
    # Integer operands are non-zero and span the int4 range [-7, 7].
    b_values = np.asarray(b).astype(np.int32)
    self.assertTrue(np.all(b_values != 0))
    self.assertEqual(b_values.min(), -7)
    self.assertEqual(b_values.max(), 7)

  @parameterized.named_parameters(
      ("fp8_fp8_to_bf16", "float8_e4m3fn", "float8_e4m3fn", "bfloat16"),
      ("fp8_int4_to_bf16", "float8_e4m3fn", "int4", "bfloat16"),
      ("e5m2_int4_to_f32", "float8_e5m2", "int4", "float32"),
      ("fp8_fp8_to_f32", "float8_e4m3fn", "float8_e4m3fn", "float32"),
  )
  def test_run_op_rescaling_accumulates_in_float32(
      self, in_dtype, rhs_dtype, out_dtype
  ):
    """FP8 and W4A8 outputs match a float32 reference with rescaling."""
    self._setup_benchmark(
        m=32,
        k=64,
        n=128,
        in_dtype=in_dtype,
        rhs_dtype=rhs_dtype,
        out_dtype=out_dtype,
        transpose_b=True,
        use_scaling_factors=True,
    )
    a, b, sf0, sf1 = self.bm.generate_inputs()
    out = self.bm.run_op(a, b, sf0, sf1)
    self.assertEqual(out.dtype, jnp.dtype(out_dtype))
    a_f32 = np.asarray(a).astype(np.float32)
    b_f32 = np.asarray(b).astype(np.float32)
    expected = (a_f32 @ b_f32.T) * (np.asarray(sf0) * np.asarray(sf1))
    rtol = 1e-2 if out_dtype == "bfloat16" else 1e-5
    np.testing.assert_allclose(
        np.asarray(out).astype(np.float32), expected, rtol=rtol, atol=1e-3
    )

  def test_run_op_int8_accumulates_in_int32(self):
    self._setup_benchmark(m=32, k=256, n=16, in_dtype="int8", out_dtype="int32")
    a, b, _, _ = self.bm.generate_inputs()
    out = self.bm.run_op(a, b)
    self.assertEqual(out.dtype, jnp.int32)
    expected = np.asarray(a).astype(np.int32) @ np.asarray(b).astype(np.int32)
    # Products of int8 operands overflow int8 accumulation.
    self.assertGreater(np.abs(expected).max(), 127)
    np.testing.assert_array_equal(np.asarray(out), expected)

  def test_rescaling_is_elementwise_not_matmul(self):
    """Rescaling accumulates in f32 and emits no second dot_general."""
    self._setup_benchmark(in_dtype="float8_e4m3fn", use_scaling_factors=True)
    inputs = self.bm.generate_inputs()
    jit_fn = self.bm._jit_fn  # pylint: disable=protected-access
    hlo = jit_fn.lower(*inputs).as_text()
    self.assertEqual(hlo.count("stablehlo.dot_general"), 1)
    self.assertRegex(hlo, r"dot_general.*-> tensor<64x64xf32>")

  def test_rescaled_int8_accumulates_in_int32(self):
    """Rescaled int8 x int8 GEMMs accumulate in int32 before rescaling."""
    self._setup_benchmark(
        in_dtype="int8", out_dtype="bfloat16", use_scaling_factors=True
    )
    inputs = self.bm.generate_inputs()
    jit_fn = self.bm._jit_fn  # pylint: disable=protected-access
    hlo = jit_fn.lower(*inputs).as_text()
    self.assertRegex(hlo, r"dot_general.*-> tensor<64x64xi32>")
    a, b, sf0, sf1 = inputs
    product = np.asarray(a).astype(np.int32) @ np.asarray(b).astype(np.int32)
    expected = (product.astype(np.float32) * np.asarray(sf0)) * np.asarray(sf1)
    np.testing.assert_allclose(
        np.asarray(self.bm.run_op(*inputs)).astype(np.float32),
        expected,
        rtol=1e-2,
        atol=1e-2,
    )

  @parameterized.named_parameters(
      ("bf16", "bfloat16", "bfloat16", "bfloat16", 64 * 64 * 2 * 3),
      ("fp8", "float8_e4m3fn", "float8_e4m3fn", "bfloat16", 64 * 64 * 4),
      ("fp8_int4", "float8_e4m3fn", "int4", "bfloat16", 64 * 64 * 3.5),
      ("fp4", "float4_e2m1fn", "float4_e2m1fn", "bfloat16", 64 * 64 * 3),
  )
  def test_get_total_bytes_counts_packed_rhs(
      self, in_dtype, rhs_dtype, out_dtype, expected_bytes
  ):
    """Sub-byte operands such as int4 and fp4 count 0.5 bytes per element."""
    self._setup_benchmark(
        in_dtype=in_dtype, rhs_dtype=rhs_dtype, out_dtype=out_dtype
    )
    self.assertEqual(self.bm.get_total_bytes(), expected_bytes)

  def test_get_total_bytes_counts_scaling_factors(self):
    """Rescaled W4A8 decode also reads float32 SF0 (M) and SF1 (N)."""
    m, k, n = 1, 512, 32768
    self._setup_benchmark(
        m=m,
        k=k,
        n=n,
        in_dtype="float8_e4m3fn",
        rhs_dtype="int4",
        use_scaling_factors=True,
    )
    # A (1 B) + packed int4 B (0.5 B) + bfloat16 OUT (2 B) + SF0, SF1 (4 B).
    expected = m * k + k * n * 0.5 + m * n * 2 + (m + n) * 4
    self.assertEqual(self.bm.get_total_bytes(), expected)
    self._setup_benchmark(
        m=m, k=k, n=n, in_dtype="float8_e4m3fn", rhs_dtype="int4"
    )
    self.assertEqual(self.bm.get_total_bytes(), expected - (m + n) * 4)

  @parameterized.named_parameters(
      ("in_dtype_complex64", {"in_dtype": "complex64"}, "complex64"),
      ("in_dtype_bool", {"in_dtype": "bool"}, "bool"),
      ("out_dtype_bool", {"out_dtype": "bool"}, "bool"),
      ("out_dtype_complex64", {"out_dtype": "complex64"}, "complex64"),
      ("rhs_dtype_bool", {"rhs_dtype": "bool"}, "bool"),
      ("rhs_dtype_complex64", {"rhs_dtype": "complex64"}, "complex64"),
  )
  def test_non_numeric_dtypes_are_rejected(self, kwargs, dtype):
    """bool and complex64 dtypes have no bit width for get_total_bytes()."""
    with self.assertRaisesRegex(ValueError, f"Unsupported dtype '{dtype}'"):
      matmul.GemmParams(**kwargs)

  @parameterized.named_parameters(
      ("in_dtype_int64", {"in_dtype": "int64"}, "in_dtype", "int64"),
      ("in_dtype_float64", {"in_dtype": "float64"}, "in_dtype", "float64"),
      ("rhs_dtype_int64", {"rhs_dtype": "int64"}, "rhs_dtype", "int64"),
      ("rhs_dtype_float64", {"rhs_dtype": "float64"}, "rhs_dtype", "float64"),
      ("out_dtype_int64", {"out_dtype": "int64"}, "out_dtype", "int64"),
      ("out_dtype_float64", {"out_dtype": "float64"}, "out_dtype", "float64"),
  )
  def test_64_bit_dtypes_are_rejected(self, kwargs, field, dtype):
    """int64 and float64 are rejected under x64 (no 64-bit TPU MXU path)."""
    with jax.enable_x64(True), self.assertRaisesRegex(
        ValueError, rf"^{field}: Unsupported dtype '{dtype}'\."
    ):
      matmul.GemmParams(**kwargs)

  @parameterized.named_parameters(
      ("uint8", "uint8", 1, 127),
      ("int8", "int8", -127, 127),
  )
  def test_integer_operands_are_nonzero_and_bounded(
      self, in_dtype, min_value, max_value
  ):
    """Integer operands span ±[1, 127] ([1, 127] when unsigned), never 0."""
    self._setup_benchmark(
        m=64, k=128, n=64, in_dtype=in_dtype, out_dtype="int32"
    )
    a, b, _, _ = self.bm.generate_inputs()
    for operand in (a, b):
      values = np.asarray(operand).astype(np.int32)
      self.assertTrue(np.all(values != 0))
      self.assertEqual(values.min(), min_value)
      self.assertEqual(values.max(), max_value)

  def test_run_op_rescaled_fp8_output_adds_scaled_fp8_c(self):
    """Rescaled fp8 output casts C to f32 before beta * C and addition."""
    self._setup_benchmark(
        m=4,
        k=4,
        n=4,
        in_dtype="float8_e4m3fn",
        out_dtype="float8_e4m3fn",
        beta=2.0,
        use_scaling_factors=True,
    )
    a = jnp.full((4, 4), -1.0, dtype=jnp.float8_e4m3fn)
    b = jnp.ones((4, 4), dtype=jnp.float8_e4m3fn)
    sf0 = jnp.full((4, 1), 50.0, dtype=jnp.float32)
    sf1 = jnp.full((1, 4), 2.0, dtype=jnp.float32)
    c = jnp.full((4, 4), 256.0, dtype=jnp.float8_e4m3fn)
    out = self.bm.run_op(a, b, sf0, sf1, c)
    self.assertEqual(out.dtype, jnp.float8_e4m3fn)
    # (-4 * 50 * 2) + (2 * 256) = 112 (exact in fp8; 2 * 256 exceeds fp8 max).
    np.testing.assert_allclose(
        np.asarray(out).astype(np.float32),
        np.full((4, 4), 112.0, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

  def test_run_op_rescales_product_before_adding_c(self):
    """SF0 * SF1 rescales alpha * A @ B but not the unquantized C."""
    self._setup_benchmark(
        m=32,
        k=64,
        n=16,
        in_dtype="float8_e4m3fn",
        out_dtype="float32",
        beta=1.0,
        use_scaling_factors=True,
    )
    a, b, sf0, sf1, c = self.bm.generate_inputs()
    out = self.bm.run_op(a, b, sf0, sf1, c)
    product = np.asarray(a).astype(np.float32) @ np.asarray(b).astype(
        np.float32
    )
    expected = product * (np.asarray(sf0) * np.asarray(sf1)) + np.asarray(c)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5, atol=1e-4)

  def test_run_orchestration_roofline_metrics(self):
    """Verifies end-to-end run emits compute roofline metrics."""
    params = {
        "m": 64,
        "k": 64,
        "n": 64,
        "in_dtype": "bfloat16",
        "out_dtype": "bfloat16",
        "warmup_tries": 1,
        "num_runs": 2,
    }
    config = matmul.GemmParams(**params)
    bm = matmul.GeneralizedGemmBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    result = bm.run()
    self.assertIn("peak_tflops_per_device", result.metrics)
    self.assertIn("roofline_tflops_per_device", result.metrics)
    self.assertIn("peak_hbm_bandwidth_per_device_gb_s", result.metrics)
    self.assertIn("wall_clock_roofline_efficiency_pct", result.metrics)
    self.assertIn("wall_clock_compute_utilization_pct", result.metrics)
    self.assertIn("wall_clock_hbm_bandwidth_per_device_gb_s", result.metrics)
    self.assertIn("wall_clock_hbm_utilization_pct", result.metrics)
    self.assertIn(result.metrics["roofline_bound_by"], ("compute", "hbm"))
    self.assertGreater(result.metrics["roofline_tflops_per_device"], 0.0)
    self.assertGreater(
        result.metrics["peak_hbm_bandwidth_per_device_gb_s"], 0.0
    )
    self.assertGreaterEqual(
        result.metrics["wall_clock_roofline_efficiency_pct"], 0.0
    )

  @parameterized.named_parameters(
      (
          "gemm",
          matmul.GeneralizedGemmBenchmark,
          matmul.GemmParams(m=64, k=64, n=64, in_dtype="bfloat16"),
      ),
      (
          "gemm_throttling",
          matmul.GemmThrottlingBenchmark,
          matmul.GemmThrottlingParams(
              m=64, k=64, n=64, in_dtype="bfloat16", min_duration_s=0.01
          ),
      ),
  )
  def test_roofline_utilization_columns_in_report_files(
      self, benchmark_cls, cfg
  ):
    """Verifies utilization formulas and CSV/JSON export for GEMM benchmarks."""
    hw_spec = system.TPU7X_HARDWARE_SPEC
    bm = benchmark_cls(config=cfg, hardware_spec=hw_spec, mesh=self.mock_mesh)
    metrics = bm.calculate_metrics([2.0, 2.0, 2.0])
    metrics["xprof_p50_ms"] = 1.5
    metrics.update(
        bm.calculate_throughput_metrics(
            latency_ms=1.5, prefix=constants.TimingDomain.XPROF
        )
    )
    metrics = bm.derive_chip_metrics(metrics)
    metrics = bm.apply_roofline_analysis(metrics)

    for domain, latency_ms in (
        (constants.TimingDomain.WALL_CLOCK, 2.0),
        (constants.TimingDomain.XPROF, 1.5),
    ):
      expected_bw = bm.get_total_bytes() / (latency_ms / 1000.0) / 1e9
      self.assertTrue(
          math.isclose(
              metrics[f"{domain}_hbm_bandwidth_per_device_gb_s"],
              expected_bw,
              rel_tol=1e-9,
          )
      )
      self.assertEqual(
          metrics[f"{domain}_roofline_efficiency_pct"],
          max(
              metrics[f"{domain}_compute_utilization_pct"],
              metrics[f"{domain}_hbm_utilization_pct"],
          ),
      )

    result = base.BenchmarkResult(
        metadata=base.BenchmarkMetadata(
            benchmark_name=bm.name,
            test_name=f"{bm.name}_test",
            start_time="2026-11-30T00:00:00",
            end_time="2026-11-30T00:01:00",
            params={"m": 64, "k": 64, "n": 64},
            platform_info=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
            hardware_spec=hw_spec,
        ),
        metrics=metrics,
        timings=base.BenchmarkTimings(
            wall_clock=base.WallClockTimings(durations_ms=[2.0, 2.0, 2.0]),
            xprof=base.XprofTimings(durations_ms=[1.5]),
        ),
    )

    expected_keys = (
        "peak_tflops_per_device",
        "peak_hbm_bandwidth_per_device_gb_s",
        "roofline_tflops_per_device",
        "roofline_bound_by",
        "wall_clock_roofline_efficiency_pct",
        "xprof_roofline_efficiency_pct",
        "wall_clock_compute_utilization_pct",
        "wall_clock_hbm_bandwidth_per_device_gb_s",
        "wall_clock_hbm_utilization_pct",
        "xprof_compute_utilization_pct",
        "xprof_hbm_bandwidth_per_device_gb_s",
        "xprof_hbm_utilization_pct",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      report.save_output([result], output_dir=tmpdir)
      with open(os.path.join(tmpdir, "summary.csv"), "r") as f:
        csv_rows = list(csv.DictReader(f))
      with open(os.path.join(tmpdir, "detailed.json"), "r") as f:
        detailed = json.load(f)
      self.assertLen(csv_rows, 1)
      self.assertLen(detailed, 1)
      for key in expected_keys:
        self.assertIn(key, csv_rows[0])
        self.assertNotEqual(csv_rows[0][key], "")
        self.assertIn(key, detailed[0]["metrics"])
        self.assertIsNotNone(detailed[0]["metrics"][key])


class GemmRhsDtypeTest(parameterized.TestCase):
  """Tests rhs_dtype and the out_dtype accumulator of the gemm benchmark."""

  def setUp(self):
    super().setUp()
    patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    self.mesh = jax.sharding.Mesh(
        np.array(jax.devices()), axis_names=("device",)
    )

  def _make(self, **kwargs):
    bm = matmul.GeneralizedGemmBenchmark(
        config=matmul.GemmParams(m=32, k=64, n=16, **kwargs),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mesh,
    )
    bm.setup()
    return bm

  def test_default_rhs_is_in_dtype(self):
    bm = self._make(in_dtype="float8_e4m3fn")
    self.assertEqual(bm.config.rhs_dtype, "float8_e4m3fn")
    self.assertNotIn("_rhs_", bm.get_run_identifier())

  @parameterized.parameters(
      ("float8_e4m3fn", "int4"),
      ("float8_e4m3fn", "float4_e2m1fn"),
      ("bfloat16", "int4"),
  )
  def test_mixed_inputs(self, in_dtype, rhs_dtype):
    bm = self._make(in_dtype=in_dtype, rhs_dtype=rhs_dtype)
    a, b, *rest = bm.generate_inputs()
    self.assertEqual(b.dtype, jnp.dtype(rhs_dtype))
    self.assertEqual(bm.get_compute_dtype(), in_dtype)
    self.assertIn(f"_rhs_{rhs_dtype}", bm.get_run_identifier())
    # XLA:CPU cannot compile sub-byte matmuls; check that it lowers.
    bm._jit_fn.lower(a, b, *rest)  # pylint: disable=protected-access

  def test_accumulator_in_out_dtype(self):
    bm = self._make(in_dtype="bfloat16", out_dtype="float32", beta=1.0)
    a, b, _, _, c = bm.generate_inputs()
    self.assertEqual(c.dtype, jnp.float32)
    np.testing.assert_allclose(
        bm.run_op(a, b, None, None, c),
        jnp.dot(a, b, preferred_element_type=jnp.float32) + c,
        rtol=1e-5,
        atol=1e-5,
    )

  def test_integer_input_with_float_out_dtype(self):
    bm = self._make(in_dtype="int8", out_dtype="bfloat16")
    a, b, *rest = bm.generate_inputs()
    bm._jit_fn.lower(a, b, *rest)  # pylint: disable=protected-access

  def test_sub_byte_rhs_bytes(self):
    bm = self._make(in_dtype="float8_e4m3fn", rhs_dtype="int4")
    # A: 1 B/elem, B: 0.5 B/elem (packed), OUT bf16: 2 B/elem.
    self.assertEqual(bm.get_total_bytes(), 32 * 64 + 64 * 16 * 0.5 + 32 * 16 * 2)

  def test_rejects_unsupported_rhs(self):
    with self.assertRaisesRegex(ValueError, "rhs_dtype"):
      matmul.GemmParams(rhs_dtype="bf16")


class GemmParamsValidationTest(parameterized.TestCase):
  """Verifies the bounds declared on GemmParams fields."""

  @parameterized.parameters(
      ("m", -1, 1),
      ("m", 0, 1),
      ("k", 0, 1),
      ("n", -5, 1),
      ("seed", -1, 0),
  )
  def test_out_of_range_values_raise_error(self, field, value, bound):
    with self.assertRaisesRegex(ValueError, f"{field} must be >= {bound}"):
      matmul.GemmParams(**{field: value})


class GemmThrottlingBenchmarkTest(parameterized.TestCase):
  """Unit tests for GemmThrottlingBenchmark."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()
    self.addCleanup(self._platform_patcher.stop)
    self.mock_mesh = jax.sharding.Mesh(
        np.array(jax.devices()), axis_names=("device",)
    )

  def _setup_benchmark(self, **kwargs):
    """Initializes a GemmThrottlingBenchmark instance for testing."""
    params = {
        "m": 64,
        "k": 64,
        "n": 64,
        "in_dtype": "bfloat16",
        "out_dtype": "bfloat16",
        "min_duration_s": 0.01,
        "samples_per_run": 5,
    }
    params.update(kwargs)
    config = matmul.GemmThrottlingParams(**params)
    self.bm = matmul.GemmThrottlingBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.bm.setup()

  def test_benchmark_registered(self):
    """Verifies that gemm_throttling is registered in the benchmark registry."""
    bm_class = registry.benchmark_registry.get_benchmark("gemm_throttling")
    self.assertEqual(bm_class, matmul.GemmThrottlingBenchmark)

  def test_gemm_throttling_params_defaults_and_validation(self):
    """Verifies GemmThrottlingParams defaults samples_per_run=25 and validates min_duration_s > 0.0."""
    default_cfg = matmul.GemmThrottlingParams(min_duration_s=120.0)
    self.assertEqual(default_cfg.min_duration_s, 120.0)
    self.assertEqual(default_cfg.samples_per_run, 25)

    with self.assertRaisesRegex(
        ValueError, "min_duration_s must be > 0.0 for soaking benchmarks."
    ):
      matmul.GemmThrottlingParams()

    cfg = matmul.GemmThrottlingParams(
        m=128,
        k=128,
        n=128,
        in_dtype="bfloat16",
        out_dtype="bfloat16",
        min_duration_s=60.0,
        samples_per_run=4,
    )
    cases = cfg.expand_test_cases()
    self.assertLen(cases, 1)
    self.assertEqual((cases[0].m, cases[0].k, cases[0].n), (128, 128, 128))
    self.assertEqual(cases[0].min_duration_s, 60.0)
    self.assertEqual(cases[0].samples_per_run, 4)

    with self.assertRaisesRegex(
        ValueError, "min_duration_s must be > 0.0 for soaking benchmarks."
    ):
      matmul.GemmThrottlingParams(min_duration_s=0.0)

  def test_generate_inputs_and_run_op_replicated(self):
    """Verifies replicated input generation and matmul execution."""
    self._setup_benchmark()
    inputs = self.bm.generate_inputs()
    self.assertLen(inputs, 4)
    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (64, 64))
    self.assertEqual(out.dtype, jnp.bfloat16)

  def test_schema_coverage(self):
    """Verifies REPORT_SCHEMA bidirectional contract for GemmThrottlingBenchmark."""
    self._setup_benchmark()
    test_report_utils.assert_schema_matches_output(
        self,
        self.bm,
    )


class QuantizedGemmBenchmarkTest(parameterized.TestCase):
  """Unit tests for QuantizedGemmBenchmark."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()
    self.addCleanup(self._platform_patcher.stop)
    self.enter_context(
        mock.patch.object(
            pltpu,
            "get_tpu_info",
            autospec=True,
            return_value=pltpu.get_tpu_info_for_chip(
                pltpu.ChipVersion.TPU_7X, 1
            ),
        )
    )
    self.mock_mesh = jax.sharding.Mesh(
        np.array(jax.devices()), axis_names=("device",)
    )

  def _setup_benchmark(self, **kwargs):
    """Initializes a QuantizedGemmBenchmark instance for testing."""
    params = {
        "m": 64,
        "k": 128,
        "n": 64,
        "in_dtype": "bfloat16",
        "quant_dtype": "float8_e4m3fn",
        "out_dtype": "bfloat16",
        "warmup_tries": 1,
        "num_runs": 2,
    }
    params.update(kwargs)
    cfg = matmul.QuantizedGemmParams(**params)
    self.bm = matmul.QuantizedGemmBenchmark(
        config=cfg,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.bm.setup()

  def test_benchmark_registered(self):
    """Tests that gemm_quantized is registered in the benchmark registry."""
    bm_class = registry.benchmark_registry.get_benchmark("gemm_quantized")
    self.assertEqual(bm_class, matmul.QuantizedGemmBenchmark)

  @parameterized.parameters(
      ("float8_e4m3fn", "float8_e4m3fn"),
      ("float8_e5m2", "float8_e5m2"),
      ("int8", "int8"),
      ("float8_e4m3fn", "int4"),
      ("float8_e5m2", "int4"),
  )
  def test_generate_inputs_and_run_op(self, qd, rhs_qd):
    """Tests input generation and numerical output against quantized matmul."""
    self._setup_benchmark(quant_dtype=qd, rhs_quant_dtype=rhs_qd)
    expected_quant_str = qd if rhs_qd == qd else f"{qd}_rhs_{rhs_qd}"
    self.assertEqual(
        self.bm.get_run_identifier(),
        f"m_64_k_128_n_64_bfloat16_to_{expected_quant_str}_dynamic_out_bfloat16",
    )
    self.assertEqual(self.bm.get_compute_dtype(), qd)
    inputs = self.bm.generate_inputs()
    self.assertLen(inputs, 2)
    a, b = inputs
    out = self.bm.run_op(a, b)
    self.assertEqual(out.shape, (64, 64))
    self.assertEqual(out.dtype, jnp.bfloat16)

    quantize_fn = jax.jit(
        matmul._quantize_per_channel,  # pylint: disable=protected-access
        static_argnames=("reduce_axis", "quant_dtype", "scaling"),
    )
    qa, _ = quantize_fn(
        a,
        reduce_axis=1,
        quant_dtype=qd,
        scaling=matmul.QuantScaling.DYNAMIC,
    )
    qb, _ = quantize_fn(
        b,
        reduce_axis=0,
        quant_dtype=rhs_qd,
        scaling=matmul.QuantScaling.DYNAMIC,
    )
    expected = jnp.matmul(qa.astype(jnp.float32), qb.astype(jnp.float32))
    np.testing.assert_allclose(out.astype(jnp.float32), expected, rtol=2e-2)

  @parameterized.parameters(
      (
          "float8_e4m3fn",
          "dynamic",
          False,
          "m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_dynamic_out_bfloat16",
          25690112.0,
      ),
      (
          "float8_e4m3fn",
          "static",
          False,
          "m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_static_out_bfloat16",
          3211264.0,
      ),
      (
          "float8_e4m3fn",
          "dynamic",
          True,
          "m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_dynamic_out_bfloat16_dequant",
          802816.0,
      ),
      (
          "float8_e4m3fn",
          "static",
          True,
          "m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_static_out_bfloat16_dequant",
          802816.0,
      ),
      (
          "int4",
          "dynamic",
          False,
          "m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_rhs_int4_dynamic_out_bfloat16",
          401408.0,
      ),
      (
          "int4",
          "dynamic",
          True,
          "m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_rhs_int4_dynamic_out_bfloat16_dequant",
          802816.0,
      ),
  )
  def test_scaling_and_dequantize_variants(
      self, rhs_qd, scaling, dequantize, expected_run_id, expected_val
  ):
    """Tests run IDs and numerical outputs across scaling and dequantize modes."""
    self._setup_benchmark(
        rhs_quant_dtype=rhs_qd, scaling=scaling, dequantize=dequantize
    )
    self.assertEqual(self.bm.get_run_identifier(), expected_run_id)
    inputs = self.bm.generate_inputs()
    out = self.bm.run_op(*inputs)
    self.assertEqual(out.shape, (64, 64))
    self.assertEqual(out.dtype, jnp.bfloat16)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))

    # Verify exact numerical quantization and dequantization with dyadic inputs:
    # A = 112.0 (dynamic sf_a = 0.25, qa = 448; static sf_a = 0.5, qa = 224)
    # B = 56.0  (dynamic sf_b = 0.125, qb = 448; static sf_b = 0.5, qb = 112)
    a = jnp.full((64, 128), 112.0, dtype=jnp.bfloat16)
    b = jnp.full((128, 64), 56.0, dtype=jnp.bfloat16)
    exact_out = self.bm.run_op(a, b)
    np.testing.assert_allclose(
        np.asarray(exact_out, dtype=np.float32),
        np.full((64, 64), expected_val, dtype=np.float32),
    )

  def test_int8_quant_dtype_rounds_and_accumulates_int32(self):
    """Tests that int8 quantization rounds to nearest integer and uses int32."""
    self._setup_benchmark(
        m=2,
        k=2,
        n=2,
        quant_dtype="int8",
        scaling="dynamic",
        dequantize=True,
    )
    # Row 0 of A has amax = 127.0 -> scale = 1.0; 0.6 rounds to 1 (not 0).
    a = jnp.array([[127.0, 0.6], [63.5, -63.5]], dtype=jnp.bfloat16)
    b = jnp.array([[127.0, 63.5], [127.0, -63.5]], dtype=jnp.bfloat16)
    out = self.bm.run_op(a, b)
    self.assertEqual(out.shape, (2, 2))
    self.assertEqual(out.dtype, jnp.bfloat16)
    # Row 0 dot Col 0: q_a=[127, 1], q_b=[127, 127], sf_a=1.0, sf_b=1.0
    # -> (127*127 + 1*127) * 1.0 = 16256.0 (would be 16129.0 without round).
    self.assertEqual(float(out[0, 0]), 16256.0)
    x_int4 = jnp.array([[7.0, 3.6], [3.5, -3.5]], dtype=jnp.bfloat16)
    q_int4, sf_int4 = matmul._quantize_per_channel(  # pylint: disable=protected-access
        x_int4,
        reduce_axis=1,
        quant_dtype=jnp.int4,
        scaling=matmul.QuantScaling.DYNAMIC,
    )
    self.assertEqual(q_int4.dtype, jnp.int4)
    np.testing.assert_array_equal(
        np.asarray(q_int4.astype(jnp.int8)),
        np.array([[7, 4], [7, -7]], dtype=np.int8),
    )
    np.testing.assert_allclose(
        np.asarray(sf_int4, dtype=np.float32),
        np.array([[1.0], [0.5]], dtype=np.float32),
    )

  def test_static_scaling_clips_outliers_to_qmax(self):
    """Tests that static scaling clips values exceeding 0.5 * q_max to q_max."""
    self._setup_benchmark(
        m=2,
        k=2,
        n=2,
        quant_dtype="float8_e4m3fn",
        scaling="static",
        dequantize=False,
    )
    # Values > 224.0 exceed q_max (448.0) after dividing by static scale 0.5;
    # without clipping to [-q_max, q_max], casting 1000.0 to float8_e4m3fn
    # overflows to NaN.
    a = jnp.array([[500.0, -500.0], [112.0, 0.0]], dtype=jnp.bfloat16)
    b = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.bfloat16)
    out = self.bm.run_op(a, b)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
    # q_a[0] clips to [448.0, -448.0] and q_b is [[2.0, 0.0], [0.0, 2.0]].
    np.testing.assert_allclose(
        np.asarray(out, dtype=np.float32),
        np.array([[896.0, -896.0], [448.0, 0.0]], dtype=np.float32),
    )
    qa, sf_a = matmul._quantize_per_channel(  # pylint: disable=protected-access
        a,
        reduce_axis=1,
        quant_dtype="float8_e4m3fn",
        scaling=matmul.QuantScaling.STATIC,
    )
    np.testing.assert_allclose(
        np.asarray(qa, dtype=np.float32),
        np.array([[448.0, -448.0], [224.0, 0.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(sf_a, dtype=np.float32),
        np.array([[0.5], [0.5]], dtype=np.float32),
    )

  def test_params_validation(self):
    """Tests that invalid scaling and quant_dtype values raise ValueError."""
    # Default rhs_quant_dtype tracks quant_dtype when omitted, including across
    # with_generation_defaults().
    self.assertEqual(
        matmul.QuantizedGemmParams(quant_dtype="int8").rhs_quant_dtype,
        "int8",
    )
    self.assertEqual(
        matmul.QuantizedGemmParams(quant_dtype="float8_e5m2").rhs_quant_dtype,
        "float8_e5m2",
    )
    default_with_int8 = matmul.QuantizedGemmParams().with_generation_defaults(
        {"quant_dtype": "int8"}
    )
    self.assertEqual(default_with_int8.quant_dtype, "int8")
    self.assertEqual(default_with_int8.rhs_quant_dtype, "int8")
    explicit_int4_with_e5m2 = matmul.QuantizedGemmParams(
        rhs_quant_dtype="int4"
    ).with_generation_defaults({"quant_dtype": "float8_e5m2"})
    self.assertEqual(explicit_int4_with_e5m2.quant_dtype, "float8_e5m2")
    self.assertEqual(explicit_int4_with_e5m2.rhs_quant_dtype, "int4")
    with self.assertRaisesRegex(ValueError, "Invalid scaling"):
      matmul.QuantizedGemmParams(**{"scaling": "invalid"})
    with self.assertRaises(ValueError):
      matmul.QuantizedGemmParams(quant_dtype="uint8")
    with self.assertRaises(ValueError):
      matmul.QuantizedGemmParams(quant_dtype="bfloat16")
    with self.assertRaises(ValueError):
      matmul.QuantizedGemmParams(rhs_quant_dtype="bfloat16")
    with self.assertRaises(ValueError):
      matmul.QuantizedGemmParams(**{"rhs_quant_dtype": None})
    with self.assertRaisesRegex(
        ValueError, "rhs_quant_dtype must match quant_dtype or be 'int4'"
    ):
      matmul.QuantizedGemmParams(quant_dtype="int8", rhs_quant_dtype="int4")
    with self.assertRaisesRegex(
        ValueError, "rhs_quant_dtype must match quant_dtype or be 'int4'"
    ):
      matmul.QuantizedGemmParams(
          quant_dtype="float8_e4m3fn", rhs_quant_dtype="int8"
      )
    with self.assertRaises(ValueError):
      matmul.QuantizedGemmParams(in_dtype="float64")
    with self.assertRaises(ValueError):
      matmul.QuantizedGemmParams(out_dtype="float16")
    self.assertTrue(issubclass(matmul.GemmParams, matmul.MatmulShapeParams))
    self.assertTrue(
        issubclass(matmul.QuantizedGemmParams, matmul.MatmulShapeParams)
    )

  def test_flops_bytes_and_compute_dtype(self):
    """Tests FLOPs, bytes, and compute dtype reporting."""
    self._setup_benchmark(m=64, k=128, n=64)
    self.assertEqual(self.bm.get_compute_dtype(), "float8_e4m3fn")
    self.assertEqual(self.bm.get_total_flops(), float(2 * 64 * 128 * 64))
    # Algorithmic HBM bytes: read A (64x128 bf16) + read B (128x64 bf16)
    # + write OUT (64x64 bf16).
    expected_bytes = float((64 * 128 + 128 * 64) * 2 + 64 * 64 * 2)
    self.assertEqual(self.bm.get_total_bytes(), expected_bytes)

    # Weight-offline (prequantize_rhs=True): read A (64x128 bf16, 2B) + read B_q
    # (128x64 fp8, 1B) + write OUT (64x64 bf16, 2B) = 16384 + 8192 + 8192.
    self._setup_benchmark(m=64, k=128, n=64, prequantize_rhs=True)
    self.assertEqual(self.bm.get_total_bytes(), 32768.0)
    self._setup_benchmark(
        m=64, k=128, n=64, prequantize_rhs=True, dequantize=True
    )
    self.assertEqual(self.bm.get_total_bytes(), 32768.0)

    # Mixed-precision weight-offline (FP8 x INT4): read A (64x128 bf16, 2B) +
    # read B_q (128x64 int4, 0.5B) + write OUT (64x64 bf16, 2B)
    # = 16384 + 4096 + 8192.
    self._setup_benchmark(
        m=64, k=128, n=64, rhs_quant_dtype="int4", prequantize_rhs=True
    )
    self.assertEqual(self.bm.get_total_bytes(), 28672.0)

    # Sub-channel weight-offline (subchannel_size=128, FP8 x INT4):
    # dequantize=False omits w_scales (65536 + 32768 + 16384 = 114688), while
    # dequantize=True adds [K // subchannel_size, 1, N] f32 w_scales
    # (4 * 128 * 4 = 2048 -> 116736).
    self._setup_benchmark(
        m=64,
        k=512,
        n=128,
        subchannel_size=128,
        rhs_quant_dtype="int4",
        prequantize_rhs=True,
        dequantize=False,
    )
    self.assertEqual(self.bm.get_total_bytes(), 114688.0)
    self._setup_benchmark(
        m=64,
        k=512,
        n=128,
        subchannel_size=128,
        rhs_quant_dtype="int4",
        prequantize_rhs=True,
        dequantize=True,
    )
    self.assertEqual(self.bm.get_total_bytes(), 116736.0)
    self._setup_benchmark(
        m=64,
        k=512,
        n=128,
        subchannel_size=128,
        rhs_quant_dtype="int4",
        prequantize_rhs=False,
        dequantize=True,
    )
    self.assertEqual(self.bm.get_total_bytes(), 212992.0)

  @parameterized.product(
      (
          dict(
              quant_dtype="float8_e4m3fn",
              rhs_quant_dtype="float8_e4m3fn",
              scaling="dynamic",
              expected_q_dtype=jnp.float8_e4m3fn,
              run_id_prefix="m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_dynamic_out_bfloat16",
          ),
          dict(
              quant_dtype="float8_e4m3fn",
              rhs_quant_dtype="float8_e4m3fn",
              scaling="static",
              expected_q_dtype=jnp.float8_e4m3fn,
              run_id_prefix="m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_static_out_bfloat16",
          ),
          dict(
              quant_dtype="int8",
              rhs_quant_dtype="int8",
              scaling="dynamic",
              expected_q_dtype=jnp.int8,
              run_id_prefix=(
                  "m_64_k_128_n_64_bfloat16_to_int8_dynamic_out_bfloat16"
              ),
          ),
          dict(
              quant_dtype="float8_e4m3fn",
              rhs_quant_dtype="int4",
              scaling="dynamic",
              expected_q_dtype=jnp.int4,
              run_id_prefix="m_64_k_128_n_64_bfloat16_to_float8_e4m3fn_rhs_int4_dynamic_out_bfloat16",
          ),
      ),
      dequantize=(False, True),
  )
  def test_weight_offline_matches_online(
      self,
      quant_dtype,
      rhs_quant_dtype,
      scaling,
      expected_q_dtype,
      run_id_prefix,
      dequantize,
  ):
    """Tests prequantize_rhs=True against online mode."""
    self._setup_benchmark(
        quant_dtype=quant_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        scaling=scaling,
        dequantize=dequantize,
        prequantize_rhs=False,
    )
    online_inputs = self.bm.generate_inputs()
    online_out = self.bm.run_op(*online_inputs)

    self._setup_benchmark(
        quant_dtype=quant_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        scaling=scaling,
        dequantize=dequantize,
        prequantize_rhs=True,
    )
    expected_run_id = (
        f"{run_id_prefix}{'_dequant' if dequantize else ''}_weight_offline"
    )
    self.assertEqual(self.bm.get_run_identifier(), expected_run_id)
    offline_inputs = self.bm.generate_inputs()
    self.assertLen(offline_inputs, 3)
    self.assertEqual(offline_inputs[0].dtype, jnp.bfloat16)
    self.assertEqual(offline_inputs[1].dtype, expected_q_dtype)
    self.assertEqual(offline_inputs[2].shape, (1, 64))
    self.assertEqual(offline_inputs[2].dtype, jnp.float32)

    offline_out = self.bm.run_op(*offline_inputs)
    np.testing.assert_array_equal(
        np.asarray(offline_out, dtype=np.float32),
        np.asarray(online_out, dtype=np.float32),
    )

  def test_schema_coverage(self):
    """Tests that benchmark output matches the report schema."""
    self._setup_benchmark()
    test_report_utils.assert_schema_matches_output(
        self, self.bm, ignored_keys={"block_m", "block_k", "block_n"}
    )

  def test_schema_coverage_blockwise(self):
    """Tests blockwise report schema coverage and selected_block metadata."""
    self._setup_benchmark(m=128, k=512, n=256, subchannel_size=128)
    meta = self.bm.get_workload_metadata()
    for key in ("selected_block_m", "selected_block_k", "selected_block_n"):
      self.assertIn(key, meta)
      self.assertGreater(meta[key], 0)
    self.assertIsInstance(meta["selected_cache_lhs"], bool)
    for key in ("block_m", "block_k", "block_n"):
      self.assertNotIn(key, meta)
    test_report_utils.assert_schema_matches_output(
        self,
        self.bm,
        ignored_keys={
            "block_m",
            "block_k",
            "block_n",
            "selected_block_m",
            "selected_block_k",
            "selected_block_n",
            "selected_cache_lhs",
        },
    )

  @parameterized.named_parameters(
      (
          "subchannel_size_not_multiple_of_128",
          dict(m=128, k=512, n=256, subchannel_size=64),
          "multiple of lanes=128",
      ),
      (
          "non_dividing_block_m",
          dict(
              m=128,
              k=512,
              n=256,
              subchannel_size=128,
              block_m=96,
              block_k=256,
              block_n=128,
          ),
          "must divide matrix dimensions",
      ),
      (
          "block_k_not_divisible_by_subchannel_size",
          dict(
              m=128,
              k=512,
              n=256,
              subchannel_size=256,
              block_m=64,
              block_k=128,
              block_n=128,
          ),
          "divisible by subchannel_size=256",
      ),
      (
          "unaligned_block_m",
          dict(
              m=128,
              k=512,
              n=256,
              subchannel_size=128,
              block_m=4,
              block_k=256,
              block_n=128,
          ),
          "multiple of sublanes=8",
      ),
      (
          "unaligned_block_n",
          dict(
              m=128,
              k=512,
              n=256,
              subchannel_size=128,
              block_m=64,
              block_k=256,
              block_n=64,
          ),
          "multiple of lanes=128",
      ),
  )
  def test_blockwise_params_fail_fast_validation(self, params, err_regex):
    """Verifies hardware-free validation in __post_init__ without TPU init."""
    with mock.patch.object(
        quantized_matmul.pltpu,
        "get_tpu_info",
        side_effect=AssertionError("must not query TPU info in __post_init__"),
    ):
      with self.assertRaisesRegex(ValueError, err_regex):
        matmul.QuantizedGemmParams(**params)

  def test_blockwise_pallas_wiring_and_explicit_blocks(self):
    """Tests sub-channel Pallas dispatch, metadata, and numerical parity."""
    with mock.patch.object(
        quantized_matmul,
        "quantized_matmul",
        functools.partial(quantized_matmul.quantized_matmul, interpret=True),
    ):
      self._setup_benchmark(
          m=128,
          k=512,
          n=256,
          subchannel_size=128,
          rhs_quant_dtype="int4",
          dequantize=True,
      )
      expected_default_id = (
          "m_128_k_512_n_256_bfloat16_to_float8_e4m3fn_rhs_int4_dynamic"
          "_out_bfloat16_sc128_dequant"
      )
      self.assertEqual(self.bm.get_run_identifier(), expected_default_id)
      a_def, b_def = self.bm.generate_inputs()
      out_def = self.bm.run_op(a_def, b_def)

      self._setup_benchmark(
          m=128,
          k=512,
          n=256,
          subchannel_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          rhs_quant_dtype="int4",
          dequantize=True,
      )
      expected_explicit_id = (
          "m_128_k_512_n_256_bfloat16_to_float8_e4m3fn_rhs_int4_dynamic"
          "_out_bfloat16_sc128_bm64_bk256_bn128_dequant"
      )
      self.assertEqual(self.bm.get_run_identifier(), expected_explicit_id)
      meta = self.bm.get_workload_metadata()
      self.assertEqual(meta["selected_block_m"], 64)
      self.assertEqual(meta["selected_block_k"], 256)
      self.assertEqual(meta["selected_block_n"], 128)
      self.assertTrue(meta["selected_cache_lhs"])
      a, b = self.bm.generate_inputs()
      out = self.bm.run_op(a, b)
      self.assertEqual(out.shape, (128, 256))
      self.assertEqual(out.dtype, jnp.bfloat16)
      np.testing.assert_allclose(
          np.asarray(out, dtype=np.float32),
          np.asarray(out_def, dtype=np.float32),
          rtol=1e-2,
          atol=1e-3,
      )

  @parameterized.named_parameters(
      ("dynamic", "dynamic", 51380224.0),
      ("static", "static", 6422528.0),
  )
  def test_blockwise_pallas_scaling_modes(self, scaling, expected_val):
    """Verifies blockwise Pallas dispatch honors dynamic vs static scaling."""
    with mock.patch.object(
        quantized_matmul,
        "quantized_matmul",
        functools.partial(quantized_matmul.quantized_matmul, interpret=True),
    ):
      self._setup_benchmark(
          m=128,
          k=256,
          n=128,
          subchannel_size=128,
          scaling=scaling,
          dequantize=False,
      )
      # Dyadic inputs exact in bfloat16:
      # A = 112.0 (dynamic qa=448, static qa=224);
      # B = 56.0  (dynamic qb=448, static qb=112).
      a = jnp.full((128, 256), 112.0, dtype=jnp.bfloat16)
      b = jnp.full((256, 128), 56.0, dtype=jnp.bfloat16)
      out = self.bm.run_op(a, b)
      np.testing.assert_allclose(
          np.asarray(out, dtype=np.float32),
          np.full((128, 128), expected_val, dtype=np.float32),
          rtol=2e-2,
      )

  def test_blockwise_param_validation_and_cli_parsing(self):
    """Tests int=0 defaults, CLI flag parsing, and invalid blockwise errors."""
    default_cfg = matmul.QuantizedGemmParams(m=128, k=512, n=256)
    self.assertEqual(default_cfg.subchannel_size, 0)
    self.assertEqual(
        (default_cfg.block_m, default_cfg.block_k, default_cfg.block_n),
        (0, 0, 0),
    )

    parser = argparse.ArgumentParser()
    cli.add_dataclass_arguments(parser, matmul.QuantizedGemmParams)
    parsed = parser.parse_args([
        "--m",
        "128",
        "--k",
        "512",
        "--n",
        "256",
        "--subchannel_size",
        "128",
        "--block_m",
        "64",
        "--block_k",
        "256",
        "--block_n",
        "128",
    ])
    cli_configs = cli.parse_cli_configs(matmul.QuantizedGemmParams, parsed)
    self.assertLen(cli_configs, 1)
    cli_cfg = cli_configs[0]
    self.assertIsInstance(cli_cfg, matmul.QuantizedGemmParams)
    self.assertEqual(cli_cfg.subchannel_size, 128)
    self.assertEqual(
        (cli_cfg.block_m, cli_cfg.block_k, cli_cfg.block_n), (64, 256, 128)
    )

    with self.assertRaisesRegex(ValueError, "0 < subchannel_size < k"):
      matmul.QuantizedGemmParams(m=128, k=512, n=256, subchannel_size=512)
    with self.assertRaisesRegex(
        ValueError, "0 < subchannel_size < k and divide"
    ):
      matmul.QuantizedGemmParams(m=128, k=512, n=256, subchannel_size=100)
    with self.assertRaisesRegex(ValueError, "must be an integer >= 0"):
      matmul.QuantizedGemmParams(
          m=128, k=512, n=256, **{"subchannel_size": True}
      )
    with self.assertRaisesRegex(ValueError, "must be an integer >= 0"):
      matmul.QuantizedGemmParams(
          m=128, k=512, n=256, **{"subchannel_size": 128.0}
      )
    with self.assertRaisesRegex(ValueError, "must be an integer >= 0"):
      matmul.QuantizedGemmParams(
          m=128, k=512, n=256, **{"subchannel_size": None}
      )
    with self.assertRaisesRegex(ValueError, "subchannel_size must be >= 0"):
      matmul.QuantizedGemmParams(m=128, k=512, n=256, subchannel_size=-128)
    with self.assertRaisesRegex(ValueError, "block_m must be >= 0"):
      matmul.QuantizedGemmParams(
          m=128, k=512, n=256, subchannel_size=128, block_m=-64
      )
    with self.assertRaisesRegex(ValueError, "require subchannel_size > 0"):
      matmul.QuantizedGemmParams(m=128, k=512, n=256, block_m=64)
    with self.assertRaisesRegex(ValueError, "all be specified together"):
      matmul.QuantizedGemmParams(
          m=128, k=512, n=256, subchannel_size=128, block_m=64
      )
    with self.assertRaisesRegex(ValueError, "exceeding usable budget"):
      self._setup_benchmark(
          m=4096,
          k=4096,
          n=4096,
          subchannel_size=128,
          block_m=4096,
          block_k=4096,
          block_n=4096,
      )

  @parameterized.named_parameters(
      ("dynamic_dequant", "dynamic", True),
      ("dynamic_no_dequant", "dynamic", False),
      ("static_dequant", "static", True),
  )
  def test_blockwise_pallas_online_and_weight_offline_parity(
      self, scaling, dequantize
  ):
    """Tests Pallas sub-channel online vs weight-offline parity and decode M."""
    with mock.patch.object(
        quantized_matmul,
        "quantized_matmul",
        functools.partial(quantized_matmul.quantized_matmul, interpret=True),
    ):
      self._setup_benchmark(
          m=16,
          k=512,
          n=256,
          subchannel_size=128,
          block_m=16,
          block_k=256,
          block_n=128,
          rhs_quant_dtype="int4",
          scaling=scaling,
          dequantize=dequantize,
          prequantize_rhs=False,
      )
      a_on, b_on = self.bm.generate_inputs()
      out_online = self.bm.run_op(a_on, b_on)

      self._setup_benchmark(
          m=16,
          k=512,
          n=256,
          subchannel_size=128,
          block_m=16,
          block_k=256,
          block_n=128,
          rhs_quant_dtype="int4",
          scaling=scaling,
          dequantize=dequantize,
          prequantize_rhs=True,
      )
      expected_run_id = (
          f"m_16_k_512_n_256_bfloat16_to_float8_e4m3fn_rhs_int4_{scaling}"
          "_out_bfloat16_sc128_bm16_bk256_bn128"
          f"{'_dequant' if dequantize else ''}_weight_offline"
      )
      self.assertEqual(self.bm.get_run_identifier(), expected_run_id)
      meta = self.bm.get_workload_metadata()
      self.assertEqual(
          (
              meta["selected_block_m"],
              meta["selected_block_k"],
              meta["selected_block_n"],
          ),
          (16, 256, 128),
      )
      self.assertFalse(meta["selected_cache_lhs"])
      offline_inputs = self.bm.generate_inputs()
      self.assertLen(offline_inputs, 3)
      self.assertEqual(offline_inputs[1].dtype, jnp.int4)
      self.assertEqual(offline_inputs[2].shape, (4, 1, 256))
      if scaling == "static":
        np.testing.assert_array_equal(
            np.asarray(offline_inputs[2]),
            np.full((4, 1, 256), 0.5, dtype=np.float32),
        )
      out_offline = self.bm.run_op(*offline_inputs)
      np.testing.assert_array_equal(
          np.asarray(out_offline, dtype=np.float32),
          np.asarray(out_online, dtype=np.float32),
      )

  def test_blockwise_pallas_auto_tiling_forwards_weight_offline_flags(self):
    """Tests _resolve_pallas_blocks forwards prequantize_rhs and dequantize."""
    with mock.patch.object(
        quantized_matmul,
        "default_quantized_matmul_blocks",
        wraps=quantized_matmul.default_quantized_matmul_blocks,
    ) as mock_default:
      self._setup_benchmark(
          m=4096,
          k=16384,
          n=16384,
          subchannel_size=512,
          rhs_quant_dtype="int4",
          prequantize_rhs=True,
          dequantize=True,
      )
      meta = self.bm.get_workload_metadata()
      self.assertEqual(
          (
              meta["selected_block_m"],
              meta["selected_block_k"],
              meta["selected_block_n"],
          ),
          (512, 2048, 4096),
      )
      self.assertTrue(meta["selected_cache_lhs"])
      mock_default.assert_called_once_with(
          4096,
          16384,
          16384,
          sc_size=512,
          in_dtype=jnp.dtype(jnp.bfloat16),
          out_dtype=jnp.dtype(jnp.bfloat16),
          quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
          prequantize_rhs=True,
          rhs_quant_dtype=jnp.dtype(jnp.int4),
          dequantize=True,
          dynamic=True,
      )
      self._setup_benchmark(
          m=4096,
          k=16384,
          n=16384,
          subchannel_size=512,
          rhs_quant_dtype="int4",
          prequantize_rhs=True,
          scaling="static",
      )
      self.assertFalse(self.bm.get_workload_metadata()["selected_cache_lhs"])
    # Calling get_workload_metadata() before setup() still resolves cache state.
    uninit_bm = matmul.QuantizedGemmBenchmark(
        config=matmul.QuantizedGemmParams(
            m=128,
            k=512,
            n=256,
            in_dtype="bfloat16",
            quant_dtype="float8_e4m3fn",
            out_dtype="bfloat16",
            subchannel_size=128,
            block_m=64,
            block_k=256,
            block_n=128,
        ),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.assertTrue(uninit_bm.get_workload_metadata()["selected_cache_lhs"])


if __name__ == "__main__":
  absltest.main()
