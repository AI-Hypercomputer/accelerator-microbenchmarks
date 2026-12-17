"""Unit tests for roofline.py."""

import dataclasses
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import roofline
from accelerator_microbenchmarks.core import system


@dataclasses.dataclass
class DummyConfig(base.BaseBenchmarkParams):
  dtype: str = "bfloat16"


class RooflineTest(parameterized.TestCase):
  """Unit tests for roofline.py."""

  def setUp(self):
    super().setUp()
    self.mock_benchmark = mock.MagicMock()
    self.mock_benchmark.get_arithmetic_intensity.return_value = 1.0
    self.mock_benchmark.get_total_bytes.return_value = 1000.0
    self.mock_benchmark.get_compute_dtype.return_value = "bfloat16"
    self.mock_benchmark.config = DummyConfig()
    self.mock_benchmark.hardware_spec = system.TPU7X_HARDWARE_SPEC

  def test_apply_roofline_analysis_none_mode(self):
    """Test that RooflineMode.NONE returns metrics unchanged without roofline keys."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.NONE
    metrics = {
        "wall_clock_tflops_per_device": 50.0,
        "wall_clock_bandwidth_per_device_gb_s": 80.0,
    }
    result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertEqual(
        result,
        {
            "wall_clock_tflops_per_device": 50.0,
            "wall_clock_bandwidth_per_device_gb_s": 80.0,
        },
    )
    self.assertNotIn("roofline_tflops_per_device", result)
    self.assertNotIn("roofline_bound_by", result)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", result)
    self.assertNotIn("peak_hbm_bandwidth_per_device_gb_s", result)

  def test_apply_roofline_analysis_compute_mode(self):
    """Test that RooflineMode.COMPUTE computes the tflops roofline and its bound."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    metrics = {
        "wall_clock_tflops_per_device": 50.0,
        "wall_clock_bandwidth_per_device_gb_s": 80.0,
    }
    mock_hw = mock.MagicMock(spec=system.HardwareSpec)
    mock_hw.name = system.TpuVersion.TPU7X
    mock_hw.tflops = system.TflopsSpec(
        peak_tflops_per_device={"bfloat16": 100.0}
    )
    mock_hw.hbm = system.HbmSpec(peak_bandwidth_gb_s=200.0)
    mock_hw.peak_hbm_bandwidth_per_device = 200.0
    self.mock_benchmark.hardware_spec = mock_hw

    result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertAlmostEqual(result["roofline_tflops_per_device"], 0.2)
    self.assertAlmostEqual(
        result["wall_clock_roofline_efficiency_pct"], 25000.0
    )
    self.assertEqual(result["peak_tflops_per_device"], 100.0)
    self.assertEqual(result["peak_hbm_bandwidth_per_device_gb_s"], 200.0)
    self.assertAlmostEqual(result["wall_clock_compute_utilization_pct"], 50.0)
    self.assertAlmostEqual(
        result["wall_clock_hbm_bandwidth_per_device_gb_s"], 50000.0
    )
    self.assertAlmostEqual(result["wall_clock_hbm_utilization_pct"], 25000.0)
    self.assertAlmostEqual(
        result["wall_clock_roofline_efficiency_pct"],
        max(
            result["wall_clock_compute_utilization_pct"],
            result["wall_clock_hbm_utilization_pct"],
        ),
    )
    # intensity * bw / 1000 = 0.2 < 100 peak TFLOPS, so HBM sets the roofline.
    self.assertEqual(result["roofline_bound_by"], constants.ComputeBound.HBM)

  def test_apply_roofline_analysis_memory_hbm_mode(self):
    """Test that RooflineMode.MEMORY_HBM computes HBM efficiency and no compute roofline."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.MEMORY_HBM
    metrics = {
        "wall_clock_tflops_per_device": 50.0,
        "wall_clock_bandwidth_per_device_gb_s": 80.0,
    }
    mock_hw = mock.MagicMock(spec=system.HardwareSpec)
    mock_hw.name = system.TpuVersion.TPU7X
    mock_hw.tflops = None
    mock_hw.hbm = system.HbmSpec(peak_bandwidth_gb_s=200.0)
    mock_hw.peak_hbm_bandwidth_per_device = 200.0
    self.mock_benchmark.hardware_spec = mock_hw
    self.mock_benchmark.get_compute_dtype.side_effect = AssertionError(
        "get_compute_dtype should not be called in MEMORY_HBM mode"
    )

    result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertEqual(result["peak_hbm_bandwidth_per_device_gb_s"], 200.0)
    self.assertAlmostEqual(
        result["wall_clock_roofline_efficiency_pct"], 40.0
    )
    self.assertNotIn("roofline_tflops_per_device", result)
    self.assertNotIn("roofline_bound_by", result)

  def test_apply_roofline_analysis_zero_tflops_yields_zero_efficiency(self):
    """Test that zero throughput yields zero efficiency and utilizations."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    metrics = {"wall_clock_tflops_per_device": 0.0}
    mock_hw = mock.MagicMock(spec=system.HardwareSpec)
    mock_hw.name = system.TpuVersion.TPU7X
    mock_hw.tflops = system.TflopsSpec(
        peak_tflops_per_device={"bfloat16": 100.0}
    )
    mock_hw.hbm = system.HbmSpec(peak_bandwidth_gb_s=200.0)
    mock_hw.peak_hbm_bandwidth_per_device = 200.0
    self.mock_benchmark.hardware_spec = mock_hw

    result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertEqual(result["peak_tflops_per_device"], 100.0)
    self.assertEqual(result["wall_clock_roofline_efficiency_pct"], 0.0)
    self.assertEqual(result["wall_clock_compute_utilization_pct"], 0.0)
    self.assertEqual(result["wall_clock_hbm_bandwidth_per_device_gb_s"], 0.0)
    self.assertEqual(result["wall_clock_hbm_utilization_pct"], 0.0)

  def test_apply_roofline_analysis_flat_peak_bandwidth_invariant_to_size(self):
    """Test roofline analysis yields constant flat peak bandwidth across transfer sizes."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.MEMORY_HBM
    self.mock_benchmark.hardware_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=1,
        hbm=system.HbmSpec(peak_bandwidth_gb_s=500.0),
    )
    for size in (1, 1024, 1024 * 1024, 1024 * 1024 * 1024):
      self.mock_benchmark.get_total_bytes.return_value = float(size)
      metrics = {"wall_clock_bandwidth_per_device_gb_s": 250.0}
      result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
      self.assertEqual(result["peak_hbm_bandwidth_per_device_gb_s"], 500.0)
      self.assertAlmostEqual(
          result["wall_clock_roofline_efficiency_pct"], 50.0
      )

  def test_apply_roofline_analysis_chip_tflops_no_roofline_efficiency(self):
    """Test that chip-level tflops does not trigger device-level roofline efficiency."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    metrics = {"wall_clock_tflops_per_chip": 100.0}
    self.mock_benchmark.hardware_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        tflops=system.TflopsSpec(peak_tflops_per_device={"bfloat16": 100.0}),
        hbm=system.HbmSpec(peak_bandwidth_gb_s=200.0),
    )
    result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", result)

  def test_apply_roofline_analysis_memory_hbm_efficiency_device_level(self):
    """Test roofline analysis calculates bandwidth efficiency strictly at device level."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.MEMORY_HBM
    self.mock_benchmark.hardware_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=2,
        tflops=system.TflopsSpec(peak_tflops_per_device={"bfloat16": 100.0}),
        hbm=system.HbmSpec(peak_bandwidth_gb_s=200.0),
    )
    # Per-device peak HBM is 200.0 / 2 = 100.0 GB/s.
    # 1. Using wall_clock_bandwidth_per_device_gb_s: 80.0 / 100.0 = 80.0%
    metrics_dev = {"wall_clock_bandwidth_per_device_gb_s": 80.0}
    res_dev = roofline.apply_roofline_analysis(
        self.mock_benchmark, metrics_dev
    )
    self.assertAlmostEqual(
        res_dev["wall_clock_roofline_efficiency_pct"], 80.0
    )

    # 2. Chip-only metric from collectives does NOT compute HBM roofline
    # efficiency.
    metrics_chip = {"wall_clock_bandwidth_per_chip_gb_s": 100.0}
    res_chip = roofline.apply_roofline_analysis(
        self.mock_benchmark, metrics_chip
    )
    self.assertNotIn("wall_clock_roofline_efficiency_pct", res_chip)

  def test_apply_roofline_analysis_zero_peak_bw(self):
    """Test roofline analysis when peak HBM bandwidth is zero."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.MEMORY_HBM
    self.mock_benchmark.hardware_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=1,
        hbm=system.HbmSpec(peak_bandwidth_gb_s=0.0),
    )
    metrics = {"wall_clock_bandwidth_per_device_gb_s": 50.0}
    result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertEqual(result["peak_hbm_bandwidth_per_device_gb_s"], 0.0)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", result)

  def test_apply_roofline_analysis_hbm_none_leaves_metrics_unchanged(self):
    """Verify apply_roofline_analysis gracefully skips when HBM spec is None."""
    hw_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=2,
        tflops=system.TflopsSpec(peak_tflops_per_device={"bfloat16": 100.0}),
        hbm=None,
    )
    self.mock_benchmark.hardware_spec = hw_spec

    # In MEMORY_HBM mode
    self.mock_benchmark.roofline_mode = constants.RooflineMode.MEMORY_HBM
    res_mem = roofline.apply_roofline_analysis(
        self.mock_benchmark, {"wall_clock_bandwidth_per_device_gb_s": 50.0}
    )
    self.assertNotIn("peak_hbm_bandwidth_per_device_gb_s", res_mem)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", res_mem)

    # In COMPUTE mode
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    res_comp = roofline.apply_roofline_analysis(
        self.mock_benchmark, {"wall_clock_tflops_per_device": 50.0}
    )
    self.assertNotIn("roofline_tflops_per_device", res_comp)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", res_comp)

  def test_apply_roofline_analysis_missing_dtype_warns_and_falls_back(self):
    """Test roofline analysis logs warning when compute dtype peak tflops is missing."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "float32"
    self.mock_benchmark.hardware_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        tflops=system.TflopsSpec(peak_tflops_per_device={"bfloat16": 100.0}),
        hbm=system.HbmSpec(peak_bandwidth_gb_s=200.0),
    )
    with self.assertLogs(level="WARNING") as log_cm:
      result = roofline.apply_roofline_analysis(self.mock_benchmark, {})
      self.assertAlmostEqual(result["roofline_tflops_per_device"], 0.2)
      self.assertTrue(
          any(
              "Peak TFLOPS setup is missing for dtype 'float32'" in log
              for log in log_cm.output
          )
      )

  def test_apply_roofline_analysis_missing_fallback_dtype_raises_key_error(
      self,
  ):
    """Test roofline analysis raises KeyError when fallback dtype is missing from HardwareSpec."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "float32"
    self.mock_benchmark.hardware_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        tflops=system.TflopsSpec(peak_tflops_per_device={"int8": 100.0}),
        hbm=system.HbmSpec(peak_bandwidth_gb_s=200.0),
    )
    with self.assertRaisesRegex(
        KeyError, "missing peak TFLOPS for canonical fallback dtype"
    ):
      roofline.apply_roofline_analysis(self.mock_benchmark, {})

  def test_apply_roofline_analysis_tpu7x_flat_peak_compute_mode(self):
    """Verify live TPU7X_HARDWARE_SPEC in COMPUTE mode for memory and compute bound shapes."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.hardware_spec = system.TPU7X_HARDWARE_SPEC
    self.mock_benchmark.get_compute_dtype.return_value = "bfloat16"

    # Memory-bound shape (intensity=1.0, bfloat16)
    self.mock_benchmark.get_arithmetic_intensity.return_value = 1.0
    metrics_mem = {"wall_clock_tflops_per_device": 3.0}
    res_mem = roofline.apply_roofline_analysis(self.mock_benchmark, metrics_mem)
    self.assertEqual(res_mem["peak_hbm_bandwidth_per_device_gb_s"], 3690.0)
    self.assertAlmostEqual(res_mem["roofline_tflops_per_device"], 3.69)
    self.assertEqual(res_mem["roofline_bound_by"], "hbm")
    self.assertAlmostEqual(
        res_mem["wall_clock_roofline_efficiency_pct"],
        (3.0 / 3.69) * 100.0,
    )

    # Compute-bound shape (intensity=400.0, bfloat16)
    self.mock_benchmark.get_arithmetic_intensity.return_value = 400.0
    metrics_compute = {"wall_clock_tflops_per_device": 1000.0}
    res_compute = roofline.apply_roofline_analysis(
        self.mock_benchmark, metrics_compute
    )
    self.assertAlmostEqual(
        res_compute["roofline_tflops_per_device"], 1153.5
    )
    self.assertEqual(res_compute["roofline_bound_by"], "compute")
    self.assertAlmostEqual(
        res_compute["wall_clock_roofline_efficiency_pct"],
        (1000.0 / 1153.5) * 100.0,
    )

  def test_apply_roofline_analysis_tpu7x_flat_peak_memory_mode(self):
    """Verify live TPU7X_HARDWARE_SPEC in MEMORY_HBM mode for small and large transfers."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.MEMORY_HBM
    self.mock_benchmark.hardware_spec = system.TPU7X_HARDWARE_SPEC

    # 2 MiB transfer (wall_clock_bandwidth_per_device_gb_s=903.75)
    self.mock_benchmark.get_total_bytes.return_value = 2 * 1024 * 1024
    metrics_2mib = {"wall_clock_bandwidth_per_device_gb_s": 903.75}
    res_2mib = roofline.apply_roofline_analysis(
        self.mock_benchmark, metrics_2mib
    )
    self.assertEqual(res_2mib["peak_hbm_bandwidth_per_device_gb_s"], 3690.0)
    self.assertAlmostEqual(
        res_2mib["wall_clock_roofline_efficiency_pct"],
        (903.75 / 3690.0) * 100.0,
    )
    self.assertAlmostEqual(
        res_2mib["wall_clock_roofline_efficiency_pct"], 24.49, places=2
    )

    # 2048 MiB transfer (wall_clock_bandwidth_per_device_gb_s=3604.0)
    self.mock_benchmark.get_total_bytes.return_value = 2048 * 1024 * 1024
    metrics_2048mib = {"wall_clock_bandwidth_per_device_gb_s": 3604.0}
    res_2048mib = roofline.apply_roofline_analysis(
        self.mock_benchmark, metrics_2048mib
    )
    self.assertEqual(res_2048mib["peak_hbm_bandwidth_per_device_gb_s"], 3690.0)
    self.assertAlmostEqual(
        res_2048mib["wall_clock_roofline_efficiency_pct"],
        (3604.0 / 3690.0) * 100.0,
    )
    self.assertAlmostEqual(
        res_2048mib["wall_clock_roofline_efficiency_pct"],
        97.67,
        places=2,
    )
    self.assertLessEqual(
        res_2048mib["wall_clock_roofline_efficiency_pct"], 100.0
    )

  def test_apply_roofline_analysis_none_hardware_spec(self):
    """Verify that None hardware_spec safely returns metrics unchanged in all modes."""
    self.mock_benchmark.hardware_spec = None
    metrics = {
        "wall_clock_tflops_per_device": 50.0,
        "wall_clock_bandwidth_per_device_gb_s": 80.0,
    }

    # MEMORY_HBM mode with hw_spec=None
    self.mock_benchmark.roofline_mode = constants.RooflineMode.MEMORY_HBM
    res_mem = roofline.apply_roofline_analysis(
        self.mock_benchmark, metrics.copy()
    )
    self.assertEqual(res_mem, metrics)

    # COMPUTE mode with hw_spec=None
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    res_comp = roofline.apply_roofline_analysis(
        self.mock_benchmark, metrics.copy()
    )
    self.assertEqual(res_comp, metrics)

  def test_apply_roofline_analysis_fallback_dtype(self):
    """Verify fallback dtype lookup and warning when requested dtype is not in spec."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "custom_unknown_dtype"
    mock_hw = mock.MagicMock(spec=system.HardwareSpec)
    mock_hw.name = system.TpuVersion.TPU7X
    mock_hw.tflops = system.TflopsSpec(
        peak_tflops_per_device={system.DEFAULT_FALLBACK_DTYPE: 1000.0}
    )
    mock_hw.hbm = system.HbmSpec(peak_bandwidth_gb_s=200.0)
    mock_hw.peak_hbm_bandwidth_per_device = 200.0
    self.mock_benchmark.hardware_spec = mock_hw

    metrics = {"wall_clock_tflops_per_device": 100.0}
    with self.assertLogs(level="WARNING") as log_output:
      res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)

    self.assertIn("roofline_tflops_per_device", res)
    self.assertEqual(res["peak_tflops_per_device"], 1000.0)
    self.assertAlmostEqual(res["wall_clock_compute_utilization_pct"], 10.0)
    self.assertTrue(
        any("Falling back to canonical" in log for log in log_output.output)
    )

  def test_apply_roofline_analysis_missing_fallback_dtype_raises_keyerror(self):
    """Verify KeyError is raised when even canonical fallback dtype is missing."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "unknown_dtype"
    mock_hw = mock.MagicMock(spec=system.HardwareSpec)
    mock_hw.name = system.TpuVersion.TPU7X
    mock_hw.tflops = system.TflopsSpec(
        peak_tflops_per_device={"other_dtype": 500.0}
    )
    mock_hw.hbm = system.HbmSpec(peak_bandwidth_gb_s=200.0)
    mock_hw.peak_hbm_bandwidth_per_device = 200.0
    self.mock_benchmark.hardware_spec = mock_hw

    metrics = {"wall_clock_tflops_per_device": 100.0}
    with self.assertRaises(KeyError):
      roofline.apply_roofline_analysis(self.mock_benchmark, metrics)

  def test_apply_roofline_analysis_unsupported_dtype_skips_compute(self):
    """Verify a `None` peak entry skips compute roofline instead of falling back."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "float4_e2m1fn"
    mock_hw = mock.MagicMock(spec=system.HardwareSpec)
    mock_hw.name = system.TpuVersion.V6E
    mock_hw.tflops = system.TflopsSpec(
        peak_tflops_per_device={
            system.DEFAULT_FALLBACK_DTYPE: 1000.0,
            "float4_e2m1fn": None,
        }
    )
    mock_hw.hbm = system.HbmSpec(peak_bandwidth_gb_s=200.0)
    mock_hw.peak_hbm_bandwidth_per_device = 200.0
    self.mock_benchmark.hardware_spec = mock_hw

    metrics = {"wall_clock_tflops_per_device": 100.0}
    with self.assertLogs(level="WARNING") as log_output:
      res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)

    self.assertEqual(res, {"wall_clock_tflops_per_device": 100.0})
    self.assertNotIn("roofline_tflops_per_device", res)
    self.assertNotIn("roofline_bound_by", res)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", res)
    self.assertTrue(
        any("marked unsupported" in log for log in log_output.output)
    )
    self.assertFalse(
        any("Falling back to canonical" in log for log in log_output.output)
    )

  def test_apply_roofline_analysis_none_fallback_dtype_raises_keyerror(self):
    """Verify KeyError is raised when the canonical fallback dtype is `None`."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "unknown_dtype"
    mock_hw = mock.MagicMock(spec=system.HardwareSpec)
    mock_hw.name = system.TpuVersion.TPU7X
    mock_hw.tflops = system.TflopsSpec(
        peak_tflops_per_device={system.DEFAULT_FALLBACK_DTYPE: None}
    )
    mock_hw.hbm = system.HbmSpec(peak_bandwidth_gb_s=200.0)
    mock_hw.peak_hbm_bandwidth_per_device = 200.0
    self.mock_benchmark.hardware_spec = mock_hw

    metrics = {"wall_clock_tflops_per_device": 100.0}
    with self.assertRaises(KeyError):
      roofline.apply_roofline_analysis(self.mock_benchmark, metrics)

  @parameterized.named_parameters(
      # Ridge point: 100 TFLOPS * 1000 / 200 GB/s = 500 FLOP/byte.
      ("below_ridge", 499.0, constants.ComputeBound.HBM),
      ("at_ridge_tie", 500.0, constants.ComputeBound.COMPUTE),
      ("above_ridge", 501.0, constants.ComputeBound.COMPUTE),
      ("zero_intensity", 0.0, constants.ComputeBound.HBM),
  )
  def test_apply_roofline_analysis_compute_bound_by_ridge_point(
      self, intensity, expected_bound
  ):
    """Verifies `roofline_bound_by` follows the ridge point, ties -> compute."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "bfloat16"
    self.mock_benchmark.get_arithmetic_intensity.return_value = intensity
    self.mock_benchmark.hardware_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=1,
        tflops=system.TflopsSpec(peak_tflops_per_device={"bfloat16": 100.0}),
        hbm=system.HbmSpec(peak_bandwidth_gb_s=200.0),
    )
    # No measured TFLOPS: the bound is static and emitted with the roofline.
    res = roofline.apply_roofline_analysis(self.mock_benchmark, {})
    self.assertEqual(res["roofline_bound_by"], expected_bound)
    self.assertAlmostEqual(
        res["roofline_tflops_per_device"], min(100.0, intensity * 0.2)
    )
    self.assertNotIn("wall_clock_roofline_efficiency_pct", res)

  def test_apply_roofline_analysis_network_ici_mode(self):
    """Verify NETWORK_ICI emits peak and per-domain ICI efficiency."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.NETWORK_ICI
    self.mock_benchmark.get_peak_ici_bandwidth_per_chip.return_value = 200.0
    metrics = {
        "wall_clock_bandwidth_per_chip_gb_s": 100.0,
        "xprof_bandwidth_per_chip_gb_s": 150.0,
    }
    res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertEqual(res["peak_ici_bandwidth_per_chip_gb_s"], 200.0)
    self.assertAlmostEqual(res["wall_clock_roofline_efficiency_pct"], 50.0)
    self.assertAlmostEqual(res["xprof_roofline_efficiency_pct"], 75.0)
    self.assertNotIn("intensity", res)
    self.assertNotIn("roofline_bound_by", res)
    self.assertNotIn("peak_hbm_bandwidth_per_device_gb_s", res)

  def test_apply_roofline_analysis_network_ici_skips_missing_domain(self):
    """Verify ICI efficiency is only emitted for domains with a bandwidth."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.NETWORK_ICI
    self.mock_benchmark.get_peak_ici_bandwidth_per_chip.return_value = 200.0
    metrics = {
        "wall_clock_bandwidth_per_chip_gb_s": 100.0,
        "xprof_bandwidth_per_chip_gb_s": None,
    }
    res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertIn("wall_clock_roofline_efficiency_pct", res)
    self.assertNotIn("xprof_roofline_efficiency_pct", res)

  def test_apply_roofline_analysis_network_ici_no_peak(self):
    """Verify no ICI keys are added when the benchmark has no modeled peak."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.NETWORK_ICI
    self.mock_benchmark.get_peak_ici_bandwidth_per_chip.return_value = None
    metrics = {"wall_clock_bandwidth_per_chip_gb_s": 100.0}
    res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertEqual(res, {"wall_clock_bandwidth_per_chip_gb_s": 100.0})

  def _set_host_link(self, scope: str, peak: float | None) -> None:
    self.mock_benchmark.roofline_mode = constants.RooflineMode.HOST_DEVICE_LINK
    self.mock_benchmark.config = mock.Mock(scope=scope)
    self.mock_benchmark.get_peak_host_link_bandwidth.return_value = peak

  def test_apply_roofline_analysis_host_link_uses_measured_scope(self):
    """Verify HOST_DEVICE_LINK names the peak and efficiency by scope."""
    for scope in ("device", "chip", "host"):
      with self.subTest(scope=scope):
        self._set_host_link(scope, 200.0)
        metrics = {
            f"wall_clock_bandwidth_per_{scope}_gb_s": 150.0,
            f"xprof_bandwidth_per_{scope}_gb_s": 180.0,
        }
        # Derived smaller-scope shares must not drive the efficiency.
        if scope != "device":
          metrics["wall_clock_bandwidth_per_device_gb_s"] = 1.0
          metrics["xprof_bandwidth_per_device_gb_s"] = 1.0
        res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
        self.assertEqual(res[f"peak_link_bandwidth_per_{scope}_gb_s"], 200.0)
        self.assertAlmostEqual(res["wall_clock_roofline_efficiency_pct"], 75.0)
        self.assertAlmostEqual(res["xprof_roofline_efficiency_pct"], 90.0)
        other_scopes = {"device", "chip", "host"} - {scope}
        for other in other_scopes:
          self.assertNotIn(f"peak_link_bandwidth_per_{other}_gb_s", res)
        self.assertEqual(res["roofline_bound_by"], "pcie")

  def test_apply_roofline_analysis_host_link_skips_missing_domain(self):
    """Verify efficiency is only emitted for domains with a bandwidth."""
    self._set_host_link("host", 128.0)
    metrics = {
        "wall_clock_bandwidth_per_host_gb_s": 64.0,
        "xprof_bandwidth_per_host_gb_s": None,
    }
    res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertAlmostEqual(res["wall_clock_roofline_efficiency_pct"], 50.0)
    self.assertNotIn("xprof_roofline_efficiency_pct", res)

  def test_apply_roofline_analysis_host_link_not_clamped(self):
    """Verify efficiency above 100% is reported as-is."""
    self._set_host_link("chip", 64.0)
    metrics = {"wall_clock_bandwidth_per_chip_gb_s": 80.0}
    res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertAlmostEqual(res["wall_clock_roofline_efficiency_pct"], 125.0)

  def test_apply_roofline_analysis_host_link_no_peak(self):
    """Verify no host-link roofline keys are added without a positive peak."""
    for peak in (None, 0.0):
      with self.subTest(peak=peak):
        self._set_host_link("host", peak)
        metrics = {"wall_clock_bandwidth_per_host_gb_s": 64.0}
        res = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
        self.assertEqual(res, {"wall_clock_bandwidth_per_host_gb_s": 64.0})

  @parameterized.named_parameters(
      (
          "memory_bound",
          float(2 * 1 * 4096 * 4096),
          float((1 * 4096 + 4096 * 4096 + 1 * 4096) * 2),
          2.0e-5,
          5.0e-6,
          "hbm_utilization_pct",
          "compute_utilization_pct",
      ),
      (
          "compute_bound",
          float(2 * 4096 * 4096 * 4096),
          float(3 * 4096 * 4096 * 2),
          2.0e-4,
          1.0e-4,
          "compute_utilization_pct",
          "hbm_utilization_pct",
      ),
  )
  def test_apply_roofline_analysis_compute_identity(
      self,
      flops,
      bytes_moved,
      wall_clock_s,
      xprof_s,
      binding_metric,
      non_binding_metric,
  ):
    """Verifies efficiency == max(compute_util, hbm_util) without clamping."""
    self.mock_benchmark.roofline_mode = constants.RooflineMode.COMPUTE
    self.mock_benchmark.get_compute_dtype.return_value = "bfloat16"
    self.mock_benchmark.get_arithmetic_intensity.return_value = (
        flops / bytes_moved
    )
    hw_spec = system.TPU7X_HARDWARE_SPEC
    self.mock_benchmark.hardware_spec = hw_spec
    expected_peak_tflops = hw_spec.tflops.peak_tflops_per_device["bfloat16"]
    expected_peak_bw = hw_spec.peak_hbm_bandwidth_per_device

    # xprof latency is chosen below the hardware ceiling so the binding
    # utilization exceeds 100% and verifies values are never clamped.
    latencies_s = {
        constants.TimingDomain.WALL_CLOCK: wall_clock_s,
        constants.TimingDomain.XPROF: xprof_s,
    }
    metrics = {
        f"{domain}_tflops_per_device": (flops / latency_s) / 1e12
        for domain, latency_s in latencies_s.items()
    }

    result = roofline.apply_roofline_analysis(self.mock_benchmark, metrics)
    self.assertEqual(result["peak_tflops_per_device"], expected_peak_tflops)

    for domain, latency_s in latencies_s.items():
      hbm_bw = result[f"{domain}_hbm_bandwidth_per_device_gb_s"]
      compute_util = result[f"{domain}_compute_utilization_pct"]
      hbm_util = result[f"{domain}_hbm_utilization_pct"]
      efficiency = result[f"{domain}_roofline_efficiency_pct"]
      expected_hbm_bw = (bytes_moved / latency_s) / 1e9
      expected_compute_util = (
          ((flops / latency_s) / 1e12) / expected_peak_tflops * 100.0
      )
      expected_hbm_util = expected_hbm_bw / expected_peak_bw * 100.0
      self.assertTrue(math.isclose(hbm_bw, expected_hbm_bw, rel_tol=1e-9))
      self.assertTrue(
          math.isclose(compute_util, expected_compute_util, rel_tol=1e-9)
      )
      self.assertTrue(math.isclose(hbm_util, expected_hbm_util, rel_tol=1e-9))
      self.assertEqual(efficiency, max(compute_util, hbm_util))
      self.assertGreater(
          result[f"{domain}_{binding_metric}"],
          result[f"{domain}_{non_binding_metric}"],
      )

    self.assertGreater(result[f"xprof_{binding_metric}"], 100.0)
    # The bound is the resource of the binding utilization.
    self.assertEqual(
        result["roofline_bound_by"],
        binding_metric.removesuffix("_utilization_pct"),
    )


if __name__ == "__main__":
  absltest.main()
