"""Tests for benchmark report and ASCII table formatting."""

import io
import json
import os
import tempfile
from typing import Any
from unittest import mock
import warnings

from absl.testing import absltest
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.tests import test_report_utils
import numpy as np
import pandas as pd


def _make_metadata(
    name: str = "DummyBenchmark",
    params: dict[str, Any] | None = None,
    platform_info: platform.PlatformInfo | None = None,
    hardware_spec: system.HardwareSpec | None = None,
    test_name: str | None = None,
    start_time: str = "2026-08-18T10:00:00",
    end_time: str = "2026-08-18T10:01:00",
    xla_flags: str = "",
    libtpu_init_args: str = "",
) -> base.BenchmarkMetadata:
  """Creates a dummy BenchmarkMetadata for testing."""
  return base.BenchmarkMetadata(
      benchmark_name=name,
      test_name=test_name or f"{name}_test",
      start_time=start_time,
      end_time=end_time,
      params=params or {},
      platform_info=platform_info
      if platform_info is not None
      else test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
      hardware_spec=hardware_spec
      if hardware_spec is not None
      else test_report_utils.DEFAULT_TEST_HARDWARE_SPEC,
      xla_flags=xla_flags,
      libtpu_init_args=libtpu_init_args,
  )


def _make_result(
    name: str = "DummyBenchmark",
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    metadata: base.BenchmarkMetadata | None = None,
    durations_ms: list[float] | None = None,
) -> base.BenchmarkResult:
  """Creates a dummy BenchmarkResult for testing."""
  if metadata is None:
    metadata = _make_metadata(name=name, params=params)
  return base.BenchmarkResult(
      metadata=metadata,
      metrics=metrics or {},
      timings=base.BenchmarkTimings(
          wall_clock=base.WallClockTimings(
              durations_ms=durations_ms if durations_ms is not None else [1.0]
          )
      ),
  )


@registry.benchmark_registry.register("dummy_report_benchmark")
class DummyBenchmark(base.BaseBenchmark):
  """A dummy benchmark for report testing."""

  REPORT_SCHEMA = (
      ("param_col", report.format_str),
      ("metric_val", report.format_2f),
  )


@registry.benchmark_registry.register("dummy_report_benchmark_1")
class DummyBenchmark1(base.BaseBenchmark):
  """First dummy benchmark for report testing."""

  REPORT_SCHEMA = (
      ("param1", report.format_str),
      ("metric1", report.format_2f),
  )


@registry.benchmark_registry.register("dummy_report_benchmark_2")
class DummyBenchmark2(base.BaseBenchmark):
  """Second dummy benchmark for report testing."""

  REPORT_SCHEMA = (
      ("param2", report.format_str),
      ("metric2", report.format_4f),
  )


@registry.benchmark_registry.register("dummy_empty_schema_benchmark")
class DummyEmptySchemaBenchmark(base.BaseBenchmark):
  """Dummy benchmark with empty schema."""

  REPORT_SCHEMA = ()
  REPORT_FORMATTERS = ()


class DummyNoSchemaBenchmark(base.BaseBenchmark):
  """Benchmark without REPORT_SCHEMA attribute."""


@registry.benchmark_registry.register("dummy_dual_formatter_benchmark")
class DummyDualFormatterBenchmark(base.BaseBenchmark):
  """Dummy benchmark with multiple formatters."""

  REPORT_SCHEMA = (
      ("dtype", report.format_str),
      ("src_device_id", report.format_str),
      ("dst_device_id", report.format_str),
      ("wall_clock_bandwidth_per_device_gb_s", report.format_2f),
  )
  REPORT_FORMATTERS = (
      report.format_standard_table,
      report.format_device_matrix,
  )


class ReportTest(absltest.TestCase):
  """Tests for benchmark table formatting and report generation."""

  def test_render_banner_box(self):
    """Tests _render_banner_box helper formatting, min_width, and padding."""
    # pylint: disable=protected-access
    # Test default min_width (88)
    box = report._render_banner_box("Short Title", "Line 1\nLine 2")
    lines = box.splitlines()
    self.assertLen(lines, 6)
    self.assertEqual(lines[0], "=" * report.DEFAULT_BANNER_MIN_WIDTH)
    self.assertEqual(lines[1], "Short Title")
    self.assertEqual(lines[2], "=" * report.DEFAULT_BANNER_MIN_WIDTH)
    self.assertEqual(lines[3], "Line 1")
    self.assertEqual(lines[4], "Line 2")
    self.assertEqual(lines[5], "=" * report.DEFAULT_BANNER_MIN_WIDTH)

    # Test title wider than min_width with padding
    long_title = "T" * 90
    box_long = report._render_banner_box(long_title, "content")
    expected_width = len(long_title) + report.DEFAULT_BANNER_PADDING
    self.assertEqual(box_long.splitlines()[0], "=" * expected_width)

  def test_format_benchmark_table(self):
    """Tests declarative format_benchmark_table formatting."""
    self.assertEqual(
        report.format_benchmark_table(pd.DataFrame(), schema=[], title="empty"),
        "",
    )
    schema = [
        ("param_col", report.format_str),
        ("metric_val", report.format_2f),
        ("missing_col", report.format_str),
        ("xprof_p50_ms", report.format_4f),
    ]
    df = pd.DataFrame([{"param_col": "hello", "metric_val": 12.3456}])
    table = report.format_benchmark_table(df, schema=schema, title="custom")
    self.assertIn("Benchmark Results (custom)", table)
    self.assertIn("param_col", table)
    self.assertIn("metric_val", table)
    self.assertIn("missing_col", table)
    self.assertNotIn("xprof_p50_ms", table)  # skipped when absent
    self.assertIn("hello", table)
    self.assertIn("12.35", table)
    self.assertIn("-", table)  # missing column formatted as '-'
    self.assertTrue(table.startswith("="))
    self.assertTrue(table.endswith("="))

  def test_format_benchmark_table_scope_bandwidth_missing_markers(self):
    """Tests format_benchmark_table keeps all scope-bandwidth columns and renders None as '-'."""
    schema = [
        ("scope", report.format_str),
        ("wall_clock_bandwidth_per_device_gb_s", report.format_2f),
        ("wall_clock_bandwidth_per_chip_gb_s", report.format_2f),
        ("wall_clock_bandwidth_per_host_gb_s", report.format_2f),
        ("xprof_bandwidth_per_device_gb_s", report.format_2f),
        ("xprof_bandwidth_per_chip_gb_s", report.format_2f),
        ("xprof_bandwidth_per_host_gb_s", report.format_2f),
    ]
    # Single-scope device DataFrame without XProf: all three wall_clock scope
    # columns are present (larger scopes all-None -> '-'); xprof_* omitted.
    df_device = pd.DataFrame([{
        "scope": "device",
        "wall_clock_bandwidth_per_device_gb_s": 56.6,
        "wall_clock_bandwidth_per_chip_gb_s": None,
        "wall_clock_bandwidth_per_host_gb_s": None,
    }])
    with warnings.catch_warnings():
      warnings.simplefilter("error", FutureWarning)
      table_device = report.format_benchmark_table(
          df_device, schema=schema, title="DeviceOnly"
      )
    self.assertIn("wall_clock_bandwidth_per_device_gb_s", table_device)
    self.assertIn("wall_clock_bandwidth_per_chip_gb_s", table_device)
    self.assertIn("wall_clock_bandwidth_per_host_gb_s", table_device)
    self.assertNotIn("xprof_bandwidth_per_", table_device)
    self.assertIn("56.60", table_device)
    self.assertIn("-", table_device)
    self.assertNotIn("None", table_device)

    # Single-scope chip DataFrame with XProf: all six bandwidth columns are
    # present; per_device is derived, per_chip is measured, per_host is '-'.
    df_xprof = pd.DataFrame([{
        "scope": "chip",
        "wall_clock_bandwidth_per_device_gb_s": 28.35,
        "wall_clock_bandwidth_per_chip_gb_s": 56.7,
        "wall_clock_bandwidth_per_host_gb_s": None,
        "xprof_bandwidth_per_device_gb_s": 29.0,
        "xprof_bandwidth_per_chip_gb_s": 58.0,
        "xprof_bandwidth_per_host_gb_s": None,
    }])
    with warnings.catch_warnings():
      warnings.simplefilter("error", FutureWarning)
      table_xprof = report.format_benchmark_table(
          df_xprof, schema=schema, title="ChipXprof"
      )
    for col_name, _ in schema:
      self.assertIn(col_name, table_xprof)
    self.assertIn("28.35", table_xprof)
    self.assertIn("56.70", table_xprof)
    self.assertIn("29.00", table_xprof)
    self.assertIn("58.00", table_xprof)
    self.assertIn("-", table_xprof)
    self.assertNotIn("None", table_xprof)

    # Multi-scope sweep DataFrame (device, chip, host).
    df_sweep = pd.DataFrame([
        {
            "scope": "device",
            "wall_clock_bandwidth_per_device_gb_s": 15.0,
            "wall_clock_bandwidth_per_chip_gb_s": None,
            "wall_clock_bandwidth_per_host_gb_s": None,
        },
        {
            "scope": "chip",
            "wall_clock_bandwidth_per_device_gb_s": 15.0,
            "wall_clock_bandwidth_per_chip_gb_s": 30.0,
            "wall_clock_bandwidth_per_host_gb_s": None,
        },
        {
            "scope": "host",
            "wall_clock_bandwidth_per_device_gb_s": 15.0,
            "wall_clock_bandwidth_per_chip_gb_s": 30.0,
            "wall_clock_bandwidth_per_host_gb_s": 120.0,
        },
    ])
    with warnings.catch_warnings():
      warnings.simplefilter("error", FutureWarning)
      table_sweep = report.format_benchmark_table(
          df_sweep, schema=schema, title="Sweep"
      )
    self.assertIn("wall_clock_bandwidth_per_device_gb_s", table_sweep)
    self.assertIn("wall_clock_bandwidth_per_chip_gb_s", table_sweep)
    self.assertIn("wall_clock_bandwidth_per_host_gb_s", table_sweep)
    self.assertIn("15.00", table_sweep)
    self.assertIn("30.00", table_sweep)
    self.assertIn("120.00", table_sweep)
    self.assertIn("-", table_sweep)
    self.assertNotIn("None", table_sweep)

  def test_host_to_device_host_scope_console_csv_json_rendering(self):
    """Verifies console table, CSV, and JSON renderings of derived and None scopes."""
    res_host = _make_result(
        "HostToDeviceBenchmark",
        params={
            "dtype": "bfloat16",
            "transfer_backend": "tpu_sync",
            "scope": "host",
            "data_size": "256MiB",
        },
        metrics={
            "num_devices": 8,
            "data_size_bytes": 268435456,
            "wall_clock_p50_ms": 14.0274,
            "wall_clock_bandwidth_per_device_gb_s": 19.15,
            "wall_clock_bandwidth_per_chip_gb_s": 38.30,
            "wall_clock_bandwidth_per_host_gb_s": 153.20,
            "xprof_p50_ms": 14.0100,
            "xprof_bandwidth_per_device_gb_s": 19.17,
            "xprof_bandwidth_per_chip_gb_s": 38.34,
            "xprof_bandwidth_per_host_gb_s": 153.36,
        },
    )
    res_chip = _make_result(
        "HostToDeviceBenchmark",
        params={
            "dtype": "bfloat16",
            "transfer_backend": "tpu_sync",
            "scope": "chip",
            "data_size": "256MiB",
        },
        metrics={
            "num_devices": 2,
            "data_size_bytes": 268435456,
            "wall_clock_p50_ms": 9.4600,
            "wall_clock_bandwidth_per_device_gb_s": 28.35,
            "wall_clock_bandwidth_per_chip_gb_s": 56.70,
            "wall_clock_bandwidth_per_host_gb_s": None,
            "xprof_p50_ms": 9.4500,
            "xprof_bandwidth_per_device_gb_s": 28.40,
            "xprof_bandwidth_per_chip_gb_s": 56.80,
            "xprof_bandwidth_per_host_gb_s": None,
        },
    )

    class DummyH2D:
      REPORT_SCHEMA = (
          ("dtype", report.format_str),
          ("transfer_backend", report.format_str),
          ("scope", report.format_str),
          ("num_devices", report.format_str),
          ("data_size", report.format_str),
          ("data_size_bytes", report.format_str),
          ("wall_clock_p50_ms", report.format_4f),
          ("wall_clock_bandwidth_per_device_gb_s", report.format_2f),
          ("wall_clock_bandwidth_per_chip_gb_s", report.format_2f),
          ("wall_clock_bandwidth_per_host_gb_s", report.format_2f),
          ("xprof_p50_ms", report.format_4f),
          ("xprof_bandwidth_per_device_gb_s", report.format_2f),
          ("xprof_bandwidth_per_chip_gb_s", report.format_2f),
          ("xprof_bandwidth_per_host_gb_s", report.format_2f),
      )

    df = report.results_to_dataframe([res_host, res_chip])
    table = report.format_standard_table(df, DummyH2D)
    for col_name, _ in DummyH2D.REPORT_SCHEMA:
      self.assertIn(col_name, table)
    self.assertNotIn("None", table)
    self.assertNotIn("NaN", table)
    for val in ("19.15", "38.30", "153.20", "28.35", "56.70"):
      self.assertIn(val, table)
    self.assertIn("-", table)

    with tempfile.TemporaryDirectory() as tmpdir:
      report.save_output([res_host, res_chip], tmpdir)
      csv_path = os.path.join(tmpdir, "summary.csv")
      json_path = os.path.join(tmpdir, "detailed.json")

      with open(csv_path, "r") as f:
        csv_text = f.read()
      self.assertNotIn("None", csv_text)
      self.assertNotIn("NaN", csv_text)
      csv_df = pd.read_csv(csv_path)
      self.assertAlmostEqual(
          csv_df["wall_clock_bandwidth_per_device_gb_s"].iloc[0], 19.15
      )
      self.assertAlmostEqual(
          csv_df["wall_clock_bandwidth_per_chip_gb_s"].iloc[0], 38.30
      )
      self.assertAlmostEqual(
          csv_df["wall_clock_bandwidth_per_host_gb_s"].iloc[0], 153.20
      )
      self.assertAlmostEqual(
          csv_df["wall_clock_bandwidth_per_device_gb_s"].iloc[1], 28.35
      )
      self.assertAlmostEqual(
          csv_df["wall_clock_bandwidth_per_chip_gb_s"].iloc[1], 56.70
      )
      self.assertTrue(
          pd.isna(csv_df["wall_clock_bandwidth_per_host_gb_s"].iloc[1])
      )
      self.assertTrue(pd.isna(csv_df["xprof_bandwidth_per_host_gb_s"].iloc[1]))

      with open(json_path, "r") as f:
        json_text = f.read()
      self.assertNotIn("None", json_text)
      self.assertNotIn("NaN", json_text)
      parsed = json.loads(json_text)
      host_metrics = parsed[0]["metrics"]
      self.assertEqual(
          host_metrics["wall_clock_bandwidth_per_device_gb_s"], 19.15
      )
      self.assertEqual(
          host_metrics["wall_clock_bandwidth_per_chip_gb_s"], 38.30
      )
      self.assertEqual(
          host_metrics["wall_clock_bandwidth_per_host_gb_s"], 153.20
      )
      chip_metrics = parsed[1]["metrics"]
      self.assertEqual(
          chip_metrics["wall_clock_bandwidth_per_device_gb_s"], 28.35
      )
      self.assertEqual(
          chip_metrics["wall_clock_bandwidth_per_chip_gb_s"], 56.70
      )
      self.assertIsNone(chip_metrics["wall_clock_bandwidth_per_host_gb_s"])
      self.assertIsNone(chip_metrics["xprof_bandwidth_per_host_gb_s"])

  def test_results_to_dataframe(self):
    """Tests flattening BenchmarkResult objects into an unformatted DataFrame."""
    self.assertTrue(report.results_to_dataframe([]).empty)
    res = _make_result(
        "DummyBenchmark",
        params={"m": 1024, "n": 2048},
        metrics={
            "wall_clock_avg_ms": 1.23,
            "wall_clock_tflops_per_device": 500.0,
        },
        metadata=_make_metadata(
            "DummyBenchmark",
            params={"m": 1024, "n": 2048},
            xla_flags="--xla_test_flag=1",
            libtpu_init_args="--tpu_arg=2",
        ),
    )
    df = report.results_to_dataframe([res])
    self.assertLen(df, 1)
    self.assertEqual(df["benchmark"].iloc[0], "DummyBenchmark")
    self.assertEqual(df["test_name"].iloc[0], "DummyBenchmark_test")
    self.assertEqual(df["m"].iloc[0], 1024)
    self.assertEqual(df["n"].iloc[0], 2048)
    self.assertEqual(df["tpu_type"].iloc[0], system.TpuVersion.TPU7X.value)
    self.assertEqual(df["xla_flags"].iloc[0], "--xla_test_flag=1")
    self.assertEqual(df["libtpu_init_args"].iloc[0], "--tpu_arg=2")
    self.assertNotIn("KET_ms", df.columns)
    self.assertNotIn("throughput", df.columns)
    self.assertEqual(df["start"].iloc[0], "2026-08-18T10:00:00")

    # Robust handling of empty/missing metadata
    res_empty = _make_result(
        name="", params={}, metrics={"wall_clock_avg_ms": 1.0}
    )
    df_none = report.results_to_dataframe([res_empty])
    self.assertLen(df_none, 1)
    self.assertEqual(df_none["benchmark"].iloc[0], "")
    self.assertEqual(df_none["xla_flags"].iloc[0], "")
    self.assertEqual(df_none["libtpu_init_args"].iloc[0], "")
    self.assertNotIn("KET_ms", df_none.columns)
    self.assertNotIn("throughput", df_none.columns)

  def test_value_formatters(self):
    """Tests float, 2f, 4f, and string formatters with valid and invalid inputs."""
    # format_float
    self.assertEqual(report.format_float(3.14159, precision=3), "3.142")
    self.assertEqual(report.format_float(12.3456, precision=1), "12.3")
    self.assertEqual(report.format_float(3.14159), "3.14")
    self.assertEqual(report.format_float(42, precision=2), "42.00")
    self.assertEqual(
        report.format_float(np.float32(1.23456), precision=3), "1.235"
    )
    self.assertEqual(report.format_float(np.int64(10), precision=1), "10.0")
    self.assertEqual(report.format_float(None), "-")
    self.assertEqual(report.format_float(True), "-")
    self.assertEqual(report.format_float(False), "-")
    self.assertEqual(report.format_float(np.bool_(True)), "-")
    self.assertEqual(report.format_float(np.bool_(False)), "-")
    self.assertEqual(report.format_float(float("nan")), "-")
    self.assertEqual(report.format_float(np.nan), "-")
    self.assertEqual(report.format_float(float("inf")), "-")
    self.assertEqual(report.format_float(float("-inf")), "-")
    self.assertEqual(report.format_float("invalid_str"), "-")

    # format_2f
    self.assertEqual(report.format_2f(3769.107), "3769.11")
    self.assertEqual(report.format_2f(7538.214), "7538.21")
    self.assertEqual(report.format_2f(100), "100.00")
    self.assertEqual(report.format_2f(np.float64(100.0)), "100.00")
    self.assertEqual(report.format_2f(np.float32(100.5)), "100.50")
    self.assertEqual(report.format_2f(np.int32(5)), "5.00")
    self.assertEqual(report.format_2f(None), "-")
    self.assertEqual(report.format_2f(True), "-")
    self.assertEqual(report.format_2f(False), "-")
    self.assertEqual(report.format_2f(np.bool_(True)), "-")
    self.assertEqual(report.format_2f(float("nan")), "-")
    self.assertEqual(report.format_2f(float("inf")), "-")
    self.assertEqual(report.format_2f(float("-inf")), "-")
    self.assertEqual(report.format_2f("invalid"), "-")

    # format_4f
    self.assertEqual(report.format_4f(0.07111), "0.0711")
    self.assertEqual(report.format_4f(np.float32(1.23456)), "1.2346")
    self.assertEqual(report.format_4f(5), "5.0000")
    self.assertEqual(report.format_4f(np.int64(7)), "7.0000")
    self.assertEqual(report.format_4f(None), "-")
    self.assertEqual(report.format_4f(True), "-")
    self.assertEqual(report.format_4f(False), "-")
    self.assertEqual(report.format_4f(np.bool_(False)), "-")
    self.assertEqual(report.format_4f(float("nan")), "-")
    self.assertEqual(report.format_4f(float("inf")), "-")
    self.assertEqual(report.format_4f(float("-inf")), "-")
    self.assertEqual(report.format_4f("invalid"), "-")

    # format_str
    self.assertEqual(report.format_str("copy"), "copy")
    self.assertEqual(report.format_str(123), "123")
    self.assertEqual(report.format_str(None), "-")
    self.assertEqual(report.format_str(""), "-")
    self.assertEqual(report.format_str(float("nan")), "-")
    self.assertEqual(report.format_str(np.nan), "-")
    self.assertEqual(report.format_str(pd.NA), "-")

  def test_format_standard_table(self):
    """Tests format_standard_table rendering schema from benchmark class."""
    dummy_res = _make_result(
        "DummyBenchmark",
        params={"param_col": "val1"},
        metrics={"metric_val": 123.456},
    )
    df = report.results_to_dataframe([dummy_res])
    table = report.format_standard_table(df, DummyBenchmark)
    self.assertIn("Benchmark Results (DummyBenchmark)", table)
    self.assertIn("param_col", table)
    self.assertIn("metric_val", table)
    self.assertIn("val1", table)
    self.assertIn("123.46", table)

  def test_format_standard_table_empty_or_missing_schema(self):
    """Tests format_standard_table returns empty string on empty/missing schema (ProductiveCoverage)."""
    df = pd.DataFrame([{"col": 1}])
    self.assertEqual(
        report.format_standard_table(df, DummyEmptySchemaBenchmark), ""
    )
    self.assertEqual(
        report.format_standard_table(df, DummyNoSchemaBenchmark), ""
    )

  def test_format_standard_table_empty_or_none_df(self):
    """Tests format_standard_table returns empty string on None or empty DataFrame."""
    self.assertEqual(report.format_standard_table(None, DummyBenchmark), "")
    self.assertEqual(
        report.format_standard_table(pd.DataFrame(), DummyBenchmark), ""
    )

  def test_format_device_matrix(self):
    """Tests format_device_matrix with single-sweep and multi-sweep configurations."""
    # Empty / invalid
    self.assertEqual(report.format_device_matrix(None), "")
    self.assertEqual(report.format_device_matrix(pd.DataFrame()), "")
    self.assertEqual(
        report.format_device_matrix(
            pd.DataFrame([{
                "src_device_id": 0,
                "wall_clock_bandwidth_per_device_gb_s": 100.0,
            }])
        ),
        "",
    )

    # Single-sweep (with missing pair formatted as '-')
    single_sweep_data = [
        {
            "src_device_id": 0,
            "dst_device_id": 1,
            "wall_clock_bandwidth_per_device_gb_s": 50.0,
        },
        {
            "src_device_id": 1,
            "dst_device_id": 0,
            "wall_clock_bandwidth_per_device_gb_s": 55.0,
        },
        {
            "src_device_id": 2,
            "dst_device_id": 0,
            "wall_clock_bandwidth_per_device_gb_s": 60.0,
        },
    ]
    single_matrix = report.format_device_matrix(
        pd.DataFrame(single_sweep_data),
        bench_cls=DummyDualFormatterBenchmark,
    )
    self.assertIn(
        "Device-to-Device Bandwidth Matrix (Wall Clock GB/s)", single_matrix
    )
    self.assertIn("D0", single_matrix)
    self.assertIn("D1", single_matrix)
    self.assertIn("D2", single_matrix)
    self.assertEqual(report.DEFAULT_DIAGONAL_MARKER, "X")
    self.assertIn(report.DEFAULT_DIAGONAL_MARKER, single_matrix)
    self.assertEqual(single_matrix.count(report.DEFAULT_DIAGONAL_MARKER), 3)
    row_tokens = {
        parts[0]: parts[1:]
        for line in single_matrix.splitlines()
        if (parts := line.split()) and parts[0] in ("D0", "D1", "D2")
    }
    self.assertEqual(row_tokens["D0"][0], report.DEFAULT_DIAGONAL_MARKER)
    self.assertEqual(row_tokens["D1"][1], report.DEFAULT_DIAGONAL_MARKER)
    self.assertEqual(row_tokens["D2"][2], report.DEFAULT_DIAGONAL_MARKER)
    self.assertIn("50.00", single_matrix)
    self.assertIn("55.00", single_matrix)
    self.assertIn("-", single_matrix)
    self.assertTrue(single_matrix.startswith("="))
    self.assertTrue(single_matrix.endswith("="))

    # Custom diagonal marker
    custom_matrix = report.format_device_matrix(
        pd.DataFrame(single_sweep_data),
        diagonal_marker="N/A",
    )
    self.assertIn("N/A", custom_matrix)
    self.assertEqual(custom_matrix.count("N/A"), 3)
    custom_tokens = {
        parts[0]: parts[1:]
        for line in custom_matrix.splitlines()
        if (parts := line.split()) and parts[0] in ("D0", "D1", "D2")
    }
    self.assertEqual(custom_tokens["D0"][0], "N/A")
    self.assertEqual(custom_tokens["D1"][1], "N/A")
    self.assertEqual(custom_tokens["D2"][2], "N/A")

    # Multi-sweep
    multi_sweep_data = [
        {
            "dtype": "bfloat16",
            "direction": "uni",
            "data_size": "1GiB",
            "src_device_id": 0,
            "dst_device_id": 1,
            "wall_clock_bandwidth_per_device_gb_s": 80.0,
        },
        {
            "dtype": "bfloat16",
            "direction": "uni",
            "data_size": "1GiB",
            "src_device_id": 1,
            "dst_device_id": 0,
            "wall_clock_bandwidth_per_device_gb_s": 85.0,
        },
        {
            "dtype": "float32",
            "direction": "bi",
            "data_size": "2GiB",
            "src_device_id": 0,
            "dst_device_id": 1,
            "wall_clock_bandwidth_per_device_gb_s": 160.0,
        },
        {
            "dtype": "float32",
            "direction": "bi",
            "data_size": "2GiB",
            "src_device_id": 1,
            "dst_device_id": 0,
            "wall_clock_bandwidth_per_device_gb_s": 165.0,
        },
    ]
    multi_matrix = report.format_device_matrix(pd.DataFrame(multi_sweep_data))
    self.assertIn(
        "Device-to-Device Bandwidth Matrix (Wall Clock GB/s) [dtype=bfloat16,"
        " direction=uni, data_size=1GiB]",
        multi_matrix,
    )
    self.assertIn(
        "Device-to-Device Bandwidth Matrix (Wall Clock GB/s) [dtype=float32,"
        " direction=bi, data_size=2GiB]",
        multi_matrix,
    )
    self.assertIn("80.00", multi_matrix)
    self.assertIn("160.00", multi_matrix)
    self.assertLen(multi_matrix.split("\n\n"), 2)

  def test_format_device_matrix_orders_by_device_id(self):
    """Tests rows and columns follow numeric device id, not row order."""
    # Non-contiguous ids, as on multi-slice; 100000 sorts after 6 numerically.
    data = [
        {
            "src_device_id": src,
            "dst_device_id": dst,
            "wall_clock_bandwidth_per_device_gb_s": 1.0,
        }
        for src, dst in ((100000, 6), (6, 4), (4, 100000))
    ]
    matrix = report.format_device_matrix(pd.DataFrame(data))
    header = next(
        line.split() for line in matrix.splitlines() if "D100000" in line
    )
    self.assertEqual(header, ["D4", "D6", "D100000"])

  def test_format_device_matrix_preserves_nan_sweep_keys(self):
    """Tests format_device_matrix preserves sweep keys with None/NaN."""
    nan_sweep_data = [
        {
            "dtype": None,
            "direction": "uni",
            "data_size": "1GiB",
            "src_device_id": 0,
            "dst_device_id": 1,
            "wall_clock_bandwidth_per_device_gb_s": 75.0,
        },
        {
            "dtype": None,
            "direction": "uni",
            "data_size": "1GiB",
            "src_device_id": 1,
            "dst_device_id": 0,
            "wall_clock_bandwidth_per_device_gb_s": 80.0,
        },
    ]
    matrix = report.format_device_matrix(pd.DataFrame(nan_sweep_data))
    self.assertTrue(matrix)
    self.assertIn(
        "Device-to-Device Bandwidth Matrix (Wall Clock GB/s) [dtype=nan,"
        " direction=uni, data_size=1GiB]",
        matrix,
    )
    self.assertIn("D0", matrix)
    self.assertIn("D1", matrix)
    self.assertIn(report.DEFAULT_DIAGONAL_MARKER, matrix)
    self.assertIn("75.00", matrix)
    self.assertIn("80.00", matrix)

  def test_generate_benchmark_report(self):
    """Tests report generation executing registered REPORT_FORMATTERS."""
    self.assertEqual(report.generate_benchmark_report(None), "")
    self.assertEqual(report.generate_benchmark_report(pd.DataFrame()), "")
    self.assertEqual(
        report.generate_benchmark_report(pd.DataFrame([{"foo": 1}])), ""
    )

    # Unknown benchmark without schema returns empty string
    unknown_res = _make_result("UnknownBench", {}, {})
    self.assertEqual(
        report.generate_benchmark_report(
            report.results_to_dataframe([unknown_res])
        ),
        "",
    )

    # Registered benchmark executing formatters
    dummy_res = _make_result(
        "DummyBenchmark",
        params={"param_col": "val1"},
        metrics={"metric_val": 123.45},
    )
    df = report.results_to_dataframe([dummy_res, unknown_res])
    rep = report.generate_benchmark_report(df)
    self.assertIn("Benchmark Results (DummyBenchmark)", rep)
    self.assertIn("val1", rep)
    self.assertIn("123.45", rep)
    self.assertEqual(rep.count("Benchmark Results (DummyBenchmark)"), 1)

  def test_generate_benchmark_report_multi_benchmark(self):
    """Tests multi-benchmark report generation with two distinct registered benchmarks."""
    res1 = _make_result(
        "DummyBenchmark1",
        params={"param1": "foo"},
        metrics={"metric1": 42.0},
    )
    res2 = _make_result(
        "DummyBenchmark2",
        params={"param2": "bar"},
        metrics={"metric2": 0.1234},
    )
    df = report.results_to_dataframe([res1, res2])
    rep = report.generate_benchmark_report(df)
    self.assertIn("Benchmark Results (DummyBenchmark1)", rep)
    self.assertIn("Benchmark Results (DummyBenchmark2)", rep)
    self.assertIn("foo", rep)
    self.assertIn("bar", rep)
    self.assertIn("42.00", rep)
    self.assertIn("0.1234", rep)
    table1 = report.format_benchmark_table(
        report.results_to_dataframe([res1]),
        schema=DummyBenchmark1.REPORT_SCHEMA,
        title="DummyBenchmark1",
    )
    table2 = report.format_benchmark_table(
        report.results_to_dataframe([res2]),
        schema=DummyBenchmark2.REPORT_SCHEMA,
        title="DummyBenchmark2",
    )
    self.assertEqual(rep, f"{table1}\n\n{table2}")

  def test_generate_benchmark_report_dual_formatter(self):
    """Tests that a benchmark with multiple REPORT_FORMATTERS renders all sections."""
    res1 = _make_result(
        "DummyDualFormatterBenchmark",
        params={
            "dtype": "bfloat16",
            "src_device_id": 0,
            "dst_device_id": 1,
        },
        metrics={"wall_clock_bandwidth_per_device_gb_s": 90.0},
    )
    res2 = _make_result(
        "DummyDualFormatterBenchmark",
        params={
            "dtype": "bfloat16",
            "src_device_id": 1,
            "dst_device_id": 0,
        },
        metrics={"wall_clock_bandwidth_per_device_gb_s": 95.0},
    )
    df = report.results_to_dataframe([res1, res2])
    rep = report.generate_benchmark_report(df)

    # Should contain standard table
    self.assertIn("Benchmark Results (DummyDualFormatterBenchmark)", rep)
    self.assertIn("90.00", rep)
    self.assertIn("95.00", rep)

    # Should also contain device matrix
    self.assertIn(
        "Device-to-Device Bandwidth Matrix (Wall Clock GB/s)", rep
    )
    self.assertIn("D0", rep)
    self.assertIn("D1", rep)
    self.assertIn(report.DEFAULT_DIAGONAL_MARKER, rep)

    # Separated by \n\n
    sections = rep.split("\n\n")
    self.assertGreaterEqual(len(sections), 2)

  def test_generate_benchmark_report_formatter_injection(self):
    """Tests that generate_benchmark_report injects bench_cls into formatters."""
    received_calls = []

    def custom_formatter(df, bench_cls=None):
      received_calls.append((df, bench_cls))
      return f"SECTION_{bench_cls.__name__ if bench_cls else 'None'}"

    @registry.benchmark_registry.register("dummy_injection_benchmark")
    class DummyInjectionBenchmark(base.BaseBenchmark):
      REPORT_FORMATTERS = (custom_formatter,)

    res = _make_result(
        "DummyInjectionBenchmark",
        params={"param_col": "foo"},
        metrics={"metric_val": 1.0},
    )
    df = report.results_to_dataframe([res])
    rep = report.generate_benchmark_report(df)
    self.assertEqual(rep, "SECTION_DummyInjectionBenchmark")
    self.assertLen(received_calls, 1)
    self.assertIs(received_calls[0][1], DummyInjectionBenchmark)
    self.assertIn("param_col", received_calls[0][0].columns)

  def test_save_output(self):
    """Tests saving summary.csv and detailed.json to output directory."""
    dummy_res = _make_result(
        "DummyBenchmark",
        params={"param_col": "val1"},
        metrics={
            "metric_val": 123.45,
            "wall_clock_avg_ms": 5.0,
            "wall_clock_tflops_per_device": 200.0,
        },
        metadata=_make_metadata(
            "DummyBenchmark",
            params={"param_col": "val1"},
            xla_flags="--xla_test_flag=1",
            libtpu_init_args="--tpu_arg=2",
        ),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      report.save_output([dummy_res], tmpdir)

      csv_path = os.path.join(tmpdir, "summary.csv")
      json_path = os.path.join(tmpdir, "detailed.json")
      self.assertTrue(os.path.exists(csv_path))
      self.assertTrue(os.path.exists(json_path))

      df = pd.read_csv(csv_path)
      self.assertLen(df, 1)
      self.assertEqual(df["benchmark"].iloc[0], "DummyBenchmark")
      self.assertEqual(df["wall_clock_avg_ms"].iloc[0], 5.0)
      self.assertEqual(df["wall_clock_tflops_per_device"].iloc[0], 200.0)
      self.assertNotIn("KET_ms", df.columns)
      self.assertNotIn("throughput", df.columns)
      self.assertEqual(df["start"].iloc[0], "2026-08-18T10:00:00")
      self.assertEqual(df["xla_flags"].iloc[0], "--xla_test_flag=1")
      self.assertEqual(df["libtpu_init_args"].iloc[0], "--tpu_arg=2")

      with open(json_path, "r") as f:
        data = json.load(f)
      self.assertLen(data, 1)
      self.assertEqual(data[0]["metadata"]["benchmark_name"], "DummyBenchmark")
      self.assertEqual(data[0]["metadata"]["xla_flags"], "--xla_test_flag=1")
      self.assertEqual(data[0]["metadata"]["libtpu_init_args"], "--tpu_arg=2")
      self.assertEqual(data[0]["metrics"]["metric_val"], 123.45)
      self.assertEqual(data[0]["metrics"]["wall_clock_avg_ms"], 5.0)
      self.assertEqual(
          data[0]["metrics"]["wall_clock_tflops_per_device"], 200.0
      )

  def test_save_output_creates_nonexistent_directory(self):
    """Tests that save_output creates nonexistent output directories."""
    dummy_res = _make_result("DummyBenchmark")
    with tempfile.TemporaryDirectory() as tmpdir:
      nested_dir = os.path.join(tmpdir, "nested", "sub_results")
      report.save_output([dummy_res], nested_dir)
      self.assertTrue(os.path.exists(os.path.join(nested_dir, "summary.csv")))
      self.assertTrue(os.path.exists(os.path.join(nested_dir, "detailed.json")))

  def test_save_output_custom_json_serialization(self):
    """Tests that save_output serializes non-primitive metric objects cleanly to strings in detailed.json."""

    class CustomObject:

      def __repr__(self):
        return "custom_str_repr"

    res_with_custom_obj = _make_result(
        "DummyBenchmark",
        metrics={"obj": CustomObject()},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      report.save_output([res_with_custom_obj], tmpdir)
      with open(os.path.join(tmpdir, "detailed.json"), "r") as f:
        data = json.load(f)
      self.assertLen(data, 1)
      self.assertEqual(data[0]["metrics"]["obj"], "custom_str_repr")

  def test_save_output_bandwidth_metric(self):
    """Tests that metrics are saved properly in summary.csv without throughput column."""
    metadata = _make_metadata(
        name="DummyBenchmark",
        params={"param1": "val1"},
    )
    metrics = {
        "wall_clock_avg_ms": 10.0,
        "wall_clock_bandwidth_per_device_gb_s": 100.0,
    }
    result = _make_result(metadata=metadata, metrics=metrics)

    with tempfile.TemporaryDirectory() as tmpdir:
      report.save_output([result], tmpdir)

      csv_path = os.path.join(tmpdir, "summary.csv")
      json_path = os.path.join(tmpdir, "detailed.json")
      self.assertTrue(os.path.exists(csv_path))
      self.assertTrue(os.path.exists(json_path))

      df = pd.read_csv(csv_path)
      self.assertNotIn("Unnamed: 0", df.columns)
      self.assertEqual(
          df["wall_clock_bandwidth_per_device_gb_s"].iloc[0], 100.0
      )
      self.assertNotIn("KET_ms", df.columns)
      self.assertEqual(df["benchmark"].iloc[0], "DummyBenchmark")
      self.assertNotIn("throughput", df.columns)

  def test_save_output_tflops(self):
    """Tests that wall_clock_tflops_per_device is preserved when saving output."""
    metadata = _make_metadata(
        name="DummyGemm",
        params={"param1": "val1"},
    )
    metrics = {
        "wall_clock_avg_ms": 10.0,
        "wall_clock_tflops_per_device": 250.0,
    }
    result = _make_result(metadata=metadata, metrics=metrics)

    with tempfile.TemporaryDirectory() as tmpdir:
      report.save_output([result], tmpdir)

      csv_path = os.path.join(tmpdir, "summary.csv")
      self.assertTrue(os.path.exists(csv_path))

      df = pd.read_csv(csv_path)
      self.assertEqual(df["wall_clock_tflops_per_device"].iloc[0], 250.0)
      self.assertNotIn("throughput", df.columns)

  def test_report_results(self):
    """Tests centralized reporting pipeline report_results."""
    dummy_res = _make_result(
        "DummyBenchmark",
        params={"param_col": "val1"},
        metrics={"metric_val": 123.45},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
        report.report_results(
            [dummy_res],
            output_dir=tmpdir,
            print_table=True,
        )
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "summary.csv")))
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "detailed.json")))
        self.assertIn(
            "Benchmark Results (DummyBenchmark)", mock_stdout.getvalue()
        )

      # print_table=False
      with mock.patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
        report.report_results(
            [dummy_res],
            output_dir=None,
            print_table=False,
        )
        self.assertEqual(mock_stdout.getvalue(), "")

  def test_generate_benchmark_report_default_fallback(self):
    """Tests that a benchmark without REPORT_FORMATTERS falls back to format_standard_table."""

    @registry.benchmark_registry.register("dummy_fallback_benchmark")
    class DummyFallbackBenchmark(base.BaseBenchmark):
      REPORT_SCHEMA = (("val", report.format_str),)

    res = _make_result(
        DummyFallbackBenchmark.__name__, params={"val": "fallback_ok"}
    )
    df = report.results_to_dataframe([res])
    rep = report.generate_benchmark_report(df)
    self.assertIn("Benchmark Results (DummyFallbackBenchmark)", rep)
    self.assertIn("fallback_ok", rep)

  def test_results_to_dataframe_h2d_d2h_d2d_metrics(self):
    """Tests results_to_dataframe with H2D, D2H, and D2D results asserting per-device bandwidth and absence of per-chip bandwidth."""
    h2d_res = _make_result(
        "HostToDeviceBenchmark",
        params={"dtype": "float32", "data_size": "64MiB"},
        metrics={
            "wall_clock_avg_ms": 5.0,
            "wall_clock_bandwidth_per_device_gb_s": 12.8,
        },
    )
    d2h_res = _make_result(
        "DeviceToHostBenchmark",
        params={"dtype": "float32", "data_size": "64MiB"},
        metrics={
            "wall_clock_avg_ms": 4.0,
            "wall_clock_bandwidth_per_device_gb_s": 16.0,
        },
    )
    d2d_res = _make_result(
        "DeviceToDeviceBenchmark",
        params={
            "dtype": "bfloat16",
            "direction": "uni",
            "src_device_id": 0,
            "dst_device_id": 1,
            "data_size": "128MiB",
        },
        metrics={
            "wall_clock_avg_ms": 2.0,
            "wall_clock_bandwidth_per_device_gb_s": 64.0,
        },
    )

    for res in (h2d_res, d2h_res, d2d_res):
      self.assertIn("wall_clock_bandwidth_per_device_gb_s", res.metrics)
      self.assertNotIn("wall_clock_bandwidth_per_chip_gb_s", res.metrics)

    df = report.results_to_dataframe([h2d_res, d2h_res, d2d_res])
    self.assertLen(df, 3)

    self.assertNotIn("throughput", df.columns)
    self.assertEqual(df["wall_clock_bandwidth_per_device_gb_s"].iloc[0], 12.8)
    self.assertEqual(df["wall_clock_bandwidth_per_device_gb_s"].iloc[1], 16.0)
    self.assertEqual(df["wall_clock_bandwidth_per_device_gb_s"].iloc[2], 64.0)

    # Format table for H2D and verify bandwidth column appears
    table_h2d = report.format_benchmark_table(
        df[df["benchmark"] == "HostToDeviceBenchmark"],
        schema=[("wall_clock_bandwidth_per_device_gb_s", report.format_2f)],
        title="HostToDeviceBenchmark",
    )
    self.assertIn("12.80", table_h2d)
    self.assertIn("wall_clock_bandwidth_per_device_gb_s", table_h2d)

  def test_format_benchmark_table_empty_active_schema(self):
    """Tests format_benchmark_table returns empty string when active_schema is empty."""
    df = pd.DataFrame([{"param_col": "hello"}])
    schema = [("xprof_p50_ms", report.format_4f)]
    self.assertEqual(report.format_benchmark_table(df, schema=schema), "")

  def test_format_device_matrix_xprof_and_empty_devices(self):
    """Tests format_device_matrix with XProf column and empty device sets."""
    df_xprof = pd.DataFrame([
        {
            "src_device_id": 0,
            "dst_device_id": 1,
            "wall_clock_bandwidth_per_device_gb_s": 50.0,
            "xprof_bandwidth_per_device_gb_s": 99.5,
        },
        {
            "src_device_id": 1,
            "dst_device_id": 0,
            "wall_clock_bandwidth_per_device_gb_s": 55.0,
            "xprof_bandwidth_per_device_gb_s": 98.0,
        },
    ])
    matrix = report.format_device_matrix(df_xprof)
    self.assertIn("Device-to-Device Bandwidth Matrix (XProf GB/s)", matrix)
    self.assertIn("99.50", matrix)

    df_empty_devs = pd.DataFrame([
        {
            "src_device_id": None,
            "dst_device_id": None,
            "wall_clock_bandwidth_per_device_gb_s": 50.0,
        }
    ])
    self.assertEqual(report.format_device_matrix(df_empty_devs), "")


if __name__ == "__main__":
  absltest.main()
