"""Unit tests for BaseRunExecutor, WindowedRunExecutor, SoakingRunExecutor, and PulseRunExecutor."""

import contextlib
import dataclasses
import io
import itertools
import os
import shutil
import tempfile
import time
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import config as config_module
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import executor
from accelerator_microbenchmarks.core import pathways
from accelerator_microbenchmarks.core import profiler
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.tests import test_report_utils
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

# Set CPU backend for fast testing without TPU requirements
jax.config.update("jax_platform_name", "cpu")


class DummyBenchmark(base.BaseBenchmark):
  """A dummy benchmark for testing execution strategies."""

  def __init__(
      self,
      config=None,
      hardware_spec=None,
      mesh=None,
      xprof_config=None,
  ):
    if config is None:
      config = base.BaseBenchmarkParams()
    if hardware_spec is None:
      hardware_spec = system.get_hardware_spec(system.TpuVersion.TPU7X)
    super().__init__(
        config=config,
        hardware_spec=hardware_spec,
        mesh=mesh,
        xprof_config=xprof_config,
    )

  def run_op(self, x):
    return x * 2.0

  def generate_inputs(self, **_params):
    return (jnp.ones((10, 10)),)

  def get_total_bytes(self, **_params):
    return 400.0

  def calculate_throughput_metrics(
      self, latency_ms: float, prefix: constants.TimingDomain
  ):
    del latency_ms, prefix
    return {}


@dataclasses.dataclass
class SoakingDummyParams(
    config_module.SoakingExecutionParamsMixin, base.BaseBenchmarkParams
):
  """Dummy parameters with SoakingExecutionParamsMixin enabled."""


class SoakingDummyBenchmark(DummyBenchmark):
  """Dummy benchmark using SoakingDummyParams."""

  Config = SoakingDummyParams  # pylint: disable=invalid-name


@dataclasses.dataclass
class PulseDummyParams(
    config_module.PulseExecutionParamsMixin, base.BaseBenchmarkParams
):
  """Dummy parameters with PulseExecutionParamsMixin enabled."""


class PulseDummyBenchmark(DummyBenchmark):
  """Dummy benchmark using PulseDummyParams."""

  Config = PulseDummyParams  # pylint: disable=invalid-name


@contextlib.contextmanager
def _fake_trace(trace_dir, **_kwargs):
  os.makedirs(trace_dir, exist_ok=True)
  yield


class SoakingBenchmarkTest(absltest.TestCase):
  """Tests for WindowedRunExecutor, SoakingRunExecutor, and PulseRunExecutor."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()
    self.mock_load_trace, self.mock_print = (
        test_report_utils.patch_xprof_trace_loading(self)
    )

  def tearDown(self):
    self._platform_patcher.stop()
    super().tearDown()

  def test_iqr_bypass_for_soaking_benchmark(self):
    """Verifies SoakingExecutionParamsMixin retains tail samples without IQR."""
    cfg = SoakingDummyParams(
        warmup_tries=1, min_duration_s=1.0, samples_per_run=2
    )
    bm = SoakingDummyBenchmark(config=cfg)
    times_ms = [1.0, 1.0, 1.0, 1.0, 100.0]
    metrics = bm.calculate_metrics(times_ms)
    # Without IQR removal, average of [1, 1, 1, 1, 100] is 20.8
    self.assertAlmostEqual(metrics["wall_clock_avg_ms"], 20.8, places=4)
    self.assertAlmostEqual(
        metrics[constants.WALL_CLOCK_PRE_SOAKING_P50_MS], 1.0, places=4
    )
    self.assertAlmostEqual(
        metrics[constants.WALL_CLOCK_POST_SOAKING_P50_MS], 100.0, places=4
    )
    self.assertAlmostEqual(
        metrics[constants.WALL_CLOCK_SLOWDOWN_RATIO], 100.0, places=4
    )
    self.assertNotIn(constants.XPROF_PRE_SOAKING_P50_MS, metrics)
    self.assertNotIn(constants.XPROF_POST_SOAKING_P50_MS, metrics)
    self.assertNotIn(constants.XPROF_SLOWDOWN_RATIO, metrics)

  def test_base_executor_warmup_and_iqr_boundary(self):
    """Verifies BaseRunExecutor warmup blocking and exact 1.5*IQR boundary."""
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=2, num_runs=1)
    )
    with mock.patch.object(
        jax, "block_until_ready", wraps=jax.block_until_ready
    ) as mock_block:
      bm.executor.run_warmup(bm.generate_inputs())
      self.assertEqual(mock_block.call_count, 2)

    # q1=10, q3=20, iqr=10 -> upper_bound = 20 + 15 = 35.0 (inclusive)
    stats = bm.calculate_latency_stats(
        [10.0, 10.0, 20.0, 20.0, 35.0], constants.TimingDomain.WALL_CLOCK
    )
    self.assertAlmostEqual(stats["wall_clock_avg_ms"], 19.0, places=4)

  def test_soaking_calculate_metrics_empty_times_returns_none(self):
    """Verifies empty times_ms sets wall-clock soaking and thermal keys to None."""
    cfg = SoakingDummyParams(
        warmup_tries=1, min_duration_s=1.0, samples_per_run=2
    )
    bm = SoakingDummyBenchmark(config=cfg)
    metrics = bm.calculate_metrics([])
    for key in (
        constants.WALL_CLOCK_PRE_SOAKING_P50_MS,
        constants.WALL_CLOCK_POST_SOAKING_P50_MS,
        constants.WALL_CLOCK_SLOWDOWN_RATIO,
        *constants.THERMAL_METRIC_KEYS,
    ):
      self.assertIsNone(metrics[key])

  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace",
      return_value=None,
  )
  @mock.patch.object(
      profiler.XprofTrace,
      "device_step_durations_ms",
      autospec=True,
      return_value=[1.0],
  )
  @mock.patch("jax.profiler.trace")
  def test_samples_per_run_and_run_window_ops(
      self, mock_trace, mock_parse_xprof, mock_upload_xprof
  ):
    """Verifies run_ops_per_window, _run_window_ops(num_ops=...), and banner."""
    del mock_trace, mock_parse_xprof, mock_upload_xprof

    class ExperimentalSoakingDummyBenchmark(SoakingDummyBenchmark):
      name = "exp_soak_dummy"
      is_experimental = True

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = SoakingDummyParams(
          warmup_tries=2, min_duration_s=0.01, samples_per_run=2
      )
      bm = ExperimentalSoakingDummyBenchmark(
          config=cfg,
          xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
      )
      self.assertIsInstance(bm.executor, executor.SoakingRunExecutor)
      self.assertIsInstance(bm.executor, executor.WindowedRunExecutor)
      self.assertEqual(bm.executor.run_ops_per_window, 2)
      # pylint: disable-next=protected-access
      out_inputs, out_outputs = bm.executor._run_window_ops(
          *bm.generate_inputs(), num_ops=2
      )
      self.assertLen(out_inputs, 1)
      self.assertIsNotNone(out_outputs)
      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        res = bm.run()
      self.assertIn(
          "Running experimental benchmark 'exp_soak_dummy'", buf.getvalue()
      )
      # Phase 1 (1) + Phase 2 (>= 1) + Phase 3 (1) >= 3 windows.
      self.assertGreaterEqual(res.metrics["actual_runs"], 6)
      self.assertGreaterEqual(len(res.timings.wall_clock.durations_ms), 3)
      self.assertEqual(res.timings.xprof.durations_ms, [1.0])
      # Post-soaking window has samples_per_run=2 traced iterations but the
      # mocked trace yields 1 duration, so the truncation is recorded and
      # warned.
      self.assertEqual(res.metrics["xprof_captured_runs"], 1)
      self.assertEqual(res.metrics["xprof_expected_runs"], 2)
      self.assertIn("Warning: XProf captured 1/2 traced runs", buf.getvalue())

  def test_soaking_warmup_executes_exact_warmup_tries(self):
    """Verifies SoakingRunExecutor.run_warmup executes exact warmup_tries."""
    cfg = SoakingDummyParams(
        warmup_tries=10,
        min_duration_s=0.01,
        samples_per_run=25,
    )
    bm = SoakingDummyBenchmark(config=cfg)
    with mock.patch.object(bm, "run_op", wraps=bm.run_op) as mock_run_op:
      bm.executor.run_warmup(bm.generate_inputs())
      self.assertEqual(mock_run_op.call_count, 10)

  def test_soaking_executor_validates_xprof_requirements(self):
    """Verifies SoakingRunExecutor fails fast when XProf requirements are unmet."""
    # 1. xprof_timing=False
    bm_no_xprof = SoakingDummyBenchmark(
        config=SoakingDummyParams(warmup_tries=0, min_duration_s=0.01),
        xprof_config=base.XprofConfig(
            xprof_timing=False, xprof_dir="/tmp/soak"
        ),
    )
    with self.assertRaisesRegex(
        ValueError, "SoakingRunExecutor requires xprof_timing=True"
    ):
      bm_no_xprof.run()

    # 2. local_xprof_dir=None
    bm_no_dir = SoakingDummyBenchmark(
        config=SoakingDummyParams(warmup_tries=0, min_duration_s=0.01),
        xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=""),
    )
    with self.assertRaisesRegex(
        ValueError, "SoakingRunExecutor requires xprof_timing=True"
    ):
      bm_no_dir.executor.execute(bm_no_dir.generate_inputs(), None)

  def test_soaking_loop_records_pre_and_post_soaking_windows(self):
    """Verifies SoakingRunExecutor.execute records pre_soaking_window and post_soaking_window."""
    cfg = SoakingDummyParams(
        warmup_tries=0, samples_per_run=1, min_duration_s=0.01
    )

    @contextlib.contextmanager
    def fake_trace(trace_dir, **_kwargs):
      os.makedirs(trace_dir, exist_ok=True)
      yield

    with tempfile.TemporaryDirectory() as tmpdir:
      bm = SoakingDummyBenchmark(
          config=cfg,
          xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
      )
      with (
          mock.patch(
              "jax.profiler.trace",
              side_effect=fake_trace,
          ),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=[[1.0], [2.5]],
          ),
          mock.patch(
              "accelerator_microbenchmarks.core.profiler.upload_xprof_trace",
              return_value=None,
          ),
      ):
        res = bm.run()
      actual_trace_root = bm._xprof_dir_actual  # pylint: disable=protected-access
      self.assertCountEqual(
          os.listdir(actual_trace_root),
          ["pre_soaking_window", "post_soaking_window"],
      )
    self.assertEqual(bm.executor.pre_soaking_xprof_durations, [1.0])
    self.assertEqual(bm.executor.post_soaking_xprof_durations, [2.5])
    self.assertAlmostEqual(
        res.metrics["xprof_pre_soaking_p50_ms"],
        1.0,
        places=4,
    )
    self.assertAlmostEqual(
        res.metrics["xprof_post_soaking_p50_ms"],
        2.5,
        places=4,
    )
    self.assertAlmostEqual(
        res.metrics["xprof_slowdown_ratio"],
        2.5,
        places=4,
    )
    # Soaking counts only the post-soaking window (samples_per_run=1,
    # 1 duration).
    self.assertEqual(res.metrics["xprof_captured_runs"], 1)
    self.assertEqual(
        res.metrics["xprof_expected_runs"],
        cfg.samples_per_run,
    )

    # Also verify non-positive synced_p50 passes has_xprof_timings=False.
    with (
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=[[-1.0], [-1.0]],
        ),
        mock.patch(
            "accelerator_microbenchmarks.core.profiler.upload_xprof_trace",
            return_value=None,
        ),
    ):
      fallback_metrics, _ = bm._apply_xprof_timing_and_sync({})  # pylint: disable=protected-access
    self.assertIsNone(fallback_metrics[constants.XPROF_PRE_SOAKING_P50_MS])
    self.assertIsNone(fallback_metrics[constants.XPROF_POST_SOAKING_P50_MS])
    self.assertIsNone(fallback_metrics[constants.XPROF_SLOWDOWN_RATIO])

  def test_soaking_execute_phases_and_window_accounting(self):
    """Verifies Phase 1, Phase 2 soak windows, and Phase 3 execute via _run_window."""
    cfg = SoakingDummyParams(
        warmup_tries=0, samples_per_run=2, min_duration_s=0.01
    )
    events: list[str] = []
    real_block = jax.block_until_ready

    def recording_block(x):
      events.append("block")
      return real_block(x)

    @contextlib.contextmanager
    def fake_trace(trace_dir, **_kwargs):
      os.makedirs(trace_dir, exist_ok=True)
      events.append(f"trace_enter:{os.path.basename(trace_dir)}")
      yield
      events.append(f"trace_exit:{os.path.basename(trace_dir)}")

    with tempfile.TemporaryDirectory() as tmpdir:
      bm = SoakingDummyBenchmark(
          config=cfg,
          xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
      )
      real_run_op = bm.run_op

      def recording_run_op(x):
        events.append("run_op")
        return real_run_op(x)

      with (
          mock.patch.object(bm, "run_op", side_effect=recording_run_op),
          mock.patch.object(
              jax, "block_until_ready", side_effect=recording_block
          ),
          mock.patch("jax.profiler.trace", side_effect=fake_trace),
      ):
        exec_result = bm.executor.execute(bm.generate_inputs(), tmpdir)
    raw_times = exec_result.durations_ms
    actual_runs = exec_result.actual_runs

    pre_enter = events.index("trace_enter:pre_soaking_window")
    pre_exit = events.index("trace_exit:pre_soaking_window")
    post_enter = events.index("trace_enter:post_soaking_window")
    post_exit = events.index("trace_exit:post_soaking_window")
    # Both traced windows execute `samples_per_run` iterations and block once.
    self.assertEqual(
        events[pre_enter + 1 : pre_exit],
        ["run_op"] * cfg.samples_per_run + ["block"],
    )
    self.assertEqual(
        events[post_enter + 1 : post_exit],
        ["run_op"] * cfg.samples_per_run + ["block"],
    )
    # Every executed iteration is counted once in actual_runs and each window
    # contributes one wall-clock sample.
    self.assertEqual(actual_runs, events.count("run_op"))
    self.assertEqual(actual_runs, len(raw_times) * cfg.samples_per_run)
    # Phase 1 + >= 1 soak window + Phase 3.
    self.assertGreaterEqual(len(raw_times), 3)
    # Only the traced `post_soaking_window` feeds xprof_* stats.
    self.assertEqual(exec_result.xprof_expected_runs, cfg.samples_per_run)

  def test_window_durations_reflect_device_completion_time(self):
    """Verifies windows are timed to device completion, not async dispatch."""
    cfg = SoakingDummyParams(
        warmup_tries=0, samples_per_run=1, min_duration_s=0.05
    )
    real_block = jax.block_until_ready
    delay_s = 0.02

    def slow_block(x):
      time.sleep(delay_s)
      return real_block(x)

    with tempfile.TemporaryDirectory() as tmpdir:
      bm = SoakingDummyBenchmark(
          config=cfg,
          xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
      )
      with (
          mock.patch.object(jax, "block_until_ready", side_effect=slow_block),
          mock.patch(
              "jax.profiler.trace", return_value=contextlib.nullcontext()
          ),
      ):
        raw_times = bm.executor.execute(
            bm.generate_inputs(), tmpdir
        ).durations_ms

    self.assertGreaterEqual(len(raw_times), 3)
    for window_ms in raw_times:
      self.assertGreaterEqual(window_ms, delay_s * 1000.0)

  def test_wall_clock_soaking_stats_derived_from_pre_and_post_windows(self):
    """Verifies wall-clock pre_soaking/post_soaking p50 use pre_soaking_window and post_soaking_window."""
    cfg = SoakingDummyParams(
        warmup_tries=1, min_duration_s=1.0, samples_per_run=2
    )
    bm = SoakingDummyBenchmark(config=cfg)
    times_ms = [10.0] + [11.0] * 8 + [12.0]
    metrics = bm.calculate_metrics(times_ms)
    self.assertAlmostEqual(
        metrics[constants.WALL_CLOCK_PRE_SOAKING_P50_MS], 10.0, places=4
    )
    self.assertAlmostEqual(
        metrics[constants.WALL_CLOCK_POST_SOAKING_P50_MS], 12.0, places=4
    )
    self.assertAlmostEqual(
        metrics[constants.WALL_CLOCK_SLOWDOWN_RATIO], 1.2, places=4
    )
    # Aggregate wall-clock stats still cover every window.
    self.assertAlmostEqual(
        metrics["wall_clock_p50_ms"], float(np.percentile(times_ms, 50)), 4
    )

  def test_soaking_local_slowest_device_selects_slowest_throttled_device(
      self,
  ):
    """Verifies soaking local_slowest_device selects the slowest local device and slices pre-soaking window once."""
    cfg = SoakingDummyParams(
        warmup_tries=0, min_duration_s=0.01, samples_per_run=2
    )
    bm = SoakingDummyBenchmark(
        config=cfg,
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE,
        ),
    )
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(8)]

    def fake_parse_xprof(trace, local_device_id=0):
      if "pre_soaking_window" in trace.trace_dir:
        return [5.008, 5.010]
      if local_device_id in (4, 5):
        return [6.021, 6.019]
      return [5.009, 5.009]

    with tempfile.TemporaryDirectory() as tmpdir:
      w0 = os.path.join(tmpdir, "pre_soaking_window")
      w1 = os.path.join(tmpdir, "post_soaking_window")
      os.makedirs(w0, exist_ok=True)
      os.makedirs(w1, exist_ok=True)
      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=fake_parse_xprof,
          ) as mock_parse,
          mock.patch.object(
              bm.executor,
              "_load_trace",
              wraps=getattr(bm.executor, "_load_trace"),
          ) as mock_load_trace,
      ):
        post_soaking = bm.executor.get_xprof_durations(tmpdir)

        self.assertEqual(mock_load_trace.call_count, 2)
        self.assertEqual(mock_parse.call_count, 9)

    self.assertEqual(bm.executor.pre_soaking_xprof_durations, [5.008, 5.010])
    self.assertEqual(bm.executor.post_soaking_xprof_durations, [6.021, 6.019])

    self.assertEqual(post_soaking.durations, [6.021, 6.019])

    target_dev_id = post_soaking.measured_device.local_hardware_id
    self.assertIn(target_dev_id, (4, 5))
    self.assertEqual(
        post_soaking.measured_device,
        executor.XprofDevice(jax.process_index(), target_dev_id),
    )
    self.assertEqual(
        post_soaking.per_local_device_durations,
        {
            executor.XprofDevice(jax.process_index(), i): (
                [6.021, 6.019] if i in (4, 5) else [5.009, 5.009]
            )
            for i in range(8)
        },
    )

    class HostCpuSoakingDummyBenchmark(SoakingDummyBenchmark):
      xprof_target_host_cpu = True

    host_cpu_bm = HostCpuSoakingDummyBenchmark(
        config=cfg,
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE,
        ),
    )
    host_cpu_trace = mock.create_autospec(profiler.XprofTrace, instance=True)
    host_cpu_trace.device_step_durations_ms.return_value = [1.0]
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            host_cpu_bm.executor, "_load_trace", return_value=host_cpu_trace
        ),
    ):
      host_cpu_post_soaking = host_cpu_bm.executor.get_xprof_durations(tmpdir)
      self.assertIsNone(host_cpu_post_soaking.measured_device)
      self.assertIsNone(host_cpu_post_soaking.per_local_device_durations)
      self.assertEqual(host_cpu_bm.executor.pre_soaking_xprof_durations, [1.0])

  def test_xprof_device_timing_aggregation_measured_or_first_vs_local_slowest(
      self,
  ):
    """Verifies XprofConfig.device_timing_aggregation ('measured_device_or_first' vs 'local_slowest_device')."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(8)]

    def fake_parse_xprof(trace, local_device_id=0):
      del trace
      if local_device_id in (4, 5):
        return [6.021, 6.019]
      return [5.009, 5.009]

    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=fake_parse_xprof,
        ),
    ):
      bm_first = DummyBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              device_timing_aggregation=constants.XprofDeviceTimingAggregation.MEASURED_DEVICE_OR_FIRST,
          )
      )
      self.assertEqual(
          bm_first.executor._parse_xprof_durations("/tmp/fake").durations, [5.009, 5.009]  # pylint: disable=protected-access
      )

      bm_max = DummyBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE,
          )
      )
      self.assertEqual(
          bm_max.executor._parse_xprof_durations("/tmp/fake").durations, [6.021, 6.019]  # pylint: disable=protected-access
      )

  def test_local_slowest_per_step_aggregates_across_local_devices(self):
    """Verifies LOCAL_SLOWEST_PER_STEP reduces across local devices per step without cross-host gather."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(3)]
    per_dev = {
        0: [10.0, 25.0, 12.0],
        1: [14.0, 18.0, 30.0],
        2: [12.0, 22.0, 20.0],
    }
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP,
        ),
    )
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=lambda _trace, local_device_id=0: list(
                per_dev[local_device_id]
            ),
        ),
        mock.patch.object(
            multihost_utils, "process_allgather"
        ) as mock_gather,
    ):
      result = bm.executor.get_xprof_durations("/tmp/fake")

    mock_gather.assert_not_called()
    self.assertEqual(result.durations, [14.0, 25.0, 30.0])
    self.assertIsNone(result.measured_device)
    self.assertEqual(
        result.per_local_device_durations,
        {executor.XprofDevice(0, i): per_dev[i] for i in range(3)},
    )

  def test_local_slowest_per_step_soaking_both_windows(self):
    """Verifies LOCAL_SLOWEST_PER_STEP reduces both pre- and post-soaking windows."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(2)]
    soak_bm = SoakingDummyBenchmark(
        config=SoakingDummyParams(
            warmup_tries=0, min_duration_s=0.01, samples_per_run=2
        ),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP,
        ),
    )

    def fake_soak_parse(trace, local_device_id=0):
      if "pre_soaking_window" in trace.trace_dir:
        return [4.0, 9.0] if local_device_id == 0 else [6.0, 7.0]
      return [8.0, 15.0] if local_device_id == 0 else [11.0, 12.0]

    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=fake_soak_parse,
        ),
        mock.patch.object(
            multihost_utils, "process_allgather"
        ) as mock_gather,
    ):
      soak_res = soak_bm.executor.get_xprof_durations("/tmp/fake")

    mock_gather.assert_not_called()
    self.assertEqual(soak_res.durations, [11.0, 15.0])
    self.assertEqual(soak_bm.executor.pre_soaking_xprof_durations, [6.0, 9.0])
    self.assertEqual(
        soak_bm.executor.post_soaking_xprof_durations, [11.0, 15.0]
    )

  def test_local_slowest_per_step_empty_device_returns_empty(self):
    """Verifies LOCAL_SLOWEST_PER_STEP returns empty when any local device has no steps."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(2)]
    bm = DummyBenchmark(
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP,
        )
    )
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=lambda _trace, local_device_id=0: (
                [5.0, 6.0] if local_device_id == 0 else []
            ),
        ),
    ):
      empty_res = bm.executor.get_xprof_durations("/tmp/fake")

    self.assertEmpty(empty_res.durations)
    self.assertIsNone(empty_res.per_local_device_durations)

  def test_local_slowest_per_step_unequal_local_counts_raises(self):
    """Verifies LOCAL_SLOWEST_PER_STEP raises ValueError when local step counts differ."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(2)]
    bm = DummyBenchmark(
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP,
        )
    )
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=lambda _trace, local_device_id=0: (
                [5.0, 6.0, 7.0] if local_device_id == 0 else [5.0, 6.0]
            ),
        ),
        self.assertRaisesRegex(
            ValueError, "Unequal XProf step counts across local devices"
        ),
    ):
      bm.executor.get_xprof_durations("/tmp/fake")

  def test_per_local_device_is_none_when_any_local_device_has_no_durations(
      self,
  ):
    """Verifies one empty local device series drops per-local-device data."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(2)]
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=lambda _trace, local_device_id: (
                [5.0, 5.0] if local_device_id == 0 else []
            ),
        ),
    ):
      for aggregation, expected_device in (
          (
              constants.XprofDeviceTimingAggregation.MEASURED_DEVICE_OR_FIRST,
              executor.XprofDevice(0, 0),
          ),
          (
              constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE,
              executor.XprofDevice(0, 0),
          ),
      ):
        with self.subTest(str(aggregation)):
          bm = DummyBenchmark(
              xprof_config=base.XprofConfig(
                  xprof_timing=True, device_timing_aggregation=aggregation
              )
          )
          result = bm.executor.get_xprof_durations("/tmp/fake")
          self.assertEqual(result.durations, [5.0, 5.0])
          self.assertEqual(result.measured_device, expected_device)
          self.assertIsNone(result.per_local_device_durations)

  def test_get_devices_to_measure_scopes_multi_device_xprof_aggregation(self):
    """Multi-device XProf aggregations inspect only get_devices_to_measure()."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(8)]
    per_dev = {
        0: [99.0, 99.0],
        1: [99.0, 99.0],
        2: [3.0, 3.2],
        3: [4.5, 4.7],
        4: [88.0, 88.0],
        5: [88.0, 88.0],
        6: [88.0, 88.0],
        7: [88.0, 88.0],
    }

    class ScopedChipBenchmark(DummyBenchmark):
      """Measures only devices [2, 3] (e.g. a single 2-die chip)."""

      def get_devices_to_measure(self):
        return list(jax.local_devices()[2:4])

    class ScopedChipSoakingBenchmark(SoakingDummyBenchmark):
      """Soaking benchmark measuring only devices [2, 3]."""

      def get_devices_to_measure(self):
        return list(jax.local_devices()[2:4])

    queried_ids: list[int | None] = []

    def fake_step_durations(unused_trace, local_device_id=0):
      queried_ids.append(local_device_id)
      return list(per_dev[local_device_id])

    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=fake_step_durations,
        ),
    ):
      # 1. LOCAL_SLOWEST_DEVICE parses only [2, 3] and picks device 3.
      bm_local = ScopedChipBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE,
          )
      )
      res_local = bm_local.executor.get_xprof_durations("/tmp/fake")
      self.assertEqual(res_local.durations, [4.5, 4.7])
      self.assertEqual(res_local.measured_device, executor.XprofDevice(0, 3))
      self.assertEqual(queried_ids, [2, 3])

      # 2. SoakingRunExecutor LOCAL_SLOWEST_DEVICE scopes worst_window to [2, 3]
      # and reuses device 3 for baseline_window.
      queried_ids.clear()
      bm_soak = ScopedChipSoakingBenchmark(
          config=SoakingDummyParams(min_duration_s=1.0),
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              device_timing_aggregation=constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE,
          ),
      )
      self.assertIsInstance(bm_soak.executor, executor.SoakingRunExecutor)
      res_soak = bm_soak.executor.get_xprof_durations("/tmp/fake")
      self.assertEqual(res_soak.durations, [4.5, 4.7])
      self.assertEqual(res_soak.measured_device, executor.XprofDevice(0, 3))
      self.assertEqual(queried_ids, [2, 3, 3])

      # 3. GLOBAL_SLOWEST_PER_STEP local stage parses only [2, 3].
      queried_ids.clear()
      bm_global = ScopedChipBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
          )
      )
      with mock.patch.object(
          multihost_utils,
          "process_allgather",
          wraps=multihost_utils.process_allgather,
      ):
        res_global = bm_global.executor.get_xprof_durations("/tmp/fake")
        np.testing.assert_allclose(res_global.durations, [4.5, 4.7], rtol=1e-5)
      self.assertEqual(queried_ids, [2, 3])

      # 4. Non-local device in get_devices_to_measure() raises ValueError
      # rather than being swallowed as PARSE_FAILED.
      remote_dev = mock.MagicMock(local_hardware_id=99)

      class BadRemoteBenchmark(DummyBenchmark):

        def get_devices_to_measure(self):
          return [fake_devs[0], remote_dev]

      bm_remote = BadRemoteBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
          )
      )
      with self.assertRaisesRegex(ValueError, "not local to process"):
        bm_remote.executor.get_xprof_durations("/tmp/fake")

  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace",
      return_value=None,
  )
  @mock.patch.object(
      profiler.XprofTrace,
      "device_step_durations_ms",
      autospec=True,
      return_value=[1.0],
  )
  @mock.patch("jax.profiler.trace")
  def test_profiler_options_base_and_soaking(
      self, mock_trace, mock_parse, mock_upload
  ):
    """Verifies trace-reduction options for all benchmarks plus soaking FW keys."""
    del mock_parse, mock_upload
    mock_trace.return_value = contextlib.nullcontext()

    # 0. Standard benchmark with xprof_timing=False or local_xprof_dir=None
    # does not invoke trace (even when only one condition is false).
    no_trace_bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=1),
        xprof_config=base.XprofConfig(xprof_timing=False),
    )
    no_trace_result = no_trace_bm.run()
    mock_trace.assert_not_called()
    self.assertNotIn("xprof_captured_runs", no_trace_result.metrics)
    self.assertNotIn("xprof_expected_runs", no_trace_result.metrics)
    no_trace_exec = no_trace_bm.executor.execute(
        no_trace_bm.generate_inputs(), "/tmp/std_xprof"
    )
    mock_trace.assert_not_called()
    self.assertIsNone(no_trace_exec.xprof_expected_runs)

    # 1. Standard non-mixin benchmark (DummyBenchmark)
    std_bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=1),
        xprof_config=base.XprofConfig(
            xprof_timing=True, xprof_dir="/tmp/std_xprof"
        ),
    )
    std_exec = std_bm.executor.execute(std_bm.generate_inputs(), None)
    mock_trace.assert_not_called()
    self.assertIsNone(std_exec.xprof_expected_runs)
    std_result = std_bm.run()
    mock_trace.assert_called_once()
    std_kwargs = mock_trace.call_args.kwargs
    self.assertFalse(std_kwargs["create_perfetto_link"])
    std_opts = std_kwargs["profiler_options"]
    self.assertEqual(
        std_opts.advanced_configuration,
        executor._BASE_PROFILER_ADVANCED_CONFIG,  # pylint: disable=protected-access
    )
    # The host tracer stays enabled: H2D/D2H time against /host:CPU events.
    self.assertNotEqual(std_opts.host_tracer_level, 0)
    # The whole standard loop is traced, so expected == actual_runs.
    self.assertEqual(
        std_result.metrics["xprof_expected_runs"],
        std_result.metrics["actual_runs"],
    )
    self.assertEqual(std_result.metrics["xprof_captured_runs"], 1)

    # 1b. DCN-style benchmark (xprof_disable_host_tracer=True) sets
    # host_tracer_level=0.
    mock_trace.reset_mock()

    class NoHostTracerDummyBenchmark(DummyBenchmark):
      xprof_disable_host_tracer = True

    dcn_bm = NoHostTracerDummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=1),
        xprof_config=base.XprofConfig(
            xprof_timing=True, xprof_dir="/tmp/dcn_xprof"
        ),
    )
    dcn_bm.run()
    mock_trace.assert_called_once()
    dcn_opts = mock_trace.call_args.kwargs["profiler_options"]
    self.assertEqual(dcn_opts.host_tracer_level, 0)

    # 2. SoakingExecutionParamsMixin benchmark
    mock_trace.reset_mock()
    soak_bm = SoakingDummyBenchmark(
        config=SoakingDummyParams(
            warmup_tries=0, min_duration_s=0.01, samples_per_run=1
        ),
        xprof_config=base.XprofConfig(
            xprof_timing=True, xprof_dir="/tmp/soak_xprof"
        ),
    )
    soak_bm.run()
    mock_trace.assert_called()
    self.assertFalse(mock_trace.call_args.kwargs["create_perfetto_link"])
    opts = mock_trace.call_args.kwargs.get("profiler_options")
    self.assertIsNotNone(opts)
    self.assertEqual(opts.host_tracer_level, 0)
    # Soaking options are a superset of the base trace-reduction options.
    self.assertLessEqual(
        executor._BASE_PROFILER_ADVANCED_CONFIG.items(),  # pylint: disable=protected-access
        opts.advanced_configuration.items(),
    )
    self.assertTrue(
        opts.advanced_configuration["tpu_e2e_enable_fw_thermal_event"]
    )
    self.assertTrue(
        opts.advanced_configuration["tpu_e2e_enable_fw_power_level_event"]
    )
    self.assertTrue(
        opts.advanced_configuration["tpu_e2e_enable_fw_throttle_event"]
    )
    self.assertNotIn("tpu_power_trace_level", opts.advanced_configuration)
    self.assertFalse(opts.advanced_configuration["tpu_perf_counters"])

  @mock.patch("jax.profiler.trace")
  @mock.patch(
      "jax.profiler.ProfileOptions",
      side_effect=RuntimeError("ProfileOptions unavailable"),
  )
  def test_profiler_options_failure_raises(self, mock_options, mock_trace):
    """Verifies both executors raise instead of tracing with default options."""
    del mock_options
    with tempfile.TemporaryDirectory() as tmpdir:
      xprof_config = base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir)
      std_bm = DummyBenchmark(
          config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=1),
          xprof_config=xprof_config,
      )
      soak_bm = SoakingDummyBenchmark(
          config=SoakingDummyParams(
              warmup_tries=0, min_duration_s=0.01, samples_per_run=1
          ),
          xprof_config=xprof_config,
      )
      for bm in (std_bm, soak_bm):
        with self.subTest(executor=type(bm.executor).__name__):
          with self.assertRaisesRegex(
              RuntimeError, "ProfileOptions unavailable"
          ):
            bm.executor.execute(bm.generate_inputs(), tmpdir)
    # A default-options trace would reintroduce run truncation.
    mock_trace.assert_not_called()

  def test_global_slowest_per_step_all_ok_multihost(self):
    """Verifies two-stage global_slowest_per_step reduction across local devices and hosts."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]

    def fake_parse_xprof(trace, local_device_id=0):
      del trace
      if local_device_id == 0:
        return [10.0, 22.0, 30.0]
      return [14.0, 18.0, 35.0]

    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )

    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=fake_parse_xprof,
        ),
        mock.patch.object(
            multihost_utils,
            "process_allgather",
            side_effect=[
                np.array([[0, 3], [0, 3]], dtype=np.int32),
                np.array(
                    [[14.0, 22.0, 35.0], [16.0, 20.0, 31.0]], dtype=np.float32
                ),
            ],
        ) as mock_gather,
    ):
      durations = bm.executor.get_xprof_durations("/tmp/fake").durations

    self.assertEqual(durations, [16.0, 22.0, 35.0])
    self.assertEqual(mock_gather.call_count, 2)
    np.testing.assert_array_equal(
        mock_gather.call_args_list[0].args[0],
        np.array([0, 3], dtype=np.int32),
    )
    np.testing.assert_allclose(
        mock_gather.call_args_list[1].args[0],
        np.array([14.0, 22.0, 35.0], dtype=np.float32),
    )

  def test_global_slowest_per_step_single_host_reduces_to_in_host_step_max(
      self,
  ):
    """Verifies single-host global_slowest_per_step reduces to in-host per-step max."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]

    def fake_parse_xprof(trace, local_device_id=0):
      del trace
      if local_device_id == 0:
        return [10.0, 22.0, 30.0]
      return [14.0, 18.0, 35.0]

    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )

    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=fake_parse_xprof,
        ),
        mock.patch.object(
            multihost_utils,
            "process_allgather",
            wraps=multihost_utils.process_allgather,
        ) as spy_gather,
    ):
      durations = bm.executor.get_xprof_durations("/tmp/fake").durations

    self.assertEqual(durations, [14.0, 22.0, 35.0])
    self.assertEqual(spy_gather.call_count, 2)

  def test_global_slowest_per_step_parse_failed_returns_empty_on_all_hosts(
      self,
  ):
    """Verifies PARSE_FAILED on any host causes all hosts to return []."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )

    with self.subTest("local_empty_slice"):

      def fake_empty(trace, local_device_id=0):
        del trace
        return [10.0, 20.0, 30.0] if local_device_id == 0 else []

      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=fake_empty,
          ),
          mock.patch.object(
              multihost_utils,
              "process_allgather",
              wraps=multihost_utils.process_allgather,
          ) as spy_gather,
      ):
        self.assertEmpty(bm.executor.get_xprof_durations("/tmp/fake").durations)
      spy_gather.assert_called_once()
      np.testing.assert_array_equal(
          spy_gather.call_args.args[0], np.array([1, 0], dtype=np.int32)
      )

    with self.subTest("local_exception"):
      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=RuntimeError("corrupt trace"),
          ),
          mock.patch.object(
              multihost_utils,
              "process_allgather",
              wraps=multihost_utils.process_allgather,
          ) as spy_gather,
      ):
        self.assertEmpty(bm.executor.get_xprof_durations("/tmp/fake").durations)
      test_report_utils.assert_swallowed_xprof_parse_error(
          self, self.mock_print
      )
      spy_gather.assert_called_once()
      np.testing.assert_array_equal(
          spy_gather.call_args.args[0], np.array([1, 0], dtype=np.int32)
      )

    with self.subTest("remote_host_parse_failed"):
      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              return_value=[14.0, 22.0, 35.0],
          ),
          mock.patch.object(
              multihost_utils,
              "process_allgather",
              side_effect=[np.array([[0, 3], [1, 0]], dtype=np.int32)],
          ) as mock_gather,
      ):
        self.assertEmpty(bm.executor.get_xprof_durations("/tmp/fake").durations)
      mock_gather.assert_called_once()

  def test_global_slowest_per_step_unequal_local_counts_raises_on_all_hosts(
      self,
  ):
    """Verifies UNEQUAL_LOCAL_COUNTS on any host raises ValueError on all hosts."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )

    with self.subTest("local_unequal_device_counts"):

      def fake_unequal(trace, local_device_id=0):
        del trace
        return [10.0, 20.0, 30.0] if local_device_id == 0 else [12.0, 18.0]

      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=fake_unequal,
          ),
          mock.patch.object(
              multihost_utils,
              "process_allgather",
              wraps=multihost_utils.process_allgather,
          ) as spy_gather,
      ):
        with self.assertRaisesRegex(
            ValueError, "Unequal XProf step counts.*statuses="
        ):
          bm.executor.get_xprof_durations("/tmp/fake")
      spy_gather.assert_called_once()
      np.testing.assert_array_equal(
          spy_gather.call_args.args[0], np.array([2, 0], dtype=np.int32)
      )

    with self.subTest("remote_unequal_device_counts"):
      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              return_value=[14.0, 22.0, 35.0],
          ),
          mock.patch.object(
              multihost_utils,
              "process_allgather",
              side_effect=[np.array([[0, 3], [2, 0]], dtype=np.int32)],
          ) as mock_gather,
      ):
        with self.assertRaisesRegex(
            ValueError, "Unequal XProf step counts.*statuses="
        ):
          bm.executor.get_xprof_durations("/tmp/fake")
      mock_gather.assert_called_once()

  def test_global_slowest_per_step_differing_step_counts_across_hosts_raises_on_all_hosts(
      self,
  ):
    """Verifies differing n_steps across OK hosts raises ValueError on all hosts."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )

    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            return_value=[14.0, 22.0, 35.0],
        ),
        mock.patch.object(
            multihost_utils,
            "process_allgather",
            side_effect=[np.array([[0, 3], [0, 2]], dtype=np.int32)],
        ) as mock_gather,
    ):
      with self.assertRaisesRegex(
          ValueError, "Unequal XProf step counts.*step_counts=\\[3, 2\\]"
      ):
        bm.executor.get_xprof_durations("/tmp/fake")
    mock_gather.assert_called_once()

  def test_soaking_executor_global_slowest_per_step_both_windows_and_pre_soaking_error_raises_immediately(
      self,
  ):
    """Verifies SoakingRunExecutor runs two-stage gathers on both windows and raises immediately on pre-soaking ValueError."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]
    cfg = SoakingDummyParams(
        warmup_tries=0, min_duration_s=0.01, samples_per_run=2
    )
    bm = SoakingDummyBenchmark(
        config=cfg,
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )

    with self.subTest("both_windows_ok"):

      def fake_parse_both(trace, local_device_id=0):
        if "pre_soaking_window" in trace.trace_dir:
          return [5.0, 6.0] if local_device_id == 0 else [5.5, 5.8]
        return [7.0, 8.0] if local_device_id == 0 else [7.5, 7.2]

      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=fake_parse_both,
          ),
          mock.patch.object(
              multihost_utils,
              "process_allgather",
              side_effect=[
                  np.array([[0, 2], [0, 2]], dtype=np.int32),
                  np.array([[5.5, 6.0], [5.9, 5.7]], dtype=np.float32),
                  np.array([[0, 2], [0, 2]], dtype=np.int32),
                  np.array([[7.5, 8.0], [7.2, 8.5]], dtype=np.float32),
              ],
          ) as mock_gather,
      ):
        durations = bm.executor.get_xprof_durations("/tmp/fake").durations

      np.testing.assert_allclose(durations, [7.5, 8.5], rtol=1e-5)
      np.testing.assert_allclose(
          bm.executor.pre_soaking_xprof_durations, [5.9, 6.0], rtol=1e-5
      )
      np.testing.assert_allclose(
          bm.executor.post_soaking_xprof_durations, [7.5, 8.5], rtol=1e-5
      )
      self.assertEqual(mock_gather.call_count, 4)

    with self.subTest("pre_soaking_error_raises_immediately"):

      def fake_parse_pre_soaking_bad(trace, local_device_id=0):
        if "pre_soaking_window" in trace.trace_dir:
          return [5.0, 6.0] if local_device_id == 0 else [5.5]
        return [7.0, 8.0]

      with (
          mock.patch.object(jax, "local_devices", return_value=fake_devs),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=fake_parse_pre_soaking_bad,
          ),
          mock.patch.object(
              multihost_utils,
              "process_allgather",
              wraps=multihost_utils.process_allgather,
          ) as spy_gather,
      ):
        with self.assertRaisesRegex(ValueError, "Unequal XProf step counts"):
          bm.executor.get_xprof_durations("/tmp/fake")

      self.assertEqual(spy_gather.call_count, 1)

  def test_extract_local_device_slices_and_custom_agg_fn(self):
    """Verifies _extract_local_device_slices returns raw 2D slices and _parse_multihost_durations supports custom agg_fn."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]

    def fake_parse_xprof(trace, local_device_id=0):
      del trace
      if local_device_id == 0:
        return [10.0, 22.0, 30.0]
      return [14.0, 18.0, 35.0]

    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )

    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=fake_parse_xprof,
        ),
    ):
      status, slices = bm.executor._extract_local_device_slices("/tmp/fake")  # pylint: disable=protected-access
      self.assertEqual(status, executor._XprofParseStatus.OK)  # pylint: disable=protected-access
      self.assertEqual(
          slices,
          {
              executor.XprofDevice(0, 0): [10.0, 22.0, 30.0],
              executor.XprofDevice(0, 1): [14.0, 18.0, 35.0],
          },
      )

      empty_status, empty_slices = bm.executor._extract_local_device_slices("")  # pylint: disable=protected-access
      self.assertEqual(empty_status, executor._XprofParseStatus.PARSE_FAILED)  # pylint: disable=protected-access
      self.assertEqual(empty_slices, {})

      with mock.patch.object(
          multihost_utils,
          "process_allgather",
          side_effect=[
              np.array([[0, 3], [0, 3]], dtype=np.int32),
              np.array(
                  [[10.0, 18.0, 30.0], [12.0, 16.0, 31.0]], dtype=np.float32
              ),
          ],
      ):
        min_durations = bm.executor._parse_multihost_durations(  # pylint: disable=protected-access
            "/tmp/fake", agg_fn=np.min
        ).durations
      self.assertEqual(min_durations, [10.0, 16.0, 30.0])

  def test_parse_multihost_owner_durations(self):
    """Verifies _parse_multihost_owner_durations for owner, non-owner, empty, and error paths."""

    class MultihostSyncDummyBenchmark(DummyBenchmark):
      """Dummy benchmark with requires_multihost_sync=True."""

      @property
      def requires_multihost_sync(self) -> bool:
        return True

      def get_device_to_measure(self):
        mock_device = mock.Mock()
        mock_device.id = 0
        mock_device.process_index = 0
        mock_device.local_hardware_id = 0
        return mock_device

    bm = MultihostSyncDummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(xprof_timing=True),
    )

    with self.subTest("owner_host_parses_and_broadcasts"):
      with (
          mock.patch("jax.process_index", return_value=0),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              return_value=[4.0, 4.1, 4.5],
          ) as mock_parse,
          mock.patch.object(
              multihost_utils,
              "broadcast_one_to_all",
              side_effect=lambda x, is_source=False: x,
          ) as mock_bcast,
      ):
        durations = bm.executor.get_xprof_durations("/tmp/fake").durations
      mock_parse.assert_called_once()
      self.assertEqual(mock_bcast.call_count, 2)
      np.testing.assert_allclose(durations, [4.0, 4.1, 4.5], rtol=1e-5)

    with self.subTest("non_owner_host_skips_parse_and_receives_broadcast"):
      with (
          mock.patch("jax.process_index", return_value=1),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
          ) as mock_parse,
          mock.patch.object(
              multihost_utils,
              "broadcast_one_to_all",
              side_effect=[
                  np.array([3, 0], dtype=np.int32),
                  np.array([4.0, 4.1, 4.5], dtype=np.float32),
              ],
          ) as mock_bcast,
      ):
        durations = bm.executor.get_xprof_durations("/tmp/fake").durations
      mock_parse.assert_not_called()
      self.assertEqual(mock_bcast.call_count, 2)
      np.testing.assert_allclose(durations, [4.0, 4.1, 4.5], rtol=1e-5)

    with self.subTest("empty_trace_returns_empty"):
      with (
          mock.patch("jax.process_index", return_value=0),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              return_value=[],
          ),
          mock.patch.object(
              multihost_utils,
              "broadcast_one_to_all",
              return_value=np.array([0, 0], dtype=np.int32),
          ) as mock_bcast,
      ):
        durations = bm.executor.get_xprof_durations("/tmp/fake").durations
      self.assertEqual(durations, [])
      mock_bcast.assert_called_once()

    with self.subTest("owner_parse_value_error_broadcasts_zero_steps"):
      with (
          mock.patch("jax.process_index", return_value=0),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              side_effect=ValueError("corrupt trace json"),
          ),
          mock.patch.object(
              multihost_utils,
              "broadcast_one_to_all",
              side_effect=lambda x, is_source=False: x,
          ) as mock_bcast,
      ):
        durations = bm.executor.get_xprof_durations("/tmp/fake").durations
      self.assertEqual(durations, [])
      test_report_utils.assert_swallowed_xprof_parse_error(
          self, self.mock_print
      )
      mock_bcast.assert_called_once()
      np.testing.assert_array_equal(mock_bcast.call_args.args[0], [0, 0])
      self.assertTrue(mock_bcast.call_args.kwargs["is_source"])

    with self.subTest("broadcast_exception_falls_back_to_local"):
      with (
          mock.patch("jax.process_index", return_value=0),
          mock.patch.object(
              profiler.XprofTrace,
              "device_step_durations_ms",
              autospec=True,
              return_value=[4.0, 4.1, 4.5],
          ),
          mock.patch.object(
              multihost_utils,
              "broadcast_one_to_all",
              side_effect=RuntimeError("broadcast failed"),
          ),
      ):
        durations = bm.executor.get_xprof_durations("/tmp/fake").durations
      self.assertEqual(durations, [4.0, 4.1, 4.5])

    with self.subTest("non_owner_labels_device_from_owner_broadcast"):
      remote_device = mock.Mock(id=5, process_index=0, local_hardware_id=None)
      with (
          mock.patch.object(
              bm, "get_device_to_measure", return_value=remote_device
          ),
          mock.patch("jax.process_index", return_value=1),
          mock.patch.object(
              multihost_utils,
              "broadcast_one_to_all",
              side_effect=[
                  np.array([2, 5], dtype=np.int32),
                  np.array([4.0, 4.5], dtype=np.float32),
              ],
          ),
      ):
        result = bm.executor.get_xprof_durations("/tmp/fake")
      self.assertEqual(result.measured_device.label, "process_0/TPU:5")
      np.testing.assert_allclose(result.durations, [4.0, 4.5], rtol=1e-5)

  def test_single_device_benchmark_under_global_slowest_per_step(self):
    """Verifies a get_devices_to_measure() override yields a one-entry map."""

    class SingleDeviceDummyBenchmark(DummyBenchmark):

      def get_devices_to_measure(self):
        return [jax.local_devices()[1]]

    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(2)]
    bm = SingleDeviceDummyBenchmark(
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        )
    )
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            return_value=[3.0, 4.0],
        ) as mock_parse,
        mock.patch.object(
            multihost_utils,
            "process_allgather",
            side_effect=lambda x: np.asarray(x)[None, ...],
        ),
    ):
      result = bm.executor.get_xprof_durations("/tmp/fake")
    mock_parse.assert_called_once()
    self.assertEqual(result.durations, [3.0, 4.0])
    self.assertIsNone(result.measured_device)
    self.assertEqual(
        result.per_local_device_durations,
        {executor.XprofDevice(0, 1): [3.0, 4.0]},
    )

  def test_other_device_parse_failure_keeps_headline(self):
    """Verifies a non-measured device's parse error only drops the per-device map."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(2)]

    def fake_parse(trace, local_device_id):
      del trace
      if local_device_id == 1:
        raise RuntimeError("bad device 1")
      return [5.0, 5.0]

    bm = DummyBenchmark(xprof_config=base.XprofConfig(xprof_timing=True))
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=fake_parse,
        ),
    ):
      result = bm.executor.get_xprof_durations("/tmp/fake")
    self.assertEqual(result.durations, [5.0, 5.0])
    self.assertEqual(result.measured_device, executor.XprofDevice(0, 0))
    self.assertIsNone(result.per_local_device_durations)
    test_report_utils.assert_swallowed_xprof_parse_error(self, self.mock_print)

  def test_measured_device_outside_devices_to_measure_raises(self):
    """Verifies get_device_to_measure() must be in get_devices_to_measure()."""
    fake_devs = [mock.MagicMock(local_hardware_id=i) for i in range(2)]

    class MismatchedDummyBenchmark(DummyBenchmark):

      def get_device_to_measure(self):
        return jax.local_devices()[0]

      def get_devices_to_measure(self):
        return [jax.local_devices()[1]]

    bm = MismatchedDummyBenchmark(
        xprof_config=base.XprofConfig(xprof_timing=True)
    )
    with (
        mock.patch.object(jax, "local_devices", return_value=fake_devs),
        self.assertRaisesRegex(ValueError, "is not in get_devices_to_measure"),
    ):
      bm.executor.get_xprof_durations("/tmp/fake")

  def test_pulse_execute_requires_xprof(self):
    """Verifies PulseRunExecutor.execute fails fast without XProf timing."""
    tmpdir = self.create_tempdir().full_path
    bm_no_xprof = PulseDummyBenchmark(
        config=PulseDummyParams(warmup_tries=0, num_cycles=2),
        xprof_config=base.XprofConfig(xprof_timing=False, xprof_dir=tmpdir),
    )
    with self.assertRaisesRegex(
        ValueError, "PulseRunExecutor requires xprof_timing=True"
    ):
      bm_no_xprof.executor.execute(bm_no_xprof.generate_inputs(), tmpdir)

  def test_pulse_execute_min_duration_extends_middle_cycles(self):
    """Verifies min_duration_s > 0.0 extends middle (sleep -> window) pulse cycles."""
    tmpdir = self.create_tempdir().full_path
    bm_soak = PulseDummyBenchmark(
        config=PulseDummyParams(
            warmup_tries=0, num_cycles=2, min_duration_s=0.05
        ),
        xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
    )
    # Every perf_counter() call advances 10 ms: soak starts at 0.03 s and the
    # duration checks after middle windows 1 and 2 see 0.03 s and 0.06 s.
    clock = itertools.count(start=0.01, step=0.01)
    with (
        mock.patch("jax.profiler.trace", side_effect=_fake_trace),
        mock.patch("time.perf_counter", side_effect=lambda: next(clock)),
        mock.patch("time.sleep") as mock_sleep,
    ):
      res_soak = bm_soak.executor.execute(bm_soak.generate_inputs(), tmpdir)
    # pre_soaking_window + 2 middle windows + post_soaking_window, with an
    # idle before each middle window and before post_soaking_window.
    self.assertEqual(res_soak.actual_runs, 4)
    self.assertLen(res_soak.durations_ms, 4)
    self.assertEqual(mock_sleep.call_count, 3)

  def test_pulse_execute_multi_cycle_without_soak(self):
    """Verifies multi-cycle pulses with min_duration_s=0 run num_cycles pulsed windows with idle sleeps."""
    for n_cycles in (2, 4):
      with self.subTest(num_cycles=n_cycles):
        tmpdir = self.create_tempdir().full_path
        bm_n = PulseDummyBenchmark(
            config=PulseDummyParams(warmup_tries=0, num_cycles=n_cycles),
            xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
        )
        with (
            mock.patch(
                "jax.profiler.trace", side_effect=_fake_trace
            ) as mock_trace,
            mock.patch("time.sleep") as mock_sleep,
            mock.patch("jax.process_count", return_value=1),
            mock.patch.object(
                multihost_utils, "sync_global_devices"
            ) as mock_barrier,
        ):
          res_n = bm_n.executor.execute(bm_n.generate_inputs(), tmpdir)
        self.assertEqual(res_n.actual_runs, n_cycles)
        self.assertLen(res_n.durations_ms, n_cycles)
        self.assertEqual(mock_trace.call_count, 2)
        self.assertEqual(mock_sleep.call_count, n_cycles - 1)
        mock_barrier.assert_not_called()

  def test_windowed_calculate_latency_stats_uses_first_and_last_window(self):
    """Verifies pre/post-soaking wall-clock stats use times_ms[0] and times_ms[-1]."""
    bm_pulse = PulseDummyBenchmark(
        config=PulseDummyParams(warmup_tries=0, num_cycles=4)
    )
    stats = bm_pulse.calculate_latency_stats(
        [10.0, 12.0, 18.0, 20.0], constants.TimingDomain.WALL_CLOCK
    )
    self.assertAlmostEqual(
        stats[constants.WALL_CLOCK_PRE_SOAKING_P50_MS], 10.0, places=4
    )
    self.assertAlmostEqual(
        stats[constants.WALL_CLOCK_POST_SOAKING_P50_MS], 20.0, places=4
    )
    self.assertAlmostEqual(
        stats[constants.WALL_CLOCK_SLOWDOWN_RATIO], 2.0, places=4
    )

  def test_pulse_execute_multihost_barriers_around_idle_sleep(self):
    """Verifies multi-host pulses place a barrier before and after each idle."""
    tmpdir = self.create_tempdir().full_path
    bm_mh = PulseDummyBenchmark(
        config=PulseDummyParams(
            warmup_tries=0, num_cycles=3, min_duration_s=0.005
        ),
        xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
    )
    call_order: list[str] = []
    clock_val = [0.0]

    def fake_perf_counter():
      clock_val[0] += 0.01
      return clock_val[0]

    with (
        mock.patch("jax.profiler.trace", side_effect=_fake_trace),
        mock.patch("jax.process_count", return_value=2),
        mock.patch("time.perf_counter", side_effect=fake_perf_counter),
        mock.patch.object(
            multihost_utils,
            "process_allgather",
            side_effect=lambda val: val,
        ) as mock_allgather,
        mock.patch.object(
            multihost_utils,
            "sync_global_devices",
            side_effect=lambda name: call_order.append(f"barrier:{name}"),
        ) as mock_barrier,
        mock.patch(
            "time.sleep",
            side_effect=lambda sec: call_order.append(f"sleep:{sec}"),
        ) as mock_sleep,
    ):
      res_mh = bm_mh.executor.execute(bm_mh.generate_inputs(), tmpdir)

    self.assertEqual(res_mh.actual_runs, 3)
    self.assertLen(res_mh.durations_ms, 3)
    self.assertEqual(mock_sleep.call_count, 2)
    self.assertEqual(mock_barrier.call_count, 4)
    self.assertEqual(mock_allgather.call_count, 1)
    self.assertEqual(
        call_order,
        [
            "barrier:pulse_idle_start_1",
            "sleep:0.05",
            "barrier:pulse_idle_end_1",
            "barrier:pulse_idle_start_2",
            "sleep:0.05",
            "barrier:pulse_idle_end_2",
        ],
    )

  def test_multihost_min_duration_soak_synchronizes_loop_exit(self):
    """Verifies multi-host min_duration_s soak exits only when all hosts finish."""
    tmpdir = self.create_tempdir().full_path
    bm = SoakingDummyBenchmark(
        config=SoakingDummyParams(
            warmup_tries=0, samples_per_run=2, min_duration_s=1.0
        ),
        xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
    )
    allgather_replies = [
        np.array([True, False], dtype=np.bool_),
        np.array([True, True], dtype=np.bool_),
    ]
    clock_val = [0.0]

    def fake_perf_counter():
      clock_val[0] += 1.5
      return clock_val[0]

    with (
        mock.patch("jax.profiler.trace", side_effect=_fake_trace),
        mock.patch("jax.process_count", return_value=2),
        mock.patch("time.perf_counter", side_effect=fake_perf_counter),
        mock.patch.object(
            multihost_utils,
            "process_allgather",
            side_effect=allgather_replies,
        ) as mock_allgather,
    ):
      res = bm.executor.execute(bm.generate_inputs(), tmpdir)

    self.assertEqual(mock_allgather.call_count, 2)
    self.assertLen(res.durations_ms, 4)
    self.assertEqual(res.actual_runs, 8)

  def test_soaking_throughput_metrics_derived_for_wall_clock_and_xprof(self):
    """Verifies SoakingRunExecutor derives pre/post-soaking throughput and validates key prefixes."""

    class ThroughputSoakingDummyBenchmark(SoakingDummyBenchmark):
      """Soaking dummy benchmark emitting synthetic throughput keys."""

      def calculate_throughput_metrics(
          self, latency_ms: float, prefix: constants.TimingDomain
      ):
        return {
            f"{prefix}_tflops_per_device": 1000.0 / latency_ms,
            f"{prefix}_bandwidth_per_device_gb_s": 500.0 / latency_ms,
        }

    cfg = SoakingDummyParams(
        warmup_tries=1, min_duration_s=1.0, samples_per_run=2
    )
    bm = ThroughputSoakingDummyBenchmark(config=cfg)
    metrics = bm.calculate_metrics([2.0, 3.0, 3.5, 4.0])

    # Full XProf window availability populates both pre and post throughput.
    bm.executor.pre_soaking_xprof_durations = [2.0]
    bm.executor.post_soaking_xprof_durations = [5.0]
    bm.executor.augment_xprof_metrics(metrics)
    for key, val in {
        "wall_clock_pre_soaking_tflops_per_device": 500.0,
        "wall_clock_post_soaking_tflops_per_device": 250.0,
        "wall_clock_pre_soaking_bandwidth_per_device_gb_s": 250.0,
        "wall_clock_post_soaking_bandwidth_per_device_gb_s": 125.0,
        "xprof_pre_soaking_tflops_per_device": 500.0,
        "xprof_post_soaking_tflops_per_device": 200.0,
        "xprof_pre_soaking_bandwidth_per_device_gb_s": 250.0,
        "xprof_post_soaking_bandwidth_per_device_gb_s": 100.0,
    }.items():
      self.assertAlmostEqual(metrics[key], val, places=4)

    # Partial XProf availability populates only the available window.
    partial_bm = ThroughputSoakingDummyBenchmark(config=cfg)
    partial_metrics = partial_bm.calculate_metrics([2.0, 3.0, 3.5, 4.0])
    partial_bm.executor.pre_soaking_xprof_durations = [2.0]
    partial_bm.executor.post_soaking_xprof_durations = []
    partial_bm.executor.augment_xprof_metrics(partial_metrics)
    for key, val in {
        "xprof_pre_soaking_tflops_per_device": 500.0,
        "xprof_pre_soaking_bandwidth_per_device_gb_s": 250.0,
    }.items():
      self.assertAlmostEqual(partial_metrics[key], val, places=4)
    self.assertNotIn("xprof_post_soaking_tflops_per_device", partial_metrics)
    self.assertNotIn(
        "xprof_post_soaking_bandwidth_per_device_gb_s", partial_metrics
    )

    # Unprefixed throughput keys must raise ValueError loudly.
    class BadThroughputSoakingDummyBenchmark(SoakingDummyBenchmark):
      """Soaking dummy benchmark returning a malformed throughput key."""

      def calculate_throughput_metrics(
          self, latency_ms: float, prefix: constants.TimingDomain
      ):
        del latency_ms, prefix
        return {"bad_key": 1.0}

    bad_bm = BadThroughputSoakingDummyBenchmark(config=cfg)
    with self.assertRaisesRegex(
        ValueError, "Expected throughput key starting with 'wall_clock_'"
    ):
      bad_bm.calculate_metrics([1.0, 2.0])


class PostRunProcessingTest(absltest.TestCase):
  """Tests for the untimed per-run hook BaseBenchmark.post_run_processing."""

  def test_called_once_per_timed_run_with_outputs_and_index(self):
    """Verifies each timed run, not warmup, calls the hook with its outputs."""
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=2, num_runs=3)
    )
    real_run_op = bm.run_op
    run_outputs = []

    def recording_run_op(x):
      outputs = real_run_op(x)
      run_outputs.append(outputs)
      return outputs

    with (
        mock.patch.object(bm, "run_op", side_effect=recording_run_op),
        mock.patch.object(bm, "post_run_processing") as mock_hook,
    ):
      inputs = bm.executor.run_warmup(bm.generate_inputs())
      mock_hook.assert_not_called()
      run_outputs.clear()
      actual_runs = bm.executor.execute(
          inputs, local_xprof_dir=None
      ).actual_runs

    self.assertEqual(actual_runs, 3)
    self.assertLen(run_outputs, actual_runs)
    self.assertLen(mock_hook.call_args_list, actual_runs)
    for run_index, (call, outputs) in enumerate(
        zip(mock_hook.call_args_list, run_outputs)
    ):
      self.assertIs(call.args[0], outputs)
      self.assertEqual(call.kwargs, {"run_index": run_index})

  def test_excluded_from_wall_clock_timing(self):
    """Verifies time spent in the hook is not counted in raw_times."""
    hook_delay_s = 0.1
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=1, num_runs=3)
    )
    # Warm up first so that the timed runs do not include op compilation.
    inputs = bm.executor.run_warmup(bm.generate_inputs())

    def slow_hook(*args, **kwargs):
      del args, kwargs
      time.sleep(hook_delay_s)

    with mock.patch.object(
        bm, "post_run_processing", side_effect=slow_hook
    ) as mock_hook:
      raw_times = bm.executor.execute(inputs, local_xprof_dir=None).durations_ms

    self.assertEqual(mock_hook.call_count, 3)
    self.assertLen(raw_times, 3)
    for run_ms in raw_times:
      self.assertLess(run_ms, hook_delay_s * 1000.0)

  def test_windowed_post_run_processing_per_window_outside_trace_and_timer(
      self,
  ):
    """Verifies per-window post_run_processing outside trace and timer."""
    cfg = PulseDummyParams(warmup_tries=3, num_cycles=3, idle_s=0.0)
    events: list[str] = []
    real_block = jax.block_until_ready

    def recording_block(x):
      events.append("block")
      return real_block(x)

    @contextlib.contextmanager
    def fake_trace(trace_dir, **_kwargs):
      os.makedirs(trace_dir, exist_ok=True)
      events.append(f"trace_enter:{os.path.basename(trace_dir)}")
      yield
      events.append(f"trace_exit:{os.path.basename(trace_dir)}")

    tmpdir = self.create_tempdir().full_path
    bm = PulseDummyBenchmark(
        config=cfg,
        xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
    )
    self.assertIsInstance(bm.executor, executor.PulseRunExecutor)
    self.assertIsInstance(bm.executor, executor.WindowedRunExecutor)
    self.assertEqual(bm.executor.run_ops_per_window, 1)
    with mock.patch.object(bm, "post_run_processing") as mock_warmup_hook:
      inputs = bm.executor.run_warmup(bm.generate_inputs())
      mock_warmup_hook.assert_not_called()

    window_last_outputs = []

    def recording_run_op(x):
      events.append("run_op")
      out = x * float(len(window_last_outputs) + 1)
      window_last_outputs.append(out)
      return out

    hook_delay_s = 0.03
    hook_calls = []

    def recording_hook(outputs, run_index):
      events.append(f"hook:{run_index}")
      time.sleep(hook_delay_s)
      hook_calls.append((outputs, run_index))

    with (
        mock.patch.object(bm, "run_op", side_effect=recording_run_op),
        mock.patch.object(
            jax, "block_until_ready", side_effect=recording_block
        ),
        mock.patch("jax.profiler.trace", side_effect=fake_trace),
        mock.patch.object(
            bm, "post_run_processing", side_effect=recording_hook
        ),
    ):
      exec_result = bm.executor.execute(inputs, tmpdir)

    self.assertEqual(exec_result.actual_runs, 3)
    self.assertLen(exec_result.durations_ms, 3)
    self.assertLen(hook_calls, 3)
    for idx, (out, recorded_idx) in enumerate(hook_calls):
      self.assertEqual(recorded_idx, idx)
      self.assertIs(out, window_last_outputs[idx])
    for per_iter_ms in exec_result.durations_ms:
      self.assertLess(per_iter_ms, hook_delay_s * 1000.0)

    # Verify hook executes strictly outside jax.profiler.trace windows.
    pre_enter = events.index("trace_enter:pre_soaking_window")
    pre_exit = events.index("trace_exit:pre_soaking_window")
    post_enter = events.index("trace_enter:post_soaking_window")
    post_exit = events.index("trace_exit:post_soaking_window")
    self.assertEqual(
        events[pre_enter + 1 : pre_exit],
        ["run_op", "block"],
    )
    self.assertEqual(events[pre_exit + 1], "hook:0")
    self.assertEqual(
        events[post_enter + 1 : post_exit],
        ["run_op", "block"],
    )
    self.assertEqual(events[post_exit + 1], "hook:2")


class PathwaysExecutorTest(absltest.TestCase):
  """Tests for Pathways proxy device mapping and trace startup handling."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()

  def tearDown(self):
    self._platform_patcher.stop()
    super().tearDown()

  def test_proxy_devices_without_local_hardware_id_use_device_id(self):
    """Verifies proxy devices map via device.id and drop untraced workers."""
    proxy_devs = [
        mock.MagicMock(id=i, process_index=0, local_hardware_id=None)
        for i in range(8)
    ]
    # Simulate a multi-host Pathways slice: worker 0 only traces devices 0..3.
    trace = profiler.XprofTrace(
        timing_events_by_pid={
            1: [{
                "pid": 1,
                "ts": 1000.0,
                "dur": 2500.0,
                "args": {
                    "device_offset_ps": 1_000_000_000,
                    "device_duration_ps": 2_500_000_000,
                },
            }]
        },
        step_spans_by_pid={1: [(500.0, 5000.0)]},
        process_pids={
            "/device:TPU:0": 1,
            "/device:TPU:1": 2,
            "/device:TPU:2": 3,
            "/device:TPU:3": 4,
            "/host:CPU": 1000,
        },
        fallback_pid=1,
    )
    bm = DummyBenchmark(
        xprof_config=base.XprofConfig(
            xprof_timing=True, xprof_dir="gs://bucket/run"
        )
    )
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(jax, "local_devices", return_value=proxy_devs),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(
            profiler, "load_xprof_trace", return_value=trace, autospec=True
        ),
    ):
      result = bm.executor.get_xprof_durations("gs://bucket/run")

    self.assertEqual(result.durations, [2.5])
    self.assertIsNotNone(result.measured_device)
    self.assertEqual(result.measured_device.label, "process_0/TPU:0")
    self.assertIsNone(result.per_local_device_durations)

  def test_mcjax_device_without_local_hardware_id_raises(self):
    """Verifies non-Pathways devices missing local_hardware_id still raise."""
    bad_devs = [mock.MagicMock(id=0, process_index=0, local_hardware_id=None)]
    bm = DummyBenchmark(xprof_config=base.XprofConfig(xprof_timing=True))
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": ""}),
        mock.patch.object(jax, "local_devices", return_value=bad_devs),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(
            profiler, "load_xprof_trace", return_value=None, autospec=True
        ),
    ):
      with self.assertRaisesRegex(ValueError, "has no local_hardware_id"):
        bm.executor.get_xprof_durations("/tmp/fake")

  def test_execute_waits_for_pathways_tracers_only_when_traced(self):
    """Verifies execute() waits for Pathways device tracers when tracing."""
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(
            warmup_tries=0, num_runs=1, min_duration_s=0.0
        ),
        xprof_config=base.XprofConfig(
            xprof_timing=True, xprof_dir="gs://bucket/run"
        ),
    )
    inputs = bm.generate_inputs()
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(
            jax.profiler, "trace", return_value=contextlib.nullcontext()
        ),
        mock.patch.object(executor.time, "sleep") as mock_sleep,
    ):
      bm.executor.execute(inputs, "gs://bucket/run")
    mock_sleep.assert_called_once_with(pathways.TRACE_STARTUP_DELAY_S)

  def test_pathways_non_default_aggregations_and_untraced_measured_device(self):
    """Verifies Pathways filters untraced devices across all aggregation modes."""
    proxy_devs = [
        mock.MagicMock(id=i, process_index=0, local_hardware_id=None)
        for i in range(4)
    ]
    # Only devices 0 and 1 are traced on worker 0; devices 2 and 3 are remote.
    trace = profiler.XprofTrace(
        timing_events_by_pid={
            1: [{
                "pid": 1,
                "ts": 1000.0,
                "dur": 2000.0,
                "args": {
                    "device_offset_ps": 1_000_000_000,
                    "device_duration_ps": 2_000_000_000,
                },
            }],
            2: [{
                "pid": 2,
                "ts": 1000.0,
                "dur": 3500.0,
                "args": {
                    "device_offset_ps": 1_000_000_000,
                    "device_duration_ps": 3_500_000_000,
                },
            }],
        },
        step_spans_by_pid={1: [(500.0, 5000.0)], 2: [(500.0, 5000.0)]},
        process_pids={"/device:TPU:0": 1, "/device:TPU:1": 2},
        fallback_pid=1,
    )

    with self.subTest("local_slowest_per_step"):
      bm = DummyBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              xprof_dir="gs://bucket/run",
              device_timing_aggregation=(
                  constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP
              ),
          )
      )
      with (
          mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
          mock.patch.object(jax, "local_devices", return_value=proxy_devs),
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(
              profiler, "load_xprof_trace", return_value=trace, autospec=True
          ),
      ):
        result = bm.executor.get_xprof_durations("gs://bucket/run")
      self.assertEqual(result.durations, [3.5])
      self.assertEqual(
          set(result.per_local_device_durations.keys()),
          {executor.XprofDevice(0, 0), executor.XprofDevice(0, 1)},
      )

    with self.subTest("local_slowest_device"):
      bm = DummyBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              xprof_dir="gs://bucket/run",
              device_timing_aggregation=(
                  constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE
              ),
          )
      )
      with (
          mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
          mock.patch.object(jax, "local_devices", return_value=proxy_devs),
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(
              profiler, "load_xprof_trace", return_value=trace, autospec=True
          ),
      ):
        result = bm.executor.get_xprof_durations("gs://bucket/run")
      self.assertEqual(result.durations, [3.5])
      self.assertEqual(result.measured_device, executor.XprofDevice(0, 1))

    with self.subTest("untraced_remote_measured_device_does_not_clone_device0"):
      bm = DummyBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True, xprof_dir="gs://bucket/run"
          )
      )
      with (
          mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
          mock.patch.object(jax, "local_devices", return_value=proxy_devs),
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(
              bm, "get_device_to_measure", return_value=proxy_devs[3]
          ),
          mock.patch.object(
              profiler, "load_xprof_trace", return_value=trace, autospec=True
          ),
      ):
        result = bm.executor.get_xprof_durations("gs://bucket/run")
      self.assertEmpty(result.durations)

  def _make_worker_trace(
      self, durs_by_dev_ms: dict[int, list[float]]
  ) -> profiler.XprofTrace:
    """Builds a synthetic worker `XprofTrace` with the given per-device durations."""
    timing_events_by_pid: dict[int, list[dict[str, Any]]] = {}
    step_spans_by_pid: dict[int, list[tuple[float, float]]] = {}
    process_pids: dict[str, int] = {}
    for idx, (dev_id, durs) in enumerate(sorted(durs_by_dev_ms.items()), 1):
      process_pids[f"/device:TPU:{dev_id}"] = idx
      timing_events_by_pid[idx] = []
      step_spans_by_pid[idx] = []
      for step_i, dur_ms in enumerate(durs):
        start_us = (step_i + 1) * 10_000.0
        dur_us = dur_ms * 1000.0
        step_spans_by_pid[idx].append(
            (start_us - 500.0, start_us + dur_us + 500.0)
        )
        timing_events_by_pid[idx].append({
            "pid": idx,
            "ts": start_us,
            "dur": dur_us,
            "args": {
                "device_offset_ps": int(start_us * 1_000_000),
                "device_duration_ps": int(dur_us * 1_000_000),
            },
        })
    return profiler.XprofTrace(
        timing_events_by_pid=timing_events_by_pid,
        step_spans_by_pid=step_spans_by_pid,
        process_pids=process_pids,
        fallback_pid=1,
    )

  def test_pathways_global_slowest_passes_max_num_hosts_and_aggregates_workers(
      self,
  ):
    """Verifies GLOBAL_SLOWEST_PER_STEP requests all hosts and aggregates every worker."""
    recorded_kwargs: list[dict[str, Any]] = []

    def fake_trace(
        log_dir,
        *,
        create_perfetto_link: bool = False,
        profiler_options: Any = None,
        max_num_hosts: int = 1,
    ):
      del log_dir
      recorded_kwargs.append({
          "create_perfetto_link": create_perfetto_link,
          "profiler_options": profiler_options,
          "max_num_hosts": max_num_hosts,
      })
      return contextlib.nullcontext()

    # 4 devices across 2 worker hosts (logical_task_id 0 and 1).
    proxy_devs = [
        mock.MagicMock(
            id=i,
            process_index=0,
            local_hardware_id=None,
            slice_index=0,
            logical_task_id=i // 2,
        )
        for i in range(4)
    ]
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=2),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir="gs://bucket/run",
            device_timing_aggregation=(
                constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP
            ),
        ),
    )

    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(jax, "local_devices", return_value=proxy_devs),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(jax.profiler, "trace", fake_trace),
        mock.patch.object(executor.time, "sleep"),
    ):
      bm.executor.execute(bm.generate_inputs(), "gs://bucket/run")
    self.assertLen(recorded_kwargs, 1)
    self.assertEqual(recorded_kwargs[0]["max_num_hosts"], 2)

    # Without logical_task_id, max_num_hosts falls back to len(devices) == 4.
    recorded_kwargs.clear()
    no_task_id_devs = [
        types.SimpleNamespace(id=i, process_index=0, local_hardware_id=None)
        for i in range(4)
    ]
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(jax, "local_devices", return_value=no_task_id_devs),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(jax.profiler, "trace", fake_trace),
        mock.patch.object(executor.time, "sleep"),
    ):
      bm.executor.execute(bm.generate_inputs(), "gs://bucket/run")
    self.assertEqual(recorded_kwargs[0]["max_num_hosts"], 4)

    # Aggregate across both workers: host 0 has [1.0, 4.0] / [2.0, 3.0],
    # host 1 has [5.0, 2.0] / [1.5, 6.0] -> global max is [5.0, 6.0].
    worker_0_trace = self._make_worker_trace({0: [1.0, 4.0], 1: [2.0, 3.0]})
    worker_1_trace = self._make_worker_trace({0: [5.0, 2.0], 1: [1.5, 6.0]})
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(jax, "local_devices", return_value=proxy_devs),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(
            profiler,
            "load_all_pathways_xprof_traces",
            return_value=[worker_0_trace, worker_1_trace],
            autospec=True,
        ) as mock_load_all,
    ):
      result = bm.executor.get_xprof_durations("gs://bucket/run")

    mock_load_all.assert_called_once_with(
        "gs://bucket/run",
        is_xprof_op_fn=bm.match_xprof_op_fallback,
        expected_devices=4,
        expected_hosts=2,
    )
    self.assertEqual(result.durations, [5.0, 6.0])
    self.assertEqual(
        set(result.per_local_device_durations.keys()),
        {
            executor.XprofDevice(0, 0),
            executor.XprofDevice(0, 1),
            executor.XprofDevice(1, 0),
            executor.XprofDevice(1, 1),
        },
    )

  def test_pathways_global_slowest_rejects_incomplete_coverage_and_mismatched_steps(
      self,
  ):
    """Verifies GLOBAL_SLOWEST_PER_STEP never silently emits partial-host max."""
    proxy_devs = [
        types.SimpleNamespace(id=i, process_index=0, local_hardware_id=None)
        for i in range(4)
    ]
    bm = DummyBenchmark(
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir="gs://bucket/run",
            device_timing_aggregation=(
                constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP
            ),
        )
    )
    worker_0_trace = self._make_worker_trace({0: [1.0, 2.0], 1: [1.5, 2.5]})

    with self.subTest("incomplete_worker_coverage_returns_empty"):
      with (
          mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
          mock.patch.object(jax, "local_devices", return_value=proxy_devs),
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(
              profiler,
              "load_all_pathways_xprof_traces",
              return_value=[worker_0_trace],
              autospec=True,
          ),
      ):
        result = bm.executor.get_xprof_durations("gs://bucket/run")
      self.assertEmpty(result.durations)

    with self.subTest("unequal_step_counts_across_workers_raises"):
      worker_1_short = self._make_worker_trace({0: [3.0], 1: [3.5]})
      with (
          mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
          mock.patch.object(jax, "local_devices", return_value=proxy_devs),
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(
              profiler,
              "load_all_pathways_xprof_traces",
              return_value=[worker_0_trace, worker_1_short],
              autospec=True,
          ),
      ):
        with self.assertRaisesRegex(ValueError, "Unequal XProf step counts"):
          bm.executor.get_xprof_durations("gs://bucket/run")

    with self.subTest("single_worker_missing_remote_subset_fails_closed"):
      with (
          mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
          mock.patch.object(jax, "local_devices", return_value=proxy_devs),
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(
              bm, "get_devices_to_measure", return_value=proxy_devs[2:]
          ),
          mock.patch.object(
              profiler,
              "load_all_pathways_xprof_traces",
              return_value=[worker_0_trace],
              autospec=True,
          ),
      ):
        result = bm.executor.get_xprof_durations("gs://bucket/run")
      self.assertEmpty(result.durations)

    with self.subTest("multihost_device_subset_fails_closed"):
      worker_1_trace = self._make_worker_trace({0: [3.0, 4.0], 1: [3.5, 4.5]})
      with (
          mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
          mock.patch.object(jax, "local_devices", return_value=proxy_devs),
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(
              bm, "get_devices_to_measure", return_value=proxy_devs[:2]
          ),
          mock.patch.object(
              profiler,
              "load_all_pathways_xprof_traces",
              return_value=[worker_0_trace, worker_1_trace],
              autospec=True,
          ),
      ):
        result = bm.executor.get_xprof_durations("gs://bucket/run")
      self.assertEmpty(result.durations)

  def test_pathways_repeated_local_hardware_id_does_not_alias_host0(self):
    """Verifies repeated per-host local_hardware_id values never alias host 0."""
    proxy_devs = [
        types.SimpleNamespace(id=i, process_index=0, local_hardware_id=i % 2)
        for i in range(4)
    ]
    worker_0_trace = self._make_worker_trace({0: [2.0], 1: [3.5]})
    bm = DummyBenchmark(
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir="gs://bucket/run",
            device_timing_aggregation=(
                constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP
            ),
        )
    )
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(jax, "local_devices", return_value=proxy_devs),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(
            profiler,
            "load_xprof_trace",
            return_value=worker_0_trace,
            autospec=True,
        ),
    ):
      result = bm.executor.get_xprof_durations("gs://bucket/run")

    self.assertEqual(result.durations, [3.5])
    self.assertEqual(
        set(result.per_local_device_durations.keys()),
        {executor.XprofDevice(0, 0), executor.XprofDevice(0, 1)},
    )

  def test_windowed_executor_waits_for_pathways_tracers_only_when_traced(self):
    """Verifies WindowedRunExecutor._run_window sleeps only on traced windows."""
    bm = SoakingDummyBenchmark(
        config=SoakingDummyParams(
            warmup_tries=0, min_duration_s=0.01, samples_per_run=1
        ),
        xprof_config=base.XprofConfig(
            xprof_timing=True, xprof_dir="gs://bucket/run"
        ),
    )
    inputs = bm.generate_inputs()
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(
            jax.profiler, "trace", return_value=contextlib.nullcontext()
        ),
        mock.patch.object(executor.time, "sleep") as mock_sleep,
    ):
      bm.executor._run_window(  # pylint: disable=protected-access
          inputs, window_index=0, trace_dir=None
      )
      mock_sleep.assert_not_called()
      bm.executor._run_window(  # pylint: disable=protected-access
          inputs, window_index=1, trace_dir="gs://bucket/run/pre"
      )
      mock_sleep.assert_called_once_with(pathways.TRACE_STARTUP_DELAY_S)


if __name__ == "__main__":
  absltest.main()
