"""Unit tests for profiler.py."""

import gzip
import io
import json
import os
import subprocess
from unittest import mock

from absl.testing import absltest
from accelerator_microbenchmarks.core import pathways
from accelerator_microbenchmarks.core import profiler
from accelerator_microbenchmarks.core import xplane_proto

import os


def _build_worker_xspace(xplane_module, *, marker_dur_ps=2_500_000_000):
  """Builds a realistic worker XSpace proto with /device:TPU:0 and /host:CPU."""
  space = xplane_module.XSpace()
  tpu = space.planes.add(id=0, name="worker-0-1 /device:TPU:0")
  tpu.stat_metadata[1].id = 1
  tpu.stat_metadata[1].name = "tf_op"
  tpu.stat_metadata[2].id = 2
  tpu.stat_metadata[2].name = "device_offset_ps"
  tpu.stat_metadata[3].id = 3
  tpu.stat_metadata[3].name = "device_duration_ps"
  tpu.stat_metadata[4].id = 4
  tpu.stat_metadata[4].name = "hlo_category"
  tpu.stat_metadata[5].id = 5
  tpu.stat_metadata[5].name = "collective"

  tpu.event_metadata[1].id = 1
  tpu.event_metadata[1].name = "jit_all_reduce_fn(123)"
  tpu.event_metadata[2].id = 2
  tpu.event_metadata[2].name = "%all-reduce = bf16[1024] all-reduce(%param)"
  tpu.event_metadata[2].display_name = "all-reduce"
  tpu.event_metadata[2].stats.add(
      metadata_id=1, str_value=f"jit(all_reduce_fn)/{profiler.MARKER}/op"
  )
  tpu.event_metadata[2].stats.add(metadata_id=4, ref_value=5)
  tpu.event_metadata[3].id = 3
  tpu.event_metadata[3].name = "async-copy"
  tpu.event_metadata[3].stats.add(
      metadata_id=1, str_value=f"jit(all_reduce_fn)/{profiler.MARKER}/async"
  )

  modules_line = tpu.lines.add(id=1, name="XLA Modules", timestamp_ns=0)
  mod_ev = modules_line.events.add(
      metadata_id=1, offset_ps=1_000_000_000, duration_ps=5_000_000_000
  )
  mod_ev.stats.add(metadata_id=2, int64_value=900_000_000)
  mod_ev.stats.add(metadata_id=3, int64_value=5_000_000_000)

  ops_line = tpu.lines.add(id=2, name="XLA Ops", timestamp_ns=0)
  op_ev = ops_line.events.add(
      metadata_id=2, offset_ps=1_500_000_000, duration_ps=3_000_000_000
  )
  op_ev.stats.add(metadata_id=2, int64_value=1_200_000_000)
  op_ev.stats.add(metadata_id=3, int64_value=marker_dur_ps)

  # Async XLA Ops line must be ignored, matching ConvertXPlaneToTraceEvents.
  async_line = tpu.lines.add(id=3, name="Async XLA Ops", timestamp_ns=0)
  async_ev = async_line.events.add(
      metadata_id=3, offset_ps=1_100_000_000, duration_ps=4_500_000_000
  )
  async_ev.stats.add(metadata_id=2, int64_value=1_000_000_000)
  async_ev.stats.add(metadata_id=3, int64_value=4_500_000_000)

  host = space.planes.add(id=10, name="/host:CPU")
  host.event_metadata[1].id = 1
  host.event_metadata[1].name = "host_step"
  host_line = host.lines.add(id=1, name="Main", timestamp_ns=0)
  host_line.events.add(metadata_id=1, offset_ps=0, duration_ps=9_000_000_000)
  return space


def _parse_xprof_durations(
    xprof_dir, is_xprof_op_fn=None, local_device_id=0
) -> list[float]:
  """Loads the trace in `xprof_dir` and parses `local_device_id` durations."""
  trace = profiler.load_xprof_trace(xprof_dir, is_xprof_op_fn)
  if trace is None:
    return []
  return trace.device_step_durations_ms(local_device_id)


class ProfilerTest(absltest.TestCase):
  """Unit tests for profiler.py."""

  def test_get_target_pid_host_cpu(self):
    """Test _get_target_pid resolution for /host:CPU when local_device_id is None."""
    trace_data = {
        "traceEvents": [
            {"pid": 1, "name": "process_name", "args": {"name": "/device:TPU:0"}},
            {"pid": 42, "name": "process_name", "args": {"name": "/host:CPU"}},
        ]
    }
    pid = profiler._get_target_pid(  # pylint: disable=protected-access
        profiler._get_process_pids(trace_data["traceEvents"]),  # pylint: disable=protected-access
        local_device_id=None,
    )
    self.assertEqual(pid, 42)

  def test_get_target_pid_tpu_device(self):
    """Test _get_target_pid resolution for TPU device when local_device_id is provided."""
    trace_data = {
        "traceEvents": [
            {"pid": 10, "name": "process_name", "args": {"name": "/device:TPU:0"}},
            {"pid": 42, "name": "process_name", "args": {"name": "/host:CPU"}},
        ]
    }
    pid = profiler._get_target_pid(  # pylint: disable=protected-access
        profiler._get_process_pids(trace_data["traceEvents"]),  # pylint: disable=protected-access
        local_device_id=0,
    )
    self.assertEqual(pid, 10)

  def test_calculate_step_durations_ms_sorts_out_of_order_bounding_events(self):
    """Test that step spans are sorted chronologically before computing durations."""
    # Bounding events in non-chronological order: step 3, step 1, step 2
    all_events = [
        {"pid": 1, "name": "jit_step3", "ts": 30000, "dur": 5000},
        {"pid": 1, "name": "jit_step1", "ts": 1000, "dur": 5000},
        {"pid": 1, "name": "jit_step2", "ts": 15000, "dur": 5000},
    ]
    candidate_events = [
        {"pid": 1, "ts": 1500, "dur": 1000},  # Step 1: 1.0 ms
        {"pid": 1, "ts": 16000, "dur": 2000},  # Step 2: 2.0 ms
        {"pid": 1, "ts": 31000, "dur": 3000},  # Step 3: 3.0 ms
    ]
    durations = profiler._calculate_step_durations_ms(  # pylint: disable=protected-access
        target_events=candidate_events,
        step_spans=profiler._get_step_spans_by_pid(all_events)[1],  # pylint: disable=protected-access
        target_pid=1,
    )
    # Must be sorted chronologically: Step 1 (1.0 ms), Step 2 (2.0 ms), Step 3 (3.0 ms)
    self.assertEqual(durations, [1.0, 2.0, 3.0])

  def test_calculate_step_durations_ms_prefers_device_ps_fields(self):
    """Step bounds and ends come from `device_offset_ps`/`device_duration_ps`."""
    all_events = [
        # Corrupted timeline ts/dur (both at ts=1000, dur=0), distinct in ps.
        {
            "pid": 1,
            "name": "jit_step1",
            "ts": 1000,
            "dur": 0,
            "args": {
                "device_offset_ps": 1_000_000_000,
                "device_duration_ps": 1_500_000_000,
            },
        },
        {
            "pid": 1,
            "name": "jit_step2",
            "ts": 1000,
            "dur": 0,
            "args": {
                "device_offset_ps": 3_000_000_000,
                "device_duration_ps": 2_500_000_000,
            },
        },
        # No ps fields: fall back to ts/dur.
        {"pid": 1, "name": "jit_step3", "ts": 15000, "dur": 5000},
    ]
    candidate_events = [
        {
            "pid": 1,
            "ts": 1000,
            "dur": 0,
            "args": {
                "device_offset_ps": 1_100_000_000,
                "device_duration_ps": 1_000_000_000,
            },
        },
        {
            "pid": 1,
            "ts": 1000,
            "dur": 0,
            "args": {
                "device_offset_ps": 3_100_000_000,
                "device_duration_ps": 2_000_000_000,
            },
        },
        {"pid": 1, "ts": 16000, "dur": 3000, "args": {}},
    ]
    durations = profiler._calculate_step_durations_ms(  # pylint: disable=protected-access
        target_events=candidate_events,
        step_spans=profiler._get_step_spans_by_pid(all_events)[1],  # pylint: disable=protected-access
        target_pid=1,
    )
    self.assertEqual(durations, [1.0, 2.0, 3.0])

  def test_event_span_us_requires_both_device_ps_fields(self):
    """Start and duration always come from the same time base.

    If only one of `device_offset_ps` / `device_duration_ps` is present the
    event falls back to `ts`/`dur` entirely, never mixing a device start with
    a host duration (or vice versa). A `device_duration_ps` of 0 is a valid
    device value, not a missing one.
    """
    both = {
        "ts": 10,
        "dur": 20,
        "args": {"device_offset_ps": 5_000_000, "device_duration_ps": 0},
    }
    offset_only = {"ts": 10, "dur": 20, "args": {"device_offset_ps": 5e6}}
    duration_only = {"ts": 10, "dur": 20, "args": {"device_duration_ps": 7e6}}
    neither = {"ts": 10, "dur": 20}
    self.assertEqual(profiler._event_span_us(both), (5.0, 0.0))  # pylint: disable=protected-access
    self.assertEqual(profiler._event_span_us(offset_only), (10.0, 20.0))  # pylint: disable=protected-access
    self.assertEqual(profiler._event_span_us(duration_only), (10.0, 20.0))  # pylint: disable=protected-access
    self.assertEqual(profiler._event_span_us(neither), (10.0, 20.0))  # pylint: disable=protected-access

  def test_get_step_spans_by_pid_partial_device_ps_falls_back_to_ts_dur(self):
    """A `jit_` step with only one device_* field uses its `ts`/`dur` span."""
    events = [
        {
            "pid": 1,
            "name": "jit_step1",
            "ts": 1000,
            "dur": 500,
            "args": {"device_offset_ps": 9_000_000_000},
        },
    ]
    spans = profiler._get_step_spans_by_pid(events)  # pylint: disable=protected-access
    self.assertEqual(spans, {1: [(1000.0, 1500.0)]})

  def test_load_xprof_trace_excludes_sync_global_devices_steps(self):
    """Verifies `jit__identity_fn` barrier spans are excluded by default."""
    trace_dir = self._write_trace([
        {"pid": 1, "name": "process_name", "args": {"name": "/device:TPU:0"}},
        {"pid": 1, "name": "jit__identity_fn", "ts": 100, "dur": 50},
        {"pid": 1, "name": "all-reduce", "ph": "X", "ts": 110, "dur": 20},
        {"pid": 1, "name": "jit__identity_fn(12345)", "ts": 500, "dur": 40},
        {"pid": 1, "name": "all-reduce", "ph": "X", "ts": 510, "dur": 15},
        {"pid": 1, "name": "jit_all_reduce_sharded", "ts": 1000, "dur": 500},
        {"pid": 1, "name": "all-reduce", "ph": "X", "ts": 1100, "dur": 300},
    ])
    is_op = lambda e: e.get("name") == "all-reduce"
    trace = profiler.load_xprof_trace(trace_dir, is_op)
    self.assertIsNotNone(trace)
    self.assertEqual(trace.step_spans_by_pid, {1: [(1000.0, 1500.0)]})
    self.assertEqual(trace.device_step_durations_ms(0), [0.3])

  @mock.patch.object(os, "walk")
  def test_parse_xprof_durations_no_trace(self, mock_walk):
    """Test parse_xprof_durations when no trace file is found."""
    mock_walk.return_value = [("/tmp", [], [])]
    result = _parse_xprof_durations("/tmp")
    self.assertEqual(result, [])

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_no_marker_events(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test parse_xprof_durations when there are no marker events in the trace."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]
    def exists_side_effect(path):
      return path.endswith("trace.json.gz")
    mock_exists.side_effect = exists_side_effect

    # Mock empty trace events
    trace_data = {"traceEvents": []}
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)

    mock_open.return_value.__enter__.return_value = out

    result = _parse_xprof_durations("/tmp")
    self.assertEqual(result, [])

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_min_pid_fallback(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test parse_xprof_durations falling back to minimum PID when target pid is missing."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]
    def exists_side_effect(path):
      return path.endswith("trace.json.gz")
    mock_exists.side_effect = exists_side_effect

    # Mock trace events with marker
    marker = profiler.MARKER
    trace_data = {
        "traceEvents": [
            {
                "pid": 1,
                "dur": 1000,
                "args": {"tf_op": f"prefix_{marker}_suffix"},
            },
            {
                "pid": 1,
                "dur": 2000,
                "args": {"tf_op": f"prefix_{marker}_suffix"},
            },
            {
                "pid": 2,
                "dur": 5000,
                "args": {"tf_op": f"prefix_{marker}_suffix"},
            },  # different pid
        ]
    }
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)

    mock_open.return_value.__enter__.return_value = out

    result = _parse_xprof_durations("/tmp")
    self.assertEqual(result, [1.0, 2.0])

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_multi_pid_with_idle_device(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test parse_xprof_durations when trace events span multiple PIDs (active and idle devices)."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]

    def exists_side_effect(path):
      return path.endswith("trace.json.gz")

    mock_exists.side_effect = exists_side_effect

    marker = profiler.MARKER
    trace_data = {
        "traceEvents": [
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            {
                "pid": 1,
                "ts": 100,
                "dur": 1000,
                "args": {"tf_op": f"prefix_{marker}_suffix"},
            },  # active device step 1
            {
                "pid": 2,
                "ts": 100,
                "dur": 10,
                "args": {"tf_op": f"prefix_{marker}_suffix"},
            },  # idle device step 1
            {
                "pid": 1,
                "ts": 1200,
                "dur": 2000,
                "args": {"tf_op": f"prefix_{marker}_suffix"},
            },  # active device step 2
            {
                "pid": 2,
                "ts": 1200,
                "dur": 10,
                "args": {"tf_op": f"prefix_{marker}_suffix"},
            },  # idle device step 2
        ]
    }
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)

    mock_open.return_value.__enter__.return_value = out

    result = _parse_xprof_durations("/tmp", local_device_id=0)
    # Should take durations for active device PID 1: [1000 us -> 1.0 ms, 2000 us -> 2.0 ms]
    self.assertEqual(result, [1.0, 2.0])

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_multiple_target_events_in_jit_enclosure(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test step duration math when multiple target markers occur within a single jit_ enclosure."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]
    mock_exists.return_value = True

    marker = profiler.MARKER
    trace_data = {
        "traceEvents": [
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            # Bounding enclosure 1: ts=1000, dur=5000 (ends 6000)
            {
                "pid": 1,
                "name": "jit_step1",
                "ts": 1000,
                "dur": 5000,
            },
            # Marker A in step 1: starts at 1500, dur=1000 (ends 2500)
            {
                "pid": 1,
                "ts": 1500,
                "dur": 1000,
                "args": {"tf_op": f"prefix_{marker}_A"},
            },
            # Marker B in step 1: starts at 3000, dur=1500 (ends 4500)
            {
                "pid": 1,
                "ts": 3000,
                "dur": 1500,
                "args": {"tf_op": f"prefix_{marker}_B"},
            },
            # Bounding enclosure 2: ts=10000, dur=4000 (ends 14000)
            {
                "pid": 1,
                "name": "jit_step2",
                "ts": 10000,
                "dur": 4000,
            },
            # Single marker in step 2: starts 11000, dur=2000 (ends 13000)
            {
                "pid": 1,
                "ts": 11000,
                "dur": 2000,
                "args": {"tf_op": f"prefix_{marker}_C"},
            },
        ]
    }
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)
    mock_open.return_value.__enter__.return_value = out

    result = _parse_xprof_durations("/tmp", local_device_id=0)
    # Step 1 span: earliest start=1500, latest end=4500 -> (4500-1500)/1000 = 3.0 ms
    # Step 2 span: earliest start=11000, latest end=13000 -> (13000-11000)/1000 = 2.0 ms
    self.assertEqual(result, [3.0, 2.0])

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_out_of_order_bounding_enclosures(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test that parse_xprof_durations sorts bounding enclosures chronologically even if emitted out of order."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]
    mock_exists.return_value = True

    marker = profiler.MARKER
    trace_data = {
        "traceEvents": [
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            # Bounding enclosure 2 is listed first in traceEvents (ts=10000, dur=4000)
            {
                "pid": 1,
                "name": "jit_step2",
                "ts": 10000,
                "dur": 4000,
            },
            # Marker in step 2: starts 11000, dur=2000 (ends 13000 -> 2.0 ms)
            {
                "pid": 1,
                "ts": 11000,
                "dur": 2000,
                "args": {"tf_op": f"prefix_{marker}_step2"},
            },
            # Bounding enclosure 1 is listed second in traceEvents (ts=1000, dur=5000)
            {
                "pid": 1,
                "name": "jit_step1",
                "ts": 1000,
                "dur": 5000,
            },
            # Marker in step 1: starts 1500, dur=1000 (ends 2500 -> 1.0 ms)
            {
                "pid": 1,
                "ts": 1500,
                "dur": 1000,
                "args": {"tf_op": f"prefix_{marker}_step1"},
            },
        ]
    }
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)
    mock_open.return_value.__enter__.return_value = out

    result = _parse_xprof_durations("/tmp", local_device_id=0)
    # Output must be ordered chronologically by step time: [1.0 ms (step 1), 2.0 ms (step 2)]
    self.assertEqual(result, [1.0, 2.0])

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_host_cpu_dma_fallback_no_jit_enclosure(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test DMA fallback duration extraction on /host:CPU when local_device_id is None."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]
    mock_exists.return_value = True

    marker = profiler.MARKER
    trace_data = {
        "traceEvents": [
            # Host CPU process metadata
            {
                "pid": 42,
                "name": "process_name",
                "args": {"name": "/host:CPU"},
            },
            # TPU process with noise activity (should be ignored when local_device_id=None)
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            {
                "pid": 1,
                "ts": 100,
                "dur": 500,
                "args": {"tf_op": f"ignored_{marker}_0"},
            },
            # Standalone DMA marker events on /host:CPU (no jit_ enclosures on PID 42)
            {
                "pid": 42,
                "ts": 200,
                "dur": 1200,
                "args": {"tf_op": f"dma_{marker}_1"},
            },
            {
                "pid": 42,
                "ts": 400,
                "args": {
                    "tf_op": f"dma_{marker}_2",
                    "device_duration_ps": 2500000000,  # 2.5 ms in picoseconds
                },
            },
        ]
    }
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)
    mock_open.return_value.__enter__.return_value = out

    result = _parse_xprof_durations("/tmp", local_device_id=None)
    # 1200 us = 1.2 ms; 2500000000 ps = 2.5 ms
    self.assertEqual(result, [1.2, 2.5])

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_sparsecore_call_done_priority(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test that SparseCore completion markers ('call-done') are prioritized."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]
    mock_exists.return_value = True

    marker = profiler.MARKER
    trace_data = {
        "traceEvents": [
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            {"pid": 1, "name": "jit_step1", "ts": 100, "dur": 500},
            # Regular marker (should be ignored when call-done exists)
            {
                "pid": 1,
                "ts": 150,
                "dur": 400,
                "args": {"tf_op": f"regular_{marker}"},
            },
            # call-done marker (priority 1 in _extract_candidate_events)
            {
                "pid": 1,
                "name": f"kernel_{marker}_call-done",
                "ts": 200,
                "dur": 150,
            },
        ]
    }
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)
    mock_open.return_value.__enter__.return_value = out

    result = _parse_xprof_durations("/tmp", local_device_id=0)
    # Only call-done event duration (150 us = 0.15 ms) should be captured
    self.assertAlmostEqual(result[0], 0.15)
    self.assertLen(result, 1)

  @mock.patch.object(os, "walk")
  @mock.patch("builtins.open")
  @mock.patch.object(os.path, "exists")
  def test_parse_xprof_durations_custom_op_fallback(
      self, mock_exists, mock_open, mock_walk
  ):
    """Test fallback to custom XProf op matching when no markers are present."""
    mock_walk.return_value = [("/tmp", [], ["trace.json.gz"])]
    mock_exists.return_value = True

    trace_data = {
        "traceEvents": [
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            {"pid": 1, "name": "jit_step1", "ts": 100, "dur": 1000},
            # Event without standard MARKER string, matched by custom fallback fn
            {
                "pid": 1,
                "ts": 200,
                "dur": 750,
                "args": {"hlo_category": "convolution fusion"},
            },
        ]
    }
    json_str = json.dumps(trace_data)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="w") as f:
      f.write(json_str.encode("utf-8"))
    out.seek(0)
    mock_open.return_value.__enter__.return_value = out

    def match_fn(e):
      return e.get("args", {}).get("hlo_category", "") == "convolution fusion"

    result = _parse_xprof_durations(
        "/tmp", is_xprof_op_fn=match_fn, local_device_id=0
    )
    self.assertEqual(result, [0.75])

  def test_load_once_and_slice_real_trace_per_device(self):
    """Pins PID resolution on a real .json.gz: per-device split, first process_name wins, missing TPU falls back to /host:CPU."""

    def process(pid, name):
      return {"pid": pid, "name": "process_name", "args": {"name": name}}

    def marker(pid, dur_us):
      return {
          "pid": pid,
          "name": f"{profiler.MARKER}_op",
          "ts": 0,
          "dur": dur_us,
      }

    trace_dir = self.create_tempdir().full_path
    with gzip.open(os.path.join(trace_dir, "host.trace.json.gz"), "wt") as f:
      json.dump(
          {
              "traceEvents": [
                  process(1, "/device:TPU:0"),
                  process(2, "/device:TPU:1"),
                  process(3, "/host:CPU"),
                  process(9, "/device:TPU:0"),  # Duplicate: ignored.
                  marker(1, 1000),
                  marker(2, 2000),
                  marker(3, 3000),
                  marker(9, 9000),
              ]
          },
          f,
      )

    trace = profiler.load_xprof_trace(trace_dir)
    self.assertIsNotNone(trace)
    self.assertEqual(trace.device_step_durations_ms(0), [1.0])
    self.assertEqual(trace.device_step_durations_ms(1), [2.0])
    self.assertEqual(trace.device_step_durations_ms(None), [3.0])
    # No /device:TPU:5 process: falls back to the /host:CPU PID.
    self.assertEqual(trace.device_step_durations_ms(5), [3.0])

  def _write_trace(self, events) -> str:
    trace_dir = self.create_tempdir().full_path
    with gzip.open(os.path.join(trace_dir, "host.trace.json.gz"), "wt") as f:
      json.dump({"traceEvents": events}, f)
    return trace_dir

  def test_equal_start_step_spans_keep_trace_order(self):
    """Verifies `jit_` steps with equal start times keep their trace order."""
    trace = profiler.load_xprof_trace(
        self._write_trace([
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            # Same start: the longer step comes first in the trace.
            {"pid": 1, "name": "jit_long", "ts": 0, "dur": 1000},
            {"pid": 1, "name": "jit_short", "ts": 0, "dur": 100},
            {"pid": 1, "name": f"{profiler.MARKER}_op", "ts": 50, "dur": 10},
            {"pid": 1, "name": f"{profiler.MARKER}_op", "ts": 500, "dur": 20},
        ])
    )
    self.assertEqual(
        trace.step_spans_by_pid, {1: [(0.0, 1000.0), (0.0, 100.0)]}
    )
    # jit_long spans both markers (50 -> 520 us), jit_short only the first.
    self.assertEqual(trace.device_step_durations_ms(0), [0.47, 0.01])

  def test_jit_ops_on_xla_ops_line_are_not_step_spans(self):
    """Only `XLA Modules` `jit_*` events are steps when that line exists.

    Mirrors an MLA decode trace: a Pallas kernel nested in a `jax.jit` emits
    `jit_*`-named scalar-prefetch ops on the `XLA Ops` line, and a timed
    kernel starts inside one of them. Pid 2 has no `XLA Modules` line, so it
    keeps using every `jit_*` event.
    """

    def thread(pid, tid, name):
      return {
          "ph": "M",
          "pid": pid,
          "tid": tid,
          "name": "thread_name",
          "args": {"name": name},
      }

    def event(pid, tid, name, ts, dur):
      return {
          "ph": "X",
          "pid": pid,
          "tid": tid,
          "name": name,
          "ts": ts,
          "dur": dur,
      }

    trace = profiler.load_xprof_trace(
        self._write_trace([
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            {
                "pid": 2,
                "name": "process_name",
                "args": {"name": "/device:TPU:1"},
            },
            thread(1, 10, "XLA Modules"),
            thread(1, 11, "XLA Ops"),
            # One step on pid 1, with two kernels (2 us and 1 us).
            event(1, 10, "jit__local(123)", 100, 50),
            event(1, 11, "jit_kernel_.1.ids_ref", 110, 1),
            event(1, 11, "KERNEL-a.1", 111, 2),
            event(1, 11, "jit_kernel_.2.ids_ref", 120, 1),
            event(1, 11, "KERNEL-b.1", 120, 1),
            # Pid 2 without thread metadata: both jit_* events are steps.
            event(2, 20, "jit_step", 100, 50),
            event(2, 20, "jit_inner", 110, 1),
            event(2, 20, "KERNEL-c.1", 110, 1),
        ]),
        lambda e: e.get("name", "").startswith("KERNEL-"),
    )
    self.assertEqual(
        trace.step_spans_by_pid,
        {1: [(100.0, 150.0)], 2: [(100.0, 150.0), (110.0, 111.0)]},
    )
    # One duration per step: earliest kernel start to latest kernel end.
    self.assertEqual(trace.device_step_durations_ms(0), [0.01])
    self.assertEqual(trace.device_step_durations_ms(1), [0.001, 0.001])

  def test_candidate_selection_is_global_across_pids(self):
    """Verifies call-done markers on one pid suppress plain markers on others."""
    trace = profiler.load_xprof_trace(
        self._write_trace([
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            {
                "pid": 2,
                "name": "process_name",
                "args": {"name": "/device:TPU:1"},
            },
            {
                "pid": 1,
                "name": f"{profiler.MARKER}_op-call-done",
                "ts": 0,
                "dur": 150,
            },
            {"pid": 2, "name": f"{profiler.MARKER}_op", "ts": 0, "dur": 900},
        ])
    )
    self.assertEqual(list(trace.timing_events_by_pid), [1])
    self.assertEqual(trace.fallback_pid, 1)
    self.assertEqual(trace.device_step_durations_ms(0), [0.15])
    self.assertEqual(trace.device_step_durations_ms(1), [])

  def test_select_worker_xplane_uris_filters_to_workers_only(self):
    """Verifies only Pathways worker `server-*.<n>.<m>.xplane.pb` URIs match."""
    prefix = "gs://b/x/plugins/profile/2026_12_14_00_00_00/"
    worker_uris = [
        prefix + "server-j-pathways-worker-0-1.0.0.xplane.pb",
        prefix + "server-gke-tpu-030c92e6-bk7p.0.0.xplane.pb",
    ]
    non_worker_uris = [
        prefix + "server-j-pathways-head-0-0.xplane.pb",
        prefix + "client.j-pathways-head-0-0.xplane.pb",
        prefix + "j-pathways-head-0-0.xplane.pb",
        prefix + "server-gke-tpu-030c92e6-bk7p.0.0.SSTABLE",
    ]
    self.assertEqual(
        pathways.select_worker_xplane_uris(worker_uris + non_worker_uris),
        sorted(worker_uris),
    )

  def test_select_worker_xplane_uris_sorts_by_numeric_suffix_before_pod_hash(
      self,
  ):
    """Verifies `(n, m)` numeric order beats alphabetical GKE pod hashes."""
    prefix = "gs://b/x/plugins/profile/t1/"
    worker_10_0 = prefix + "server-gke-tpu-000b.10.0.xplane.pb"
    worker_1_0 = prefix + "server-gke-tpu-000a.1.0.xplane.pb"
    worker_0_1 = prefix + "server-gke-tpu-zzzz.0.1.xplane.pb"
    worker_0_0 = prefix + "server-gke-tpu-ffff.0.0.xplane.pb"
    self.assertEqual(
        pathways.select_worker_xplane_uris(
            [worker_10_0, worker_1_0, worker_0_1, worker_0_0]
        ),
        [worker_0_0, worker_0_1, worker_1_0, worker_10_0],
    )

  def test_load_all_pathways_xprof_traces_polls_all_workers_in_suffix_order(
      self,
  ):
    """Verifies multi-worker polling waits for inferred worker count and orders by `(n, m)`."""
    local_dir = self.create_tempdir().full_path
    profile_dir = os.path.join(local_dir, "plugins", "profile", "t1")
    os.makedirs(profile_dir)
    worker_1_path = os.path.join(
        profile_dir, "server-gke-tpu-000a.1.0.xplane.pb"
    )
    worker_0_path = os.path.join(
        profile_dir, "server-gke-tpu-ffff.0.0.xplane.pb"
    )
    w0_bytes = _build_worker_xspace(
        xplane_proto.xplane_pb2, marker_dur_ps=1_500_000_000
    ).SerializeToString()
    w1_bytes = _build_worker_xspace(
        xplane_proto.xplane_pb2, marker_dur_ps=2_750_000_000
    ).SerializeToString()
    # Worker 1 arrives first; worker 0 arrives on the second poll.
    with open(worker_1_path, "wb") as f:
      f.write(w1_bytes)
    clock = [0.0]

    def fake_sleep(seconds):
      clock[0] += seconds
      with open(worker_0_path, "wb") as f:
        f.write(w0_bytes)

    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(
            profiler.time, "monotonic", side_effect=lambda: clock[0]
        ),
        mock.patch.object(profiler.time, "sleep", side_effect=fake_sleep),
    ):
      traces = profiler.load_all_pathways_xprof_traces(
          local_dir, expected_devices=2
      )

    self.assertLen(traces, 2)
    self.assertEqual(traces[0].device_step_durations_ms(0), [1.5])
    self.assertEqual(traces[1].device_step_durations_ms(0), [2.75])
    self.assertGreater(clock[0], 0.0)

  def test_normalize_process_name_strips_host_prefix_only(self):
    """Verifies host-prefixed device names normalize while other names stay."""
    self.assertEqual(
        pathways.normalize_process_name("worker-0-2 /device:TPU:0"),
        "/device:TPU:0",
    )
    self.assertEqual(
        pathways.normalize_process_name("/device:TPU:0"), "/device:TPU:0"
    )
    self.assertEqual(
        pathways.normalize_process_name("#Chip0 Host Interface"),
        "#Chip0 Host Interface",
    )

  def test_xspace_to_trace_dict_extracts_device_time_in_g3_and_oss_pb2(self):
    """Verifies XSpace conversion extracts device time for Google3 and OSS."""
    oss_xplane_pb2 = xplane_proto._build_xplane_pb2()  # pylint: disable=protected-access
    for label, mod in (
        ("google3", xplane_proto.xplane_pb2),
        ("oss", oss_xplane_pb2),
    ):
      with self.subTest(label):
        raw = _build_worker_xspace(
            mod, marker_dur_ps=2_500_000_000
        ).SerializeToString()
        parsed = mod.XSpace()
        parsed.ParseFromString(raw)
        trace_dict = pathways.xspace_to_trace_dict(parsed)
        events = trace_dict["traceEvents"]
        # Verify ref_value resolved to string stat and Async XLA Ops skipped.
        op_events = [e for e in events if e.get("name") == "all-reduce"]
        self.assertLen(op_events, 1)
        self.assertEqual(op_events[0]["args"]["hlo_category"], "collective")
        self.assertEqual(
            [e for e in events if e.get("name") == "async-copy"], []
        )
        # Verify profiler extracts on-device duration (2.5 ms, not 3.0 ms).
        with mock.patch.object(
            profiler, "_load_xprof_trace", return_value=trace_dict
        ):
          self.assertEqual(_parse_xprof_durations("/unused"), [2.5])

  def test_pathways_gcs_polls_worker_xplane_and_ignores_client_traces(self):
    """Verifies Pathways polling waits for worker `.xplane.pb` and skips head."""
    worker_uri = (
        "gs://my-bucket/xprof/run1/plugins/profile/t1/"
        "server-j-pathways-worker-0-1.0.0.xplane.pb"
    )
    client_uri = (
        "gs://my-bucket/xprof/run1/plugins/profile/t1/"
        "client.j-pathways-head-0-0.xplane.pb"
    )
    head_uri = (
        "gs://my-bucket/xprof/run1/plugins/profile/t1/"
        "server-j-pathways-head-0-0.xplane.pb"
    )
    xplane_bytes = _build_worker_xspace(
        xplane_proto.xplane_pb2, marker_dur_ps=1_750_000_000
    ).SerializeToString()
    listings = [
        [client_uri, head_uri],
        [client_uri, head_uri, worker_uri],
    ]
    clock = [0.0]

    def fake_sleep(seconds):
      clock[0] += seconds

    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(
            profiler, "list_gcs_files", side_effect=listings, autospec=True
        ) as mock_list,
        mock.patch.object(
            profiler,
            "read_gcs_bytes",
            return_value=xplane_bytes,
            autospec=True,
        ) as mock_read,
        mock.patch.object(
            profiler.time, "monotonic", side_effect=lambda: clock[0]
        ),
        mock.patch.object(profiler.time, "sleep", side_effect=fake_sleep),
    ):
      result = _parse_xprof_durations("gs://my-bucket/xprof/run1")

    self.assertEqual(result, [1.75])
    self.assertEqual(mock_list.call_count, 2)
    mock_read.assert_called_once_with(worker_uri)

  def test_pathways_gcs_timeout_returns_none_without_falling_back_to_json_gz(
      self,
  ):
    """Verifies Pathways returns None on timeout instead of reading json.gz."""
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(pathways, "WORKER_XPLANE_WAIT_S", 0.0),
        mock.patch.object(
            profiler,
            "list_gcs_files",
            return_value=[
                "gs://my-bucket/xprof/plugins/profile/t1/"
                "client.head-0.xplane.pb"
            ],
            autospec=True,
        ) as mock_list,
    ):
      self.assertIsNone(profiler.load_xprof_trace("gs://my-bucket/xprof"))
    mock_list.assert_called_once_with("gs://my-bucket/xprof", ".xplane.pb")

  def test_pathways_local_posix_polls_worker_xplane_and_skips_json_gz(self):
    """Verifies Pathways polls local POSIX dirs for worker `.xplane.pb`."""
    local_dir = self.create_tempdir().full_path
    profile_dir = os.path.join(local_dir, "plugins", "profile", "t1")
    os.makedirs(profile_dir)
    # Write client `.trace.json.gz` and head `.xplane.pb` that must be ignored.
    with gzip.open(
        os.path.join(profile_dir, "client.head-0.trace.json.gz"), "wt"
    ) as f:
      json.dump({"traceEvents": []}, f)
    with open(os.path.join(profile_dir, "client.head-0.xplane.pb"), "wb") as f:
      f.write(b"client")
    with open(os.path.join(profile_dir, "server-head-0.xplane.pb"), "wb") as f:
      f.write(b"head")

    worker_path = os.path.join(
        profile_dir, "server-j-pathways-worker-0-1.0.0.xplane.pb"
    )
    xplane_bytes = _build_worker_xspace(
        xplane_proto.xplane_pb2, marker_dur_ps=1_750_000_000
    ).SerializeToString()
    clock = [0.0]

    def fake_sleep(seconds):
      clock[0] += seconds
      with open(worker_path, "wb") as f:
        f.write(xplane_bytes)

    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(
            profiler.time, "monotonic", side_effect=lambda: clock[0]
        ),
        mock.patch.object(profiler.time, "sleep", side_effect=fake_sleep),
    ):
      result = _parse_xprof_durations(local_dir)

    self.assertEqual(result, [1.75])
    self.assertGreater(clock[0], 0.0)

  def test_pathways_local_posix_timeout_returns_none_without_json_gz_fallback(
      self,
  ):
    """Verifies Pathways local POSIX timeout never falls back to client json.gz."""
    local_dir = self.create_tempdir().full_path
    with gzip.open(
        os.path.join(local_dir, "client.head-0.trace.json.gz"), "wt"
    ) as f:
      json.dump(
          {
              "traceEvents": [{
                  "pid": 1,
                  "name": "process_name",
                  "args": {"name": "/host:CPU"},
              }]
          },
          f,
      )
    with open(os.path.join(local_dir, "client.head-0.xplane.pb"), "wb") as f:
      f.write(b"")

    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy"}),
        mock.patch.object(pathways, "WORKER_XPLANE_WAIT_S", 0.0),
    ):
      self.assertIsNone(profiler.load_xprof_trace(local_dir))

  def test_load_xprof_trace_from_gcs_non_pathways_json_gz_fallback(self):
    """Verifies non-Pathways gs:// dirs still parse .json.gz via gcloud."""
    marker = profiler.MARKER
    payload = gzip.compress(
        json.dumps({
            "traceEvents": [
                {
                    "pid": 1,
                    "name": "process_name",
                    "args": {"name": "worker-0 /device:TPU:0"},
                },
                {"pid": 1, "name": "jit_step1", "ts": 1000, "dur": 5000},
                {
                    "pid": 1,
                    "ts": 1500,
                    "dur": 2500,
                    "args": {"tf_op": f"pw_{marker}_op"},
                },
            ]
        }).encode("utf-8")
    )

    def fake_run(cmd, **kwargs):
      del kwargs
      if cmd[:3] == ["gcloud", "storage", "ls"]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=(
                "gs://my-bucket/xprof/run1/plugins/profile/t1/"
                "host0.trace.json.gz\n"
            ),
            stderr="",
        )
      if cmd[:3] == ["gcloud", "storage", "cat"]:
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=b"")
      raise AssertionError(f"Unexpected command: {cmd}")

    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": ""}),
        mock.patch.dict("sys.modules", {"google.cloud": None}),
        mock.patch.object(
            profiler.subprocess, "run", side_effect=fake_run, autospec=True
        ),
    ):
      result = _parse_xprof_durations("gs://my-bucket/xprof/run1")
    self.assertEqual(result, [2.5])

  def test_step_durations_prefer_device_clock_events_over_derived_lines(self):
    """Verifies device-clock events take precedence over derived trace lines."""
    marker = profiler.MARKER
    trace = profiler.load_xprof_trace(
        self._write_trace([
            {
                "pid": 1,
                "name": "process_name",
                "args": {"name": "/device:TPU:0"},
            },
            {
                "pid": 1,
                "tid": 1,
                "name": "thread_name",
                "args": {"name": "XLA Modules"},
            },
            {
                "pid": 1,
                "tid": 1,
                "name": "jit_step",
                "ts": 1000.0,
                "dur": 5000.0,
                "args": {
                    "device_offset_ps": 1_000_000_000,
                    "device_duration_ps": 5_000_000_000,
                },
            },
            {
                "pid": 1,
                "tid": 2,
                "name": "all-reduce",
                "ts": 1200.0,
                "dur": 2000.0,
                "args": {
                    "tf_op": f"{marker}_op",
                    "device_offset_ps": 1_200_000_000,
                    "device_duration_ps": 2_000_000_000,
                },
            },
            # Derived scope event without device timestamps, offset by 500 us.
            {
                "pid": 1,
                "tid": 3,
                "name": f"{marker}_scope",
                "ts": 1700.0,
                "dur": 2000.0,
                "args": {},
            },
        ])
    )
    self.assertIsNotNone(trace)
    self.assertEqual(trace.device_step_durations_ms(0), [2.0])

  def test_load_xprof_trace_from_gcs_missing_returns_none(self):
    """Verifies empty gs:// XProf directories return None cleanly."""
    with (
        mock.patch.dict(os.environ, {"JAX_PLATFORMS": ""}),
        mock.patch.object(
            profiler, "list_gcs_files", return_value=[], autospec=True
        ),
    ):
      self.assertIsNone(profiler.load_xprof_trace("gs://my-bucket/empty"))

  def test_load_xprof_trace_from_gcs_corrupt_json_gz_returns_none(self):
    """Verifies truncated or corrupt GCS .json.gz files return None cleanly."""
    valid_gz = gzip.compress(b'{"traceEvents": []}')
    truncated_gz = valid_gz[:-4]
    corrupt_deflate = valid_gz[:10] + b"\xff\xff\xff\xff" + valid_gz[-8:]

    for label, payload in (
        ("truncated", truncated_gz),
        ("corrupt_deflate", corrupt_deflate),
    ):
      with self.subTest(label):
        with (
            mock.patch.dict(os.environ, {"JAX_PLATFORMS": ""}),
            mock.patch.object(
                profiler,
                "list_gcs_files",
                side_effect=lambda _, suffix: (
                    ["gs://my-bucket/run/host0.trace.json.gz"]
                    if suffix == ".json.gz"
                    else []
                ),
                autospec=True,
            ),
            mock.patch.object(
                profiler,
                "read_gcs_bytes",
                return_value=payload,
                autospec=True,
            ),
        ):
          self.assertIsNone(profiler.load_xprof_trace("gs://my-bucket/run"))

  def test_gcs_helpers_reject_non_gcs_and_pass_double_dash_to_gcloud(self):
    """Verifies _parse_gcs_uri rejects non-gs:// URIs and gcloud passes --."""
    with self.assertRaisesRegex(ValueError, "must start with 'gs://'"):
      profiler.list_gcs_files("--flag=value", ".xplane.pb")
    with self.assertRaisesRegex(ValueError, "must start with 'gs://'"):
      profiler.read_gcs_bytes("/local/path/file.xplane.pb")

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
      del kwargs
      seen_cmds.append(list(cmd))
      if cmd[:3] == ["gcloud", "storage", "ls"]:
        return subprocess.CompletedProcess(
            cmd, 0, stdout="gs://my-bucket/dir/a.xplane.pb\n", stderr=""
        )
      return subprocess.CompletedProcess(cmd, 0, stdout=b"bytes", stderr=b"")

    with (
        mock.patch.dict("sys.modules", {"google.cloud": None}),
        mock.patch.object(
            profiler.subprocess, "run", side_effect=fake_run, autospec=True
        ),
    ):
      self.assertEqual(
          profiler.list_gcs_files("gs://my-bucket/dir", ".xplane.pb"),
          ["gs://my-bucket/dir/a.xplane.pb"],
      )
      self.assertEqual(
          profiler.read_gcs_bytes("gs://my-bucket/dir/a.xplane.pb"), b"bytes"
      )
    self.assertEqual(
        seen_cmds[0],
        ["gcloud", "storage", "ls", "-r", "--", "gs://my-bucket/dir/**"],
    )
    self.assertEqual(
        seen_cmds[1],
        ["gcloud", "storage", "cat", "--", "gs://my-bucket/dir/a.xplane.pb"],
    )


if __name__ == "__main__":
  absltest.main()
