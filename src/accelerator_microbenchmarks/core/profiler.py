"""Profiling operations for JAX benchmarks."""

import dataclasses
import gzip
import importlib
import json
import math
import os
import re
import subprocess
import time
from typing import Any, Callable, Optional, TypedDict
import zlib

from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import pathways
from accelerator_microbenchmarks.core import xplane_proto
from google.protobuf import message as protobuf_message

import os

xplane_pb2 = xplane_proto.xplane_pb2
MARKER = constants.MARKER

# `thread_name` of the TPU trace line holding one event per module execution.
_XLA_MODULES_THREAD_NAME = "XLA Modules"

# `multihost_utils.sync_global_devices` jits JAX's private `_identity_fn`
# (jax/experimental/multihost_utils.py); We don't want to benchmark it.
# Therefore adding _SYNC_GLOBAL_DEVICES_STEP_PREFIX to filter out these events.
_SYNC_GLOBAL_DEVICES_STEP_PREFIX = "jit__identity_fn"


class TraceEvent(TypedDict, total=False):
  """One event of an XProf `.trace.json.gz` file (Chrome trace event format).

  Attributes:
    pid: Trace viewer row (process) the event belongs to, e.g. the row of
      `/device:TPU:0` or `/host:CPU`.
    tid: Trace line (thread) within the pid, e.g. `XLA Modules` or `XLA Ops`.
    name: Event name, e.g. an HLO op, a `jit_*` step, or `process_name` /
      `thread_name` metadata.
    ts: Start timestamp in microseconds.
    dur: Duration in microseconds.
    args: Extra event arguments, e.g. `name` for `process_name` metadata,
      `tf_op`, or `device_duration_ps`.
  """

  pid: int
  tid: int
  name: str
  ts: float
  dur: float
  args: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class XprofTrace:
  """An XProf trace indexed by device once, for per-device step durations.

  Each "pid" is one row of the trace viewer, i.e. one device such as
  `/device:TPU:0` or `/host:CPU`. `load_xprof_trace` builds this once per
  trace (stage 1); `XprofTrace.device_step_durations_ms` then only looks up
  one pid's entries (stage 2) instead of rescanning every trace event per
  device.

  Attributes:
    timing_events_by_pid: Timing events chosen by `_extract_candidate_events`
      across the whole trace, grouped by pid in their original trace order.
      Events without a pid are grouped under None.
    step_spans_by_pid: `(start, end)` timestamps (us) of each `jit_*` step event
      that has both `ts` and `dur` (only on the `XLA Modules` line for pids
      that have one), grouped by pid and stably sorted by start time, so steps
      with equal start times keep their trace order.
    process_pids: Pid of each `process_name` metadata event keyed by process
      name (e.g. `/device:TPU:0`, `/host:CPU`); the first occurrence wins.
    fallback_pid: Smallest pid among the timing events that have a pid, used
      when the requested device has no `process_name` metadata; None if no
      timing event has a pid.
  """

  timing_events_by_pid: dict[int | None, list[TraceEvent]]
  step_spans_by_pid: dict[int, list[tuple[float, float]]]
  process_pids: dict[str, int | None]
  fallback_pid: int | None

  def device_step_durations_ms(
      self, local_device_id: int | None = 0
  ) -> list[float]:
    """Stage 2 (per device): computes step durations (ms) for one device.

    1. Look up the device's pid from `process_name` metadata, falling back to
       the smallest pid among the timing events.
    2. Compute step durations from that pid's timing events, using its `jit_*`
       step spans (PRIMARY) or each standalone timing event (FALLBACK).

    Args:
      local_device_id: Local hardware ID of the target TPU device
        (`/device:TPU:{id}`), or None to measure `/host:CPU`.

    Returns:
      Per-step durations in milliseconds.

    Raises:
      ValueError: If the device has no metadata pid and no timing event has a
        pid to fall back to.
    """
    # 1. Resolve target PID (metadata -> min timing event PID)
    target_pid = _get_target_pid(self.process_pids, local_device_id)
    if target_pid is None:
      if self.fallback_pid is None:
        raise ValueError(
            "Target PID not found in metadata and no timing event has a PID."
        )
      target_pid = self.fallback_pid
      print(
          "Target PID not found in metadata; falling back to min PID:"
          f" {target_pid}"
      )

    # 2. Group events by step and compute durations (enclosure -> standalone)
    return _calculate_step_durations_ms(
        self.timing_events_by_pid.get(target_pid, []),
        self.step_spans_by_pid.get(target_pid, []),
        target_pid,
    )


def _get_process_pids(events: list[TraceEvent]) -> dict[str, int | None]:
  """Maps each `process_name` metadata name to its PID (first occurrence)."""
  process_pids: dict[str, int | None] = {}
  for event in events:
    if event.get("name") == "process_name":
      raw_name = event.get("args", {}).get("name", "")
      process_pids.setdefault(
          pathways.normalize_process_name(raw_name), event.get("pid")
      )
  return process_pids


def _get_target_pid(
    process_pids: dict[str, int | None], local_device_id: int | None = 0
) -> int | None:
  """Resolves the measured process PID from XProf metadata in order:

  1. TPU device process (/device:TPU:{local_device_id}) if local_device_id is
  set.
  2. Host CPU process (/host:CPU).
  """
  target_names = []
  if local_device_id is not None:
    target_names.append(f"/device:TPU:{local_device_id}")
  target_names.append("/host:CPU")

  for name in target_names:
    if name in process_pids:
      return process_pids[name]
  return None


# Timeout (seconds) for fallback `gcloud storage` subprocess invocations.
_GCS_CMD_TIMEOUT_S = 120


def is_gcs_path(path: str) -> bool:
  """Returns whether `path` is a Google Cloud Storage (`gs://`) URI."""
  return path.startswith("gs://")


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
  """Splits `gs://bucket/path` into `(bucket, object_prefix)`."""
  if not is_gcs_path(uri):
    raise ValueError(f"Invalid GCS URI (must start with 'gs://'): {uri!r}")
  without_scheme = uri[len("gs://") :]
  bucket, _, prefix = without_scheme.partition("/")
  if not bucket:
    raise ValueError(f"Invalid GCS URI (missing bucket): {uri!r}")
  return bucket, prefix


def list_gcs_files(gcs_dir: str, suffix: str) -> list[str]:
  """Lists objects under `gcs_dir` whose URI ends with `suffix`.

  Tries `google.cloud.storage` first when available and falls back to
  `gcloud storage ls -r` so open-source and Pathways environments work without
  adding mandatory client dependencies.

  Args:
    gcs_dir: Base `gs://bucket/prefix` URI.
    suffix: Required filename suffix (for example, `.json.gz` or `.xplane.pb`).

  Returns:
    Sorted list of matching `gs://` object URIs.
  """
  bucket_name, prefix = _parse_gcs_uri(gcs_dir)
  normalized_prefix = prefix.rstrip("/")
  if normalized_prefix:
    normalized_prefix += "/"

  try:
    storage: Any = importlib.import_module("google.cloud.storage")

    client = storage.Client()
    blobs = client.list_blobs(bucket_name, prefix=normalized_prefix)
    return sorted(
        f"gs://{bucket_name}/{blob.name}"
        for blob in blobs
        if blob.name.endswith(suffix)
    )
  except ImportError:
    pass
  except Exception as e:  # pylint: disable=broad-exception-caught
    print(
        f"google.cloud.storage listing failed for {gcs_dir}: {e}; "
        "falling back to gcloud storage."
    )

  pattern = f"{gcs_dir.rstrip('/')}/**"
  try:
    result = subprocess.run(
        ["gcloud", "storage", "ls", "-r", "--", pattern],
        capture_output=True,
        text=True,
        check=True,
        timeout=_GCS_CMD_TIMEOUT_S,
    )
  except (FileNotFoundError, subprocess.SubprocessError) as e:
    print(f"Failed to list GCS trace files under {gcs_dir}: {e}")
    return []

  return sorted(
      line.strip()
      for line in result.stdout.splitlines()
      if line.strip().startswith("gs://") and line.strip().endswith(suffix)
  )


def read_gcs_bytes(gcs_uri: str) -> bytes:
  """Reads raw bytes from a `gs://` object URI.

  Tries `google.cloud.storage` first when available and falls back to
  `gcloud storage cat`.

  Args:
    gcs_uri: Full `gs://bucket/object` URI.

  Returns:
    Raw object contents as bytes.
  """
  bucket_name, blob_name = _parse_gcs_uri(gcs_uri)
  if not blob_name:
    raise ValueError(f"GCS URI does not reference an object: {gcs_uri!r}")

  try:
    storage: Any = importlib.import_module("google.cloud.storage")

    client = storage.Client()
    return client.bucket(bucket_name).blob(blob_name).download_as_bytes()
  except ImportError:
    pass
  except Exception as e:  # pylint: disable=broad-exception-caught
    print(
        f"google.cloud.storage read failed for {gcs_uri}: {e}; "
        "falling back to gcloud storage."
    )

  result = subprocess.run(
      ["gcloud", "storage", "cat", "--", gcs_uri],
      capture_output=True,
      check=True,
      timeout=_GCS_CMD_TIMEOUT_S,
  )
  return result.stdout


def _list_local_files(local_dir: str, suffix: str) -> list[str]:
  """Lists files under local/gfile `local_dir` whose path ends with `suffix`."""
  if not os.path.exists(local_dir):
    return []
  paths: list[str] = []
  for root, _, files in os.walk(local_dir):
    for file in files:
      if file.endswith(suffix):
        paths.append(os.path.join(root, file))
  return sorted(paths)


def _read_xplane_bytes(xplane_path: str) -> bytes:
  """Reads raw `.xplane.pb` bytes from a `gs://` URI or local/gfile path."""
  if is_gcs_path(xplane_path):
    return read_gcs_bytes(xplane_path)
  with open(xplane_path, "rb") as f:
    return f.read()


def find_worker_xplane_paths(
    xprof_dir: str,
    wait_s: float = 0.0,
    poll_interval_s: float = pathways.WORKER_XPLANE_POLL_INTERVAL_S,
    min_count: int = 1,
) -> list[str]:
  """Lists Pathways worker `.xplane.pb` paths under `xprof_dir`, polling if requested.

  Supports both Cloud Storage (`gs://`) prefixes and local/POSIX directories.

  Args:
    xprof_dir: Cloud Storage (`gs://`) prefix or local/POSIX XProf directory.
    wait_s: Maximum seconds to poll until `min_count` worker profiles appear.
    poll_interval_s: Sleep interval between polling attempts in seconds.
    min_count: Minimum number of worker profiles to wait for before returning.

  Returns:
    Pathways worker `.xplane.pb` paths or URIs ordered by `(n, m)` suffix.
  """
  target_count = max(1, min_count)
  deadline = time.monotonic() + max(0.0, wait_s)
  while True:
    all_xplane = (
        list_gcs_files(xprof_dir, ".xplane.pb")
        if is_gcs_path(xprof_dir)
        else _list_local_files(xprof_dir, ".xplane.pb")
    )
    paths = pathways.select_worker_xplane_uris(all_xplane)
    if len(paths) >= target_count or time.monotonic() >= deadline:
      return paths
    sleep_s = min(poll_interval_s, max(0.0, deadline - time.monotonic()))
    if sleep_s > 0:
      time.sleep(sleep_s)


def _load_xplane_trace(xplane_path: str) -> dict[str, Any] | None:
  """Reads a `.xplane.pb` profile from GCS or local disk and converts it."""
  print(f"Found worker xplane file: {xplane_path}")
  try:
    raw_bytes = _read_xplane_bytes(xplane_path)
    space = xplane_pb2.XSpace()
    space.ParseFromString(raw_bytes)
    return pathways.xspace_to_trace_dict(space)
  except (
      OSError,
      subprocess.SubprocessError,
      ValueError,
      protobuf_message.DecodeError,
  ) as e:
    print(f"Failed to read xplane file {xplane_path}: {e}")
    return None


def _load_xprof_trace(xprof_dir: str) -> dict[str, Any] | None:
  """Locates, reads, and parses the XProf trace file from GCS or local disk."""
  if pathways.is_active():
    # Pathways workers write `server-<host>.<n>.<m>.xplane.pb` to GCS or a
    # shared POSIX directory asynchronously, while the client may also write a
    # CPU-only `<head>.trace.json.gz` to the same directory. Only read worker
    # `.xplane.pb` profiles so we never time the client's `/host:CPU`.
    worker_paths = find_worker_xplane_paths(
        xprof_dir, wait_s=pathways.WORKER_XPLANE_WAIT_S
    )
    if not worker_paths:
      print(f"No Pathways worker .xplane.pb trace found in {xprof_dir}")
      return None
    return _load_xplane_trace(worker_paths[0])

  if is_gcs_path(xprof_dir):
    worker_uris = find_worker_xplane_paths(xprof_dir, wait_s=0.0)
    if worker_uris:
      return _load_xplane_trace(worker_uris[0])

    trace_uris = list_gcs_files(xprof_dir, ".json.gz")
    if not trace_uris:
      print(f"No .json.gz trace file found in {xprof_dir}")
      return None
    trace_uri = trace_uris[0]
    print(f"Found trace file: {trace_uri}")
    try:
      raw_bytes = read_gcs_bytes(trace_uri)
      return json.loads(gzip.decompress(raw_bytes))
    except (
        OSError,
        EOFError,
        zlib.error,
        subprocess.SubprocessError,
        ValueError,
    ) as e:
      print(f"Failed to read GCS trace file {trace_uri}: {e}")
      return None

  trace_path = None
  for root, _, files in os.walk(xprof_dir):
    for file in files:
      if file.endswith(".json.gz"):
        trace_path = os.path.join(root, file)
        print(f"Found trace file: {trace_path}")
        break
    if trace_path:
      break

  if not trace_path or not os.path.exists(trace_path):
    print(f"No .json.gz trace file found in {xprof_dir}")
    return None

  with open(trace_path, "rb") as f_gz:
    with gzip.GzipFile(fileobj=f_gz) as f:
      return json.loads(f.read())


def _extract_candidate_events(
    events: list[TraceEvent],
    is_xprof_op_fn: Optional[Callable[[TraceEvent], bool]] = None,
) -> list[TraceEvent]:
  """Extracts candidate timing events across all trace processes in order:

  1. MARKER events filtered to SparseCore completion markers ('call-done').
  2. MARKER events filtered to exclude async initiation markers ('-start').
  3. Custom fallback XProf ops (if no MARKER events are found).

  The choice is made across all pids together, so 'call-done' markers on one
  pid suppress plain markers on every other pid.

  Args:
    events: All trace events.
    is_xprof_op_fn: Custom XProf op matcher used when no MARKER events exist.

  Returns:
    The selected timing events, in trace order.
  """
  # 1. Search all trace events for MARKER.
  all_markers = [
      e
      for e in events
      if MARKER in e.get("name", "")
      or MARKER in e.get("args", {}).get("tf_op", "")
  ]
  # 2. Filter MARKER events to SparseCore completion markers ('call-done').
  call_done = [
      e for e in all_markers if e.get("name", "").endswith("call-done")
  ]
  if call_done:
    return call_done

  # 3. Exclude async initiation markers ('-start').
  candidates = [e for e in all_markers if "start" not in e.get("name", "")]
  # 4. Fallback to custom XProf op matching if no markers exist.
  if not candidates and is_xprof_op_fn:
    print(
        f"No '{MARKER}' events found; falling back to custom XProf op matching."
    )
    candidates = [e for e in events if is_xprof_op_fn(e)]
  return candidates


def _has_device_timestamps(event: TraceEvent) -> bool:
  """Returns whether `event` carries both on-device timestamp fields."""
  args = event.get("args", {})
  return (
      args.get("device_offset_ps") is not None
      and args.get("device_duration_ps") is not None
  )


def _event_span_us(event: TraceEvent) -> tuple[float, float]:
  """Returns (start_us, duration_us), preferring on-device timestamps.

  TPU device events carry `device_offset_ps` / `device_duration_ps` taken
  from the on-chip cycle counter; host events carry neither. Both fields are
  required together so start and duration always share one time base.
  """
  if _has_device_timestamps(event):
    args = event["args"]
    return (
        float(args["device_offset_ps"]) / 1e6,
        float(args["device_duration_ps"]) / 1e6,
    )
  return float(event["ts"]), float(event["dur"])


def _calculate_step_durations_ms(
    target_events: list[TraceEvent],
    step_spans: list[tuple[float, float]],
    target_pid: int,
) -> list[float]:
  """Computes step durations by grouping target events by benchmark step:

  - PRIMARY (bounding enclosure): Each step-level enclosure (e.g. 'jit_'
    execution) defines a step. Step duration is the span from earliest target
    start to latest target end within the enclosure.
  - FALLBACK (standalone marker): If no bounding enclosures exist (e.g.,
  host-device
    DMA), each standalone target marker event defines a step.

  Args:
    target_events: Timing events of `target_pid`, in trace order.
    step_spans: `(start, end)` of the `jit_*` step events of `target_pid`,
      sorted by start time.
    target_pid: Pid of the measured device, used only in log messages.

  Returns:
    Per-step durations in milliseconds.
  """
  # 1. FALLBACK: Without bounding enclosures, each standalone marker is a step.
  if not step_spans:
    durations_ms = []
    for e in target_events:
      if e.get("args", {}).get("device_duration_ps"):
        durations_ms.append(float(e["args"]["device_duration_ps"]) / 1e9)
      elif "dur" in e:
        durations_ms.append(float(e["dur"]) / 1e3)
    print(
        "No bounding events ('jit_') found; fallback collected"
        f" {len(durations_ms)} timing events for PID {target_pid}."
    )
    return durations_ms

  # 2. PRIMARY: Span from earliest start to latest end within each enclosure.
  durations_ms = []
  for c_start, c_end in step_spans:
    in_step_events = [
        e for e in target_events if c_start <= _event_span_us(e)[0] <= c_end
    ]
    # A device plane can repeat a timed op on derived lines (such as a
    # framework name-scope line) without on-device timestamps. Their
    # trace-clock `ts` is slightly offset from the device clock, so spanning
    # both stretches the step. Prefer on-device-clock events when present.
    device_clock_events = [
        e for e in in_step_events if _has_device_timestamps(e)
    ]
    if device_clock_events:
      in_step_events = device_clock_events
    in_step = [_event_span_us(e) for e in in_step_events]
    if in_step:
      s_start = min(start for start, _ in in_step)
      s_end = max(start + dur for start, dur in in_step)
      durations_ms.append((s_end - s_start) / 1000.0)

  print(
      f"Collected {len(durations_ms)} step events from trace for PID"
      f" {target_pid}."
  )
  return durations_ms


def _group_timing_events_by_pid(
    candidate_events: list[TraceEvent],
) -> dict[int | None, list[TraceEvent]]:
  """Groups timing events by pid, keeping trace order within each pid."""
  by_pid: dict[int | None, list[TraceEvent]] = {}
  for e in candidate_events:
    by_pid.setdefault(e.get("pid"), []).append(e)
  return by_pid


def _get_module_threads(
    events: list[TraceEvent],
) -> set[tuple[int | None, int | None]]:
  """Returns the `(pid, tid)` of every `XLA Modules` trace line."""
  return {
      (e.get("pid"), e.get("tid"))
      for e in events
      if e.get("name") == "thread_name"
      and e.get("args", {}).get("name") == _XLA_MODULES_THREAD_NAME
  }


def _get_step_spans_by_pid(
    events: list[TraceEvent],
) -> dict[int, list[tuple[float, float]]]:
  """Returns `(start, end)` of each `jit_*` step event per pid, sorted by start.

  On TPU, a step is one module execution on the pid's `XLA Modules` line. The
  `XLA Ops` line can also carry `jit_*` events (HLO ops inlined from a nested
  `jax.jit`, such as the scalar-prefetch ops of Pallas kernels), which are not
  steps. So for a pid with an `XLA Modules` line, only `jit_*` events on that
  line are used; pids without one (e.g. host-only traces) use every `jit_*`
  event.

  The sort is stable and keyed on the start only, so step events with equal
  start times keep their trace order.

  Args:
    events: All trace events.

  Returns:
    Step spans (us) keyed by pid; events without a pid are skipped.
  """
  module_threads = _get_module_threads(events)
  pids_with_module_threads = {pid for pid, _ in module_threads}
  spans_by_pid: dict[int, list[tuple[float, float]]] = {}
  for e in events:
    pid = e.get("pid")
    name = e.get("name", "")
    if (
        pid is not None
        and name.startswith("jit_")
        and not name.startswith(_SYNC_GLOBAL_DEVICES_STEP_PREFIX)
        and "ts" in e
        and "dur" in e
        and (
            pid not in pids_with_module_threads
            or (pid, e.get("tid")) in module_threads
        )
    ):
      start, dur = _event_span_us(e)
      spans_by_pid.setdefault(pid, []).append((start, start + dur))
  for spans in spans_by_pid.values():
    spans.sort(key=lambda span: span[0])
  return spans_by_pid


_TPU_DEVICE_PLANE_RE = re.compile(r"^/device:TPU:(\d+)$")


def tpu_device_ids_in_trace(trace: XprofTrace) -> list[int]:
  """Returns sorted numeric device IDs from `/device:TPU:<id>` planes in `trace`."""
  ids: list[int] = []
  for name in trace.process_pids:
    match = _TPU_DEVICE_PLANE_RE.match(name)
    if match is not None:
      ids.append(int(match.group(1)))
  return sorted(ids)


def _index_xprof_trace(
    trace: dict[str, Any],
    source_label: str,
    is_xprof_op_fn: Optional[Callable[[TraceEvent], bool]] = None,
) -> XprofTrace | None:
  """Indexes a loaded Chrome trace dict into an `XprofTrace`."""
  events: list[TraceEvent] = trace.get("traceEvents", [])

  # Extract candidate timing events (markers -> custom ops)
  candidate_events = _extract_candidate_events(events, is_xprof_op_fn)
  if not candidate_events:
    print(f"Warning: No valid timing events found in {source_label}")
    return None

  # Index timing events, step spans, and process metadata per pid.
  return XprofTrace(
      timing_events_by_pid=_group_timing_events_by_pid(candidate_events),
      step_spans_by_pid=_get_step_spans_by_pid(events),
      process_pids=_get_process_pids(events),
      fallback_pid=min(
          (e["pid"] for e in candidate_events if "pid" in e), default=None
      ),
  )


def load_xprof_trace(
    xprof_dir: str,
    is_xprof_op_fn: Optional[Callable[[TraceEvent], bool]] = None,
) -> XprofTrace | None:
  """Stage 1 (once per trace): loads an XProf trace and indexes it per device.

  1. Load and decompress the .json.gz trace file.
  2. Pick the timing events across the whole trace, in order: MARKER
     'call-done' events, else MARKER events excluding '-start', else custom
     XProf ops. The choice is made for all pids together.
  3. Index the timing events, `jit_*` step spans, and `process_name` metadata
     per pid, so stage 2 never rescans the trace.

  Args:
    xprof_dir: Directory containing the XProf trace.
    is_xprof_op_fn: Custom XProf op matcher used when no MARKER events exist.

  Returns:
    The indexed trace, or None if no trace file or no timing events are found.
  """
  # 1. Load trace (.json.gz or Pathways worker .xplane.pb)
  trace = _load_xprof_trace(xprof_dir)
  if not trace:
    return None
  return _index_xprof_trace(trace, xprof_dir, is_xprof_op_fn)


def load_all_pathways_xprof_traces(
    xprof_dir: str,
    is_xprof_op_fn: Optional[Callable[[TraceEvent], bool]] = None,
    *,
    expected_devices: int = 1,
    expected_hosts: int | None = None,
) -> list[XprofTrace]:
  """Loads and indexes every Pathways worker `.xplane.pb` trace in `xprof_dir`.

  Polls until `expected_hosts` worker profiles appear (or, when
  `expected_hosts` is unknown, infers the required worker count from the first
  worker's `/device:TPU:*` plane count and `expected_devices`), stopping when
  the polling budget expires.

  Args:
    xprof_dir: Cloud Storage (`gs://`) prefix or local/POSIX XProf directory.
    is_xprof_op_fn: Custom XProf op matcher used when no MARKER events exist.
    expected_devices: Total TPU devices expected across all workers.
    expected_hosts: Exact number of worker hosts expected, or None to infer from
      `expected_devices` and the first worker's TPU plane count.

  Returns:
    Indexed `XprofTrace` objects in deterministic `(n, m)` worker order.
  """
  deadline = time.monotonic() + max(0.0, pathways.WORKER_XPLANE_WAIT_S)
  initial_min = max(1, expected_hosts) if expected_hosts is not None else 1
  worker_paths = find_worker_xplane_paths(
      xprof_dir,
      wait_s=max(0.0, deadline - time.monotonic()),
      min_count=initial_min,
  )
  if not worker_paths:
    print(f"No Pathways worker .xplane.pb trace found in {xprof_dir}")
    return []

  def _load_and_index(path: str) -> XprofTrace | None:
    trace_dict = _load_xplane_trace(path)
    if not trace_dict:
      return None
    return _index_xprof_trace(trace_dict, path, is_xprof_op_fn)

  loaded: dict[str, XprofTrace | None] = {}
  first_path = worker_paths[0]
  first_trace = _load_and_index(first_path)
  loaded[first_path] = first_trace

  if (
      expected_hosts is None
      and expected_devices > 0
      and first_trace is not None
  ):
    devices_per_worker = len(tpu_device_ids_in_trace(first_trace))
    if devices_per_worker > 0:
      needed_workers = math.ceil(expected_devices / devices_per_worker)
      if needed_workers > len(worker_paths):
        remaining_s = max(0.0, deadline - time.monotonic())
        worker_paths = find_worker_xplane_paths(
            xprof_dir, wait_s=remaining_s, min_count=needed_workers
        )

  traces: list[XprofTrace] = []
  for path in worker_paths:
    if path not in loaded:
      loaded[path] = _load_and_index(path)
    indexed = loaded[path]
    if indexed is not None:
      traces.append(indexed)
  return traces


def upload_xprof_trace(xprof_dir: str, cns_dir: str) -> str | None:
  """Uploads xplane to xprof and stores xprof url in CNS. Returns xprof url."""
  return None
