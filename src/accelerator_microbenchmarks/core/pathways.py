"""Pathways runtime helpers and XSpace-to-trace conversion.

With `JAX_PLATFORMS=proxy`, a single TPUMS client drives every TPU in a slice
through the Pathways proxy, and Pathways workers write XSpace protos
(`server-<host>.<n>.<m>.xplane.pb`) to Cloud Storage or a shared POSIX
directory instead of writing a local `.trace.json.gz`. This module detects
Pathways execution, selects worker profiles from a GCS or POSIX profile
directory, and converts XSpace protos into Chrome trace-event dicts using pure
protobuf so on-device timing works in both Google3 and OSS containers without
TensorFlow.
"""

from collections.abc import Sequence
import os
import posixpath
import re
from typing import Any

from accelerator_microbenchmarks.core import xplane_proto

# Wait after entering `jax.profiler.trace` on Pathways so workers start
# recording device planes before the first measured iteration.
TRACE_STARTUP_DELAY_S = 1.0

# Polling budget while waiting for Pathways workers to finish uploading
# `.xplane.pb` profiles to Cloud Storage after `jax.profiler.trace` exits.
WORKER_XPLANE_WAIT_S = 60.0
WORKER_XPLANE_POLL_INTERVAL_S = 2.0

# Pathways worker profiles carry a numeric `<n>.<m>` suffix, e.g.
# `server-j-pathways-worker-0-1.0.0.xplane.pb` or
# `server-gke-tpu-030c92e6-bk7p.0.0.xplane.pb`. Head (`server-<host>.xplane.pb`)
# and client (`client.<host>.xplane.pb`) profiles do not.
_WORKER_XPLANE_BASENAME_RE = re.compile(
    r"^server-.*\.([0-9]+)\.([0-9]+)\.xplane\.pb$"
)

_HOST_THREADS_PLANE_NAME = "/host:CPU"
_DEVICE_PLANE_PREFIXES = ("/device:GPU:", "/device:TPU:", "/device:CUSTOM:")
_XLA_ASYNC_OP_LINE_NAME = "Async XLA Ops"
_COUNTERS_LINE_NAME = "_counters_"
_HOST_THREADS_PID = 1000
_PS_PER_NS = 1000
_PS_PER_US = 1e6


def is_active() -> bool:
  """Returns whether JAX is configured to run on the Pathways proxy backend."""
  platforms = os.environ.get("JAX_PLATFORMS", "")
  return any(
      token.strip().lower() == "proxy"
      for token in platforms.split(",")
      if token.strip()
  )


def select_worker_xplane_uris(uris: Sequence[str]) -> list[str]:
  """Returns URIs matching Pathways worker `.xplane.pb` filenames, ordered by `(n, m)`."""
  matched: list[tuple[int, int, str]] = []
  for uri in uris:
    match = _WORKER_XPLANE_BASENAME_RE.match(posixpath.basename(uri))
    if match is not None:
      matched.append((int(match.group(1)), int(match.group(2)), uri))
  matched.sort()
  return [uri for _, _, uri in matched]


def normalize_process_name(name: str) -> str:
  """Strips a leading host prefix before `/device:...` or `/host:...`.

  Multi-host XProf conversions prefix device planes with a host label, such as
  `"worker-0-2 /device:TPU:0"`. Local traces use bare `"/device:TPU:0"`.
  Names without a space-delimited `/` path (such as `"#Chip0 Host Interface"`)
  are returned unchanged.

  Args:
    name: Raw `process_name` metadata string or XPlane name.

  Returns:
    Normalized process name matching local XProf trace conventions.
  """
  marker = name.find(" /")
  if marker != -1:
    return name[marker + 1 :]
  return name


def _extract_stat_value(
    stat: xplane_proto.xplane_pb2.XStat,
    stat_names: dict[int, str],
) -> str | int | float | None:
  """Extracts a trace-event arg value from an XStat proto, or None to skip."""
  value_field = stat.WhichOneof("value")
  if value_field is None or value_field == "bytes_value":
    return None
  if value_field == "ref_value":
    return stat_names.get(stat.ref_value)
  return getattr(stat, value_field)


def _select_trace_planes(
    space: xplane_proto.xplane_pb2.XSpace,
) -> list[tuple[int, xplane_proto.xplane_pb2.XPlane]]:
  """Selects device planes and `/host:CPU` with stable PIDs.

  Matches `tsl::profiler::ConvertXSpaceToTraceContainer`: selects GPU, else
  TPU, else custom device planes (assigned sequential PIDs starting at 1 so
  device planes precede host threads), plus `/host:CPU` if present.

  Args:
    space: Parsed XSpace protobuf message.

  Returns:
    Ordered list of `(pid, plane)` pairs to convert.
  """
  device_planes: list[xplane_proto.xplane_pb2.XPlane] = []
  for prefix in _DEVICE_PLANE_PREFIXES:
    matched = [
        plane
        for plane in space.planes
        if normalize_process_name(plane.name).startswith(prefix)
    ]
    if matched:
      device_planes = matched
      break

  selected: list[tuple[int, xplane_proto.xplane_pb2.XPlane]] = [
      (idx + 1, plane) for idx, plane in enumerate(device_planes)
  ]
  for plane in space.planes:
    if normalize_process_name(plane.name) == _HOST_THREADS_PLANE_NAME:
      host_pid = max(_HOST_THREADS_PID, len(selected) + 1)
      selected.append((host_pid, plane))
      break
  return selected


def xspace_to_trace_dict(
    space: xplane_proto.xplane_pb2.XSpace,
) -> dict[str, Any]:
  """Converts an XSpace protobuf into Chrome trace-viewer `traceEvents`.

  Mirrors `tsl::profiler::ConvertXSpaceToTraceEventsString` for the planes,
  lines, metadata, and on-device timing stats (`tf_op`, `hlo_category`,
  `device_offset_ps`, `device_duration_ps`, `long_name`) consumed by
  `core.profiler`.

  Args:
    space: Parsed XSpace protobuf message (Google3 or OSS pure-protobuf).

  Returns:
    A trace dictionary with `"traceEvents"` formatted like `.trace.json.gz`.
  """
  events: list[dict[str, Any]] = []
  for pid, plane in _select_trace_planes(space):
    events.append({
        "ph": "M",
        "pid": pid,
        "name": "process_name",
        "args": {"name": normalize_process_name(plane.name)},
    })
    stat_names = {
        meta_id: meta.name for meta_id, meta in plane.stat_metadata.items()
    }
    meta_cache: dict[int, tuple[str, dict[str, Any], str | None]] = {}
    for meta_id, meta in plane.event_metadata.items():
      base_args: dict[str, Any] = {}
      if meta.display_name:
        event_name = meta.display_name
        base_args["long_name"] = meta.name
      else:
        event_name = meta.name
      step_name_override: str | None = None
      for stat in meta.stats:
        stat_name = stat_names.get(stat.metadata_id)
        if not stat_name:
          continue
        val = _extract_stat_value(stat, stat_names)
        if val is None:
          continue
        base_args[stat_name] = val
        if stat_name == "step_name":
          step_name_override = str(val)
      meta_cache[meta_id] = (event_name, base_args, step_name_override)

    for line in plane.lines:
      line_name = line.display_name or line.name
      if line_name in (_XLA_ASYNC_OP_LINE_NAME, _COUNTERS_LINE_NAME):
        continue
      tid = line.display_id or line.id
      events.append({
          "ph": "M",
          "pid": pid,
          "tid": tid,
          "name": "thread_name",
          "args": {"name": line_name},
      })
      line_start_ps = line.timestamp_ns * _PS_PER_NS
      for xevent in line.events:
        if xevent.WhichOneof("data") == "num_occurrences":
          continue
        cached = meta_cache.get(xevent.metadata_id)
        if cached is None:
          continue
        base_name, base_args, step_name_override = cached
        event_name = step_name_override or base_name
        args = dict(base_args)
        for stat in xevent.stats:
          stat_name = stat_names.get(stat.metadata_id)
          if not stat_name:
            continue
          val = _extract_stat_value(stat, stat_names)
          if val is None:
            continue
          args[stat_name] = val
          if stat_name == "step_name":
            event_name = str(val)
        events.append({
            "ph": "X",
            "pid": pid,
            "tid": tid,
            "name": event_name,
            "ts": (line_start_ps + xevent.offset_ps) / _PS_PER_US,
            "dur": xevent.duration_ps / _PS_PER_US,
            "args": args,
        })
  return {"traceEvents": events}
