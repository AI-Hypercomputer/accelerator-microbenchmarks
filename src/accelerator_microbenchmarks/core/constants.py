"""Shared constants for JAX benchmarks."""

import enum
from typing import Any, Self

MARKER = "MARKER!!!"


class ParamType:
  """A type a benchmark parameter can hold.

  Params fields annotated with a `ParamType` subclass are parsed by
  `BaseBenchmarkParams`: `parse()` turns a raw value from a config file or a
  CLI flag into an instance, so params hold typed values instead of raw
  strings.
  """

  __slots__ = ()

  @classmethod
  def parse(cls, raw: Any, *, param_name: str) -> Self:
    """Returns `raw` as an instance of this type.

    Args:
      raw: The raw value from a config file or CLI flag, or an existing
        instance.
      param_name: The parameter's name, for error messages.

    Raises:
      ValueError: If `raw` is invalid, with a message that names the parameter.
    """
    raise NotImplementedError


class ParamEnum(ParamType, enum.StrEnum):
  """Base class for string-based enums with formatting utilities."""

  @classmethod
  def parse(cls, raw: Any, *, param_name: str) -> Self:
    """Returns the member whose value is `raw`.

    Raises:
      ValueError: If `raw` is not a member value; the message lists them.
    """
    try:
      return cls(raw)
    except (ValueError, TypeError) as exc:
      raise ValueError(
          f"Invalid {param_name} '{raw}'. Must be one of"
          f" {[member.value for member in cls]}."
      ) from exc

  @classmethod
  def supported_options_str(cls) -> str:
    """Returns a comma-separated string of all enum values."""
    return ", ".join(cls)


class Scope(ParamEnum):
  """Measurement and device-selection scope for benchmarks."""

  DEVICE = "device"
  CHIP = "chip"
  HOST = "host"


class RooflineMode(str, enum.Enum):
  """Roofline calculation mode for microbenchmarks.

  Attributes:
    NONE: No roofline analysis performed; metrics are returned in original form.
    COMPUTE: Compute-bound roofline analysis modeling arithmetic intensity and
      theoretical peak compute (TFLOPS) ceiling. Emits
      `roofline_tflops_per_device`, `roofline_bound_by` (`ComputeBound`),
      `peak_tflops_per_device`, `peak_hbm_bandwidth_per_device_gb_s`,
      `<domain>_roofline_efficiency_pct`,
      `<domain>_compute_utilization_pct`,
      `<domain>_hbm_bandwidth_per_device_gb_s` and
      `<domain>_hbm_utilization_pct`.
    MEMORY_HBM: Memory-bound roofline analysis evaluating HBM bandwidth against
      theoretical peak hardware bandwidth. Emits
      `peak_hbm_bandwidth_per_device_gb_s` and
      `<domain>_roofline_efficiency_pct`. Note that smaller transfer
      sizes will report lower efficiency by construction due to fixed launch
      latency and bandwidth ramp; this is expected behavior rather than a
      performance regression.
    NETWORK_ICI: ICI-bound roofline analysis comparing the measured collective
      bus bandwidth per chip against a collective-specific theoretical ICI peak
      supplied by the benchmark (`all_to_all`, bounded by bisection
      bandwidth; `all_gather`, `reduce_scatter` and `all_reduce`, bounded by
      the per-chip links on the replica group's axes). Emits
      `peak_ici_bandwidth_per_chip_gb_s` and
      `<domain>_roofline_efficiency_pct`.
    HOST_DEVICE_LINK: Host<->device transfer roofline: the measured bandwidth
      at the active measurement scope is compared against the host link peak
      of the chips involved, as supplied by the benchmark. Emits
      `peak_link_bandwidth_per_<scope>_gb_s`, `roofline_bound_by`
      (`TransferLink.PCIE`), and `<domain>_roofline_efficiency_pct`.
  """

  NONE = "none"
  COMPUTE = "compute"
  MEMORY_HBM = "memory_hbm"
  NETWORK_ICI = "network_ici"
  HOST_DEVICE_LINK = "host_device_link"


class TransferLink(enum.StrEnum):
  """Physical link bounding a host<->device transfer.

  The values are the strings emitted in the `roofline_bound_by` metric.
  """

  PCIE = "pcie"


class ComputeBound(enum.StrEnum):
  """Ceiling that sets the COMPUTE-mode roofline of a benchmark row.

  The values are the strings emitted in the `roofline_bound_by` metric.
  `COMPUTE` when `peak_tflops <= intensity * peak_hbm_bandwidth / 1000`
  (ties included), otherwise `HBM`.
  """

  COMPUTE = "compute"
  HBM = "hbm"


class TimingDomain(enum.StrEnum):
  """Canonical timing measurement domains for benchmark metrics."""

  WALL_CLOCK = "wall_clock"
  XPROF = "xprof"


class XprofDeviceTimingAggregation(ParamEnum):
  """How XProf durations are aggregated across devices into one per-step series.

  Input: [device, step] duration matrix. Output: [step] series, then summarized
  (IQR filter -> avg/p50/p90/std) identically for every member.
  """

  # Row selection: the device returned by get_device_to_measure() (or first
  # local device TPU:0 by default).
  MEASURED_DEVICE_OR_FIRST = "measured_device_or_first"
  # Row selection: the local device whose median duration is highest.
  LOCAL_SLOWEST_DEVICE = "local_slowest_device"
  # Slowest (max duration) over measured local devices on this host, taken at
  # each step.
  LOCAL_SLOWEST_PER_STEP = "local_slowest_per_step"
  # Slowest (max duration) over all devices on all hosts, taken at each step.
  GLOBAL_SLOWEST_PER_STEP = "global_slowest_per_step"


HBM_PEAK_TEMP_C = "hbm_peak_temp_c"
PEAK_TEMP_C = "peak_temp_c"
PEAK_TEMP_SOURCE = "peak_temp_source"
HBM_THROTTLE_TIME_PCT = "hbm_throttle_time_pct"
HBM_THROTTLE_MEAN_PCT = "hbm_throttle_mean_pct"
VDD_CORE_THROTTLE_TIME_PCT = "vdd_core_throttle_time_pct"
VDD_CORE_THROTTLE_MEAN_PCT = "vdd_core_throttle_mean_pct"
VDD_CORE_POWER_MEAN_W = "vdd_core_power_mean_w"
HBM_POWER_MEAN_W = "hbm_power_mean_w"
TOTAL_POWER_MEAN_W = "total_power_mean_w"
PSTATE_MIN = "pstate_min"
PSTATE_MAX = "pstate_max"
PSTATE_CHANGES = "pstate_changes"

THERMAL_METRIC_KEYS: tuple[str, ...] = (
    HBM_PEAK_TEMP_C,
    PEAK_TEMP_C,
    PEAK_TEMP_SOURCE,
    HBM_THROTTLE_TIME_PCT,
    HBM_THROTTLE_MEAN_PCT,
    VDD_CORE_THROTTLE_TIME_PCT,
    VDD_CORE_THROTTLE_MEAN_PCT,
    VDD_CORE_POWER_MEAN_W,
    HBM_POWER_MEAN_W,
    TOTAL_POWER_MEAN_W,
    PSTATE_MIN,
    PSTATE_MAX,
    PSTATE_CHANGES,
)

PEAK_TEMP_SOURCE_COMPUTE_DIE = "compute_die"
PEAK_TEMP_SOURCE_HBM = "hbm"

HBM_PEAK_TEMP_C_PRE_SOAKING = f"{HBM_PEAK_TEMP_C}_pre_soaking"
PEAK_TEMP_C_PRE_SOAKING = f"{PEAK_TEMP_C}_pre_soaking"

PSTATE_REQUESTED = "pstate_requested"
LIBTPU_DVFS_P_STATE_FLAG = "--xla_tpu_dvfs_p_state"

THERMAL_PER_DEVICE = "thermal_per_device"
THERMAL_PER_DEVICE_PRE_SOAKING = "thermal_per_device_pre_soaking"
THERMAL_PRE_SOAKING = "thermal_pre_soaking"

PRE_SOAKING = "pre_soaking"
POST_SOAKING = "post_soaking"
PRE_SOAKING_P50_MS = f"{PRE_SOAKING}_p50_ms"
POST_SOAKING_P50_MS = f"{POST_SOAKING}_p50_ms"
SLOWDOWN_RATIO = "slowdown_ratio"

SOAKING_LATENCY_SUFFIXES: tuple[str, ...] = (
    PRE_SOAKING_P50_MS,
    POST_SOAKING_P50_MS,
    SLOWDOWN_RATIO,
)

WALL_CLOCK_PRE_SOAKING_P50_MS = (
    f"{TimingDomain.WALL_CLOCK}_{PRE_SOAKING_P50_MS}"
)
WALL_CLOCK_POST_SOAKING_P50_MS = (
    f"{TimingDomain.WALL_CLOCK}_{POST_SOAKING_P50_MS}"
)
WALL_CLOCK_SLOWDOWN_RATIO = f"{TimingDomain.WALL_CLOCK}_{SLOWDOWN_RATIO}"

XPROF_PRE_SOAKING_P50_MS = f"{TimingDomain.XPROF}_{PRE_SOAKING_P50_MS}"
XPROF_POST_SOAKING_P50_MS = f"{TimingDomain.XPROF}_{POST_SOAKING_P50_MS}"
XPROF_SLOWDOWN_RATIO = f"{TimingDomain.XPROF}_{SLOWDOWN_RATIO}"

SOAKING_METRIC_KEYS: tuple[str, ...] = (
    WALL_CLOCK_PRE_SOAKING_P50_MS,
    WALL_CLOCK_POST_SOAKING_P50_MS,
    WALL_CLOCK_SLOWDOWN_RATIO,
    XPROF_PRE_SOAKING_P50_MS,
    XPROF_POST_SOAKING_P50_MS,
    XPROF_SLOWDOWN_RATIO,
)

WALL_CLOCK_PRE_SOAKING_TFLOPS_PER_DEVICE = (
    f"{TimingDomain.WALL_CLOCK}_{PRE_SOAKING}_tflops_per_device"
)
WALL_CLOCK_POST_SOAKING_TFLOPS_PER_DEVICE = (
    f"{TimingDomain.WALL_CLOCK}_{POST_SOAKING}_tflops_per_device"
)
XPROF_PRE_SOAKING_TFLOPS_PER_DEVICE = (
    f"{TimingDomain.XPROF}_{PRE_SOAKING}_tflops_per_device"
)
XPROF_POST_SOAKING_TFLOPS_PER_DEVICE = (
    f"{TimingDomain.XPROF}_{POST_SOAKING}_tflops_per_device"
)

XPROF_HBM_PEAK_TEMP_STAT = "hbm fw max temperature(c)"
XPROF_COMPUTE_DIE_PEAK_TEMP_STAT = "compute die fw max temperature(c)"
XPROF_HBM_THROTTLE_PCT_STAT = "hbm fw throttle(%)"
XPROF_VDD_CORE_THROTTLE_PCT_STAT = "vdd core fw throttle(%)"
XPROF_VDD_CORE_POWER_PL1_STAT = "vdd core fw power meter pl1(w)"
XPROF_HBM_POWER_PL1_STAT = "hbm fw power meter pl1(w)"
XPROF_PSTATE_EVENT = "p state"
XPROF_XLA_OPS_LINE = "xla ops"
THERMAL_PRE_SOAKING_METRIC_KEYS: tuple[str, ...] = (
    HBM_PEAK_TEMP_C_PRE_SOAKING,
    PEAK_TEMP_C_PRE_SOAKING,
)
