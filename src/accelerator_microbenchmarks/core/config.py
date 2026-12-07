"""Configuration management for JAX benchmarks."""

import dataclasses
import enum
import itertools
import numbers
from typing import Any

from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import csv_loader
from accelerator_microbenchmarks.core import model_configs
from accelerator_microbenchmarks.core import registry
import yaml


class BenchmarkKey(str, enum.Enum):
  NAME = "name"
  MODEL_PRESET = "model_preset"
  PARAMS = "params"
  CASES = "cases"
  CASES_FROM_CSV = "cases_from_csv"
  SWEEP = "sweep"
  XPROF_TIMING = "xprof_timing"
  XPROF_DEVICE_TIMING_AGGREGATION = "xprof_device_timing_aggregation"
  STANDALONE_HOST_INIT = "standalone_host_init"


_ALLOWED_BENCHMARK_KEYS = frozenset(BenchmarkKey)
_MAX_COMBINATIONS = 1000


def expand_sweep(
    base_params: dict[str, Any], sweep_spec: dict[str, Any] | None
) -> list[dict[str, Any]]:
  """Expands a parameter dictionary across all Cartesian sweep axes.

  Args:
    base_params: Baseline parameter dictionary to expand.
    sweep_spec: Mapping of parameter name to either a list of values, a single
      scalar value, or a range dictionary specifying 'start', 'end', and
      optionally 'multiplier' or 'increase_by'. Range bounds must be numbers.
      If None or empty, returns a single-element list containing a copy of
      base_params.

  Returns:
    A list of resolved parameter dictionaries covering the Cartesian product
    of all sweep axes, capped at _MAX_COMBINATIONS.

  Raises:
    ValueError: If a range sweep specification has non-numeric bounds, defines
      start > end, or has non-positive progression (multiplier <= 1 and
      increase_by <= 0).
  """
  if not sweep_spec:
    return [base_params.copy()]

  keys = list(sweep_spec.keys())
  values = []
  for key in keys:
    val = sweep_spec[key]
    if isinstance(val, list):
      values.append(val)
    elif isinstance(val, dict) and "start" in val and "end" in val:
      start, end = val["start"], val["end"]
      if not all(isinstance(v, numbers.Real) for v in (start, end)):
        raise ValueError(
            f"Range sweep for '{key}' needs numeric start/end; list the"
            " values instead, e.g. [16MiB, 64MiB]."
        )
      if start > end:
        raise ValueError(
            f"Sweep range for key '{key}' has start ({start}) > end ({end})."
        )
      mult = val.get("multiplier", 1)
      inc = val.get("increase_by", 1) if mult == 1 else 0
      if mult <= 1 and inc <= 0:
        raise ValueError(
            f"Range sweep for '{key}' must have positive progression"
            f" (multiplier > 1 or increase_by > 0), but got multiplier={mult}"
            f" and increase_by={inc}."
        )
      curr, seq = start, []
      while curr <= end:
        seq.append(curr)
        curr = curr * mult if mult > 1 else curr + inc
      values.append(seq)
    else:
      values.append([val])

  # Generate Cartesian product of all sweep parameters
  combinations = []
  product_size = 1
  for val_list in values:
    product_size *= len(val_list)
  if product_size > _MAX_COMBINATIONS:
    print(
        f"Warning: Sweep generates {product_size} combinations, capping at"
        f" {_MAX_COMBINATIONS} to prevent explosion."
    )

  for combo in itertools.islice(itertools.product(*values), _MAX_COMBINATIONS):
    param_set = base_params.copy()
    param_set.update(dict(zip(keys, combo)))
    combinations.append(param_set)
  return combinations


def _validate_disjoint_sweep_keys(
    benchmark_name: str,
    sweep: dict[str, Any],
    params: dict[str, Any],
    cases_list: list[dict[str, Any]] | None,
    cases_source: BenchmarkKey,
) -> None:
  """Validates that sweep parameters do not collide with reserved, baseline, or case keys."""
  sweep_keys = set(sweep.keys())
  reserved_collision = sweep_keys & _ALLOWED_BENCHMARK_KEYS
  if reserved_collision:
    raise ValueError(
        f"Benchmark '{benchmark_name}' has reserved key(s)"
        f" {sorted(reserved_collision)} defined in"
        f" '{BenchmarkKey.SWEEP.value}'."
    )
  params_collision = sweep_keys & set(params.keys())
  if params_collision:
    raise ValueError(
        f"Benchmark '{benchmark_name}' has parameter(s)"
        f" {sorted(params_collision)} defined in '{BenchmarkKey.SWEEP.value}'"
        f" that collide with keys in '{BenchmarkKey.PARAMS.value}'."
    )
  if cases_list:
    case_keys = set()
    for c in cases_list:
      if isinstance(c, dict):
        case_keys.update(c.keys())
    case_collision = sweep_keys & case_keys
    if case_collision:
      raise ValueError(
          f"Benchmark '{benchmark_name}' has parameter(s)"
          f" {sorted(case_collision)} defined in '{BenchmarkKey.SWEEP.value}'"
          f" that collide with keys in '{cases_source.value}'."
      )


def load_config(path: str) -> list[dict[str, Any]]:
  """Load and expand a single-benchmark YAML configuration.

  A model preset describes a whole model, of which each benchmark uses only some
  fields, so 'model_preset:' supplies only the fields that the benchmark's
  `Config` defines. Keys written in 'params:', 'cases:' / 'cases_from_csv:' and
  'sweep:' are always kept.

  Args:
    path: Path to the YAML configuration file.

  Returns:
    A list of resolved parameter dictionaries, each containing 'name':
      <benchmark_name>.

  Raises:
    ValueError: If the file is not a dictionary, lacks 'benchmark:', violates
      schema constraints, or names a model preset that sets no parameter of the
      benchmark.
    KeyError: If 'model_preset:' is set and the benchmark is not registered.
  """
  with open(path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

  if not isinstance(data, dict):
    raise ValueError(f"Config file at {path} must define a YAML dictionary.")

  if "benchmark" not in data or not isinstance(data["benchmark"], dict):
    raise ValueError(
        f"Config file at '{path}' must define a 'benchmark:' mapping."
    )

  extra_top_keys = set(data.keys()) - {"benchmark"}
  if extra_top_keys:
    raise ValueError(
        f"Unrecognized top-level key(s) in '{path}': {sorted(extra_top_keys)}."
        " Baseline execution parameters should be placed under 'benchmark:' ->"
        f" '{BenchmarkKey.PARAMS.value}:'."
    )

  benchmark_spec = data["benchmark"].copy()

  benchmark_name = benchmark_spec.get(BenchmarkKey.NAME)
  if not benchmark_name:
    raise ValueError(
        f"Config file at '{path}' must specify '{BenchmarkKey.NAME.value}:'"
        " inside the 'benchmark:' mapping."
    )

  extra_keys = set(benchmark_spec.keys()) - _ALLOWED_BENCHMARK_KEYS
  if extra_keys:
    raise ValueError(
        f"Unrecognized key(s) in 'benchmark' mapping of '{path}':"
        f" {sorted(extra_keys)}. Baseline execution parameters should be"
        f" placed under '{BenchmarkKey.PARAMS.value}:'."
    )

  if (
      BenchmarkKey.CASES in benchmark_spec
      and BenchmarkKey.CASES_FROM_CSV in benchmark_spec
  ):
    raise ValueError(
        f"Benchmark '{benchmark_name}' cannot specify both"
        f" '{BenchmarkKey.CASES.value}' and"
        f" '{BenchmarkKey.CASES_FROM_CSV.value}'. Choose one."
    )

  # Validate and extract params
  params = benchmark_spec.get(BenchmarkKey.PARAMS)
  if params is None:
    params = {}
  elif not isinstance(params, dict):
    raise ValueError(
        f"Expected '{BenchmarkKey.PARAMS.value}' in benchmark"
        f" '{benchmark_name}' to be a dict, but got {type(params).__name__}."
    )

  params_reserved = set(params.keys()) & _ALLOWED_BENCHMARK_KEYS
  if params_reserved:
    raise ValueError(
        f"Benchmark '{benchmark_name}' has reserved key(s)"
        f" {sorted(params_reserved)} defined in '{BenchmarkKey.PARAMS.value}'."
    )

  # Validate and extract model preset
  model_name = benchmark_spec.get(BenchmarkKey.MODEL_PRESET)
  if model_name is not None and model_name not in model_configs.MODELS:
    raise ValueError(
        f"Unknown model preset '{model_name}'. Valid presets are:"
        f" {sorted(model_configs.MODELS.keys())}."
    )
  model_defaults = {}
  if model_name:
    accepted = registry.benchmark_registry.config_field_names(benchmark_name)
    model_defaults = {
        k: v
        for k, v in dataclasses.asdict(model_configs.MODELS[model_name]).items()
        if k in accepted
    }
    if not model_defaults:
      raise ValueError(
          f"Model preset '{model_name}' sets no parameter of benchmark"
          f" '{benchmark_name}'; remove '{BenchmarkKey.MODEL_PRESET.value}:'."
      )

  # Validate and extract cases
  cases_list = None
  cases_source = BenchmarkKey.CASES
  if BenchmarkKey.CASES in benchmark_spec:
    cases_list = benchmark_spec.get(BenchmarkKey.CASES)
    if not isinstance(cases_list, list):
      raise ValueError(
          f"Expected '{BenchmarkKey.CASES.value}' in benchmark"
          f" '{benchmark_name}' to be a list, but got"
          f" {type(cases_list).__name__}."
      )
  elif BenchmarkKey.CASES_FROM_CSV in benchmark_spec:
    csv_path = benchmark_spec.get(BenchmarkKey.CASES_FROM_CSV)
    if not isinstance(csv_path, str) or not csv_path.strip():
      raise ValueError(
          f"Expected '{BenchmarkKey.CASES_FROM_CSV.value}' in benchmark"
          f" '{benchmark_name}' to be a non-empty str, but got"
          f" {type(csv_path).__name__}."
      )
    cases_list = csv_loader.load_cases_from_csv(csv_path)
    cases_source = BenchmarkKey.CASES_FROM_CSV

  if cases_list is not None:
    for c in cases_list:
      if not isinstance(c, dict):
        raise ValueError(
            f"Expected each item in '{cases_source.value}' of benchmark"
            f" '{benchmark_name}' to be a dict, but got {type(c).__name__}."
        )
      cases_reserved = set(c.keys()) & _ALLOWED_BENCHMARK_KEYS
      if cases_reserved:
        raise ValueError(
            f"Benchmark '{benchmark_name}' has reserved key(s)"
            f" {sorted(cases_reserved)} defined in '{cases_source.value}'."
        )

  # Validate and extract sweep
  sweep = benchmark_spec.get(BenchmarkKey.SWEEP)
  if sweep is not None:
    if not isinstance(sweep, dict) or not sweep:
      raise ValueError(
          f"Expected '{BenchmarkKey.SWEEP.value}' in benchmark"
          f" '{benchmark_name}' to be a non-empty dict, but got"
          f" {type(sweep).__name__}."
      )
    _validate_disjoint_sweep_keys(
        benchmark_name=benchmark_name,
        sweep=sweep,
        params=params,
        cases_list=cases_list,
        cases_source=cases_source,
    )

  # Stage 1 (model_preset) & Stage 2 (params): Base parameters
  # params overrides model_defaults; benchmark name is injected.
  base_params = {**model_defaults, **params, "name": benchmark_name}
  xprof_timing = benchmark_spec.get(BenchmarkKey.XPROF_TIMING)
  if xprof_timing is not None:
    if not isinstance(xprof_timing, bool):
      raise ValueError(
          f"Expected '{BenchmarkKey.XPROF_TIMING.value}' in benchmark"
          f" '{benchmark_name}' to be a bool, but got"
          f" {type(xprof_timing).__name__}."
      )
    base_params["xprof_timing"] = xprof_timing

  xprof_device_timing_aggregation = benchmark_spec.get(
      BenchmarkKey.XPROF_DEVICE_TIMING_AGGREGATION
  )
  if xprof_device_timing_aggregation is not None:
    valid_modes = tuple(m.value for m in constants.XprofDeviceTimingAggregation)
    if (
        not isinstance(xprof_device_timing_aggregation, str)
        or xprof_device_timing_aggregation not in valid_modes
    ):
      raise ValueError(
          f"Expected '{BenchmarkKey.XPROF_DEVICE_TIMING_AGGREGATION.value}' in"
          f" benchmark '{benchmark_name}' to be one of {list(valid_modes)}, but"
          f" got '{xprof_device_timing_aggregation}'."
      )
    base_params["xprof_device_timing_aggregation"] = (
        xprof_device_timing_aggregation
    )

  standalone_host_init = benchmark_spec.get(BenchmarkKey.STANDALONE_HOST_INIT)
  if standalone_host_init is not None:
    if not isinstance(standalone_host_init, bool):
      raise ValueError(
          f"Expected '{BenchmarkKey.STANDALONE_HOST_INIT.value}' in benchmark"
          f" '{benchmark_name}' to be a bool, but got"
          f" {type(standalone_host_init).__name__}."
      )
    base_params["standalone_host_init"] = standalone_host_init

  # Stage 3: Cases (per-case parameter overrides over base_params)
  case_dicts = (
      [{**base_params, **case} for case in cases_list]
      if cases_list is not None
      else [base_params]
  )

  # Stage 4: Sweep Cartesian product expansion across combinations
  if sweep is not None:
    return list(
        itertools.chain.from_iterable(
            expand_sweep(case, sweep) for case in case_dicts
        )
    )
  return case_dicts


@dataclasses.dataclass
class SoakingExecutionParamsMixin:
  """Mixin for continuous hardware soaking benchmark parameters."""

  samples_per_run: int = dataclasses.field(
      default=25,
      metadata={
          "min": 1,
          "help": (
              "Number of back-to-back iterations dispatched per window before"
              " host `jax.block_until_ready` synchronization across Warmup,"
              " Phase 1 (`pre_soaking_window`), Phase 2 (`min_duration_s`"
              " soak), and Phase 3 (`post_soaking_window`)."
          ),
      },
  )

  def __post_init__(self):
    super().__post_init__()  # pyrefly: ignore[missing-attribute]
    if self.min_duration_s <= 0.0:  # pyrefly: ignore[missing-attribute]
      raise ValueError("min_duration_s must be > 0.0 for soaking benchmarks.")


@dataclasses.dataclass
class PulseExecutionParamsMixin:
  """Mixin for multi-cycle load-pulsing benchmark parameters."""

  num_cycles: int = dataclasses.field(
      default=10,
      metadata={
          "min": 2,
          "help": (
              "Minimum number of active load cycles separated by idle_s"
              " host-side pauses (including pre_soaking_window and"
              " post_soaking_window)."
          ),
      },
  )
  idle_s: float = dataclasses.field(
      default=0.05,
      metadata={
          "min": 0.0,
          "help": "Idle pause duration in seconds between active load cycles.",
      },
  )
