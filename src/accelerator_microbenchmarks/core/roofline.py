"""Roofline analysis for benchmark metrics."""

import logging
from typing import Any, TYPE_CHECKING

from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import system

if TYPE_CHECKING:
  from accelerator_microbenchmarks.core import base  # pylint: disable=g-import-not-at-top


def apply_roofline_analysis(
    benchmark_instance: "base.BaseBenchmark[Any]", metrics: dict[str, Any]
) -> dict[str, Any]:
  """Apply roofline estimation to finalized metrics.

  Note on Per-Device vs. Per-Chip Efficiency Invariance:
    Both `actual` throughput and hardware `peak`/`roofline` limits scale
    linearly with `hardware_spec.devices_per_chip`. Consequently, roofline
    efficiency percentages (`(actual / limit) * 100.0`) are mathematically
    identical at the per-device and per-chip levels:
      `(actual_per_device / limit_per_device) == (actual_per_chip /
      limit_per_chip)`
    Therefore, COMPUTE and MEMORY_HBM `<domain>_roofline_efficiency_pct`,
    `<domain>_compute_utilization_pct` and `<domain>_hbm_utilization_pct`
    apply invariantly to both scopes. NETWORK_ICI efficiency is defined per
    chip only, since ICI collectives report exclusively
    `*_bandwidth_per_chip_gb_s`. HOST_DEVICE_LINK efficiency is computed at
    the measured `config.scope` only, never from derived smaller-scope shares.

  Note on COMPUTE mode utilizations:
    `roofline_tflops_per_device` is `min(peak_tflops, intensity *
    peak_hbm_bandwidth / 1000)`, and `roofline_bound_by` names the ceiling
    that sets it (`ComputeBound.COMPUTE` on a tie).
    `<domain>_roofline_efficiency_pct` is achieved TFLOPS over that roofline,
    which equals the larger of the compute utilization and the HBM
    utilization, also reported separately. The HBM bandwidth is derived as
    `tflops * 1000 / intensity`, i.e. the benchmark's modeled bytes over
    latency. Values above 100% are never clamped.

  Args:
    benchmark_instance: The benchmark instance being analyzed.
    metrics: Dictionary of finalized benchmark metrics to enrich in place.

  Returns:
    The enriched metrics dictionary with roofline limits and efficiency keys.

  Raises:
    KeyError: If the hardware spec is missing peak TFLOPS for the canonical
      fallback dtype or is marked unsupported (None).
  """
  mode = getattr(
      benchmark_instance, "roofline_mode", constants.RooflineMode.NONE
  )
  if mode == constants.RooflineMode.NONE:
    return metrics

  hw_spec = getattr(benchmark_instance, "hardware_spec", None)

  if mode == constants.RooflineMode.MEMORY_HBM:
    if hw_spec and hw_spec.hbm:
      bw = hw_spec.peak_hbm_bandwidth_per_device
      metrics["peak_hbm_bandwidth_per_device_gb_s"] = bw
      for prefix in constants.TimingDomain:
        actual_bw = metrics.get(f"{prefix}_bandwidth_per_device_gb_s")
        if actual_bw is not None and actual_bw >= 0 and bw > 0:
          metrics[f"{prefix}_roofline_efficiency_pct"] = (
              actual_bw / bw
          ) * 100.0
    return metrics

  if mode == constants.RooflineMode.COMPUTE:
    if hw_spec and hw_spec.tflops and hw_spec.hbm:
      dtype = benchmark_instance.get_compute_dtype()
      peaks = hw_spec.tflops.peak_tflops_per_device
      if dtype in peaks:
        peak_tflops = peaks[dtype]
        if peak_tflops is None:
          logging.warning(
              "dtype '%s' is marked unsupported on %s; skipping compute"
              " roofline analysis.",
              dtype,
              hw_spec.name,
          )
          return metrics
      else:
        fallback_dtype = system.DEFAULT_FALLBACK_DTYPE
        peak_tflops = peaks.get(fallback_dtype)
        if peak_tflops is None:
          raise KeyError(
              f"HardwareSpec for '{hw_spec.name}' is invalid: missing peak"
              f" TFLOPS for canonical fallback dtype '{fallback_dtype}'."
          )
        logging.warning(
            "Peak TFLOPS setup is missing for dtype '%s' on %s. "
            "Falling back to canonical '%s' peak TFLOPS (%.1f TFLOPS).",
            dtype,
            hw_spec.name,
            fallback_dtype,
            peak_tflops,
        )

      intensity = benchmark_instance.get_arithmetic_intensity()
      bw = hw_spec.peak_hbm_bandwidth_per_device
      hbm_ceiling_tflops = (intensity * bw) / 1000.0
      roofline_tflops = min(peak_tflops, hbm_ceiling_tflops)
      metrics["roofline_tflops_per_device"] = roofline_tflops
      metrics["roofline_bound_by"] = str(
          constants.ComputeBound.COMPUTE
          if peak_tflops <= hbm_ceiling_tflops
          else constants.ComputeBound.HBM
      )
      metrics["peak_tflops_per_device"] = peak_tflops
      metrics["peak_hbm_bandwidth_per_device_gb_s"] = bw
      for prefix in constants.TimingDomain:
        actual_tflops = metrics.get(f"{prefix}_tflops_per_device")
        if actual_tflops is not None and actual_tflops >= 0:
          compute_util = None
          hbm_util = None
          if peak_tflops > 0:
            compute_util = (actual_tflops / peak_tflops) * 100.0
            metrics[f"{prefix}_compute_utilization_pct"] = compute_util
          if intensity > 0:
            # The benchmark's modeled bytes over the TFLOPS' latency.
            hbm_bw = (actual_tflops * 1000.0) / intensity
            metrics[f"{prefix}_hbm_bandwidth_per_device_gb_s"] = hbm_bw
            if bw > 0:
              hbm_util = (hbm_bw / bw) * 100.0
              metrics[f"{prefix}_hbm_utilization_pct"] = hbm_util
          if compute_util is not None and hbm_util is not None:
            metrics[f"{prefix}_roofline_efficiency_pct"] = max(
                compute_util, hbm_util
            )
    return metrics

  if mode == constants.RooflineMode.NETWORK_ICI:
    peak_bw = benchmark_instance.get_peak_ici_bandwidth_per_chip()
    if peak_bw is None or peak_bw <= 0:
      return metrics
    metrics["peak_ici_bandwidth_per_chip_gb_s"] = peak_bw
    for prefix in constants.TimingDomain:
      actual_bw = metrics.get(f"{prefix}_bandwidth_per_chip_gb_s")
      if actual_bw is not None and actual_bw >= 0:
        metrics[f"{prefix}_roofline_efficiency_pct"] = (
            actual_bw / peak_bw
        ) * 100.0
    return metrics

  if mode == constants.RooflineMode.HOST_DEVICE_LINK:
    peak_bw = benchmark_instance.get_peak_host_link_bandwidth()
    if peak_bw is None or peak_bw <= 0:
      return metrics
    scope = constants.Scope(benchmark_instance.config.scope).value
    metrics[f"peak_link_bandwidth_per_{scope}_gb_s"] = peak_bw
    # Name the bounding link so the peak column is self-describing.
    metrics["roofline_bound_by"] = str(constants.TransferLink.PCIE)
    for prefix in constants.TimingDomain:
      actual_bw = metrics.get(f"{prefix}_bandwidth_per_{scope}_gb_s")
      if actual_bw is not None and actual_bw >= 0:
        metrics[f"{prefix}_roofline_efficiency_pct"] = (
            actual_bw / peak_bw
        ) * 100.0
    return metrics

  return metrics
