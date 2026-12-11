"""Unit tests for GemmChainedParams, make_chain_fn, GemmChainedBenchmark, GemmPulseParams, and GemmPulseBenchmark."""

import contextlib
import csv
import dataclasses
import json
import math
import os
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks.benchmarks import matmul
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import checksum
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import executor
from accelerator_microbenchmarks.core import profiler
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.tests import test_report_utils
import jax
import jax.numpy as jnp
import numpy as np

_NUM_CPU_DEVICES = 8

# Force multiple virtual CPU devices so shard_map and checksum consensus can be
# tested without TPUs. Must run before the JAX backend is initialized; JAX
# raises an error if the backend has already been initialized.
jax.config.update("jax_num_cpu_devices", _NUM_CPU_DEVICES)
# Set CPU backend for fast testing without TPU requirements
jax.config.update("jax_platform_name", "cpu")

# The dtypes GemmChainedParams lists for in_dtype / out_dtype: the floats with a
# checksummable (8/16/32-bit) width.
_CHAIN_DTYPE_NAMES = "bfloat16, float16, float32, float8_e4m3fn, float8_e5m2"


def _flip_bit(x, flat_index, bit):
  """Returns `x` with bit `bit` of element `flat_index` (row-major) flipped."""
  uint_dtype = checksum.get_bitcast_uint_dtype(x.dtype)
  u = jax.lax.bitcast_convert_type(x, uint_dtype).reshape(-1)
  u = u.at[flat_index].set(u[flat_index] ^ jnp.asarray(1 << bit, uint_dtype))
  return jax.lax.bitcast_convert_type(u.reshape(x.shape), x.dtype)


def _mesh(num_devices):
  return jax.sharding.Mesh(
      np.array(jax.devices()[:num_devices]), axis_names=("device",)
  )


def _with_device_fault(arr, mesh, device_index, flat_index=0, bit=0):
  """Returns `arr` with one bit flipped in its shard on one mesh device.

  JAX does not check that the shards of an array are consistent (e.g. that
  the replicas of a replicated array agree), so this simulates a single-bit
  fault on one device without any fault-injection code in the benchmark.

  Args:
    arr: Array with one shard on each mesh device.
    mesh: Mesh whose devices hold the shards.
    device_index: Position in `mesh.devices.flat` of the corrupted shard, or
      None to return `arr` unchanged.
    flat_index: Row-major element index to corrupt within the shard.
    bit: Bit to flip in that element.
  """
  if device_index is None:
    return arr
  shards = {s.device: s.data for s in arr.addressable_shards}
  bad_device = mesh.devices.flat[device_index]
  buffers = [
      _flip_bit(shards[d], flat_index, bit) if d == bad_device else shards[d]
      for d in mesh.devices.flat
  ]
  return jax.make_array_from_single_device_arrays(
      arr.shape, arr.sharding, buffers
  )


def _replicated_with_fault(x, mesh, device_index=None, flat_index=0, bit=0):
  """Builds a P()-replicated array whose copy on one mesh device is corrupted.

  See `_with_device_fault`; with `device_index=None` all replicas are
  identical.

  Returns:
    A `jax.Array` with `NamedSharding(mesh, P())`.
  """
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  return _with_device_fault(
      jax.device_put(jnp.asarray(x), sharding),
      mesh,
      device_index,
      flat_index,
      bit,
  )


def _reference_chain(x, b, steps, in_dtype, out_dtype):
  """Plain-JAX reference for `steps` chain steps (same formula as the chain)."""
  x = jnp.asarray(x).astype(out_dtype)
  for _ in range(steps):
    x = jnp.dot(x.astype(in_dtype), jnp.asarray(b)).astype(out_dtype)
  return x


class _CorruptedInputGemmChained(matmul.GemmChainedBenchmark):
  """Starts the chain from X_{start_step} with one optionally corrupted replica.

  `generate_inputs()` computes X_{start_step} with `_reference_chain` and
  replicates it (and B) to every mesh device, corrupting the copy of
  `operand` ("x" or "b") on mesh device `device_index`. Running the remaining
  `config.chain_length` steps is equivalent to a fault injected after step
  `start_step` of a longer chain on that device only.
  """

  def __init__(
      self,
      *args,
      start_step=0,
      operand="x",
      device_index=None,
      flat_index=0,
      bit=0,
      **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self._start_step = start_step
    self._operand = operand
    self._device_index = device_index
    self._flat_index = flat_index
    self._bit = bit

  def generate_inputs(self):
    x0, b = super().generate_inputs()
    b_host = np.asarray(b)
    xs = _reference_chain(
        np.asarray(x0),
        b_host,
        self._start_step,
        dtypes.parse_dtype(self.config.in_dtype),
        dtypes.parse_dtype(self.config.out_dtype),
    )
    x_bad = self._device_index if self._operand == "x" else None
    b_bad = self._device_index if self._operand == "b" else None
    return (
        _replicated_with_fault(
            xs, self.mesh, x_bad, self._flat_index, self._bit
        ),
        _replicated_with_fault(
            b_host, self.mesh, b_bad, self._flat_index, self._bit
        ),
    )


class _TransientFaultGemmChained(matmul.GemmChainedBenchmark):
  """Flips one bit of one device's final X in one timed run only.

  The fault is applied to the X that `post_run_processing` checksums, as if
  that device miscomputed the chain in that run only. Block `d` of X along
  axis 0 is the final X of mesh device `d` (see `matmul.make_chain_fn`).
  """

  def __init__(self, *args, fault_run, device_index, flat_index, bit, **kwargs):
    super().__init__(*args, **kwargs)
    self._fault_run = fault_run
    self._device_index = device_index
    self._flat_index = flat_index
    self._bit = bit

  def post_run_processing(self, outputs, run_index):
    if run_index == self._fault_run:
      outputs = _with_device_fault(
          outputs, self.mesh, self._device_index, self._flat_index, self._bit
      )
    super().post_run_processing(outputs, run_index)


class InputsFnTest(absltest.TestCase):
  """Tests for `make_inputs_fn` on simulated CPU devices."""

  def test_every_device_generates_its_own_replica(self):
    """Verifies X0 and B are generated by one program spanning the mesh.

    The program has no collectives, so no device receives another device's
    inputs, and every device holds an identical replica of the seeded
    X0 ~ N(0, 1) and B ~ N(0, 1) / sqrt(k).
    """
    num_devices, m, k, seed = 4, 8, 16, 3
    mesh = _mesh(num_devices)
    inputs_fn = matmul.make_inputs_fn(
        mesh, m=m, k=k, in_dtype=jnp.bfloat16, seed=seed
    )
    x0, b = inputs_fn()

    compiled_hlo = inputs_fn.lower().compile().as_text()
    for collective in (
        "all-gather",
        "all-reduce",
        "all-to-all",
        "collective-permute",
        "reduce-scatter",
    ):
      self.assertNotIn(collective, compiled_hlo)

    k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
    references = (
        jax.random.normal(k1, (m, k)),
        jax.random.normal(k2, (k, k)) / np.sqrt(k),
    )
    for arr, reference in zip((x0, b), references):
      self.assertEqual(arr.shape, reference.shape)
      self.assertEqual(arr.dtype, jnp.bfloat16)
      self.assertTrue(arr.sharding.is_fully_replicated)
      self.assertEqual(arr.sharding.device_set, set(mesh.devices.flat))
      replicas = [np.asarray(s.data) for s in arr.addressable_shards]
      self.assertLen(replicas, num_devices)
      for replica in replicas[1:]:
        np.testing.assert_array_equal(replica, replicas[0])
      # The reference is float32; X0 and B are rounded to bfloat16.
      np.testing.assert_allclose(
          replicas[0].astype(np.float32),
          np.asarray(reference, dtype=np.float32),
          rtol=1e-2,
          atol=1e-2,
      )


class ChainFnTest(absltest.TestCase):
  """Tests for `make_chain_fn` on simulated CPU devices."""

  def test_each_device_keeps_its_own_final_x(self):
    """Verifies the chain returns each device's own final X.

    Device `bad` gets a corrupted replica of X0, so only its block of X may
    differ from the other devices'.
    """
    num_devices, m, k, chain_length, bad = 4, 8, 16, 3, 2
    mesh = _mesh(num_devices)
    x0 = jax.random.normal(jax.random.PRNGKey(0), (m, k)).astype(jnp.bfloat16)
    b = (jax.random.normal(jax.random.PRNGKey(1), (k, k)) / 4.0).astype(
        jnp.bfloat16
    )
    chain_fn = matmul.make_chain_fn(
        mesh, chain_length, jnp.bfloat16, jnp.bfloat16
    )
    x = chain_fn(
        _replicated_with_fault(x0, mesh, device_index=bad, flat_index=3, bit=6),
        _replicated_with_fault(b, mesh),
    )

    self.assertEqual(x.shape, (num_devices * m, k))
    self.assertEqual(x.dtype, jnp.bfloat16)

    x_blocks = {s.device: np.asarray(s.data) for s in x.addressable_shards}
    healthy = x_blocks[mesh.devices.flat[0]]
    np.testing.assert_allclose(
        healthy.astype(np.float32),
        np.asarray(
            _reference_chain(x0, b, chain_length, jnp.bfloat16, jnp.bfloat16),
            dtype=np.float32,
        ),
        rtol=2e-2,
        atol=2e-2,
    )
    for d, device in enumerate(mesh.devices.flat):
      block = x_blocks[device]
      self.assertEqual(block.shape, (m, k))
      if d == bad:
        self.assertFalse(np.array_equal(block, healthy))
      else:
        np.testing.assert_array_equal(block, healthy)


class GemmChainedBenchmarkTest(parameterized.TestCase):
  """End-to-end unit tests for GemmChainedParams and GemmChainedBenchmark."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()
    self.addCleanup(self._platform_patcher.stop)
    self.mesh = _mesh(8)

  def _benchmark(self, cfg, cls=matmul.GemmChainedBenchmark, **kwargs):
    return cls(
        config=cfg,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mesh,
        **kwargs,
    )

  def _assert_one_diverging_device(
      self, metrics, device_index, healthy_checksum, failed_runs
  ):
    """Asserts only `device_index` diverges, in exactly `failed_runs`.

    Args:
      metrics: Metrics of a run on this test's single-host mesh.
      device_index: The only device expected to diverge.
      healthy_checksum: Checksum of a run without the fault.
      failed_runs: Expected timed runs in which `device_index` diverges.

    Returns:
      The `diverging_devices` entry of `device_index`.
    """
    self.assertTrue(metrics["all_devices_valid_checksum"])
    self.assertIs(metrics["intra_host_checksum_match"], False)
    self.assertIs(metrics["global_checksum_match"], False)
    self.assertEqual(metrics["checksum"], healthy_checksum)
    (div,) = metrics["diverging_devices"]
    self.assertEqual(div["device_id"], device_index)
    self.assertEqual(div["process_index"], 0)
    self.assertEqual(div["consensus"], healthy_checksum)
    self.assertEqual([f["run"] for f in div["failed_runs"]], failed_runs)
    for f in div["failed_runs"]:
      self.assertNotEqual(f["checksum"], healthy_checksum)
    return div

  @parameterized.named_parameters(
      ("m", "m", 0, 1),
      ("k", "k", 0, 1),
      ("seed", "seed", -1, 0),
      ("chain_length", "chain_length", 0, 1),
  )
  def test_params_out_of_range_values_raise_error(self, field, value, bound):
    """Verifies the bounds declared on GemmChainedParams fields."""
    with self.assertRaisesRegex(ValueError, f"{field} must be >= {bound}"):
      matmul.GemmChainedParams(**{field: value})

  @parameterized.named_parameters(
      ("int8_in", {"in_dtype": "int8"}, "in_dtype", "int8"),
      ("int8_out", {"out_dtype": "int8"}, "out_dtype", "int8"),
      ("int4_in", {"in_dtype": "int4"}, "in_dtype", "int4"),
  )
  def test_params_reject_non_float_dtypes(self, dtype_kwargs, field, dtype):
    """Verifies integer (incl. sub-byte) dtypes are rejected."""
    with self.assertRaisesRegex(
        ValueError,
        rf"^{field}: Unsupported dtype '{dtype}'\. Supported dtypes for"
        rf" {field}: {_CHAIN_DTYPE_NAMES}$",
    ):
      matmul.GemmChainedParams(m=128, k=128, **dtype_kwargs)

  @parameterized.named_parameters(
      ("float64_in", {"in_dtype": "float64"}, "in_dtype", "float64"),
      ("float64_out", {"out_dtype": "float64"}, "out_dtype", "float64"),
      (
          "float4_e2m1fn_in",
          {"in_dtype": "float4_e2m1fn"},
          "in_dtype",
          "float4_e2m1fn",
      ),
  )
  def test_params_reject_unsupported_width_dtypes(
      self, dtype_kwargs, field, dtype
  ):
    """Verifies float dtypes the checksum cannot handle are not allowed."""
    # With x64 off, float64 fails the x64 check before DTYPE_CONSTRAINTS.
    with jax.enable_x64(True), self.assertRaisesRegex(
        ValueError,
        rf"^{field}: Unsupported dtype '{dtype}'\. Supported dtypes for"
        rf" {field}: {_CHAIN_DTYPE_NAMES}$",
    ):
      matmul.GemmChainedParams(m=128, k=128, **dtype_kwargs)

  @parameterized.named_parameters(
      ("bfloat16", "bfloat16", "bfloat16"),
      ("float32", "float32", "float32"),
      ("float16", "float16", "float16"),
      ("fp8_to_bf16", "float8_e4m3fn", "bfloat16"),
  )
  def test_params_accept_supported_float_dtypes(self, in_dtype, out_dtype):
    """Verifies 8/16/32-bit floating-point dtypes are accepted."""
    cfg = matmul.GemmChainedParams(
        m=128, k=128, in_dtype=in_dtype, out_dtype=out_dtype
    )
    self.assertEqual((cfg.in_dtype, cfg.out_dtype), (in_dtype, out_dtype))

  def test_params_require_zero_min_duration_s(self):
    """Verifies min_duration_s must be 0, so every host runs num_runs runs."""
    self.assertEqual(matmul.GemmChainedParams().min_duration_s, 0.0)
    with self.assertRaisesRegex(ValueError, "min_duration_s must be <= 0.0"):
      matmul.GemmChainedParams(min_duration_s=1.0)
    # The overriding field keeps its inherited place, so the CLI flags and the
    # summary.csv columns keep their order.
    base_fields = [f.name for f in dataclasses.fields(base.BaseBenchmarkParams)]
    fields = [f.name for f in dataclasses.fields(matmul.GemmChainedParams)]
    self.assertEqual(fields[: len(base_fields)], base_fields)

  def test_flops_bytes_tflops_and_run_identifier(self):
    """Verifies FLOPs, bytes and TFLOPs cover the whole chain; the run id."""
    chain_length, m, k = 5, 32, 64
    cfg = matmul.GemmChainedParams(
        m=m,
        k=k,
        in_dtype="bfloat16",
        out_dtype="float32",
        chain_length=chain_length,
    )
    bm = self._benchmark(cfg)
    chain_flops = chain_length * 2 * m * k * k
    self.assertEqual(bm.get_total_flops(), float(chain_flops))
    # bytes per step = 32*64*2 (A) + 64*64*2 (B) + 32*64*4 (Out) = 20480
    self.assertEqual(bm.get_total_bytes(), chain_length * 20480.0)
    self.assertAlmostEqual(
        bm.get_arithmetic_intensity(), (2 * m * k * k) / 20480.0
    )
    # TFLOPs divide the whole chain's FLOPs by the per-chain latency.
    latency_ms = 2.0
    metrics = bm.calculate_throughput_metrics(
        latency_ms=latency_ms, prefix=constants.TimingDomain.WALL_CLOCK
    )
    self.assertAlmostEqual(
        metrics["wall_clock_tflops_per_device"],
        chain_flops / (latency_ms / 1e3) / 1e12,
    )
    self.assertEqual(
        bm.get_run_identifier(), "m_32_k_64_bfloat16_to_float32_chain_5"
    )

  def test_compute_roofline_uses_in_dtype(self):
    """Verifies the compute roofline looks up peak TFLOPS by in_dtype."""
    bm = self._benchmark(
        matmul.GemmChainedParams(
            m=16, k=16, in_dtype="float8_e4m3fn", out_dtype="bfloat16"
        )
    )
    self.assertEqual(bm.roofline_mode, constants.RooflineMode.COMPUTE)
    self.assertEqual(bm.get_compute_dtype(), "float8_e4m3fn")

  def test_zero_latency_throughput_metrics(self):
    """Verifies a zero latency yields inf TFLOPS instead of dividing by zero."""
    bm = self._benchmark(matmul.GemmChainedParams(m=16, k=16))
    metrics = bm.calculate_throughput_metrics(
        latency_ms=0.0, prefix=constants.TimingDomain.WALL_CLOCK
    )
    self.assertEqual(metrics["wall_clock_tflops_per_device"], float("inf"))

  def test_uninitialized_hooks_raise_value_error(self):
    """Verifies the timed and checksum hooks raise ValueError before setup."""
    bm = self._benchmark(matmul.GemmChainedParams(m=16, k=16))
    with self.assertRaisesRegex(ValueError, "JIT function not initialized."):
      bm.run_op()
    with self.assertRaisesRegex(
        ValueError, "Checksum function not initialized."
    ):
      bm.post_run_processing(None, 0)

  @parameterized.named_parameters(
      ("bfloat16", "bfloat16", "bfloat16"),
      ("fp8_to_bf16", "float8_e4m3fn", "bfloat16"),
  )
  def test_healthy_8_device_run_and_rerun_stability(self, in_dtype, out_dtype):
    """Verifies a healthy run matches across all devices and across reruns."""
    params = dict(
        m=16,
        k=16,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
        chain_length=4,
        warmup_tries=1,
        num_runs=2,
    )
    m1 = (
        self._benchmark(matmul.GemmChainedParams(seed=42, **params))
        .run()
        .metrics
    )

    self.assertTrue(m1["all_devices_valid_checksum"])
    self.assertTrue(m1["intra_host_checksum_match"])
    self.assertTrue(m1["global_checksum_match"])
    self.assertEqual(m1["diverging_devices"], [])
    self.assertTrue(m1["checksum"].startswith("0x"))
    self.assertLen(m1["device_checksums"], 8)
    for idx, entry in enumerate(m1["device_checksums"]):
      self.assertEqual(entry["device_id"], idx)
      self.assertEqual(entry["checksum"], m1["checksum"])
      self.assertIsNone(entry["coords"])
      self.assertIsNone(entry["core_on_chip"])

    # Rerun with identical config produces the exact same checksum
    m2 = (
        self._benchmark(matmul.GemmChainedParams(seed=42, **params))
        .run()
        .metrics
    )
    self.assertEqual(m2["checksum"], m1["checksum"])

    # Rerun with different seed produces a different checksum
    m3 = (
        self._benchmark(matmul.GemmChainedParams(seed=99, **params))
        .run()
        .metrics
    )
    self.assertNotEqual(m3["checksum"], m1["checksum"])

  @parameterized.named_parameters(
      # (operand, start_step, device_index, flat_index, bit)
      ("x_at_first_step", "x", 0, 5, 3, 6),
      ("x_before_last_step", "x", 3, 5, 3, 6),
      ("b_corrupted_weight", "b", 0, 2, 7, 6),
  )
  def test_single_bit_fault_on_one_device_identifies_diverging_device(
      self, operand, start_step, device_index, flat_index, bit
  ):
    """Verifies a 1-bit fault on one device's replica flags only that device.

    The fault is injected by giving one device a corrupted copy of X (at chain
    step `start_step`) or of B; the benchmark itself has no fault hooks.
    """
    total_chain_length = 4
    cfg = matmul.GemmChainedParams(
        m=16,
        k=16,
        in_dtype="bfloat16",
        out_dtype="bfloat16",
        chain_length=total_chain_length - start_step,
        seed=7,
        warmup_tries=1,
        num_runs=2,
    )
    common = dict(
        cls=_CorruptedInputGemmChained,
        start_step=start_step,
        operand=operand,
        flat_index=flat_index,
        bit=bit,
    )
    healthy_checksum = (
        self._benchmark(cfg, device_index=None, **common)
        .run()
        .metrics["checksum"]
    )
    if start_step == 0:
      # Sanity check: the test subclass reproduces the production benchmark.
      self.assertEqual(
          self._benchmark(cfg).run().metrics["checksum"], healthy_checksum
      )

    fm = self._benchmark(cfg, device_index=device_index, **common).run().metrics

    # The corrupted replica makes every timed run fail the same way.
    div = self._assert_one_diverging_device(
        fm, device_index, healthy_checksum, failed_runs=[0, 1]
    )
    (bad_checksum,) = {f["checksum"] for f in div["failed_runs"]}

    # All other 7 devices in device_checksums must match healthy_checksum
    for entry in fm["device_checksums"]:
      if entry["device_id"] == device_index:
        self.assertEqual(entry["checksum"], bad_checksum)
      else:
        self.assertEqual(entry["checksum"], healthy_checksum)

  @parameterized.named_parameters(
      ("first_run", 0),
      ("last_run", 2),
  )
  def test_transient_fault_in_one_timed_run_flags_that_device_and_run(
      self, fault_run
  ):
    """Verifies a 1-bit fault in one timed run of one device is caught.

    Earlier runs used to go unchecked, as only the last run was checksummed.
    """
    device_index = 5
    cfg = matmul.GemmChainedParams(
        m=16, k=16, chain_length=4, seed=7, warmup_tries=1, num_runs=3
    )
    healthy_checksum = self._benchmark(cfg).run().metrics["checksum"]

    fm = (
        self._benchmark(
            cfg,
            cls=_TransientFaultGemmChained,
            fault_run=fault_run,
            device_index=device_index,
            flat_index=3,
            bit=6,
        )
        .run()
        .metrics
    )

    self._assert_one_diverging_device(
        fm, device_index, healthy_checksum, failed_runs=[fault_run]
    )
    # The device's other runs are healthy, so its own checksum is too.
    for entry in fm["device_checksums"]:
      self.assertEqual(entry["checksum"], healthy_checksum)

  def test_checksums_every_timed_run_and_gathers_after_the_loop(self):
    """Verifies one checksum per timed run and one gather after the loop."""
    m, k, num_runs = 16, 16, 3
    bm = self._benchmark(
        matmul.GemmChainedParams(
            m=m, k=k, chain_length=2, warmup_tries=2, num_runs=num_runs
        )
    )
    bm.setup()
    inputs = bm.generate_inputs()
    # The timed op returns every device's final X, not its checksum.
    x = bm.run_op(*inputs)
    self.assertEqual(x.shape, (_NUM_CPU_DEVICES * m, k))
    self.assertEqual(x.dtype, jnp.bfloat16)

    with mock.patch.object(
        bm,
        "_checksum_fn",
        wraps=bm._checksum_fn,  # pylint: disable=protected-access
    ) as spy_checksum, mock.patch.object(
        checksum.multihost_utils,
        "process_allgather",
        wraps=checksum.multihost_utils.process_allgather,
    ) as spy_gather:
      bm.executor.run_warmup(inputs)
      self.assertEqual(spy_checksum.call_count, 0)
      bm.executor.execute(inputs, local_xprof_dir=None)
      # One checksum per timed run, and no collective during the timed loop.
      self.assertEqual(spy_checksum.call_count, num_runs)
      self.assertEqual(spy_gather.call_count, 0)
      metrics = bm.calculate_metrics([1.0] * num_runs)
      # The rows of every run, gathered once.
      spy_gather.assert_called_once()
      self.assertEqual(spy_checksum.call_count, num_runs)
    self.assertIs(metrics["global_checksum_match"], True)
    self.assertEqual(metrics["diverging_devices"], [])

  def test_schema_coverage_and_report_output_files(self):
    """Verifies REPORT_SCHEMA and summary.csv / detailed.json output."""
    bm = self._benchmark(
        matmul.GemmChainedParams(
            m=16, k=16, chain_length=2, warmup_tries=1, num_runs=1
        )
    )
    bm.setup()
    inputs = bm.generate_inputs()
    bm.run_op(*inputs)

    self.assertEqual(
        [col for col, _ in matmul.GemmChainedBenchmark.REPORT_SCHEMA],
        [
            "in_dtype",
            "out_dtype",
            "m",
            "k",
            "chain_length",
            "all_devices_valid_checksum",
            "intra_host_checksum_match",
            "global_checksum_match",
            "total_flops",
            "wall_clock_p50_ms",
            "wall_clock_tflops_per_chip",
            "xprof_p50_ms",
            "xprof_tflops_per_chip",
        ],
    )
    test_report_utils.assert_schema_matches_output(
        self,
        bm,
        ignored_keys={
            # Checksum fields too wide for the console table.
            checksum.CHECKSUM,
            checksum.DEVICE_CHECKSUMS,
            checksum.DIVERGING_DEVICES,
        },
    )

    res = bm.run()
    latency_s = res.metrics["wall_clock_p50_ms"] / 1000.0
    self.assertTrue(
        math.isclose(
            res.metrics["wall_clock_hbm_bandwidth_per_device_gb_s"],
            bm.get_total_bytes() / latency_s / 1e9,
            rel_tol=1e-9,
        )
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      report.report_results([res], output_dir=tmpdir, print_table=True)
      with open(os.path.join(tmpdir, "detailed.json"), "r") as f:
        detailed = json.load(f)
      self.assertLen(detailed, 1)
      for key in checksum.CHECKSUM_METRIC_KEYS:
        self.assertIn(key, detailed[0]["metrics"])
      self.assertIsInstance(detailed[0]["metrics"]["device_checksums"], list)
      self.assertIsInstance(detailed[0]["metrics"]["diverging_devices"], list)

      with open(os.path.join(tmpdir, "summary.csv"), "r") as f:
        csv_rows = list(csv.DictReader(f))
      self.assertLen(csv_rows, 1)
      for key in checksum.CHECKSUM_METRIC_KEYS:
        self.assertIn(key, csv_rows[0])
      self.assertEqual(csv_rows[0]["checksum"], res.metrics["checksum"])
      self.assertEqual(csv_rows[0]["all_devices_valid_checksum"], "True")
      self.assertEqual(csv_rows[0]["intra_host_checksum_match"], "True")
      self.assertEqual(csv_rows[0]["global_checksum_match"], "True")
      self.assertEqual(csv_rows[0]["diverging_devices"], "[]")
      self.assertTrue(csv_rows[0]["device_checksums"].startswith("[{"))
      for key in (
          "peak_tflops_per_device",
          "wall_clock_compute_utilization_pct",
          "wall_clock_hbm_bandwidth_per_device_gb_s",
          "wall_clock_hbm_utilization_pct",
      ):
        self.assertIn(key, detailed[0]["metrics"])
        self.assertIn(key, csv_rows[0])


class GemmPulseBenchmarkTest(parameterized.TestCase):
  """Unit tests for GemmPulseParams and GemmPulseBenchmark."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()
    self.addCleanup(self._platform_patcher.stop)
    self.mock_load_trace, self.mock_print = (
        test_report_utils.patch_xprof_trace_loading(self)
    )
    self.mesh = _mesh(8)

  def _run_pulse(
      self,
      cfg: matmul.GemmPulseParams,
      bench_cls: type[matmul.GemmPulseBenchmark] = matmul.GemmPulseBenchmark,
  ) -> tuple[matmul.GemmPulseBenchmark, base.BenchmarkResult, mock.MagicMock]:
    """Runs GemmPulseBenchmark with stubbed XProf trace loading."""

    @contextlib.contextmanager
    def fake_trace(trace_dir, **_kwargs):
      del trace_dir
      yield

    tmpdir = self.create_tempdir().full_path
    bm = bench_cls(
        config=cfg,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mesh,
        xprof_config=base.XprofConfig(xprof_timing=True, xprof_dir=tmpdir),
    )
    with (
        mock.patch("jax.profiler.trace", side_effect=fake_trace),
        mock.patch("time.sleep") as mock_sleep,
        mock.patch.object(
            profiler.XprofTrace,
            "device_step_durations_ms",
            autospec=True,
            side_effect=(
                lambda trace, *_a, **_kw: [0.4]
                if trace.trace_dir.endswith("pre_soaking_window")
                else [0.8]
            ),
        ),
        mock.patch(
            "accelerator_microbenchmarks.core.profiler.upload_xprof_trace",
            return_value=None,
        ),
    ):
      res = bm.run()
    return bm, res, mock_sleep

  def test_registration_defaults_and_validation(self):
    """Verifies registration, defaults, and pulse parameter validation."""
    self.assertIs(
        registry.benchmark_registry.get_benchmark("gemm_pulse"),
        matmul.GemmPulseBenchmark,
    )

    default_cfg = matmul.GemmPulseParams()
    self.assertEqual(default_cfg.num_cycles, 10)
    self.assertEqual(default_cfg.idle_s, 0.05)
    self.assertEqual(default_cfg.min_duration_s, 0.0)
    self.assertEqual(default_cfg.chain_length, 1)
    self.assertTrue(default_cfg.enable_checksum)
    self.assertNotIn("samples_per_run", dataclasses.asdict(default_cfg))

    cfg_two_cycles = matmul.GemmPulseParams(min_duration_s=1.0, num_cycles=2)
    self.assertEqual(cfg_two_cycles.min_duration_s, 1.0)
    self.assertEqual(cfg_two_cycles.num_cycles, 2)

    with self.assertRaisesRegex(
        ValueError,
        "num_cycles must be >= 2",
    ):
      matmul.GemmPulseParams(num_cycles=1)

    with self.assertRaisesRegex(
        ValueError,
        rf"^in_dtype: Unsupported dtype 'float4_e2m1fn'\. Supported dtypes"
        rf" for in_dtype: {_CHAIN_DTYPE_NAMES}$",
    ):
      matmul.GemmPulseParams(in_dtype="float4_e2m1fn", enable_checksum=False)

    bm = matmul.GemmPulseBenchmark(
        config=matmul.GemmPulseParams(
            m=16, k=16, chain_length=3, num_cycles=4, idle_s=0.02
        ),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mesh,
    )
    self.assertIsInstance(bm.executor, executor.PulseRunExecutor)
    self.assertEqual(bm.executor.run_ops_per_window, 1)
    self.assertEqual(
        bm.get_run_identifier(),
        "m_16_k_16_bfloat16_to_bfloat16_chain_3_cycles_4_idle_0.02_dur_0.0_checksum_True",
    )

  def test_end_to_end_pulse_checksum_and_fault_detection(self):
    """Verifies per-window checksums, fault detection, and schema coverage."""
    cfg = matmul.GemmPulseParams(
        m=16,
        k=16,
        chain_length=3,
        warmup_tries=1,
        num_cycles=4,
        idle_s=0.01,
        seed=11,
    )
    bm, res, mock_sleep = self._run_pulse(cfg)
    self.assertEqual(mock_sleep.call_count, 3)
    test_report_utils.assert_schema_matches_output(
        self,
        bm,
        ignored_keys={
            checksum.CHECKSUM,
            checksum.DEVICE_CHECKSUMS,
            checksum.DIVERGING_DEVICES,
        },
    )

    self.assertLen(bm._local_runs, 4)  # pylint: disable=protected-access
    self.assertEqual(res.metrics["actual_runs"], 4)
    self.assertTrue(res.metrics["all_devices_valid_checksum"])
    self.assertTrue(res.metrics["intra_host_checksum_match"])
    self.assertTrue(res.metrics["global_checksum_match"])
    self.assertEqual(res.metrics["diverging_devices"], [])
    for key in (
        constants.WALL_CLOCK_PRE_SOAKING_TFLOPS_PER_DEVICE,
        constants.WALL_CLOCK_POST_SOAKING_TFLOPS_PER_DEVICE,
        constants.XPROF_PRE_SOAKING_TFLOPS_PER_DEVICE,
        constants.XPROF_POST_SOAKING_TFLOPS_PER_DEVICE,
    ):
      self.assertIsNotNone(res.metrics[key])

    class _TransientFaultGemmPulse(matmul.GemmPulseBenchmark):

      def post_run_processing(self, outputs, run_index):
        if run_index == 2:
          outputs = _with_device_fault(
              outputs, self.mesh, device_index=3, flat_index=1, bit=5
          )
        super().post_run_processing(outputs, run_index)

    _, fault_res, _ = self._run_pulse(cfg, bench_cls=_TransientFaultGemmPulse)
    self.assertTrue(fault_res.metrics["all_devices_valid_checksum"])
    self.assertFalse(fault_res.metrics["intra_host_checksum_match"])
    self.assertFalse(fault_res.metrics["global_checksum_match"])
    (div,) = fault_res.metrics["diverging_devices"]
    self.assertEqual(div["device_id"], 3)
    self.assertEqual([f["run"] for f in div["failed_runs"]], [2])

  def test_end_to_end_pulse_with_min_duration_s(self):
    """Verifies middle soaking phase extends pulse cycles when min_duration_s > 0.0."""
    cfg = matmul.GemmPulseParams(
        m=16,
        k=16,
        chain_length=2,
        warmup_tries=1,
        min_duration_s=0.01,
        num_cycles=2,
        idle_s=0.01,
        seed=13,
    )
    bm, res, mock_sleep = self._run_pulse(cfg)
    self.assertGreaterEqual(res.metrics["actual_runs"], 3)
    self.assertEqual(mock_sleep.call_count, res.metrics["actual_runs"] - 1)
    self.assertLen(
        bm._local_runs, res.metrics["actual_runs"]  # pylint: disable=protected-access
    )
    self.assertTrue(res.metrics["all_devices_valid_checksum"])
    self.assertTrue(res.metrics["intra_host_checksum_match"])
    self.assertTrue(res.metrics["global_checksum_match"])
    self.assertEqual(res.metrics["diverging_devices"], [])

  def test_enable_checksum_false_skips_checksum(self):
    """Verifies enable_checksum=False skips checksum readback and gather."""
    cfg = matmul.GemmPulseParams(
        m=16,
        k=16,
        chain_length=2,
        warmup_tries=1,
        num_cycles=3,
        idle_s=0.01,
        enable_checksum=False,
    )
    with (
        mock.patch.object(
            checksum,
            "checksum_local_rows",
            wraps=checksum.checksum_local_rows,
        ) as spy_local_rows,
        mock.patch.object(
            checksum,
            "gather_and_compare_checksums",
            wraps=checksum.gather_and_compare_checksums,
        ) as spy_gather,
    ):
      bm, res, _ = self._run_pulse(cfg)
    spy_local_rows.assert_not_called()
    spy_gather.assert_not_called()

    self.assertEmpty(bm._local_runs)  # pylint: disable=protected-access
    self.assertEqual(res.metrics["actual_runs"], 3)
    for key in checksum.CHECKSUM_METRIC_KEYS:
      self.assertNotIn(key, res.metrics)
    rendered_report = report.generate_benchmark_report(
        report.results_to_dataframe([res])
    )
    self.assertIn("GemmPulseBenchmark", rendered_report)


if __name__ == "__main__":
  absltest.main()
