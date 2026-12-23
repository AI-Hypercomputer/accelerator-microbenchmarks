"""Test for collective benchmarks."""

import argparse
import dataclasses
import gzip
import io
import itertools
import json
import math
import os
from typing import Any, Sequence
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from accelerator_microbenchmarks import cli
from accelerator_microbenchmarks.benchmarks import collectives
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import profiler
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.tests import test_report_utils
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np


_ALL_CPU_DEVICES: tuple[jax.Device, ...] = ()


def setUpModule():  # pylint: disable=invalid-name
  global _ALL_CPU_DEVICES
  # Force 5 CPU devices so DCN tests can form 2..5-slice meshes while
  # CollectivesBenchmarkTest.setUp() scopes existing ICI tests to 4 devices.
  os.environ["XLA_FLAGS"] = (
      os.environ.get("XLA_FLAGS", "")
      + " --xla_force_host_platform_device_count=5"
  )
  # Set CPU backend for fast testing without TPU requirements
  jax.config.update("jax_platform_name", "cpu")
  _ALL_CPU_DEVICES = tuple(jax.devices())


_ALL_DIMS_GE_4 = system.WraparoundRule.ALL_DIMS_GE_4
_PER_DIM_GE_16 = system.WraparoundRule.PER_DIM_GE_16
_NO_WRAP = system.WraparoundRule.NONE
_LINK_BW = 100.0


def _box_coords(dims: Sequence[int]) -> list[tuple[int, ...]]:
  """Returns the chip coordinates of a solid box starting at the origin."""
  return list(itertools.product(*(range(d) for d in dims)))


def _geometry(
    rank: int,
    k: int,
    group_dims: Sequence[int],
    topology_dims: Sequence[int],
    rule: system.WraparoundRule,
) -> collectives.IciReplicaGroupGeometry:
  return collectives.IciReplicaGroupGeometry.from_chip_coords(
      rank=rank,
      devices_per_chip_in_group=k,
      group_chip_coords=_box_coords(group_dims),
      topology_dims=topology_dims,
      wraparound_rule=rule,
  )


def _peak(
    rank: int,
    k: int,
    group_dims: Sequence[int],
    topology_dims: Sequence[int],
    rule: system.WraparoundRule,
) -> float:
  return collectives.all_to_all_peak_bandwidth_per_chip_gb_s(
      _geometry(rank, k, group_dims, topology_dims, rule), _LINK_BW
  )


def _link_count_peak(
    group_dims: Sequence[int],
    topology_dims: Sequence[int],
    rule: system.WraparoundRule,
    k: int = 1,
) -> float:
  return collectives.link_count_peak_bandwidth_per_chip_gb_s(
      _geometry(math.prod(group_dims) * k, k, group_dims, topology_dims, rule),
      _LINK_BW,
  )


_COLLECTIVES_IGNORED_KEYS: frozenset[str] = frozenset({
    "transfer_size_per_chip_mib",
    "transfer_size_per_device_mib",
    "replica_group_type",
    "replica_group_rank",
    "requested_matrix_dim",
})

# Default and metadata of every collective param field, keyed by field name.
# Compared by name only, so it does not pin the dataclass field order.
_HEAD_FIELD_SPEC: dict[str, tuple[object, dict[str, object]]] = {
    "warmup_tries": (
        10,
        {"min": 0, "help": "Number of warmup iterations before measurement."},
    ),
    "num_runs": (
        10,
        {"min": 0, "help": "Number of measurement iterations."},
    ),
    "min_duration_s": (
        0.0,
        {
            "min": 0.0,
            "help": (
                "Minimum measurement duration in seconds. Also runs warmup for"
                " at least min_duration_s / 5 (capped at 1.0s)."
            ),
        },
    ),
    "dtype": (
        "bfloat16",
        {
            "help": "Data type for tensor operations (e.g. bfloat16, float32).",
            "dtype": True,
        },
    ),
    "matrix_dim": (
        1024,
        {
            "min": 1,
            "help": (
                "Leading dimension of the replicated per-device input"
                " (matrix_dim, sublane_count, 128). Ops that split it across"
                " the replica group floor it to a multiple of the group size."
            ),
        },
    ),
    "seed": (
        0,
        {"min": 0, "help": "Random seed for tensor initialization."},
    ),
    "mesh_shape": (
        None,
        {"help": "Logical TPU mesh shape string (e.g. '2x4x4', '2x2x1')."},
    ),
    "device_placement": (
        collectives.DevicePlacement.MESH_UTILS,
        {
            "help": (
                "Mesh device placement: 'mesh_utils' (topology-aware) or"
                " 'id_sorted' (sorted by device id)."
            )
        },
    ),
    "sharding_strategy": (
        None,
        {
            "help": (
                "Device axis sharding strategy string (e.g. '2x2x2', '2x2x1')."
            )
        },
    ),
    "reduce_op": (
        collectives.ReduceOp.SUM,
        {"help": "Reduction operation."},
    ),
}


@dataclasses.dataclass
class _MockTpuDevice:
  id: int
  core_on_chip: int
  coords: tuple[int, ...] | None = None
  slice_index: int = 0


def _mock_tpu7x_devices(
    topology: tuple[int, int, int],
    cores: tuple[int, ...] = (0, 1),
    slice_index: int = 0,
) -> list[_MockTpuDevice]:
  """Returns mock TPU7x devices (2 cores per chip) for a chip-level topology."""
  chip_coords = itertools.product(*(range(d) for d in topology))
  return [
      _MockTpuDevice(
          id=2 * chip + core,
          core_on_chip=core,
          coords=coords,
          slice_index=slice_index,
      )
      for chip, coords in enumerate(chip_coords)
      for core in cores
  ]


# DCN benchmarks and their configs, for tests of the shared DCN base.
_DCN_BENCHMARKS: tuple[tuple[str, type[Any], type[Any]], ...] = (
    (
        "dcn_all_reduce",
        collectives.DcnAllReduceBenchmark,
        collectives.DcnAllReduceParams,
    ),
    (
        "dcn_all_gather",
        collectives.DcnAllGatherBenchmark,
        collectives.DcnCollectivesParams,
    ),
    (
        "dcn_all_to_all",
        collectives.DcnAllToAllBenchmark,
        collectives.DcnCollectivesParams,
    ),
)


def _setup_on_dcn_mesh(
    bm: collectives.DcnCollectiveBenchmark,
    num_slices: int,
    extra_coords: tuple[int, ...] = (0, 0),
    cores_per_chip: int = 2,
) -> None:
  """Runs bm.setup() with CPU devices split evenly into num_slices slices.

  Uses `len(_ALL_CPU_DEVICES) // num_slices` devices per slice (2 per slice
  for 2 slices, 1 per slice for 3..5 slices). The mocked devices pass the DCN
  slice checks in setup(), and the patched Mesh returns a real ("dcn", "ici")
  CPU mesh so the jitted op can run.

  Args:
    bm: DCN benchmark to set up.
    num_slices: Number of slices to split the CPU devices into.
    extra_coords: Remaining chip coordinates beyond axis 0.
    cores_per_chip: Number of cores per chip on the mocked devices.
  """
  devices_per_slice = len(_ALL_CPU_DEVICES) // num_slices
  total_devices = num_slices * devices_per_slice
  dcn_mesh = jax.sharding.Mesh(
      np.array(_ALL_CPU_DEVICES[:total_devices]).reshape(
          (num_slices, devices_per_slice)
      ),
      ("dcn", "ici"),
  )
  mock_devices = [
      mock.Mock(
          id=i,
          coords=(i // cores_per_chip, *extra_coords),
          core_on_chip=i % cores_per_chip,
          slice_index=i // devices_per_slice,
      )
      for i in range(total_devices)
  ]
  with (
      mock.patch.object(jax, "devices", return_value=mock_devices),
      mock.patch.object(jax.sharding, "Mesh", return_value=dcn_mesh),
  ):
    bm.setup()


class CollectivesBenchmarkTest(parameterized.TestCase):
  """Unit tests for collectives.py."""

  def setUp(self):
    super().setUp()
    default_devices = list(_ALL_CPU_DEVICES[:4])
    self.enter_context(
        mock.patch.object(jax, "devices", return_value=default_devices)
    )
    self.enter_context(
        mock.patch.object(jax, "local_devices", return_value=default_devices)
    )
    self.enter_context(mock.patch.object(jax, "device_count", return_value=4))
    self.enter_context(
        mock.patch.object(jax, "local_device_count", return_value=4)
    )
    # Create a dummy mesh for testing on CPU
    self.mock_mesh = jax.sharding.Mesh(
        np.array(default_devices), axis_names=("device",)
    )
    # CPU devices lack core_on_chip, so tag each first replica group device
    # with id % 2 (TPU7x device ids are 2 * chip + core).
    bm_cls = collectives.BaseCollectiveBenchmark
    get_devices = bm_cls._get_first_replica_group_devices  # pylint: disable=protected-access
    self.enter_context(
        mock.patch.object(
            bm_cls,
            "_get_first_replica_group_devices",
            autospec=True,
            side_effect=lambda bm: [
                _MockTpuDevice(id=d.id, core_on_chip=d.id % 2)
                for d in get_devices(bm)
            ],
        )
    )

  def test_all_reduce_registered(self):
    """Verify that all_reduce is correctly registered."""
    bm_class = registry.benchmark_registry.get_benchmark("all_reduce")
    self.assertEqual(bm_class, collectives.AllReduceBenchmark)
    self.assertEqual(bm_class.Config, collectives.AllReduceParams)

  @parameterized.parameters("complex64", "bool")
  def test_reduction_collectives_dtype_raises_error(self, dtype):
    """Verify all-reduce/reduce-scatter reject complex64/bool, unlike others."""
    collectives.IciCollectivesParams(dtype=dtype)
    collectives.AllReduceParams(dtype="int8")
    collectives.ReduceScatterParams(dtype="int8")
    for params_cls in (
        collectives.AllReduceParams,
        collectives.DcnAllReduceParams,
        collectives.ReduceScatterParams,
    ):
      with self.assertRaisesRegex(
          ValueError,
          rf"^dtype: Unsupported dtype '{dtype}'\. Supported dtypes for dtype:",
      ):
        params_cls(dtype=dtype)

  def test_all_reduce_invalid_op_raises_error(self):
    """Verify that invalid reduce_op raises ValueError at initialization."""
    params = {
        "matrix_dim": 64,
        "dtype": "bfloat16",
        "reduce_op": "invalid_op",
    }
    with self.assertRaisesRegex(ValueError, "Invalid reduce_op 'invalid_op'"):
      collectives.AllReduceParams(**params)

  def test_all_reduce_get_run_identifier(self):
    """Verify get_run_identifier returns dim_1024_op_max format."""
    params = {
        "matrix_dim": 1024,
        "reduce_op": "max",
    }
    config = collectives.AllReduceParams(**params)
    bm = collectives.AllReduceBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC, mesh=self.mock_mesh
    )
    self.assertEqual(bm.get_run_identifier(), "dim_1024_op_max")

  def test_dcn_all_reduce_registered(self):
    """Verify that dcn_all_reduce is correctly registered with DcnAllReduceParams."""
    bm_class = registry.benchmark_registry.get_benchmark("dcn_all_reduce")
    self.assertEqual(bm_class, collectives.DcnAllReduceBenchmark)
    self.assertEqual(bm_class.Config, collectives.DcnAllReduceParams)

  def test_dcn_all_gather_registered(self):
    """Verify dcn_all_gather is registered with DcnCollectivesParams."""
    bm_class = registry.benchmark_registry.get_benchmark("dcn_all_gather")
    self.assertEqual(bm_class, collectives.DcnAllGatherBenchmark)
    self.assertEqual(bm_class.Config, collectives.DcnCollectivesParams)

  def test_all_gather_registered(self):
    """Verify that the benchmark is correctly registered."""
    bm_class = registry.benchmark_registry.get_benchmark("all_gather")
    self.assertEqual(bm_class, collectives.AllGatherBenchmark)
    self.assertEqual(bm_class.Config, collectives.IciCollectivesParams)

  def test_all_to_all_registered(self):
    """Verify that the benchmark is correctly registered."""
    bm_class = registry.benchmark_registry.get_benchmark("all_to_all")
    self.assertEqual(bm_class, collectives.AllToAllBenchmark)
    self.assertEqual(bm_class.Config, collectives.IciCollectivesParams)

  def test_reduce_scatter_registered(self):
    """Verify that the benchmark is correctly registered."""
    bm_class = registry.benchmark_registry.get_benchmark("reduce_scatter")
    self.assertEqual(bm_class, collectives.ReduceScatterBenchmark)
    self.assertEqual(bm_class.Config, collectives.ReduceScatterParams)

  @parameterized.named_parameters(
      # Pattern 1: SparseCore-offloaded reduce-scatter that lost MARKER.
      ("rs_offloaded_call_done", "reduce-scatter.5.cloned.1.call-done", True),
      ("rs_other_instance", "reduce-scatter.4.cloned.1.call-done", True),
      ("rs_call_start", "reduce-scatter.5.cloned.1.call-start", False),
      ("rs_call_update", "reduce-scatter.5.cloned.1.call-update", False),
      ("rs_async_done", "reduce-scatter-done.1", False),
      # Pattern 2: tiny input compiled as an offloaded all-reduce + slice.
      ("ar_offloaded_call_done", "all-reduce.3.cloned.1.call-done", True),
      ("ar_call_start", "all-reduce.3.cloned.1.call-start", False),
      ("ar_call_update", "all-reduce.3.cloned.1.call-update", False),
      # Pattern 3: tiny input compiled as a TensorCore all-reduce + slice.
      ("ar_tensorcore", "all-reduce", True),
      ("ar_tensorcore_numbered", "all-reduce.2", True),
      ("ar_tensorcore_async_start", "all-reduce-start.1", False),
      # No pattern: the slice and other collectives are never timed.
      ("dynamic_slice", "dynamic-slice", False),
      ("other_collective", "all-gather.2.cloned.1.call-done", False),
      ("no_name", None, False),
  )
  def test_reduce_scatter_match_xprof_op_fallback(self, name, expected):
    """Verify the fallback matches only the reduce-scatter's collective."""
    bm = collectives.ReduceScatterBenchmark(
        config=collectives.ReduceScatterParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    event = {} if name is None else {"name": name}

    self.assertEqual(bm.match_xprof_op_fallback(event), expected)

  @parameterized.named_parameters(
      # MARKER-less offloaded reduce-scatter: call-start / call-update must not
      # widen the timed span.
      (
          "offloaded_reduce_scatter",
          (
              ("reduce-scatter.5.cloned.1.call-start", 10, 5),
              ("reduce-scatter.5.cloned.1.call-update", 20, 5),
              ("reduce-scatter.5.cloned.1.call-done", 100, None),
          ),
      ),
      # Tiny input compiled as an offloaded all-reduce + slice.
      (
          "offloaded_all_reduce_rewrite",
          (
              ("all-reduce.3.cloned.1.call-start", 10, 5),
              ("all-reduce.3.cloned.1.call-update", 20, 5),
              ("dynamic-slice", 30, 5),
              ("all-reduce.3.cloned.1.call-done", 100, None),
              ("constant_dynamic-slice_fusion", 850, 5),
          ),
      ),
      # Tiny input compiled as a TensorCore all-reduce + slice: the copies and
      # slice around the all-reduce are not timed.
      (
          "tensorcore_all_reduce_rewrite",
          (
              ("copy-start", 10, 5),
              ("copy-done", 20, 5),
              ("dynamic-slice", 30, 5),
              ("all-reduce", 100, None),
              ("constant_dynamic-slice_fusion", 850, 5),
          ),
      ),
  )
  def test_reduce_scatter_xprof_times_untagged_collective(self, step_ops):
    """Verify XProf times only the untagged collective in each step."""
    bm = collectives.ReduceScatterBenchmark(
        config=collectives.ReduceScatterParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )

    def event(name: str, ts: float, dur: float) -> dict[str, Any]:
      return {"pid": 1, "name": name, "ts": ts, "dur": dur}

    events = [
        {"pid": 1, "name": "process_name", "args": {"name": "/device:TPU:0"}},
    ]
    # Two steps; `None` marks the collective, which lasts `collective_dur_us`.
    for start_us, collective_dur_us in ((0, 300), (1000, 500)):
      events.append(event("jit_reduce_scatter_sharded", start_us, 900))
      for name, offset_us, dur_us in step_ops:
        events.append(
            event(name, start_us + offset_us, dur_us or collective_dur_us)
        )
    trace_dir = self.create_tempdir().full_path
    with gzip.open(os.path.join(trace_dir, "host.trace.json.gz"), "wt") as f:
      json.dump({"traceEvents": events}, f)

    trace = profiler.load_xprof_trace(trace_dir, bm.match_xprof_op_fallback)

    self.assertIsNotNone(trace)
    self.assertEqual(trace.device_step_durations_ms(0), [0.3, 0.5])

  # int8 / bool cover non-float input generation (jax.random.normal is
  # float-only); all-reduce rejects bool.
  @parameterized.parameters("bfloat16", "int8")
  def test_all_reduce_generate_inputs(self, dtype):
    """Verify input generation for all_reduce."""
    params = {
        "matrix_dim": 64,
        "dtype": dtype,
    }
    config = collectives.AllReduceParams(**params)
    bm = collectives.AllReduceBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC, mesh=self.mock_mesh
    )
    bm.setup()
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (64, 8, 128))
    self.assertEqual(data.dtype, jnp.dtype(dtype))

  @parameterized.parameters("bfloat16", "int8", "bool")
  def test_all_gather_generate_inputs(self, dtype):
    """Verify input generation for all_gather."""
    params = {
        "matrix_dim": 64,
        "dtype": dtype,
    }
    config = collectives.IciCollectivesParams(**params)
    bm = collectives.AllGatherBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC, mesh=self.mock_mesh
    )
    bm.setup()
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (64, 8, 128))
    self.assertEqual(data.dtype, jnp.dtype(dtype))

  @parameterized.parameters("bfloat16", "int8", "bool")
  def test_all_to_all_generate_inputs(self, dtype):
    """Verify input generation for all_to_all."""
    params = {
        "matrix_dim": 64,
        "dtype": dtype,
    }
    config = collectives.IciCollectivesParams(**params)
    bm = collectives.AllToAllBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC, mesh=self.mock_mesh
    )
    bm.setup()
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (64, 8, 128))
    self.assertEqual(data.dtype, jnp.dtype(dtype))

  def test_input_shape_uses_hardware_spec_sublane_count(self):
    """Verify collective input shape and byte size use hardware sublane_count."""
    spec_16 = dataclasses.replace(system.TPU7X_HARDWARE_SPEC, sublane_count=16)
    config = collectives.ReduceScatterParams(matrix_dim=64, dtype="bfloat16")
    bm = collectives.ReduceScatterBenchmark(
        config=config, hardware_spec=spec_16, mesh=self.mock_mesh
    )
    bm.setup()
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (64, 16, 128))
    self.assertEqual(bm._get_shard_size_bytes(), 64 * 16 * 128 * 2)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ("sum", "sum", 4.0),
      ("mean", "mean", 1.0),
      ("max", "max", 1.0),
      ("min", "min", 1.0),
  )
  def test_all_reduce_correctness(self, op, factor):
    """Verify numerical correctness for sum, mean, max, min operators."""
    params = {
        "matrix_dim": 2,
        "dtype": "float32",
        "reduce_op": op,
    }
    config = collectives.AllReduceParams(**params)
    bm = collectives.AllReduceBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC, mesh=self.mock_mesh
    )
    bm.setup()
    (data,) = bm.generate_inputs()
    out = bm.run_op(data)
    expected = factor * np.array(data)
    for shard in out.addressable_shards:
      np.testing.assert_allclose(np.array(shard.data), expected, rtol=1e-5)

  def test_all_gather_with_sharding_strategy(self):
    # Case 1: sharding_strategy = 2x1 (only d_0)
    params_2x1 = {
        "matrix_dim": 64,
        "dtype": "bfloat16",
        "mesh_shape": "2x2",
        "sharding_strategy": "2x1",
    }
    config_2x1 = collectives.IciCollectivesParams(**params_2x1)
    bm = collectives.AllGatherBenchmark(
        config=config_2x1, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    bm.setup()
    self.assertEqual(bm.sharding_strategy, "2x1")
    self.assertEqual(bm._get_sharding_axes(), ("d_0",))

    (data_2x1,) = bm.generate_inputs()
    self.assertEqual(data_2x1.shape, (64, 8, 128))

    out_2x1 = bm.run_op(data_2x1)
    self.assertEqual(out_2x1.shape, (128, 8, 128))

    # Case 2: sharding_strategy = 2x2 (d_0 and d_1)
    params_2x2 = {
        "matrix_dim": 64,
        "dtype": "bfloat16",
        "mesh_shape": "2x2",
        "sharding_strategy": "2x2",
    }
    config_2x2 = collectives.IciCollectivesParams(**params_2x2)
    bm = collectives.AllGatherBenchmark(
        config=config_2x2, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    bm.setup()
    self.assertEqual(bm.sharding_strategy, "2x2")
    self.assertEqual(bm._get_sharding_axes(), ("d_0", "d_1"))

    (data_2x2,) = bm.generate_inputs()
    self.assertEqual(data_2x2.shape, (64, 8, 128))

    out_2x2 = bm.run_op(data_2x2)
    self.assertEqual(out_2x2.shape, (256, 8, 128))

  def test_reduce_scatter_with_sharding_strategy(self):
    # Case 1: sharding_strategy = 2x1 (only d_0)
    params_2x1 = {
        "matrix_dim": 64,
        "dtype": "bfloat16",
        "mesh_shape": "2x2",
        "sharding_strategy": "2x1",
    }
    config_2x1 = collectives.IciCollectivesParams(**params_2x1)
    bm = collectives.ReduceScatterBenchmark(
        config=config_2x1, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    bm.setup()
    self.assertEqual(bm.sharding_strategy, "2x1")
    self.assertEqual(bm._get_sharding_axes(), ("d_0",))

    (data_2x1,) = bm.generate_inputs()
    self.assertEqual(data_2x1.shape, (64, 8, 128))

    # Each device keeps a (64 / 2, 8, 128) chunk of the sum of 2 replicas.
    out_2x1 = bm.run_op(data_2x1)
    self.assertEqual(out_2x1.shape, (64, 8, 128))
    np.testing.assert_allclose(
        np.asarray(out_2x1, np.float32),
        2 * np.asarray(data_2x1, np.float32),
        rtol=1e-2,
    )

    # Case 2: sharding_strategy = 2x2 (d_0 and d_1)
    params_2x2 = {
        "matrix_dim": 64,
        "dtype": "bfloat16",
        "mesh_shape": "2x2",
        "sharding_strategy": "2x2",
    }
    config_2x2 = collectives.IciCollectivesParams(**params_2x2)
    bm = collectives.ReduceScatterBenchmark(
        config=config_2x2, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    bm.setup()
    self.assertEqual(bm.sharding_strategy, "2x2")
    self.assertEqual(bm._get_sharding_axes(), ("d_0", "d_1"))

    (data_2x2,) = bm.generate_inputs()
    self.assertEqual(data_2x2.shape, (64, 8, 128))

    out_2x2 = bm.run_op(data_2x2)
    self.assertEqual(out_2x2.shape, (64, 8, 128))
    np.testing.assert_allclose(
        np.asarray(out_2x2, np.float32),
        4 * np.asarray(data_2x2, np.float32),
        rtol=1e-2,
    )

  def test_all_to_all_with_sharding_strategy(self):
    # Case 1: 2D mesh (V6E_HARDWARE_SPEC)
    for sharding_strategy, expected_axes in [
        ("2x1", ("d_0",)),
        ("2x2", ("d_0", "d_1")),
    ]:
      config_2d = collectives.IciCollectivesParams(
          matrix_dim=64,
          dtype="bfloat16",
          mesh_shape="2x2",
          sharding_strategy=sharding_strategy,
      )
      bm_2d = collectives.AllToAllBenchmark(
          config=config_2d,
          hardware_spec=system.V6E_HARDWARE_SPEC,
      )
      bm_2d.setup()
      self.assertEqual(bm_2d.sharding_strategy, sharding_strategy)
      self.assertEqual(bm_2d._get_sharding_axes(), expected_axes)
      (data_2d,) = bm_2d.generate_inputs()
      self.assertEqual(data_2d.shape, (64, 8, 128))
      out_2d = bm_2d.run_op(data_2d)
      self.assertEqual(out_2d.shape, (64, 8, 128))

    # Case 2: 3D mesh (TPU7X_HARDWARE_SPEC)
    for sharding_strategy, expected_axes in [
        ("2x1x1", ("d_0",)),
        ("2x2x1", ("d_0", "d_1")),
    ]:
      config_3d = collectives.IciCollectivesParams(
          matrix_dim=64,
          dtype="bfloat16",
          mesh_shape="2x2x1",
          sharding_strategy=sharding_strategy,
      )
      bm_3d = collectives.AllToAllBenchmark(
          config=config_3d,
          hardware_spec=system.TPU7X_HARDWARE_SPEC,
      )
      bm_3d.setup()
      self.assertEqual(bm_3d.sharding_strategy, sharding_strategy)
      self.assertEqual(bm_3d._get_sharding_axes(), expected_axes)
      (data_3d,) = bm_3d.generate_inputs()
      self.assertEqual(data_3d.shape, (64, 8, 128))
      out_3d = bm_3d.run_op(data_3d)
      self.assertEqual(out_3d.shape, (64, 8, 128))

  @parameterized.named_parameters(
      (
          "all_gather",
          collectives.AllGatherBenchmark,
          collectives.IciCollectivesParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2x1",
              sharding_strategy="2x2x1",
          ),
          "shard_size_mib",
      ),
      (
          "all_reduce",
          collectives.AllReduceBenchmark,
          collectives.AllReduceParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2x1",
              sharding_strategy="2x2x1",
              reduce_op="sum",
          ),
          "shard_size_mib",
      ),
      (
          "all_to_all",
          collectives.AllToAllBenchmark,
          collectives.IciCollectivesParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2x1",
              sharding_strategy="2x2x1",
          ),
          "shard_size_mib",
      ),
      (
          "reduce_scatter",
          collectives.ReduceScatterBenchmark,
          collectives.ReduceScatterParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2x1",
              sharding_strategy="2x2x1",
          ),
          "shard_size_mib",
      ),
  )
  def test_input_shape_and_transfer_metrics_invariant(
      self, benchmark_cls, config, size_metric_key
  ):
    """Guardrail ensuring generated input tensor bytes strictly equal local_size_bytes in transfer metrics."""
    bm = benchmark_cls(config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC)
    bm.setup()
    (data,) = bm.generate_inputs()
    metrics = bm.calculate_metrics([1.0])

    actual_input_bytes = data.size * data.dtype.itemsize
    metrics_local_bytes = int(round(metrics[size_metric_key] * 1024 * 1024))
    self.assertEqual(
        actual_input_bytes,
        metrics_local_bytes,
        f"For {benchmark_cls.__name__}, generated input tensor bytes"
        f" ({actual_input_bytes}) must strictly equal {size_metric_key} in"
        f" transfer metrics ({metrics_local_bytes}) to prevent shape/metric"
        " disconnects.",
    )

  @parameterized.named_parameters(
      (
          "all_gather_tpu7x",
          collectives.AllGatherBenchmark,
          collectives.IciCollectivesParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
          ),
          system.TPU7X_HARDWARE_SPEC,
          8.388608,
      ),
      (
          "all_gather_v6e",
          collectives.AllGatherBenchmark,
          collectives.IciCollectivesParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
          ),
          system.V6E_HARDWARE_SPEC,
          12.582912,
      ),
      (
          "all_reduce_tpu7x",
          collectives.AllReduceBenchmark,
          collectives.AllReduceParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
              reduce_op="sum",
          ),
          system.TPU7X_HARDWARE_SPEC,
          4.194304,
      ),
      (
          "all_reduce_v6e",
          collectives.AllReduceBenchmark,
          collectives.AllReduceParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
              reduce_op="sum",
          ),
          system.V6E_HARDWARE_SPEC,
          6.291456,
      ),
      (
          "all_to_all_tpu7x",
          collectives.AllToAllBenchmark,
          collectives.IciCollectivesParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
          ),
          system.TPU7X_HARDWARE_SPEC,
          4.194304,
      ),
      (
          "all_to_all_v6e",
          collectives.AllToAllBenchmark,
          collectives.IciCollectivesParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
          ),
          system.V6E_HARDWARE_SPEC,
          3.145728,
      ),
      (
          "reduce_scatter_tpu7x",
          collectives.ReduceScatterBenchmark,
          collectives.ReduceScatterParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
          ),
          system.TPU7X_HARDWARE_SPEC,
          2.097152,
      ),
      (
          "reduce_scatter_v6e",
          collectives.ReduceScatterBenchmark,
          collectives.ReduceScatterParams(
              matrix_dim=1024,
              dtype="float32",
              mesh_shape="2x2",
              sharding_strategy="2x2",
          ),
          system.V6E_HARDWARE_SPEC,
          3.145728,
      ),
  )
  def test_transfer_metrics_calculation(
      self, benchmark_cls, config, hardware_spec, expected_bw
  ):
    bm = benchmark_cls(config=config, hardware_spec=hardware_spec)
    bm.setup()
    metrics = bm.calculate_metrics([1.0])
    self.assertAlmostEqual(
        metrics["wall_clock_bandwidth_per_chip_gb_s"], expected_bw, places=4
    )
    self.assertNotIn("wall_clock_bandwidth_per_device_gb_s", metrics)
    self.assertNotIn("sharding_size", metrics)
    derived = bm.derive_chip_metrics(dict(metrics))
    self.assertNotIn("wall_clock_bandwidth_per_device_gb_s", derived)

  @parameterized.named_parameters(
      ("parallel", "2x1", "parallel", 2, 8.388608),
      ("non_parallel", "2x2", "non-parallel", 4, 8.388608),
  )
  def test_mesh_based_parallel_vs_non_parallel_metrics(
      self, sharding_strategy, expected_group_type, expected_rank, expected_bw
  ):
    """Verify parallel vs non-parallel detection directly from mesh device layout without HLO dump files."""
    config = collectives.IciCollectivesParams(
        matrix_dim=1024,
        dtype="float32",
        mesh_shape="2x2",
        sharding_strategy=sharding_strategy,
    )
    ag_bm = collectives.AllGatherBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    ag_bm.setup()
    metrics = ag_bm.calculate_metrics([1.0])
    self.assertEqual(metrics["replica_group_type"], expected_group_type)
    self.assertEqual(metrics["replica_group_rank"], expected_rank)
    self.assertNotIn("sharding_size", metrics)
    self.assertAlmostEqual(
        metrics["wall_clock_bandwidth_per_chip_gb_s"], expected_bw, places=4
    )

  @parameterized.named_parameters(
      (
          "mesh_parallel_2_chips",
          "2x1",
          None,
          "parallel",
          2,
          4194304.0,
          4.194304,
      ),
      (
          "mesh_non_parallel_2_chips",
          "2x2",
          None,
          "non-parallel",
          4,
          4194304.0,
          4.194304,
      ),
      (
          "parallel_8_chips",
          "2x2",
          [0, 2, 4, 6, 8, 10, 12, 14],
          "parallel",
          8,
          7340032.0,
          7.340032,
      ),
      (
          "non_parallel_8_chips",
          "2x2",
          list(range(16)),
          "non-parallel",
          16,
          7340032.0,
          7.340032,
      ),
  )
  def test_all_to_all_parallel_vs_non_parallel_transfer_metrics(
      self,
      sharding_strategy,
      group_ids,
      expected_group_type,
      expected_rank,
      expected_bytes,
      expected_bw,
  ):
    """Verify AllToAllBenchmark counts all devices_per_chip cores in both parallel and non-parallel modes."""
    config = collectives.IciCollectivesParams(
        matrix_dim=1024,
        dtype="float32",
        mesh_shape="2x2",
        sharding_strategy=sharding_strategy,
    )
    a2a_bm = collectives.AllToAllBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    a2a_bm.setup()
    self.assertEqual(a2a_bm.hardware_spec.devices_per_chip, 2)
    if group_ids is not None:
      # Larger TPU7x replica group than the 4 CPU devices can form.
      a2a_bm._get_first_replica_group_devices = lambda: [  # pylint: disable=protected-access
          _MockTpuDevice(id=i, core_on_chip=i % 2) for i in group_ids
      ]

    metadata = a2a_bm.get_workload_metadata()
    self.assertEqual(metadata["replica_group_type"], expected_group_type)
    self.assertEqual(metadata["replica_group_rank"], expected_rank)
    self.assertAlmostEqual(
        metadata["transfer_size_per_chip_mib"] * 1024 * 1024,
        expected_bytes,
        places=1,
    )

    metrics = a2a_bm.calculate_metrics([1.0])
    self.assertAlmostEqual(
        metrics["wall_clock_bandwidth_per_chip_gb_s"], expected_bw, places=4
    )

  # Per-device input S for shape (1024, 8, 128) in float32 = 4 MiB, the same
  # for every R. Expected per-chip bytes are
  # (S * P / R) * sending_devices_per_chip.
  @parameterized.named_parameters(
      # R=2, P=1, 2 sending cores: 4 MiB.
      ("mesh_parallel_2_chips", "2x1", None, "parallel", 2, 4194304.0),
      # R=4, P=2, 1 sending core: 2 MiB.
      ("mesh_non_parallel_2_chips", "2x2", None, "non-parallel", 4, 2097152.0),
      # R=8, P=7, 2 sending cores: 7 MiB.
      (
          "parallel_8_chips",
          "2x2",
          [0, 2, 4, 6, 8, 10, 12, 14],
          "parallel",
          8,
          7340032.0,
      ),
      # R=16, P=14, 1 sending core: 3.5 MiB.
      (
          "non_parallel_8_chips",
          "2x2",
          list(range(16)),
          "non-parallel",
          16,
          3670016.0,
      ),
  )
  def test_reduce_scatter_parallel_vs_non_parallel_transfer_metrics(
      self,
      sharding_strategy,
      group_ids,
      expected_group_type,
      expected_rank,
      expected_bytes,
  ):
    """Verify ReduceScatterBenchmark computes S*P/R per device with S = input."""
    config = collectives.ReduceScatterParams(
        matrix_dim=1024,
        dtype="float32",
        mesh_shape="2x2",
        sharding_strategy=sharding_strategy,
    )
    rs_bm = collectives.ReduceScatterBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    rs_bm.setup()
    self.assertEqual(rs_bm.hardware_spec.devices_per_chip, 2)
    if group_ids is not None:
      # Larger TPU7x replica group than the 4 CPU devices can form.
      rs_bm._get_first_replica_group_devices = lambda: [  # pylint: disable=protected-access
          _MockTpuDevice(id=i, core_on_chip=i % 2) for i in group_ids
      ]

    metadata = rs_bm.get_workload_metadata()
    self.assertEqual(metadata["replica_group_type"], expected_group_type)
    self.assertEqual(metadata["replica_group_rank"], expected_rank)
    self.assertAlmostEqual(metadata["shard_size_mib"], 4.0)
    self.assertAlmostEqual(
        metadata["transfer_size_per_chip_mib"] * 1024 * 1024,
        expected_bytes,
        places=1,
    )

    metrics = rs_bm.calculate_metrics([1.0])
    expected_bw_gb_s = expected_bytes / 1e6  # bytes / 1 ms -> GB/s
    self.assertAlmostEqual(
        metrics["wall_clock_bandwidth_per_chip_gb_s"],
        expected_bw_gb_s,
        places=4,
    )

  def _make_all_to_all_ici_benchmark(
      self,
      replica_group: list[_MockTpuDevice],
      topology_devices: list[Any],
      hardware_spec: system.HardwareSpec = system.TPU7X_HARDWARE_SPEC,
  ) -> collectives.AllToAllBenchmark:
    """Returns an AllToAllBenchmark with mocked replica group and topology."""
    a2a_bm = collectives.AllToAllBenchmark(
        config=collectives.CollectivesParams(matrix_dim=64),
        hardware_spec=hardware_spec,
        mesh=self.mock_mesh,
    )
    a2a_bm._get_first_replica_group_devices = lambda: replica_group  # pylint: disable=protected-access
    a2a_bm._get_topology_devices = lambda: topology_devices  # pylint: disable=protected-access
    return a2a_bm

  def _make_ici_benchmark(
      self,
      bm_cls: type[collectives.IciCollectiveBenchmark[Any]],
      replica_group: list[_MockTpuDevice],
      topology_devices: list[Any],
      hardware_spec: system.HardwareSpec = system.TPU7X_HARDWARE_SPEC,
  ) -> collectives.IciCollectiveBenchmark[Any]:
    """Returns an ICI collective with mocked replica group and topology."""
    bm = bm_cls(
        config=bm_cls.Config(matrix_dim=64),
        hardware_spec=hardware_spec,
        mesh=self.mock_mesh,
    )
    bm._get_first_replica_group_devices = lambda: replica_group  # pylint: disable=protected-access
    bm._get_topology_devices = lambda: topology_devices  # pylint: disable=protected-access
    return bm

  @parameterized.named_parameters(
      ("all_reduce", collectives.AllReduceBenchmark),
      ("all_gather", collectives.AllGatherBenchmark),
      ("reduce_scatter", collectives.ReduceScatterBenchmark),
  )
  def test_link_count_roofline_mode_is_network_ici(self, bm_cls):
    self.assertEqual(bm_cls.roofline_mode, constants.RooflineMode.NETWORK_ICI)

  @parameterized.named_parameters(
      # 2x2x1 mesh: 1 link on each of 2 axes.
      ("all_reduce_non_parallel_2x2x1", collectives.AllReduceBenchmark,
       (2, 2, 1), (2, 2, 1), (0, 1), 200.0),
      ("all_gather_parallel_2x2x1", collectives.AllGatherBenchmark,
       (2, 2, 1), (2, 2, 1), (0,), 200.0),
      # 4x4x4 torus: 2 links on each of 3 axes.
      ("reduce_scatter_non_parallel_4x4x4",
       collectives.ReduceScatterBenchmark, (4, 4, 4), (4, 4, 4), (0, 1),
       600.0),
      ("all_reduce_parallel_4x4x4", collectives.AllReduceBenchmark,
       (4, 4, 4), (4, 4, 4), (0,), 600.0),
      # A 4x4 plane of a 4x4x4 cube: 2 wrapped axes.
      ("all_gather_parallel_4x4_in_4x4x4", collectives.AllGatherBenchmark,
       (4, 4, 1), (4, 4, 4), (0,), 400.0),
  )
  def test_link_count_peak_ici_bandwidth(
      self, bm_cls, group_topology, topology, group_cores, expected_peak
  ):
    """Verify the AG / RS / AR ICI peak from mocked TPU7x devices."""
    bm = self._make_ici_benchmark(
        bm_cls,
        replica_group=_mock_tpu7x_devices(group_topology, cores=group_cores),
        topology_devices=_mock_tpu7x_devices(topology),
    )
    with self.assertNoLogs(level="WARNING"):
      peak = bm.get_peak_ici_bandwidth_per_chip()
    self.assertAlmostEqual(peak, expected_peak)

  @parameterized.named_parameters(
      ("all_reduce", collectives.AllReduceBenchmark),
      ("all_gather", collectives.AllGatherBenchmark),
      ("reduce_scatter", collectives.ReduceScatterBenchmark),
  )
  def test_link_count_apply_roofline_analysis_emits_ici_efficiency(
      self, bm_cls
  ):
    bm = self._make_ici_benchmark(
        bm_cls,
        replica_group=_mock_tpu7x_devices((2, 2, 1)),
        topology_devices=_mock_tpu7x_devices((2, 2, 1)),
    )
    metrics = bm.apply_roofline_analysis({
        "wall_clock_bandwidth_per_chip_gb_s": 150.0,
        "xprof_bandwidth_per_chip_gb_s": 180.0,
    })
    self.assertAlmostEqual(metrics["peak_ici_bandwidth_per_chip_gb_s"], 200.0)
    self.assertAlmostEqual(metrics["wall_clock_roofline_efficiency_pct"], 75.0)
    self.assertAlmostEqual(metrics["xprof_roofline_efficiency_pct"], 90.0)

  @parameterized.named_parameters(
      ("all_reduce", collectives.AllReduceBenchmark),
      ("all_gather", collectives.AllGatherBenchmark),
      ("reduce_scatter", collectives.ReduceScatterBenchmark),
  )
  def test_link_count_ici_skipped_for_multi_slice(self, bm_cls):
    slice_0 = _mock_tpu7x_devices((2, 2, 1), slice_index=0)
    slice_1 = _mock_tpu7x_devices((2, 2, 1), slice_index=1)
    bm = self._make_ici_benchmark(
        bm_cls,
        replica_group=slice_0 + slice_1,
        topology_devices=slice_0 + slice_1,
    )
    with self.assertLogs(level="WARNING") as logs:
      self.assertIsNone(bm.get_peak_ici_bandwidth_per_chip())
    self.assertIn("multi-slice", logs.output[0])
    metrics = bm.apply_roofline_analysis(
        {"wall_clock_bandwidth_per_chip_gb_s": 75.0}
    )
    self.assertNotIn("peak_ici_bandwidth_per_chip_gb_s", metrics)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", metrics)

  def test_all_to_all_roofline_mode_is_network_ici(self):
    self.assertEqual(
        collectives.AllToAllBenchmark.roofline_mode,
        constants.RooflineMode.NETWORK_ICI,
    )

  @parameterized.named_parameters(
      ("non_parallel_2x2x1", (2, 2, 1), (2, 2, 1), (0, 1), 150.0),
      ("parallel_2x2x1", (2, 2, 1), (2, 2, 1), (0,), 150.0),
      ("non_parallel_4x4x4", (4, 4, 4), (4, 4, 4), (0, 1), 196.875),
      # Replica group spans a subset of the ICI topology (a 4x4 plane).
      ("parallel_4x4_in_4x4x4", (4, 4, 1), (4, 4, 4), (0,), 187.5),
  )
  def test_all_to_all_peak_ici_bandwidth(
      self, group_topology, topology, group_cores, expected_peak
  ):
    """Verify the ICI peak is modeled from mocked TPU7x devices."""
    a2a_bm = self._make_all_to_all_ici_benchmark(
        replica_group=_mock_tpu7x_devices(group_topology, cores=group_cores),
        topology_devices=_mock_tpu7x_devices(topology),
    )
    with self.assertNoLogs(level="WARNING"):
      peak = a2a_bm.get_peak_ici_bandwidth_per_chip()
    self.assertAlmostEqual(peak, expected_peak)

  def test_all_to_all_apply_roofline_analysis_emits_ici_efficiency(self):
    a2a_bm = self._make_all_to_all_ici_benchmark(
        replica_group=_mock_tpu7x_devices((2, 2, 1)),
        topology_devices=_mock_tpu7x_devices((2, 2, 1)),
    )
    metrics = a2a_bm.apply_roofline_analysis(
        {"wall_clock_bandwidth_per_chip_gb_s": 75.0}
    )
    self.assertAlmostEqual(metrics["peak_ici_bandwidth_per_chip_gb_s"], 150.0)
    self.assertAlmostEqual(
        metrics["wall_clock_roofline_efficiency_pct"], 50.0
    )

  def test_all_to_all_ici_skipped_without_device_coords(self):
    """CPU devices have no physical coordinates, so no ICI peak is modeled."""
    a2a_bm = self._make_all_to_all_ici_benchmark(
        replica_group=[_MockTpuDevice(id=0, core_on_chip=0)],
        topology_devices=list(jax.devices()),
    )
    with self.assertLogs(level="WARNING") as logs:
      self.assertIsNone(a2a_bm.get_peak_ici_bandwidth_per_chip())
    self.assertIn("no physical chip coordinates", logs.output[0])
    metrics = a2a_bm.apply_roofline_analysis(
        {"wall_clock_bandwidth_per_chip_gb_s": 75.0}
    )
    self.assertNotIn("peak_ici_bandwidth_per_chip_gb_s", metrics)
    self.assertNotIn("wall_clock_roofline_efficiency_pct", metrics)

  def test_all_to_all_ici_skipped_without_ici_spec(self):
    a2a_bm = self._make_all_to_all_ici_benchmark(
        replica_group=_mock_tpu7x_devices((2, 2, 1)),
        topology_devices=_mock_tpu7x_devices((2, 2, 1)),
        hardware_spec=dataclasses.replace(
            system.TPU7X_HARDWARE_SPEC, ici=None
        ),
    )
    with self.assertLogs(level="WARNING") as logs:
      self.assertIsNone(a2a_bm.get_peak_ici_bandwidth_per_chip())
    self.assertIn("no ICI spec", logs.output[0])

  def test_all_to_all_ici_skipped_for_multi_slice(self):
    slice_0 = _mock_tpu7x_devices((2, 2, 1), slice_index=0)
    slice_1 = _mock_tpu7x_devices((2, 2, 1), slice_index=1)
    a2a_bm = self._make_all_to_all_ici_benchmark(
        replica_group=slice_0 + slice_1,
        topology_devices=slice_0 + slice_1,
    )
    with self.assertLogs(level="WARNING") as logs:
      self.assertIsNone(a2a_bm.get_peak_ici_bandwidth_per_chip())
    self.assertIn("multi-slice", logs.output[0])

  def test_all_to_all_ici_skipped_for_single_chip_group(self):
    topology_devices = _mock_tpu7x_devices((2, 2, 1))
    a2a_bm = self._make_all_to_all_ici_benchmark(
        replica_group=topology_devices[:2],  # Both cores of chip (0, 0, 0).
        topology_devices=topology_devices,
    )
    with self.assertLogs(level="WARNING") as logs:
      self.assertIsNone(a2a_bm.get_peak_ici_bandwidth_per_chip())
    self.assertIn("single chip", logs.output[0])

  def test_all_to_all_ici_skipped_for_scattered_group(self):
    topology_devices = _mock_tpu7x_devices((4, 1, 1), cores=(0,))
    a2a_bm = self._make_all_to_all_ici_benchmark(
        # Chips at x=0 and x=2 only.
        replica_group=[topology_devices[0], topology_devices[2]],
        topology_devices=topology_devices,
    )
    with self.assertLogs(level="WARNING") as logs:
      self.assertIsNone(a2a_bm.get_peak_ici_bandwidth_per_chip())
    self.assertIn("do not form a contiguous 3x1x1 box", logs.output[0])

  def test_replica_groups_ignores_hlo_dump_and_uses_mesh_devices(self):
    """Verify replica groups are derived from mesh.devices instead of HLO dumps."""
    devices = np.array(jax.devices()).reshape((2, 2))

    # Even if an HLO dump file exists with 8-element strided logical indices,
    # _get_first_replica_group_devices derives physical devices
    # directly from self.mesh.devices[indexer].
    dump_dir = self.create_tempdir().full_path
    with open(os.path.join(dump_dir, "after_optimizations.txt"), "w") as f:
      f.write("HloModule ... replica_groups={{0,2,4,6},{1,3,5,7}}")

    # 2x1 sharding on 2x2 mesh ([0, 1], [2, 3]) -> first group is
    # devices[:, 0] = [0, 2] -> parallel.
    config_parallel = collectives.IciCollectivesParams(
        matrix_dim=1024,
        dtype="float32",
        mesh_shape="2x2",
        sharding_strategy="2x1",
    )
    ag_parallel = collectives.AllGatherBenchmark(
        config=config_parallel, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    ag_parallel.setup()
    self.assertEqual(
        [d.id for d in ag_parallel._get_first_replica_group_devices()],  # pylint: disable=protected-access
        [0, 2],
    )
    metrics_p = ag_parallel.calculate_metrics([1.0])
    self.assertEqual(metrics_p["replica_group_type"], "parallel")
    self.assertEqual(metrics_p["replica_group_rank"], 2)

    # Reordered mesh where devices[:, 0] has physical IDs [0, 1] -> non-parallel
    # even when HLO dump file has even logical indices {{0,2},{1,3}}.
    reordered_devices = np.array(
        [devices.flat[0], devices.flat[2], devices.flat[1], devices.flat[3]]
    ).reshape((2, 2))
    reordered_mesh = jax.sharding.Mesh(
        reordered_devices, axis_names=("d_0", "d_1")
    )
    ag_parallel.mesh = reordered_mesh
    self.assertEqual(
        [d.id for d in ag_parallel._get_first_replica_group_devices()],  # pylint: disable=protected-access
        [0, 1],
    )
    metrics_logical = ag_parallel.calculate_metrics([1.0])
    self.assertEqual(metrics_logical["replica_group_type"], "non-parallel")
    self.assertEqual(metrics_logical["replica_group_rank"], 2)

  @parameterized.named_parameters(
      # 2x4x4 misplaced group: ids all even, but half the devices are core 1.
      (
          "even_ids_mixed_cores",
          [0, 2, 4, 6, 8, 10, 12, 14],
          [0, 0, 0, 0, 1, 1, 1, 1],
          "non-parallel",
          6,
      ),
      # Mixed-parity ids that all sit on core 0 -> one core per chip.
      (
          "mixed_ids_same_core",
          [0, 4, 8, 12, 1, 5, 9, 13],
          [0, 0, 0, 0, 0, 0, 0, 0],
          "parallel",
          7,
      ),
  )
  def test_replica_group_type_uses_core_on_chip(
      self, ids, cores, expected_group_type, expected_participating_ranks
  ):
    """Verify parallel detection uses core_on_chip rather than id parity."""
    group = [_MockTpuDevice(id=i, core_on_chip=c) for i, c in zip(ids, cores)]

    config = collectives.IciCollectivesParams(matrix_dim=1024, dtype="float32")
    ag_bm = collectives.AllGatherBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    ag_bm.setup()
    ag_bm._get_first_replica_group_devices = lambda: group  # pylint: disable=protected-access

    metadata = ag_bm.get_workload_metadata()
    self.assertEqual(metadata["replica_group_type"], expected_group_type)
    # Metadata is a serialization boundary: plain str, not the enum member.
    self.assertIs(type(metadata["replica_group_type"]), str)
    self.assertLen(ids, metadata["replica_group_rank"])
    sending_devices_per_chip = 2 if expected_group_type == "parallel" else 1
    local_bytes = (
        1024
        * system.TPU7X_HARDWARE_SPEC.sublane_count
        * collectives._BASE_K  # pylint: disable=protected-access
        * 4
    )
    self.assertEqual(
        metadata["transfer_size_per_chip_mib"],
        local_bytes
        * expected_participating_ranks
        * sending_devices_per_chip
        / (1024 * 1024),
    )

  def test_format_benchmark_table(self):
    """Tests formatting of collective benchmark tables."""
    res_base = base.BenchmarkResult(
        metadata=base.BenchmarkMetadata(
            benchmark_name="AllReduceBenchmark",
            test_name="AllReduceBenchmark_test",
            start_time="2026-08-18T10:00:00",
            end_time="2026-08-18T10:01:00",
            params={
                "matrix_dim": 4096,
                "mesh_shape": "2x2x2",
                "reduce_op": "sum",
                "sharding_strategy": "2x2x1",
                "dtype": "bfloat16",
                "device_placement": collectives.DevicePlacement.ID_SORTED,
            },
            platform_info=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
            hardware_spec=test_report_utils.DEFAULT_TEST_HARDWARE_SPEC,
        ),
        metrics={
            "shard_size_mib": 32.0,
            "wall_clock_p50_ms": 0.05201,
            "wall_clock_bandwidth_per_chip_gb_s": 350.123,
            "xprof_bandwidth_per_chip_gb_s": 360.000,
            "xprof_p50_ms": 0.04812,
        },
        timings=base.BenchmarkTimings(
            wall_clock=base.WallClockTimings(durations_ms=[1.0])
        ),
    )
    expected_cols = [
        "dtype",
        "reduce_op",
        "mesh_shape",
        "device_placement",
        "sharding_strategy",
        "matrix_dim",
        "shard_size_mib",
        "wall_clock_p50_ms",
        "wall_clock_bandwidth_per_chip_gb_s",
        "xprof_p50_ms",
        "xprof_bandwidth_per_chip_gb_s",
    ]
    schema_cols = [
        col for col, _ in collectives.AllReduceBenchmark.REPORT_SCHEMA
    ]
    self.assertEqual(schema_cols, expected_cols)

    df_ar = report.results_to_dataframe([res_base])
    table_ar = report.format_benchmark_table(
        df_ar,
        schema=collectives.AllReduceBenchmark.REPORT_SCHEMA,
        title="AllReduceBenchmark",
    )
    self.assertIn("Benchmark Results (AllReduceBenchmark)", table_ar)
    for col in expected_cols:
      self.assertIn(col, table_ar)
    self.assertIn("bfloat16", table_ar)
    self.assertIn("sum", table_ar)
    self.assertIn("2x2x2", table_ar)
    self.assertIn("2x2x1", table_ar)
    self.assertIn("id_sorted", table_ar)
    self.assertIn("4096", table_ar)
    self.assertIn("32.00", table_ar)
    self.assertIn("350.12", table_ar)
    self.assertIn("360.00", table_ar)
    self.assertIn("0.0520", table_ar)
    self.assertIn("0.0481", table_ar)

    res_a2a = base.BenchmarkResult(
        metadata=base.BenchmarkMetadata(
            benchmark_name="AllToAllBenchmark",
            test_name="AllToAllBenchmark_test",
            start_time="2026-08-18T10:00:00",
            end_time="2026-08-18T10:01:00",
            params={
                "matrix_dim": 4096,
                "mesh_shape": "2x2x2",
                "sharding_strategy": "2x2x1",
                "dtype": "bfloat16",
            },
            platform_info=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
            hardware_spec=test_report_utils.DEFAULT_TEST_HARDWARE_SPEC,
        ),
        metrics={
            "shard_size_mib": 64.0,
            "wall_clock_p50_ms": 0.05201,
            "wall_clock_bandwidth_per_chip_gb_s": 350.123,
            "xprof_bandwidth_per_chip_gb_s": 360.000,
            "xprof_p50_ms": 0.04812,
            "peak_ici_bandwidth_per_chip_gb_s": 400.0,
            "wall_clock_roofline_efficiency_pct": 87.53075,
            "xprof_roofline_efficiency_pct": 90.0,
        },
        timings=base.BenchmarkTimings(
            wall_clock=base.WallClockTimings(durations_ms=[1.0])
        ),
    )
    expected_a2a_cols = [
        "dtype",
        "mesh_shape",
        "device_placement",
        "sharding_strategy",
        "matrix_dim",
        "shard_size_mib",
        "wall_clock_p50_ms",
        "wall_clock_bandwidth_per_chip_gb_s",
        "xprof_p50_ms",
        "xprof_bandwidth_per_chip_gb_s",
    ]
    schema_a2a_cols = [
        col for col, _ in collectives.AllToAllBenchmark.REPORT_SCHEMA
    ]
    self.assertEqual(schema_a2a_cols, expected_a2a_cols)

    df_a2a = report.results_to_dataframe([res_a2a])
    table_a2a = report.format_benchmark_table(
        df_a2a,
        schema=collectives.AllToAllBenchmark.REPORT_SCHEMA,
        title="AllToAllBenchmark",
    )
    self.assertIn("Benchmark Results (AllToAllBenchmark)", table_a2a)
    for col in expected_a2a_cols:
      self.assertIn(col, table_a2a)
    self.assertIn("bfloat16", table_a2a)
    self.assertIn("2x2x2", table_a2a)
    self.assertIn("2x2x1", table_a2a)
    self.assertIn("4096", table_a2a)
    self.assertIn("64.00", table_a2a)
    self.assertIn("350.12", table_a2a)
    self.assertIn("360.00", table_a2a)
    self.assertIn("0.0520", table_a2a)
    self.assertIn("0.0481", table_a2a)
    # Roofline columns go to summary.csv / detailed.json only, not stdout.
    self.assertNotIn("peak_ici_bandwidth_per_chip_gb_s", table_a2a)
    self.assertNotIn("87.53", table_a2a)

  def test_all_reduce_schema_coverage(self):
    """Verify AllReduceBenchmark REPORT_SCHEMA matches output keys."""
    params = {"matrix_dim": 64, "dtype": "bfloat16"}
    config = collectives.AllReduceParams(**params)
    bm = collectives.AllReduceBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC, mesh=self.mock_mesh
    )
    bm.setup()
    test_report_utils.assert_schema_matches_output(
        self, bm, ignored_keys=_COLLECTIVES_IGNORED_KEYS
    )

  @parameterized.named_parameters(
      (
          f"{case_name}_{hw_name}",
          bm_cls,
          config_cls,
          num_slices,
          expected_out,
          bytes_per_shard,
          hardware_spec,
          extra_coords,
          cores_per_chip,
      )
      for (
          case_name,
          bm_cls,
          config_cls,
          num_slices,
          expected_out,
          bytes_per_shard,
      ) in (
          # Ring all-reduce: 2 * (n - 1) / n * shard_bytes per device.
          (
              "all_reduce_two_slices",
              collectives.DcnAllReduceBenchmark,
              collectives.DcnAllReduceParams,
              2,
              lambda x: x * 2,
              1.0,
          ),
          (
              "all_reduce_four_slices",
              collectives.DcnAllReduceBenchmark,
              collectives.DcnAllReduceParams,
              4,
              lambda x: x * 4,
              1.5,
          ),
          # All-gather: (n - 1) * shard_bytes per device.
          (
              "all_gather_two_slices",
              collectives.DcnAllGatherBenchmark,
              collectives.DcnCollectivesParams,
              2,
              lambda x: np.tile(x, (2, 1, 1)),
              1.0,
          ),
          (
              "all_gather_four_slices",
              collectives.DcnAllGatherBenchmark,
              collectives.DcnCollectivesParams,
              4,
              lambda x: np.tile(x, (4, 1, 1)),
              3.0,
          ),
      )
      for hw_name, hardware_spec, extra_coords, cores_per_chip in (
          ("tpu7x", system.TPU7X_HARDWARE_SPEC, (0, 0), 2),
          ("v6e", system.V6E_HARDWARE_SPEC, (0,), 1),
      )
  )
  def test_dcn_schema_coverage(
      self,
      bm_cls,
      config_cls,
      num_slices,
      expected_out,
      bytes_per_shard,
      hardware_spec,
      extra_coords,
      cores_per_chip,
  ):
    """Verify DCN collective REPORT_SCHEMA, execution, and output keys."""
    config = config_cls(matrix_dim=64, dtype="float32")
    bm = bm_cls(config=config, hardware_spec=hardware_spec)
    _setup_on_dcn_mesh(
        bm,
        num_slices,
        extra_coords=extra_coords,
        cores_per_chip=cores_per_chip,
    )
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (64, 8, 128))
    out = bm.run_op(data)
    expected = expected_out(np.array(data))
    self.assertEqual(out.shape, expected.shape)
    for shard in out.addressable_shards:
      np.testing.assert_allclose(np.array(shard.data), expected, rtol=1e-5)
    metadata = bm.get_workload_metadata()
    self.assertEqual(metadata["replica_group_rank"], num_slices)
    shard_bytes = 64 * 8 * 128 * 4
    self.assertAlmostEqual(
        bm.get_total_bytes(), bytes_per_shard * shard_bytes
    )
    test_report_utils.assert_schema_matches_output(
        self, bm, ignored_keys=_COLLECTIVES_IGNORED_KEYS
    )
    # DCN reports the transfer size per device, with no devices_per_chip factor.
    shard_mib = 64 * 8 * 128 * 4 / (1024 * 1024)
    self.assertAlmostEqual(metadata["shard_size_mib"], shard_mib)
    self.assertAlmostEqual(
        metadata["transfer_size_per_device_mib"], bytes_per_shard * shard_mib
    )
    self.assertNotIn("transfer_size_per_chip_mib", metadata)
    metrics = bm.derive_chip_metrics(bm.calculate_metrics([1.0]))
    expected_gbps = (
        bm.get_total_bytes() * 8.0 * jax.local_device_count() / (0.001 * 1e9)
    )
    self.assertAlmostEqual(
        metrics["wall_clock_bandwidth_per_host_gbps"], expected_gbps
    )
    self.assertNotIn("wall_clock_bandwidth_per_chip_gb_s", metrics)

  @parameterized.named_parameters(
      # (name, bm_cls, config_cls, spec, group_type, expected)
      # Default hook: every core of a chip sends in parallel replica groups...
      (
          "default_parallel",
          collectives.AllReduceBenchmark,
          collectives.AllReduceParams,
          system.TPU7X_HARDWARE_SPEC,
          collectives.ReplicaGroupType.PARALLEL,
          2,
      ),
      # ...and the chip is counted once in non-parallel replica groups.
      (
          "default_non_parallel",
          collectives.AllReduceBenchmark,
          collectives.AllReduceParams,
          system.TPU7X_HARDWARE_SPEC,
          collectives.ReplicaGroupType.NON_PARALLEL,
          1,
      ),
      # All-to-all chunks are distinct, so every core sends in both modes.
      (
          "all_to_all_non_parallel",
          collectives.AllToAllBenchmark,
          collectives.IciCollectivesParams,
          system.TPU7X_HARDWARE_SPEC,
          collectives.ReplicaGroupType.NON_PARALLEL,
          2,
      ),
  )
  def test_sending_devices_per_chip(
      self, bm_cls, config_cls, spec, group_type, expected
  ):
    """Verify the per-chip scale factor of each ICI collective."""
    bm = bm_cls(config=config_cls(matrix_dim=64), hardware_spec=spec)
    self.assertEqual(
        bm._get_sending_devices_per_chip(group_type),  # pylint: disable=protected-access
        expected,
    )

  @parameterized.named_parameters(
      (f"{bm_name}_{hw_name}", bm_cls, config_cls, hardware_spec, extra_coords)
      for bm_name, bm_cls, config_cls in _DCN_BENCHMARKS
      for hw_name, hardware_spec, extra_coords in (
          ("tpu7x", system.TPU7X_HARDWARE_SPEC, (0, 0)),
          ("v6e", system.V6E_HARDWARE_SPEC, (0,)),
      )
  )
  def test_dcn_setup_single_slice_raises_error(
      self, bm_cls, config_cls, hardware_spec, extra_coords
  ):
    """Verify DcnCollectiveBenchmark.setup rejects fewer than 2 slices."""
    bm = bm_cls(
        config=config_cls(matrix_dim=64, dtype="float32"),
        hardware_spec=hardware_spec,
    )
    # Default CPU devices do not have slice_index -> treated as slice 0 only.
    with self.assertRaisesRegex(
        ValueError, "requires at least 2 slices for DCN collectives"
    ):
      bm.setup()

    # Single-slice TPU devices all having slice_index=0.
    single_slice_devices = [
        mock.Mock(
            id=i, coords=(i, *extra_coords), core_on_chip=0, slice_index=0
        )
        for i in range(4)
    ]
    with mock.patch.object(jax, "devices", return_value=single_slice_devices):
      with self.assertRaisesRegex(
          ValueError, "requires at least 2 slices for DCN collectives"
      ):
        bm.setup()

  @parameterized.named_parameters(
      (f"{bm_name}_{hw_name}", bm_cls, config_cls, hardware_spec, extra_coords)
      for bm_name, bm_cls, config_cls in _DCN_BENCHMARKS
      for hw_name, hardware_spec, extra_coords in (
          ("tpu7x", system.TPU7X_HARDWARE_SPEC, (0, 0)),
          ("v6e", system.V6E_HARDWARE_SPEC, (0,)),
      )
  )
  def test_dcn_setup_unequal_slice_device_counts_raises_error(
      self, bm_cls, config_cls, hardware_spec, extra_coords
  ):
    """Verify DcnCollectiveBenchmark.setup rejects slices with different device counts."""
    bm = bm_cls(
        config=config_cls(matrix_dim=64, dtype="float32"),
        hardware_spec=hardware_spec,
    )
    mismatched_devices = [
        mock.Mock(
            id=0, coords=(0, *extra_coords), core_on_chip=0, slice_index=0
        ),
        mock.Mock(
            id=1, coords=(1, *extra_coords), core_on_chip=0, slice_index=0
        ),
        mock.Mock(
            id=2, coords=(0, *extra_coords), core_on_chip=0, slice_index=1
        ),
    ]
    with mock.patch.object(jax, "devices", return_value=mismatched_devices):
      with self.assertRaisesRegex(
          ValueError, "All slices must have the same number of devices"
      ):
        bm.setup()

  @parameterized.named_parameters(
      # (n - 1) / n of the local buffer per device, with no devices_per_chip
      # factor even though TPU7X_HARDWARE_SPEC has 2 devices per chip.
      ("two_slices", 2, 0.5),
      ("four_slices", 4, 0.75),
  )
  def test_dcn_all_to_all_output_bytes_and_schema(
      self, num_slices, bytes_per_shard
  ):
    """Verify DCN all-to-all output chunks, transfer bytes and REPORT_SCHEMA."""
    self.assertEqual(system.TPU7X_HARDWARE_SPEC.devices_per_chip, 2)
    bm = collectives.DcnAllToAllBenchmark(
        config=collectives.DcnCollectivesParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    _setup_on_dcn_mesh(bm, num_slices)
    self.assertEqual(bm.mesh.shape["dcn"], num_slices)
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (64, 8, 128))
    out = bm.run_op(data)
    self.assertEqual(out.shape, (64, 8, 128))
    # Every replica holds the same input, so the device in slice s receives
    # chunk s from every slice: chunk s tiled num_slices times.
    x = np.array(data)
    chunk = 64 // num_slices
    for shard in out.addressable_shards:
      slice_id = int(np.argwhere(bm.mesh.devices == shard.device)[0][0])
      expected = np.tile(
          x[slice_id * chunk : (slice_id + 1) * chunk], (num_slices, 1, 1)
      )
      np.testing.assert_allclose(np.array(shard.data), expected, rtol=1e-5)
    metadata = bm.get_workload_metadata()
    self.assertEqual(metadata["replica_group_rank"], num_slices)
    shard_bytes = 64 * 8 * 128 * 4
    self.assertAlmostEqual(
        metadata["transfer_size_per_device_mib"],
        bytes_per_shard * shard_bytes / 2**20,
    )
    self.assertNotIn("transfer_size_per_chip_mib", metadata)
    self.assertAlmostEqual(metadata["shard_size_mib"], shard_bytes / 2**20)
    test_report_utils.assert_schema_matches_output(
        self, bm, ignored_keys=_COLLECTIVES_IGNORED_KEYS
    )
    metrics = bm.derive_chip_metrics(bm.calculate_metrics([1.0]))
    expected_gbps = (
        bm.get_total_bytes() * 8.0 * jax.local_device_count() / (0.001 * 1e9)
    )
    self.assertAlmostEqual(
        metrics["wall_clock_bandwidth_per_host_gbps"], expected_gbps
    )
    self.assertNotIn("wall_clock_bandwidth_per_chip_gb_s", metrics)

  @parameterized.named_parameters(
      ("two_slices", 2, 64, 0.25),
      ("three_slices", 3, 63, 0.24609375),
      ("five_slices", 5, 60, 0.234375),
  )
  def test_dcn_all_to_all_floors_matrix_dim(
      self, num_slices, effective_dim, expected_shard_mib
  ):
    """Verify DCN all-to-all floors matrix_dim across n in {2, 3, 5}."""
    config = collectives.DcnCollectivesParams(matrix_dim=64, dtype="float32")
    bm = collectives.DcnAllToAllBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    _setup_on_dcn_mesh(bm, num_slices)

    (data,) = bm.generate_inputs()
    metadata = bm.get_workload_metadata()
    self.assertEqual(config.matrix_dim, 64)
    self.assertEqual(bm.config.matrix_dim, effective_dim)
    self.assertEqual(bm.get_run_identifier(), f"dim_{effective_dim}")
    self.assertEqual(data.shape, (effective_dim, 8, 128))
    self.assertAlmostEqual(metadata["shard_size_mib"], expected_shard_mib)
    self.assertEqual(metadata["requested_matrix_dim"], 64)

  @parameterized.named_parameters(
      ("all_to_all", collectives.AllToAllBenchmark),
      ("reduce_scatter", collectives.ReduceScatterBenchmark),
  )
  def test_tiled_collective_floors_matrix_dim_and_logs_warning(self, bm_cls):
    """Verify tiled ICI collectives floor indivisible matrix_dim with warning."""
    bm = bm_cls(
        config=bm_cls.Config(matrix_dim=65, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    with self.assertLogs(level="WARNING") as cm:
      bm.setup()

    self.assertIn(
        f"{bm_cls.__name__}: flooring matrix_dim from 65 to 64 (largest"
        " multiple of replica group size 4).",
        "\n".join(cm.output),
    )
    self.assertEqual(bm.config.matrix_dim, 64)
    self.assertEqual(bm.get_run_identifier(), "dim_64")
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (64, 8, 128))
    self.assertEqual(bm.get_workload_metadata()["requested_matrix_dim"], 65)

  @parameterized.named_parameters(
      ("all_gather", collectives.AllGatherBenchmark),
      ("all_reduce", collectives.AllReduceBenchmark),
  )
  def test_non_tiled_collective_keeps_matrix_dim(self, bm_cls):
    """Verify non-tiled collectives keep matrix_dim and omit requested_matrix_dim."""
    bm = bm_cls(
        config=bm_cls.Config(matrix_dim=65, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    bm.setup()

    self.assertEqual(bm.config.matrix_dim, 65)
    (data,) = bm.generate_inputs()
    self.assertEqual(data.shape, (65, 8, 128))
    self.assertNotIn("requested_matrix_dim", bm.get_workload_metadata())

  @parameterized.named_parameters(
      ("all_to_all", collectives.AllToAllBenchmark),
      ("reduce_scatter", collectives.ReduceScatterBenchmark),
  )
  def test_tiled_collective_reports_requested_matrix_dim_for_group_of_one(
      self, bm_cls
  ):
    """Verify tiled collectives keep requested_matrix_dim when R = 1."""
    bm = bm_cls(
        config=bm_cls.Config(
            matrix_dim=65,
            dtype="float32",
            mesh_shape="2x2",
            sharding_strategy="1x1",
        ),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    bm.setup()

    metadata = bm.get_workload_metadata()
    self.assertEqual(metadata["replica_group_rank"], 1)
    self.assertEqual(bm.config.matrix_dim, 65)
    self.assertEqual(metadata["requested_matrix_dim"], 65)

  @parameterized.named_parameters(
      ("all_to_all", collectives.AllToAllBenchmark),
      ("reduce_scatter", collectives.ReduceScatterBenchmark),
  )
  def test_tiled_collective_matrix_dim_smaller_than_group_size_raises_error(
      self, bm_cls
  ):
    """Verify tiled ICI collectives reject matrix_dim < group size."""
    bm = bm_cls(
        config=bm_cls.Config(matrix_dim=3, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    with self.assertRaisesRegex(
        ValueError,
        rf"{bm_cls.__name__}: matrix_dim \(3\) must be >= the replica group"
        r" size \(4\)",
    ):
      bm.setup()

  def test_dcn_all_to_all_matrix_dim_smaller_than_group_size_raises_error(
      self,
  ):
    """Verify DCN all-to-all rejects matrix_dim < number of slices."""
    dcn_bm = collectives.DcnAllToAllBenchmark(
        config=collectives.DcnCollectivesParams(matrix_dim=4, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    with self.assertRaisesRegex(
        ValueError,
        r"DcnAllToAllBenchmark: matrix_dim \(4\) must be >= the replica group"
        r" size \(5\)",
    ):
      _setup_on_dcn_mesh(dcn_bm, num_slices=5)

  def test_all_to_all_and_dcn_all_reduce_op_scope_by_topology(self):
    """Verify ICI all-to-all lowers inside MARKER and DCN collectives do not."""
    ici_bm = collectives.AllToAllBenchmark(
        config=collectives.IciCollectivesParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    ici_bm.setup()
    (ici_x,) = ici_bm.generate_inputs()
    self.assertIn(
        constants.MARKER,
        ici_bm._jit_fn.lower(ici_x).as_text(debug_info=True),  # pylint: disable=protected-access
    )

    dcn_a2a_bm = collectives.DcnAllToAllBenchmark(
        config=collectives.DcnCollectivesParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    _setup_on_dcn_mesh(dcn_a2a_bm, num_slices=2)
    (dcn_a2a_x,) = dcn_a2a_bm.generate_inputs()
    self.assertNotIn(
        constants.MARKER,
        dcn_a2a_bm._jit_fn.lower(dcn_a2a_x).as_text(debug_info=True),  # pylint: disable=protected-access
    )

    dcn_ar_bm = collectives.DcnAllReduceBenchmark(
        config=collectives.DcnAllReduceParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    _setup_on_dcn_mesh(dcn_ar_bm, num_slices=2)
    (dcn_ar_x,) = dcn_ar_bm.generate_inputs()
    self.assertNotIn(
        constants.MARKER,
        dcn_ar_bm._jit_fn.lower(dcn_ar_x).as_text(debug_info=True),  # pylint: disable=protected-access
    )

  def test_all_gather_op_scope_by_topology(self):
    """Verify ICI all-gather lowers inside MARKER and DCN all-gather does not."""
    ici_bm = collectives.AllGatherBenchmark(
        config=collectives.IciCollectivesParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    ici_bm.setup()
    (ici_x,) = ici_bm.generate_inputs()
    self.assertIn(
        constants.MARKER,
        ici_bm._jit_fn.lower(ici_x).as_text(debug_info=True),  # pylint: disable=protected-access
    )

    dcn_bm = collectives.DcnAllGatherBenchmark(
        config=collectives.DcnCollectivesParams(matrix_dim=64, dtype="float32"),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    _setup_on_dcn_mesh(dcn_bm, num_slices=2)
    (dcn_x,) = dcn_bm.generate_inputs()
    self.assertNotIn(
        constants.MARKER,
        dcn_bm._jit_fn.lower(dcn_x).as_text(debug_info=True),  # pylint: disable=protected-access
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="host_send",
          event={
              "name": "send",
              "ph": "X",
              "args": {"hlo_category": "host send", "sf": 1},
          },
          expected=True,
      ),
      dict(
          testcase_name="host_recv",
          event={
              "name": "recv.1",
              "ph": "X",
              "args": {"hlo_category": "host recv", "sf": 1},
          },
          expected=True,
      ),
      dict(
          testcase_name="host_send_done",
          event={
              "name": "send-done",
              "ph": "X",
              "args": {
                  "group_id": 133,
                  "hlo_category": "host send-done",
                  "bytes_accessed": 24,
                  "device_offset_ps": 103782804193277,
                  "device_duration_ps": 161012655462,
                  "sf": 1,
              },
          },
          expected=True,
      ),
      dict(
          testcase_name="host_recv_done",
          event={
              "name": "recv-done.1",
              "ph": "X",
              "args": {
                  "group_id": 133,
                  "hlo_category": "host recv-done",
                  "bytes_accessed": 4294967296,
                  "device_offset_ps": 104219147405762,
                  "device_duration_ps": 312088012005,
                  "sf": 1,
              },
          },
          expected=True,
      ),
      dict(
          testcase_name="slice_add_loop_fusion",
          event={
              "name": "slice_add_fusion",
              "ph": "X",
              "args": {
                  "group_id": 133,
                  "hlo_category": "loop fusion",
                  "model_flops": 1073741824,
                  "device_offset_ps": 104175604421369,
                  "device_duration_ps": 1996888355,
                  "sf": 1,
              },
          },
          expected=True,
      ),
      dict(
          testcase_name="async_send_start_included",
          event={
              "name": "send-start",
              "ph": "X",
              "args": {"hlo_category": "host send"},
          },
          expected=True,
      ),
      dict(
          testcase_name="async_recv_start_included",
          event={
              "name": "recv-start",
              "ph": "X",
              "args": {"hlo_category": "host recv"},
          },
          expected=True,
      ),
      dict(
          testcase_name="data_formatting_copy_included",
          event={
              "name": "copy.3",
              "ph": "X",
              "args": {"hlo_category": "data formatting"},
          },
          expected=True,
      ),
      dict(
          testcase_name="pad_included",
          event={"name": "pad", "ph": "X", "args": {"hlo_category": "pad"}},
          expected=True,
      ),
      dict(
          testcase_name="slice_included",
          event={"name": "slice", "ph": "X", "args": {"hlo_category": "slice"}},
          expected=True,
      ),
      dict(
          testcase_name="future_hlo_op_included",
          event={
              "name": "dynamic-slice",
              "ph": "X",
              "args": {"hlo_category": "dynamic-slice"},
          },
          expected=True,
      ),
      dict(
          testcase_name="barrier_cores_excluded",
          event={"name": "barrier-cores", "ph": "X", "args": {}},
          expected=False,
      ),
      dict(
          testcase_name="xla_module_excluded",
          event={
              "name": "jit_all_reduce_sharded(1)",
              "ph": "X",
              "args": {"core_type": "0"},
          },
          expected=False,
      ),
      dict(
          testcase_name="metadata_event_excluded",
          event={
              "name": "thread_name",
              "ph": "M",
              "args": {"hlo_category": "host send"},
          },
          expected=False,
      ),
      dict(
          testcase_name="empty_hlo_category_excluded",
          event={"name": "unknown", "ph": "X", "args": {"hlo_category": "  "}},
          expected=False,
      ),
  )
  def test_dcn_match_xprof_op_fallback(self, event, expected):
    """Verify fallback matcher includes all on-device XLA HLO ops and excludes TraceMe/metadata."""
    bm = collectives.DcnAllReduceBenchmark(
        config=collectives.DcnAllReduceParams(),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    self.assertEqual(bm.match_xprof_op_fallback(event), expected)

  @parameterized.named_parameters(
      (
          "dcn_all_reduce",
          collectives.DcnAllReduceBenchmark,
          collectives.DcnAllReduceParams,
      ),
      (
          "dcn_all_gather",
          collectives.DcnAllGatherBenchmark,
          collectives.DcnCollectivesParams,
      ),
  )
  def test_dcn_post_run_processing_syncs_global_devices(
      self, bm_cls, config_cls
  ):
    """Verify post_run_processing calls sync_global_devices after each run."""
    bm = bm_cls(
        config=config_cls(),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    with mock.patch.object(
        multihost_utils, "sync_global_devices", autospec=True
    ) as mock_sync:
      bm.post_run_processing(outputs=None, run_index=3)
    mock_sync.assert_called_once_with(f"{bm_cls.__name__}:measure:3")

  def test_dcn_all_to_all_post_run_processing_does_not_sync(self):
    """Verify dcn_all_to_all post_run_processing does not sync hosts."""
    bm = collectives.DcnAllToAllBenchmark(
        config=collectives.DcnCollectivesParams(),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    with mock.patch.object(
        multihost_utils, "sync_global_devices", autospec=True
    ) as mock_sync:
      bm.post_run_processing(outputs=None, run_index=3)
    mock_sync.assert_not_called()

  @parameterized.named_parameters(*_DCN_BENCHMARKS)
  def test_dcn_setup_rejects_nonzero_min_duration(self, bm_cls, config_cls):
    """Verify setup rejects min_duration_s != 0 to avoid multihost deadlocks."""
    bm_nonzero = bm_cls(
        config=config_cls(min_duration_s=1.0),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    with self.assertRaisesRegex(ValueError, "min_duration_s=0"):
      bm_nonzero.setup()

    bm_zero = bm_cls(
        config=config_cls(min_duration_s=0.0),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    with mock.patch.object(
        collectives.BaseCollectiveBenchmark, "setup"
    ) as mock_super_setup:
      bm_zero.setup()
    mock_super_setup.assert_called_once_with()

  def _write_dcn_trace(self, module_name: str) -> str:
    """Writes a 2-device, 2-step DCN XProf trace with an interleaved barrier."""
    trace_dir = self.create_tempdir().full_path
    trace_path = os.path.join(trace_dir, "dcn_host0.trace.json.gz")

    def _x_event(
        pid: int,
        tid: int,
        name: str,
        start_ms: float,
        dur_ms: float,
        hlo_category: str | None = None,
    ) -> dict[str, Any]:
      args: dict[str, Any] = {
          "device_offset_ps": int(round(start_ms * 1_000_000_000)),
          "device_duration_ps": int(round(dur_ms * 1_000_000_000)),
      }
      if hlo_category is not None:
        args["hlo_category"] = hlo_category
      return {
          "ph": "X",
          "pid": pid,
          "tid": tid,
          "name": name,
          "ts": start_ms * 1000.0,
          "dur": dur_ms * 1000.0,
          "args": args,
      }

    # 2 local devices (/device:TPU:0 -> pid 3, /device:TPU:1 -> pid 4), 2 timed
    # steps interleaved with a sync_global_devices() barrier (`jit__identity_fn`
    # excluded by profiler.py):
    # Step 0: barrier-cores excluded; pad..slice (103 ms) on TPU:0,
    #         send..copy.3 (82 ms) on TPU:1 -> local max 103 ms.
    # Step 1: barrier-cores excluded; send..copy.3 (72 ms) on TPU:0,
    #         send-start..copy.3 (122 ms) on TPU:1 -> local max 122 ms.
    # local_slowest_per_step = [103 ms, 122 ms] (p50 = 112.5 ms).
    trace_events = [
        {
            "ph": "M",
            "pid": 3,
            "name": "process_name",
            "args": {"name": "/device:TPU:0"},
        },
        {
            "ph": "M",
            "pid": 4,
            "name": "process_name",
            "args": {"name": "/device:TPU:1"},
        },
        {
            "ph": "M",
            "pid": 3,
            "tid": 2,
            "name": "thread_name",
            "args": {"name": "XLA Modules"},
        },
        {
            "ph": "M",
            "pid": 4,
            "tid": 2,
            "name": "thread_name",
            "args": {"name": "XLA Modules"},
        },
        # Step 0 on TPU:0 (pid 3): 1 ms barrier-cores (excluded) + 103 ms
        # XLA Ops (pad..slice)
        _x_event(3, 2, module_name, 9.0, 104.0),
        _x_event(3, 7, "barrier-cores", 9.0, 1.0),
        _x_event(3, 3, "pad", 10.0, 2.0, "pad"),
        _x_event(3, 3, "send", 12.0, 0.0, "host send"),
        _x_event(3, 3, "recv-done", 20.0, 40.0, "host recv-done"),
        _x_event(3, 3, "slice_add_fusion", 60.0, 2.0, "loop fusion"),
        _x_event(3, 3, "recv-done.1", 62.0, 49.0, "host recv-done"),
        _x_event(3, 3, "slice", 111.0, 2.0, "slice"),
        # Interleaved sync_global_devices() barrier step on TPU:0 (excluded).
        _x_event(3, 2, "jit__identity_fn(1)", 140.0, 5.0),
        _x_event(3, 3, "all-reduce", 141.0, 4.0, "all-reduce"),
        # Step 0 on TPU:1 (pid 4): 1 ms barrier-cores (excluded) + 82 ms
        # XLA Ops (send..copy.3)
        _x_event(4, 2, module_name, 9.0, 83.0),
        _x_event(4, 7, "barrier-cores", 9.0, 1.0),
        _x_event(4, 3, "send", 10.0, 0.0, "host send"),
        _x_event(4, 3, "recv-done.1", 40.0, 50.0, "host recv-done"),
        _x_event(4, 3, "copy.3", 90.0, 2.0, "data formatting"),
        # Interleaved sync_global_devices() barrier step on TPU:1 (excluded).
        _x_event(4, 2, "jit__identity_fn(1)", 140.0, 5.0),
        _x_event(4, 3, "all-reduce", 141.0, 4.0, "all-reduce"),
        # Step 1 on TPU:0 (pid 3): 2 ms barrier-cores (excluded) + 72 ms
        # XLA Ops ending with copy.3
        _x_event(3, 2, module_name, 198.0, 74.0),
        _x_event(3, 7, "barrier-cores", 198.0, 2.0),
        _x_event(3, 3, "send", 200.0, 0.0, "host send"),
        _x_event(3, 3, "recv-done", 210.0, 58.0, "host recv-done"),
        _x_event(3, 3, "slice_add_fusion", 268.0, 2.0, "loop fusion"),
        _x_event(3, 3, "copy.3", 270.0, 2.0, "data formatting"),
        # Step 1 on TPU:1 (pid 4): 2 ms barrier-cores (excluded) + 122 ms
        # XLA Ops starting with send-start and ending with copy.3
        _x_event(4, 2, module_name, 198.0, 124.0),
        _x_event(4, 7, "barrier-cores", 198.0, 2.0),
        _x_event(4, 3, "send-start", 200.0, 0.0, "host send"),
        _x_event(4, 3, "recv-done", 220.0, 98.0, "host recv-done"),
        _x_event(4, 3, "slice_add_fusion", 318.0, 2.0, "loop fusion"),
        _x_event(4, 3, "copy.3", 320.0, 2.0, "data formatting"),
    ]
    with gzip.open(trace_path, "wt", encoding="utf-8") as f:
      json.dump({"traceEvents": trace_events}, f)
    return trace_dir

  def test_dcn_all_reduce_xprof_fallback_and_global_slowest_per_step(self):
    """Verify DCN XProf fallback and global_slowest_per_step end-to-end."""
    # Remote slice (host 1) local maxima = [90 ms, 130 ms] ->
    # global_slowest_per_step = [103 ms, 130 ms] (p50 = 116.5 ms).
    trace_dir = self._write_dcn_trace("jit_all_reduce_sharded(1)")
    bm = collectives.DcnAllReduceBenchmark(
        config=collectives.DcnAllReduceParams(
            matrix_dim=64, dtype="float32", warmup_tries=0, num_runs=2
        ),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir=trace_dir,
            device_timing_aggregation=(
                constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP
            ),
        ),
    )
    self.assertTrue(bm.xprof_disable_host_tracer)
    _setup_on_dcn_mesh(bm, num_slices=2)
    bm._xprof_dir_actual = trace_dir  # pylint: disable=protected-access
    two_local_devs = list(_ALL_CPU_DEVICES[:2])
    with (
        mock.patch.object(jax, "local_devices", return_value=two_local_devs),
        mock.patch.object(jax, "local_device_count", return_value=2),
        mock.patch.object(
            multihost_utils,
            "process_allgather",
            autospec=True,
            side_effect=[
                np.array([[0, 2], [0, 2]], dtype=np.int32),
                np.array([[103.0, 122.0], [90.0, 130.0]], dtype=np.float32),
            ],
        ),
        mock.patch.object(
            profiler, "upload_xprof_trace", autospec=True, return_value=None
        ),
    ):
      metrics = bm.calculate_metrics([105.0, 135.0])
      metrics, xprof_res = bm._apply_xprof_timing_and_sync(metrics)  # pylint: disable=protected-access
      per_dev_summary = bm._summarize_metrics_per_local_device(  # pylint: disable=protected-access
          xprof_res.per_local_device_durations
      )

    self.assertEqual(metrics["xprof_captured_runs"], 2)
    self.assertAlmostEqual(metrics["xprof_p50_ms"], 116.5, places=4)
    expected_xprof_gbps = (
        bm.get_total_bytes() * 8.0 * 2 / ((116.5 / 1000.0) * 1e9)
    )
    self.assertAlmostEqual(
        metrics["xprof_bandwidth_per_host_gbps"], expected_xprof_gbps, places=4
    )
    self.assertIsNone(xprof_res.measured_device)
    self.assertEqual(xprof_res.durations, [103.0, 130.0])
    self.assertIsNotNone(per_dev_summary)
    self.assertAlmostEqual(
        per_dev_summary["process_0/TPU:0"]["p50_ms"], 87.5, places=4
    )
    self.assertAlmostEqual(
        per_dev_summary["process_0/TPU:1"]["p50_ms"], 102.0, places=4
    )

  def test_dcn_all_gather_xprof_local_slowest_per_step(self):
    """Verify DCN all-gather XProf fallback and local_slowest_per_step."""
    trace_dir = self._write_dcn_trace("jit_all_gather_sharded(1)")
    bm = collectives.DcnAllGatherBenchmark(
        config=collectives.DcnCollectivesParams(
            matrix_dim=64, dtype="float32", warmup_tries=0, num_runs=2
        ),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir=trace_dir,
            device_timing_aggregation=(
                constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP
            ),
        ),
    )
    self.assertTrue(bm.xprof_disable_host_tracer)
    _setup_on_dcn_mesh(bm, num_slices=2)
    bm._xprof_dir_actual = trace_dir  # pylint: disable=protected-access
    two_local_devs = list(_ALL_CPU_DEVICES[:2])
    with (
        mock.patch.object(jax, "local_devices", return_value=two_local_devs),
        mock.patch.object(jax, "local_device_count", return_value=2),
        mock.patch.object(
            multihost_utils, "process_allgather", autospec=True
        ) as mock_allgather,
        mock.patch.object(
            profiler, "upload_xprof_trace", autospec=True, return_value=None
        ),
    ):
      metrics = bm.calculate_metrics([105.0, 135.0])
      metrics, xprof_res = bm._apply_xprof_timing_and_sync(metrics)  # pylint: disable=protected-access
      per_dev_summary = bm._summarize_metrics_per_local_device(  # pylint: disable=protected-access
          xprof_res.per_local_device_durations
      )

    mock_allgather.assert_not_called()
    self.assertEqual(metrics["xprof_captured_runs"], 2)
    self.assertAlmostEqual(metrics["xprof_p50_ms"], 112.5, places=4)
    expected_xprof_gbps = (
        bm.get_total_bytes() * 8.0 * 2 / ((112.5 / 1000.0) * 1e9)
    )
    self.assertAlmostEqual(
        metrics["xprof_bandwidth_per_host_gbps"], expected_xprof_gbps, places=4
    )
    self.assertIsNone(xprof_res.measured_device)
    self.assertEqual(xprof_res.durations, [103.0, 122.0])
    self.assertIsNotNone(per_dev_summary)
    self.assertAlmostEqual(
        per_dev_summary["process_0/TPU:0"]["p50_ms"], 87.5, places=4
    )
    self.assertAlmostEqual(
        per_dev_summary["process_0/TPU:1"]["p50_ms"], 102.0, places=4
    )

  def test_all_gather_schema_coverage(self):
    """Verify AllGatherBenchmark REPORT_SCHEMA matches output keys."""
    params = {"matrix_dim": 64, "dtype": "bfloat16"}
    config = collectives.IciCollectivesParams(**params)
    bm = collectives.AllGatherBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    bm.setup()
    test_report_utils.assert_schema_matches_output(
        self, bm, ignored_keys=_COLLECTIVES_IGNORED_KEYS
    )

  def test_all_to_all_schema_coverage(self):
    """Verify AllToAllBenchmark REPORT_SCHEMA matches output keys."""
    params = {"matrix_dim": 64, "dtype": "bfloat16"}
    config = collectives.IciCollectivesParams(**params)
    bm = collectives.AllToAllBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    bm.setup()
    test_report_utils.assert_schema_matches_output(
        self, bm, ignored_keys=_COLLECTIVES_IGNORED_KEYS
    )

  def test_reduce_scatter_schema_coverage(self):
    """Verify ReduceScatterBenchmark REPORT_SCHEMA matches output keys."""
    params = {"matrix_dim": 64, "dtype": "bfloat16"}
    config = collectives.IciCollectivesParams(**params)
    bm = collectives.ReduceScatterBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    bm.setup()
    test_report_utils.assert_schema_matches_output(
        self, bm, ignored_keys=_COLLECTIVES_IGNORED_KEYS
    )

  @parameterized.named_parameters(
      (
          "collectives",
          collectives.CollectivesParams,
          base.SingleDtypeBenchmarkParams,
          (),
          {"matrix_dim", "seed"},
      ),
      (
          "ici_collectives",
          collectives.IciCollectivesParams,
          collectives.CollectivesParams,
          (),
          {"mesh_shape", "device_placement", "sharding_strategy"},
      ),
      (
          "dcn_collectives",
          collectives.DcnCollectivesParams,
          collectives.CollectivesParams,
          (),
          set(),
      ),
      (
          "all_reduce",
          collectives.AllReduceParams,
          collectives.IciCollectivesParams,
          (collectives.AllReduceParamsMixin,),
          {"reduce_op"},
      ),
      (
          "dcn_all_reduce",
          collectives.DcnAllReduceParams,
          collectives.DcnCollectivesParams,
          (collectives.AllReduceParamsMixin,),
          {"reduce_op"},
      ),
  )
  def test_collectives_params_hierarchy(
      self, param_cls, parent_cls, mixins, expected_new_fields
  ):
    """Verify inheritance and field segregation across collective params."""
    for base_cls in (parent_cls, *mixins):
      self.assertTrue(issubclass(param_cls, base_cls))
    parent_fields = {f.name for f in dataclasses.fields(parent_cls)}
    actual_fields = {f.name for f in dataclasses.fields(param_cls)}
    self.assertEqual(actual_fields, parent_fields | expected_new_fields)
    self.assertFalse(
        issubclass(collectives.AllReduceParamsMixin, base.BaseBenchmarkParams)
    )
    self.assertEqual(
        [f.name for f in dataclasses.fields(collectives.AllReduceParamsMixin)],
        ["reduce_op"],
    )
    self.assertEqual(
        collectives.AllReduceParams.__mro__[1:3],
        (collectives.AllReduceParamsMixin, collectives.IciCollectivesParams),
    )
    self.assertEqual(
        collectives.DcnAllReduceParams.__mro__[1:3],
        (collectives.AllReduceParamsMixin, collectives.DcnCollectivesParams),
    )

  def test_collectives_use_ici_not_hbm_roofline_analysis(self):
    """Verify ICI collectives compare against the ICI peak, never HBM."""
    bm = self._make_ici_benchmark(
        collectives.AllReduceBenchmark,
        replica_group=_mock_tpu7x_devices((2, 2, 1)),
        topology_devices=_mock_tpu7x_devices((2, 2, 1)),
    )
    result_metrics = bm.apply_roofline_analysis(
        {"wall_clock_bandwidth_per_chip_gb_s": 95.0, "wall_clock_avg_ms": 1.0}
    )
    self.assertEqual(bm.roofline_mode, constants.RooflineMode.NETWORK_ICI)
    self.assertAlmostEqual(
        result_metrics["peak_ici_bandwidth_per_chip_gb_s"], 200.0
    )
    self.assertAlmostEqual(
        result_metrics["wall_clock_roofline_efficiency_pct"], 47.5
    )
    self.assertNotIn("roofline_tflops_per_device", result_metrics)
    self.assertNotIn("peak_hbm_bandwidth_per_device_gb_s", result_metrics)
    self.assertNotIn("roofline_bound_by", result_metrics)

  def test_zero_latency_and_get_total_bytes(self):
    """Verify zero-latency guard in calculate_throughput_metrics and get_total_bytes."""
    params = {"matrix_dim": 64, "dtype": "bfloat16"}
    config = collectives.AllReduceParams(**params)
    bm = collectives.AllReduceBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    bm.setup()
    self.assertGreater(bm.get_total_bytes(), 0.0)
    zero_metrics = bm.calculate_throughput_metrics(
        0.0, constants.TimingDomain.WALL_CLOCK
    )
    self.assertEqual(
        zero_metrics["wall_clock_bandwidth_per_chip_gb_s"], float("inf")
    )

  def test_single_rank_replica_group_returns_zero_bandwidth(self):
    """Verify calculate_throughput_metrics returns 0.0 bandwidth when replica_group_rank == 1."""
    config = collectives.AllReduceParams(
        matrix_dim=64,
        dtype="bfloat16",
        mesh_shape="2x2",
        sharding_strategy="1x1",
    )
    bm = collectives.AllReduceBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
    )
    bm.setup()
    metadata = bm.get_workload_metadata()
    self.assertEqual(metadata["replica_group_rank"], 1)
    self.assertEqual(metadata["replica_group_type"], "non-parallel")
    self.assertNotIn("sharding_size", metadata)
    throughput_metrics = bm.calculate_throughput_metrics(
        1.0, constants.TimingDomain.WALL_CLOCK
    )
    self.assertEqual(
        throughput_metrics["wall_clock_bandwidth_per_chip_gb_s"], 0.0
    )
    metrics = bm.calculate_metrics([1.0])
    self.assertEqual(metrics["wall_clock_bandwidth_per_chip_gb_s"], 0.0)
    self.assertNotIn("sharding_size", metrics)

  def test_default_device_placement_uses_mesh_utils(self):
    """Verify default device_placement builds the mesh via mesh_utils."""
    config = collectives.IciCollectivesParams(
        matrix_dim=64,
        dtype="bfloat16",
        mesh_shape="2x2",
        sharding_strategy="2x2",
    )
    self.assertEqual(
        config.device_placement, collectives.DevicePlacement.MESH_UTILS
    )
    bm = collectives.AllGatherBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    with mock.patch.object(
        collectives.mesh_utils,
        "create_device_mesh",
        wraps=collectives.mesh_utils.create_device_mesh,
    ) as mock_create:
      bm.setup()
    mock_create.assert_called_once_with([2, 2], devices=jax.devices())
    self.assertEqual(bm.mesh.devices.shape, (2, 2))

  @parameterized.named_parameters(
      ("full_mesh", "2x2", (256, 8, 128)),
      ("sub_axis", "2x1", (128, 8, 128)),
  )
  def test_id_sorted_device_placement_builds_sorted_mesh(
      self, sharding_strategy, expected_out_shape
  ):
    """Verify id_sorted builds the mesh from devices sorted ascending by id."""
    config = collectives.IciCollectivesParams(
        matrix_dim=64,
        dtype="bfloat16",
        mesh_shape="2x2",
        sharding_strategy=sharding_strategy,
        device_placement="id_sorted",
    )
    bm = collectives.AllGatherBenchmark(
        config=config, hardware_spec=system.TPU7X_HARDWARE_SPEC
    )
    with mock.patch.object(
        collectives.mesh_utils, "create_device_mesh"
    ) as mock_create:
      bm.setup()
    mock_create.assert_not_called()

    self.assertEqual(bm.mesh.devices.shape, (2, 2))
    flat_ids = [d.id for d in bm.mesh.devices.flatten()]
    self.assertEqual(flat_ids, sorted(d.id for d in jax.devices()))

    (data,) = bm.generate_inputs()
    out = bm.run_op(data)
    self.assertEqual(out.shape, expected_out_shape)

  def test_all_reduce_lowering_has_marker(self):
    """Verify the all-reduce op is lowered inside the MARKER named scope."""
    config = collectives.AllReduceParams(matrix_dim=64, dtype="float32")
    bm = collectives.AllReduceBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    bm.setup()
    (x,) = bm.generate_inputs()
    lowered_text = bm._jit_fn.lower(x).as_text(debug_info=True)  # pylint: disable=protected-access
    self.assertIn("MARKER!!!", lowered_text)

  @parameterized.named_parameters(
      (
          "base",
          collectives.BaseCollectiveBenchmark,
          (base.BaseBenchmark,),
          collectives.CollectivesParams,
      ),
      (
          "ici_base",
          collectives.IciCollectiveBenchmark,
          (collectives.BaseCollectiveBenchmark,),
          collectives.IciCollectivesParams,
      ),
      (
          "dcn_base",
          collectives.DcnCollectiveBenchmark,
          (collectives.BaseCollectiveBenchmark,),
          collectives.DcnCollectivesParams,
      ),
      (
          "all_gather",
          collectives.AllGatherBenchmark,
          (
              collectives.AllGatherOpMixin,
              collectives.IciLinkCountRooflineMixin,
              collectives.IciCollectiveBenchmark,
          ),
          collectives.IciCollectivesParams,
      ),
      (
          "all_to_all",
          collectives.AllToAllBenchmark,
          (collectives.AllToAllOpMixin, collectives.IciCollectiveBenchmark),
          collectives.IciCollectivesParams,
      ),
      (
          "reduce_scatter",
          collectives.ReduceScatterBenchmark,
          (
              collectives.IciLinkCountRooflineMixin,
              collectives.IciCollectiveBenchmark,
          ),
          collectives.ReduceScatterParams,
      ),
      (
          "all_reduce",
          collectives.AllReduceBenchmark,
          (
              collectives.AllReduceOpMixin,
              collectives.IciLinkCountRooflineMixin,
              collectives.IciCollectiveBenchmark,
          ),
          collectives.AllReduceParams,
      ),
      (
          "dcn_all_reduce",
          collectives.DcnAllReduceBenchmark,
          (collectives.AllReduceOpMixin, collectives.DcnCollectiveBenchmark),
          collectives.DcnAllReduceParams,
      ),
      (
          "dcn_all_gather",
          collectives.DcnAllGatherBenchmark,
          (collectives.AllGatherOpMixin, collectives.DcnCollectiveBenchmark),
          collectives.DcnCollectivesParams,
      ),
      (
          "dcn_all_to_all",
          collectives.DcnAllToAllBenchmark,
          (collectives.AllToAllOpMixin, collectives.DcnCollectiveBenchmark),
          collectives.DcnCollectivesParams,
      ),
  )
  def test_collective_benchmark_hierarchy(
      self, bm_cls, expected_bases, expected_config
  ):
    """Verify the topology-neutral base, ICI/DCN bases, and the op mixin."""
    self.assertEqual(
        bm_cls.__mro__[1 : 1 + len(expected_bases)], expected_bases
    )
    self.assertIs(bm_cls.Config, expected_config)
    self.assertNotIn(
        "REPORT_SCHEMA", vars(collectives.BaseCollectiveBenchmark)
    )

  @parameterized.named_parameters(
      (
          "all_gather",
          collectives.AllGatherBenchmark,
          [
              "dtype",
              "mesh_shape",
              "device_placement",
              "sharding_strategy",
              "matrix_dim",
              "shard_size_mib",
              "wall_clock_p50_ms",
              "wall_clock_bandwidth_per_chip_gb_s",
              "xprof_p50_ms",
              "xprof_bandwidth_per_chip_gb_s",
          ],
      ),
      (
          "all_to_all",
          collectives.AllToAllBenchmark,
          [
              "dtype",
              "mesh_shape",
              "device_placement",
              "sharding_strategy",
              "matrix_dim",
              "shard_size_mib",
              "wall_clock_p50_ms",
              "wall_clock_bandwidth_per_chip_gb_s",
              "xprof_p50_ms",
              "xprof_bandwidth_per_chip_gb_s",
          ],
      ),
      (
          "reduce_scatter",
          collectives.ReduceScatterBenchmark,
          [
              "dtype",
              "mesh_shape",
              "device_placement",
              "sharding_strategy",
              "matrix_dim",
              "shard_size_mib",
              "wall_clock_p50_ms",
              "wall_clock_bandwidth_per_chip_gb_s",
              "xprof_p50_ms",
              "xprof_bandwidth_per_chip_gb_s",
          ],
      ),
      (
          "all_reduce",
          collectives.AllReduceBenchmark,
          [
              "dtype",
              "reduce_op",
              "mesh_shape",
              "device_placement",
              "sharding_strategy",
              "matrix_dim",
              "shard_size_mib",
              "wall_clock_p50_ms",
              "wall_clock_bandwidth_per_chip_gb_s",
              "xprof_p50_ms",
              "xprof_bandwidth_per_chip_gb_s",
          ],
      ),
      (
          "dcn_all_reduce",
          collectives.DcnAllReduceBenchmark,
          [
              "dtype",
              "reduce_op",
              "matrix_dim",
              "shard_size_mib",
              "wall_clock_p50_ms",
              "wall_clock_bandwidth_per_host_gbps",
              "xprof_p50_ms",
              "xprof_bandwidth_per_host_gbps",
          ],
      ),
      (
          "dcn_all_gather",
          collectives.DcnAllGatherBenchmark,
          [
              "dtype",
              "matrix_dim",
              "shard_size_mib",
              "wall_clock_p50_ms",
              "wall_clock_bandwidth_per_host_gbps",
              "xprof_p50_ms",
              "xprof_bandwidth_per_host_gbps",
          ],
      ),
      (
          "dcn_all_to_all",
          collectives.DcnAllToAllBenchmark,
          [
              "dtype",
              "matrix_dim",
              "shard_size_mib",
              "wall_clock_p50_ms",
              "wall_clock_bandwidth_per_host_gbps",
              "xprof_p50_ms",
              "xprof_bandwidth_per_host_gbps",
          ],
      ),
  )
  def test_report_schema_columns(self, bm_cls, expected_cols):
    """Verify the REPORT_SCHEMA columns of every registered collective."""
    self.assertEqual([col for col, _ in bm_cls.REPORT_SCHEMA], expected_cols)

  @parameterized.named_parameters(
      (
          "all_gather",
          collectives.AllGatherBenchmark,
          collectives.IciCollectivesParams,
      ),
      (
          "dcn_all_gather",
          collectives.DcnAllGatherBenchmark,
          collectives.DcnCollectivesParams,
      ),
      (
          "all_to_all",
          collectives.AllToAllBenchmark,
          collectives.IciCollectivesParams,
      ),
      (
          "reduce_scatter",
          collectives.ReduceScatterBenchmark,
          collectives.ReduceScatterParams,
      ),
  )
  def test_get_run_identifier(self, bm_cls, config_cls):
    """Verify non-all-reduce collectives use the dim_<matrix_dim> identifier."""
    bm = bm_cls(
        config=config_cls(matrix_dim=64),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.assertEqual(bm.get_run_identifier(), "dim_64")

  def test_all_reduce_op_mixin_requires_reduce_op_config(self):
    """Verify AllReduceOpMixin rejects a config without AllReduceParamsMixin."""

    class _Bad(
        collectives.AllReduceOpMixin[collectives.IciCollectivesParams],
        collectives.IciCollectiveBenchmark[collectives.IciCollectivesParams],
    ):
      pass

    bm = _Bad(
        config=collectives.IciCollectivesParams(matrix_dim=64),
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    with self.assertRaises(TypeError):
      bm._get_reduce_op()  # pylint: disable=protected-access


class CollectivesParamsValidationTest(parameterized.TestCase):
  """Verifies the bounds declared on CollectivesParams fields."""

  @parameterized.parameters(
      ("matrix_dim", 0, 1),
      ("matrix_dim", -1, 1),
      ("seed", -1, 0),
  )
  def test_out_of_range_values_raise_error(self, field, value, bound):
    with self.assertRaisesRegex(ValueError, f"{field} must be >= {bound}"):
      collectives.CollectivesParams(**{field: value})

  @parameterized.product(
      params_cls=(
          collectives.IciCollectivesParams,
          collectives.DcnCollectivesParams,
          collectives.AllReduceParams,
          collectives.DcnAllReduceParams,
          collectives.ReduceScatterParams,
      ),
      dtype=("int4", "float4_e2m1fn"),
  )
  def test_sub_byte_dtype_raises_error(self, params_cls, dtype):
    """Verify every collective rejects sub-byte dtypes (1 byte/elem counted)."""
    with self.assertRaisesRegex(
        ValueError, f"^dtype: Unsupported sub-byte dtype '{dtype}'"
    ):
      params_cls(dtype=dtype)

  def test_reduce_op_coerces_to_enum(self):
    params = collectives.AllReduceParams(reduce_op="mean")
    self.assertEqual(params.reduce_op, collectives.ReduceOp.MEAN)
    self.assertIsInstance(params.reduce_op, collectives.ReduceOp)

  def test_invalid_reduce_op_raises_error(self):
    with self.assertRaisesRegex(ValueError, "Invalid reduce_op 'unsupported'"):
      collectives.AllReduceParams(reduce_op="unsupported")

  @parameterized.named_parameters(
      ("mesh_utils", "mesh_utils", collectives.DevicePlacement.MESH_UTILS),
      ("id_sorted", "id_sorted", collectives.DevicePlacement.ID_SORTED),
  )
  def test_device_placement_coerces_to_enum(self, raw, expected):
    """Verify YAML string values are coerced into DevicePlacement members."""
    params = collectives.IciCollectivesParams(device_placement=raw)
    self.assertEqual(params.device_placement, expected)
    self.assertIsInstance(params.device_placement, collectives.DevicePlacement)
    self.assertEqual(dataclasses.asdict(params)["device_placement"], raw)

  def test_invalid_device_placement_raises_error(self):
    with self.assertRaisesRegex(ValueError, "Invalid device_placement 'bogus'"):
      collectives.IciCollectivesParams(device_placement="bogus")

  @parameterized.parameters(
      "mesh_shape", "device_placement", "sharding_strategy"
  )
  def test_api_change_collectives_params_rejects_mesh_fields(self, field):
    """Verify ICI mesh fields live on IciCollectivesParams only."""
    with self.assertRaises(TypeError):
      collectives.CollectivesParams(**{field: "2x2"})

  @parameterized.named_parameters(
      ("all_reduce", collectives.AllReduceParams, frozenset()),
      ("ici", collectives.IciCollectivesParams, frozenset({"reduce_op"})),
      (
          "dcn_all_reduce",
          collectives.DcnAllReduceParams,
          frozenset({"mesh_shape", "device_placement", "sharding_strategy"}),
      ),
      (
          "dcn",
          collectives.DcnCollectivesParams,
          frozenset({
              "mesh_shape",
              "device_placement",
              "sharding_strategy",
              "reduce_op",
          }),
      ),
  )
  def test_field_defaults_and_help_unchanged(self, params_cls, excluded):
    """Verify every collective field keeps its default and metadata, by name."""
    fields = {f.name: f for f in dataclasses.fields(params_cls)}
    self.assertEqual(set(fields), set(_HEAD_FIELD_SPEC) - excluded)
    for name, field in fields.items():
      default, metadata = _HEAD_FIELD_SPEC[name]
      self.assertEqual(field.default, default, msg=name)
      self.assertEqual(dict(field.metadata), metadata, msg=name)

  @parameterized.named_parameters(
      (op.name.lower(), op.value) for op in collectives.ReduceOp
  )
  def test_all_reduce_reduce_op_help_message_and_default_value(
      self, choice: str
  ):
    """Verifies help message includes choice and matching default."""
    parser = argparse.ArgumentParser()
    cli.add_dataclass_arguments(parser, collectives.AllReduceParams)
    s = io.StringIO()
    parser.print_help(file=s)
    help_msg = s.getvalue()

    normalized_help = " ".join(help_msg.split())
    self.assertIn(
        choice,
        help_msg,
        f"Enum value '{choice}' missing from help message: {help_msg}",
    )

    default_op = collectives.AllReduceParams().reduce_op.value
    self.assertIn(
        f"(default: {default_op})",
        normalized_help,
        f"Displayed default '{default_op}' missing from help: {help_msg}",
    )


class AllToAllPeakBandwidthTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # Replica group spans the full ICI topology.
      # M = 2 (wrap) * 4*4 = 32: 4*100*32*63/64^2.
      ("tpu7x_4x4x4_parallel", 64, 1, (4, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4,
       196.875),
      ("tpu7x_4x4x4_non_parallel", 128, 2, (4, 4, 4), (4, 4, 4),
       _ALL_DIMS_GE_4, 196.875),
      # M = 2 * 8*8 = 128.
      ("tpu7x_8x8x8_parallel", 512, 1, (8, 8, 8), (8, 8, 8), _ALL_DIMS_GE_4,
       99.8046875),
      # No wrap (2 < 4); cut across a 4-axis: M = 2*4 = 8 (two smaller dims).
      ("tpu7x_2x4x4_parallel", 32, 1, (2, 4, 4), (2, 4, 4), _ALL_DIMS_GE_4,
       96.875),
      # M = 2.
      ("tpu7x_2x2x1_parallel", 4, 1, (2, 2, 1), (2, 2, 1), _ALL_DIMS_GE_4,
       150.0),
      ("tpu7x_2x2x1_non_parallel", 8, 2, (2, 2, 1), (2, 2, 1),
       _ALL_DIMS_GE_4, 150.0),
      # v6e: no wrap below 16; M = 4.
      ("v6e_4x4", 16, 1, (4, 4, 1), (4, 4, 1), _PER_DIM_GE_16, 93.75),
      # Both axes wrap: M = 2 * 16 = 32.
      ("v6e_16x16", 256, 1, (16, 16, 1), (16, 16, 1), _PER_DIM_GE_16,
       49.8046875),
      # Only the 16-axis wraps: cut across it gives M = 2 * 8 = 16, and the
      # cut across the 8-axis gives 1 * 16 = 16.
      ("v6e_16x8", 128, 1, (16, 8, 1), (16, 8, 1), _PER_DIM_GE_16,
       49.609375),
      # No wrap-around rule: M = 16.
      ("no_wrap_4x4x4", 64, 1, (4, 4, 4), (4, 4, 4), _NO_WRAP, 98.4375),
      # Replica group spans a subset of the ICI topology.
      # 4x4 plane of a 4x4x4 cube: spans x and y fully, M = 2 * 4 = 8.
      ("tpu7x_4x4_in_4x4x4", 16, 1, (4, 4, 1), (4, 4, 4), _ALL_DIMS_GE_4,
       187.5),
      # 4-chip ring along x of a 4x4x4 cube: M = 2 * 1 = 2.
      ("tpu7x_4x1x1_in_4x4x4", 4, 1, (4, 1, 1), (4, 4, 4), _ALL_DIMS_GE_4,
       150.0),
      # x is not fully spanned (no wrap): x cut 1*16 = 16; y/z cuts 2*(2*4)
      # = 16; M = 16.
      ("tpu7x_2x4x4_in_4x4x4", 32, 1, (2, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4,
       193.75),
      # Topology without wrap-around: M = 4.
      ("tpu7x_4x4_in_4x4x1", 16, 1, (4, 4, 1), (4, 4, 1), _ALL_DIMS_GE_4,
       93.75),
  )
  def test_peak_bandwidth(
      self, rank, k, group_dims, topology_dims, rule, expected
  ):
    self.assertAlmostEqual(
        _peak(rank, k, group_dims, topology_dims, rule), expected
    )

  @parameterized.parameters(
      ((2, 2, 1),), ((2, 4, 4),), ((4, 4, 4),), ((8, 8, 8),)
  )
  def test_parallel_and_non_parallel_peaks_match(self, dims):
    """The same chips move the same bytes over the same links."""
    chips = math.prod(dims)
    parallel = _peak(chips, 1, dims, dims, _ALL_DIMS_GE_4)
    non_parallel = _peak(2 * chips, 2, dims, dims, _ALL_DIMS_GE_4)
    self.assertAlmostEqual(parallel, non_parallel)

  def test_duplicate_chip_coords_are_deduplicated(self):
    """Both cores of a chip share coordinates and count as one chip."""
    coords = _box_coords((2, 2, 1))
    geometry = collectives.IciReplicaGroupGeometry.from_chip_coords(
        rank=8,
        devices_per_chip_in_group=2,
        group_chip_coords=coords + coords,
        topology_dims=(2, 2, 1),
        wraparound_rule=_ALL_DIMS_GE_4,
    )
    self.assertAlmostEqual(
        collectives.all_to_all_peak_bandwidth_per_chip_gb_s(geometry, _LINK_BW),
        150.0,
    )


class LinkCountPeakBandwidthTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # TPU7x: no wrap below 4x4x4, so 1 link per spanned axis.
      ("tpu7x_2x2x1", (2, 2, 1), (2, 2, 1), _ALL_DIMS_GE_4, 200.0),
      ("tpu7x_2x2x2", (2, 2, 2), (2, 2, 2), _ALL_DIMS_GE_4, 300.0),
      ("tpu7x_2x2x4", (2, 2, 4), (2, 2, 4), _ALL_DIMS_GE_4, 300.0),
      ("tpu7x_2x4x4", (2, 4, 4), (2, 4, 4), _ALL_DIMS_GE_4, 300.0),
      # Every axis wraps: 2 links per axis.
      ("tpu7x_4x4x4", (4, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4, 600.0),
      ("tpu7x_4x4x8", (4, 4, 8), (4, 4, 8), _ALL_DIMS_GE_4, 600.0),
      # v6e: an axis wraps only when it is 16 long.
      ("v6e_2x2", (2, 2, 1), (2, 2, 1), _PER_DIM_GE_16, 200.0),
      ("v6e_2x4", (2, 4, 1), (2, 4, 1), _PER_DIM_GE_16, 200.0),
      ("v6e_8x8", (8, 8, 1), (8, 8, 1), _PER_DIM_GE_16, 200.0),
      ("v6e_8x16", (8, 16, 1), (8, 16, 1), _PER_DIM_GE_16, 300.0),
      ("v6e_16x16", (16, 16, 1), (16, 16, 1), _PER_DIM_GE_16, 400.0),
      # Replica group spans a subset of the topology: a wrap-around link only
      # counts on an axis the group spans fully.
      ("tpu7x_4x4_in_4x4x4", (4, 4, 1), (4, 4, 4), _ALL_DIMS_GE_4, 400.0),
      ("tpu7x_4x1x1_in_4x4x4", (4, 1, 1), (4, 4, 4), _ALL_DIMS_GE_4, 200.0),
      ("tpu7x_2x4x4_in_4x4x4", (2, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4, 500.0),
      ("no_wrap_4x4x4", (4, 4, 4), (4, 4, 4), _NO_WRAP, 300.0),
  )
  def test_peak_bandwidth(self, group_dims, topology_dims, rule, expected):
    self.assertAlmostEqual(
        _link_count_peak(group_dims, topology_dims, rule), expected
    )

  @parameterized.parameters(
      ((2, 2, 1),), ((2, 4, 4),), ((4, 4, 4),), ((4, 4, 8),)
  )
  def test_parallel_and_non_parallel_peaks_match(self, dims):
    """Each chip counts once in the measured bytes, so k does not matter."""
    self.assertAlmostEqual(
        _link_count_peak(dims, dims, _ALL_DIMS_GE_4, k=1),
        _link_count_peak(dims, dims, _ALL_DIMS_GE_4, k=2),
    )


class IciReplicaGroupGeometryTest(parameterized.TestCase):

  def test_fields(self):
    geometry = _geometry(32, 1, (2, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4)
    self.assertEqual(geometry.group_dims, (2, 4, 4))
    self.assertEqual(geometry.topology_dims, (4, 4, 4))
    self.assertEqual(geometry.topology_wraps, (True, True, True))
    self.assertEqual(geometry.participating_ranks, 31)

  def test_group_wraps_only_on_fully_spanned_wrapped_axes(self):
    geometry = _geometry(32, 1, (2, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4)
    self.assertEqual(
        [geometry.group_wraps(axis) for axis in range(3)],
        [False, True, True],
    )

  @parameterized.named_parameters(
      ("tpu7x_2x2x1", (2, 2, 1), (2, 2, 1), _ALL_DIMS_GE_4, 2, 2),
      ("tpu7x_4x4x4", (4, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4, 6, 32),
      ("tpu7x_2x4x4_in_4x4x4", (2, 4, 4), (4, 4, 4), _ALL_DIMS_GE_4, 5, 16),
      ("v6e_8x16", (8, 16, 1), (8, 16, 1), _PER_DIM_GE_16, 3, 16),
      ("v6e_16x16", (16, 16, 1), (16, 16, 1), _PER_DIM_GE_16, 4, 32),
  )
  def test_link_counts(
      self, group_dims, topology_dims, rule, link_count, bisection_link_count
  ):
    geometry = _geometry(
        math.prod(group_dims), 1, group_dims, topology_dims, rule
    )
    self.assertEqual(geometry.link_count(), link_count)
    self.assertEqual(geometry.bisection_link_count(), bisection_link_count)

  def test_single_chip_raises(self):
    with self.assertRaisesRegex(ValueError, "single chip"):
      collectives.IciReplicaGroupGeometry.from_chip_coords(
          rank=2,
          devices_per_chip_in_group=2,
          group_chip_coords=[(0, 0, 0), (0, 0, 0)],
          topology_dims=(2, 2, 1),
          wraparound_rule=_ALL_DIMS_GE_4,
      )

  def test_scattered_replica_group_raises(self):
    with self.assertRaisesRegex(
        ValueError, "2 chips do not form a contiguous 3x1x1 box"
    ):
      collectives.IciReplicaGroupGeometry.from_chip_coords(
          rank=2,
          devices_per_chip_in_group=1,
          group_chip_coords=[(0, 0, 0), (2, 0, 0)],
          topology_dims=(4, 2, 1),
          wraparound_rule=_ALL_DIMS_GE_4,
      )

  def test_empty_replica_group_raises(self):
    with self.assertRaisesRegex(ValueError, "no chip coordinates"):
      collectives.IciReplicaGroupGeometry.from_chip_coords(
          rank=0,
          devices_per_chip_in_group=1,
          group_chip_coords=[],
          topology_dims=(2, 2, 1),
          wraparound_rule=_ALL_DIMS_GE_4,
      )

  def test_asymmetric_replica_group_raises(self):
    """Both cores of one chip plus one core of the other 3 chips (R=5)."""
    with self.assertRaisesRegex(
        ValueError, "5 devices, not 4 chips x 2 devices per chip"
    ):
      collectives.IciReplicaGroupGeometry.from_chip_coords(
          rank=5,
          devices_per_chip_in_group=2,
          group_chip_coords=[(0, 0, 0)] + _box_coords((2, 2, 1)),
          topology_dims=(2, 2, 1),
          wraparound_rule=_ALL_DIMS_GE_4,
      )

if __name__ == "__main__":
  absltest.main()
