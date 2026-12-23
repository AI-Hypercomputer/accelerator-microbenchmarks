"""Collective communication benchmarks."""

import contextlib
import dataclasses
import enum
import logging
import math
from typing import Any, Callable, ClassVar, Generic, Optional, Sequence, TypeVar
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.core import utils
import jax
from jax import core
from jax import ffi
from jax.experimental import mesh_utils
from jax.experimental import multihost_utils
from jax.interpreters import mlir
import jax.numpy as jnp
import numpy as np

_BASE_K = 128


# 1. Define the Primitive
# pytype: disable=module-attr
Primitive = type(jax.lax.add_p)
# pytype: enable=module-attr
zero_crop_p = Primitive("zero_crop")


# 2. Implement Abstract Evaluation (output shape/dtype is same as input)
def zero_crop_abstract_eval(x):
  return core.ShapedArray(x.shape, x.dtype)


zero_crop_p.def_abstract_eval(zero_crop_abstract_eval)


# 3. Implement the Lowering Rule using jax.ffi
def zero_crop_lowering(ctx, x):
  return ffi.ffi_lowering("ZeroCrop", has_side_effect=True)(ctx, x)


mlir.register_lowering(zero_crop_p, zero_crop_lowering)


# 4. Create a Python Wrapper using jax.ffi.ffi_call
def zero_crop(x):
  if jax.default_backend() == "cpu":
    return x
  return ffi.ffi_call(
      "ZeroCrop",
      result_shape_dtypes=jax.ShapeDtypeStruct(x.shape, x.dtype),
      has_side_effect=True,
  )(x)


class ReduceOp(constants.ParamEnum):
  """Reduction operations supported by all-reduce collective benchmark."""

  SUM = "sum"
  MEAN = "mean"
  MAX = "max"
  MIN = "min"


_REDUCE_OP_MAP: dict[ReduceOp, Callable[..., Any]] = {
    ReduceOp.SUM: jax.lax.psum,
    ReduceOp.MEAN: jax.lax.pmean,
    ReduceOp.MAX: jax.lax.pmax,
    ReduceOp.MIN: jax.lax.pmin,
}


class DevicePlacement(constants.ParamEnum):
  """Device placement strategies used when building the collective mesh."""

  MESH_UTILS = "mesh_utils"
  ID_SORTED = "id_sorted"


class ReplicaGroupType(enum.StrEnum):
  """How an ICI replica group maps onto the cores of multi-core chips."""

  # One core per chip in the group; one group per core runs concurrently.
  PARALLEL = "parallel"
  # All cores of each chip in the same group, or single-core chips.
  NON_PARALLEL = "non-parallel"


@dataclasses.dataclass(frozen=True)
class ReplicaGroupInfo:
  """Size and core mapping of the replica groups of an ICI collective.

  Attributes:
    rank: R, the number of devices in the group.
    participating_ranks: P, the number of peers each device reaches over ICI,
      excluding die-to-die peers on the same chip.
    group_type: How the group maps onto the cores of its chips.
  """

  rank: int  # R
  participating_ranks: int  # P
  group_type: ReplicaGroupType


@dataclasses.dataclass(frozen=True)
class IciReplicaGroupGeometry:
  """Physical chip-level shape of one ICI replica group in its slice.

  Built from physical chip coordinates, never from the logical `mesh_shape`,
  so a logical mesh such as 16x4x2 on a 4x4x4 slice resolves to the physical
  4x4x4 box.

  Attributes:
    rank: R, the number of devices in the replica group.
    devices_per_chip_in_group: k, devices of each chip in the group (1 for
      parallel replica groups, devices_per_chip otherwise).
    group_dims: Chip extent of the group on each physical axis.
    topology_dims: Chip extent of the ICI topology on each physical axis.
    topology_wraps: Whether each topology axis has wrap-around links.
  """

  rank: int
  devices_per_chip_in_group: int
  group_dims: tuple[int, ...]
  topology_dims: tuple[int, ...]
  topology_wraps: tuple[bool, ...]

  @classmethod
  def from_chip_coords(
      cls,
      rank: int,
      devices_per_chip_in_group: int,
      group_chip_coords: Sequence[Sequence[int]],
      topology_dims: Sequence[int],
      wraparound_rule: system.WraparoundRule,
  ) -> "IciReplicaGroupGeometry":
    """Validates a replica group and returns its geometry.

    Args:
      rank: R, the number of devices in the replica group.
      devices_per_chip_in_group: k, devices of each chip in the group.
      group_chip_coords: Chip coordinates of the group's devices (devices on
        the same chip share coordinates).
      topology_dims: Chip-level extent of the full ICI topology on each axis.
      wraparound_rule: Which topology axes have wrap-around links.

    Returns:
      The geometry of the replica group.

    Raises:
      ValueError: If the group has no chips or spans a single chip, its chips
        contribute unequal device counts, or its chips do not fill their
        bounding box.
    """
    chips = {tuple(c) for c in group_chip_coords}
    group_dims = platform.bounding_box_dims(list(chips))
    if len(chips) <= 1:
      raise ValueError("replica group spans a single chip (die-to-die only)")
    # The models assume every chip contributes the same k devices; asymmetric
    # groups (e.g. both cores of one chip but one core of the others) do not
    # fit them.
    if rank != len(chips) * devices_per_chip_in_group:
      raise ValueError(
          f"replica group has {rank} devices, not {len(chips)} chips x"
          f" {devices_per_chip_in_group} devices per chip"
      )
    # The group is a solid box iff its chips fill every position of their
    # bounding box; otherwise it is scattered (e.g. chips at x=0 and x=2 only),
    # its traffic hops through chips outside the group, and the models do not
    # apply.
    if len(chips) != math.prod(group_dims):
      raise ValueError(
          f"replica group's {len(chips)} chips do not form a contiguous"
          f" {'x'.join(map(str, group_dims))} box"
      )
    topology_dims = tuple(topology_dims)
    return cls(
        rank=rank,
        devices_per_chip_in_group=devices_per_chip_in_group,
        group_dims=group_dims,
        topology_dims=topology_dims,
        topology_wraps=wraparound_rule.axis_wraps(topology_dims),
    )

  @property
  def participating_ranks(self) -> int:
    """P, the peers each device reaches over ICI (not die-to-die)."""
    return self.rank - self.devices_per_chip_in_group

  def group_wraps(self, axis: int) -> bool:
    """Returns whether the group uses the wrap-around links of `axis`.

    A wrap-around link only counts if the group spans the whole axis;
    otherwise it leads to chips outside the group.

    Args:
      axis: Physical axis index.
    """
    # TODO(simonleesyuan): Validate on hardware for replica groups spanning a
    # subset of the ICI topology (e.g. sharding_strategy 4x4x1 on a 4x4x4
    # topology), which affects both the link-count and all-to-all peaks.
    # Every checked-in config spans the full topology.
    return (
        self.topology_wraps[axis]
        and self.group_dims[axis] == self.topology_dims[axis]
    )

  def link_count(self) -> int:
    """Returns N_links, the ICI links per chip along the group's axes.

    Each axis the group spans contributes 2 links if the group wraps on it
    and 1 otherwise.
    """
    return sum(
        2 if self.group_wraps(axis) else 1
        for axis, extent in enumerate(self.group_dims)
        if extent > 1
    )

  def bisection_link_count(self) -> int:
    """Returns M, the unidirectional links across the group's minimum bisection.

    Tries halving the group across each axis it spans; the bisection is the
    cut crossed by the fewest links.
    """
    links_per_cut = []
    for cut_axis, extent in enumerate(self.group_dims):
      if extent <= 1:
        continue
      # Links the cut crosses: the product of the other dims, e.g. cutting a
      # 2x4x4 replica group across a 4-axis crosses 2*4 = 8 links.
      cross_section_links = math.prod(
          d for axis, d in enumerate(self.group_dims) if axis != cut_axis
      )
      # A wrap-around link is a second path across the cut (a ring cut in
      # half is cut in two places).
      wrap_factor = 2 if self.group_wraps(cut_axis) else 1
      links_per_cut.append(wrap_factor * cross_section_links)
    return min(links_per_cut)


def link_count_peak_bandwidth_per_chip_gb_s(
    geometry: IciReplicaGroupGeometry,
    link_bandwidth_per_direction_gb_s: float,
) -> float:
  """Returns the theoretical peak AG / RS / AR bus bandwidth per chip (GB/s).

  Shared by all_gather, reduce_scatter and all_reduce:

      peak_bw_per_chip = B * N_links

  where B is the per-link bandwidth per direction and N_links is
  `geometry.link_count()`. Every chip receives over all of its links on the
  group's axes at once. The measured per-chip bus bytes (`S*P`, `S*P/R`,
  `2*S*P/R`, times the sending devices per chip) count each chip once, so
  the three ops and parallel and non-parallel replica groups share this
  peak.

  Args:
    geometry: Geometry of the replica group.
    link_bandwidth_per_direction_gb_s: B, theoretical per-link ICI bandwidth
      per direction.
  """
  return link_bandwidth_per_direction_gb_s * geometry.link_count()


def all_to_all_peak_bandwidth_per_chip_gb_s(
    geometry: IciReplicaGroupGeometry,
    link_bandwidth_per_direction_gb_s: float,
) -> float:
  """Returns the theoretical peak all-to-all bus bandwidth per chip (GB/s).

  The all-to-all is bounded by the bisection bandwidth of the replica group.
  Bus-bandwidth view:

      peak_bw_per_chip = 4 * B * M * P / R^2 * k

  Derivation (S = input bytes per device, D = devices per chip,
  M = `geometry.bisection_link_count()`):
    1. Bytes crossing the bisection, per direction: R/2 devices on one side
       each send one S/R chunk to each of the R/2 devices on the other side:
       (R/2) * (R/2) * (S/R) = R*S/4.
    2. Bisection bandwidth: M links * B per link = M*B.
    3. Roofline runtime: D/k replica groups run concurrently on the same chips
       (2 for parallel replica groups on 2-device chips, otherwise 1) and
       share the M links: T = (D/k) * (R*S/4) / (M*B).
    4. Bus bytes per device: S * P/R.
    5. Peak bus bandwidth per device: (S*P/R) / T = 4*B*M*P / R^2 * k/D.
    6. Peak per chip: x D, the same per-chip scaling as the measured bytes in
       `AllToAllBenchmark._get_sending_devices_per_chip`. Unlike
       all-gather/all-reduce, every (source -> destination) chunk of an
       all-to-all is distinct, so each core of a chip sends its own chunks
       over ICI. D cancels, leaving 4*B*M*P / R^2 * k, so parallel and
       non-parallel replica groups on the same chips share the same per-chip
       peak.

  Args:
    geometry: Geometry of the replica group.
    link_bandwidth_per_direction_gb_s: B, theoretical per-link ICI bandwidth
      per direction.
  """
  # 4 = 2 * 2: 1/2 of the senders are on one side of the cut, and 1/2 of
  # each sender's destinations are on the other side (step 1 above).
  bisection_divisor = 4
  # Steps 5-6: the per-device peak (x k/D) times D per chip; D cancels.
  return (
      bisection_divisor
      * link_bandwidth_per_direction_gb_s
      * geometry.bisection_link_count()
      * geometry.participating_ranks
      / geometry.rank**2
      * geometry.devices_per_chip_in_group
  )


@dataclasses.dataclass
class CollectivesParams(base.SingleDtypeBenchmarkParams):
  """Topology-neutral parameters shared by all collective benchmarks."""

  # get_total_bytes() counts itemsize bytes per element.
  ALLOW_SUB_BYTE_DTYPES = False

  matrix_dim: int = dataclasses.field(
      default=1024,
      metadata={
          "min": 1,
          "help": (
              "Leading dimension of the replicated per-device input"
              " (matrix_dim, sublane_count, 128). Ops that split it across the"
              " replica group floor it to a multiple of the group size."
          ),
      },
  )
  seed: int = dataclasses.field(
      default=0,
      metadata={"min": 0, "help": "Random seed for tensor initialization."},
  )


@dataclasses.dataclass
class IciCollectivesParams(CollectivesParams):
  """Parameters for collectives over the ICI mesh of a single slice."""

  mesh_shape: Optional[str] = dataclasses.field(
      default=None,
      metadata={
          "help": "Logical TPU mesh shape string (e.g. '2x4x4', '2x2x1')."
      },
  )
  device_placement: DevicePlacement = dataclasses.field(
      default=DevicePlacement.MESH_UTILS,
      metadata={
          "help": (
              "Mesh device placement: 'mesh_utils' (topology-aware) or"
              " 'id_sorted' (sorted by device id)."
          )
      },
  )
  sharding_strategy: Optional[str] = dataclasses.field(
      default=None,
      metadata={
          "help": (
              "Device axis sharding strategy string (e.g. '2x2x2', '2x2x1')."
          )
      },
  )


@dataclasses.dataclass
class DcnCollectivesParams(CollectivesParams):
  """Parameters for DCN collective benchmarks."""


# XLA does not implement complex all-reduce or reduce-scatter on TPU, and psum
# widens bool to int32, which would change the bytes moved.
_REDUCTION_DTYPES = (jnp.integer, jnp.floating)


@dataclasses.dataclass
class AllReduceParamsMixin:
  """All-reduce parameters, reusable with any topology params class."""

  DTYPE_CONSTRAINTS = {"dtype": _REDUCTION_DTYPES}

  reduce_op: ReduceOp = dataclasses.field(
      default=ReduceOp.SUM,
      metadata={
          "help": "Reduction operation.",
      },
  )


@dataclasses.dataclass
class AllReduceParams(AllReduceParamsMixin, IciCollectivesParams):
  """Parameters for the ICI all-reduce benchmark."""


@dataclasses.dataclass
class DcnAllReduceParams(AllReduceParamsMixin, DcnCollectivesParams):
  """Parameters for DCN all-reduce collective benchmarks."""


@dataclasses.dataclass
class ReduceScatterParams(IciCollectivesParams):
  """Parameters for the ICI reduce-scatter benchmark."""

  DTYPE_CONSTRAINTS = {"dtype": _REDUCTION_DTYPES}


TCollectiveConfig = TypeVar("TCollectiveConfig", bound=CollectivesParams)
TIciConfig = TypeVar("TIciConfig", bound=IciCollectivesParams)
TDcnConfig = TypeVar("TDcnConfig", bound=DcnCollectivesParams)


class BaseCollectiveBenchmark(
    base.BaseBenchmark[TCollectiveConfig], Generic[TCollectiveConfig]
):
  """Base class for all collective communication benchmarks.

  Holds the logic shared by every collective: the setup lifecycle, input
  generation, run_op and replica-group slicing of the mesh. Every collective
  runs on a replicated `(matrix_dim, sublane_count, 128)` per-device input, so
  `matrix_dim` and `shard_size_mib` describe the per-device input for every
  op. `setup()` runs `_build_mesh()`, then `_resolve_matrix_dim()`, then
  `_setup_jit_fn()`. A concrete benchmark combines an op with a topology base,
  and the two split the remaining hooks:

  Topology base (`IciCollectiveBenchmark` / `DcnCollectiveBenchmark`):
    - `_build_mesh()`: builds `self.mesh`.
    - `_get_sharding_axes()`: mesh axes the collective runs over.
    - `get_total_bytes()`: per-device transfer size scaled to the reporting
      scope (per chip for ICI, per device for DCN).
    - `get_workload_metadata()` and `calculate_throughput_metrics()`.
    - `_op_scope()` (optional): scope wrapped around the collective.
  Op (`*OpMixin` or op class):
    - `_setup_jit_fn()`: the jitted collective.
    - `_get_transfer_size_bytes_per_device()`: topology-neutral bus bytes.
    - `_SPLITS_MATRIX_DIM` (optional): True for ops that split input axis 0
      across the replica group, so `matrix_dim` must be a multiple of its size.
    - `_get_input_shape()` and `_get_input_sharding()` (optional): input
      layout. `_get_shard_size_bytes()` follows the shape.
  """

  Config = CollectivesParams
  # True for ops that split input axis 0 (`matrix_dim`) into one chunk per
  # replica-group member (tiled all_to_all, tiled psum_scatter): `matrix_dim`
  # is floored to a multiple of the group size and `requested_matrix_dim` is
  # reported.
  _SPLITS_MATRIX_DIM: ClassVar[bool] = False

  def __init__(
      self,
      config: TCollectiveConfig,
      hardware_spec: system.HardwareSpec,
      mesh: Optional[jax.sharding.Mesh] = None,
      xprof_config: Optional[base.XprofConfig] = None,
  ):
    super().__init__(
        config=config,
        hardware_spec=hardware_spec,
        mesh=mesh,
        xprof_config=xprof_config,
    )
    # setup() may floor config.matrix_dim; keep the requested value to report.
    self._requested_matrix_dim: int = self.config.matrix_dim

  def setup(self):
    """Builds the mesh, resolves matrix_dim for the op, then builds the op."""
    self._build_mesh()
    self._resolve_matrix_dim()
    self._setup_jit_fn()

  def _build_mesh(self) -> None:
    """Sets `self.mesh` and any topology state the sharding axes need."""
    raise NotImplementedError("Subclasses must implement _build_mesh")

  def _get_matrix_dim_split_count(self) -> int:
    """Returns how many chunks `matrix_dim` is split into.

    The replica-group size for ops that split `matrix_dim` (see
    `_SPLITS_MATRIX_DIM`), otherwise 1 (not split).
    """
    if self._SPLITS_MATRIX_DIM:
      return self._get_num_sharded_devices()
    return 1

  def _resolve_matrix_dim(self) -> None:
    """Floors `config.matrix_dim` to a multiple of its split count.

    Matches nccl-tests, which floors the per-rank count and uses
    `nranks * base` as the buffer.

    Raises:
      ValueError: If the requested matrix_dim is smaller than the split count.
    """
    split_count = self._get_matrix_dim_split_count()
    requested_dim = self._requested_matrix_dim
    if requested_dim < split_count:
      raise ValueError(
          f"{type(self).__name__}: matrix_dim ({requested_dim}) must be >= the"
          f" replica group size ({split_count}), since the op splits it into"
          " one chunk per group member."
      )
    effective_dim = (requested_dim // split_count) * split_count
    if effective_dim != requested_dim:
      logging.warning(
          "%s: flooring matrix_dim from %d to %d (largest multiple of replica"
          " group size %d).",
          type(self).__name__,
          requested_dim,
          effective_dim,
          split_count,
      )
    if self.config.matrix_dim != effective_dim:
      self.config = dataclasses.replace(self.config, matrix_dim=effective_dim)

  def _get_matrix_dim_metadata(self) -> dict[str, Any]:
    """Returns `requested_matrix_dim` for ops that split matrix_dim.

    Keyed on the class, not the runtime group size, so the output columns of a
    benchmark do not depend on the topology.
    """
    if not self._SPLITS_MATRIX_DIM:
      return {}
    return {"requested_matrix_dim": self._requested_matrix_dim}

  def get_run_identifier(self) -> str:
    return f"dim_{self.config.matrix_dim}"

  def _get_sharding_axes(self) -> str | tuple[Any, ...]:
    raise NotImplementedError("Subclasses must implement _get_sharding_axes")

  def _get_num_sharded_devices(
      self, sharding_axes: Optional[str | tuple[Any, ...]] = None
  ) -> int:
    """Returns the number of devices the input is sharded across.

    Args:
      sharding_axes: Mesh axis name or tuple of axis names to shard over. If
        None, computed via `_get_sharding_axes()`.

    Returns:
      The product of the mesh sizes over `sharding_axes`, or 1 if no axis is
      sharded.
    """
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    if sharding_axes is None:
      sharding_axes = self._get_sharding_axes()
    if isinstance(sharding_axes, str):
      return self.mesh.shape[sharding_axes]
    return math.prod(self.mesh.shape[axis] for axis in sharding_axes)

  def _setup_jit_fn(self):
    raise NotImplementedError("Subclasses must implement _setup_jit_fn")

  def _op_scope(self) -> contextlib.AbstractContextManager[Any]:
    """Returns the scope wrapped around the collective inside shard_map.

    The MARKER named scope lets xprof timing find the collective's events. A
    topology base overrides this to change how its collectives are scoped.
    """
    return jax.named_scope(constants.MARKER)

  def _get_input_shape(self) -> tuple[int, ...]:
    """Returns the per-device input shape, `(matrix_dim, sublane_count, 128)`."""
    return (self.config.matrix_dim, self.hardware_spec.sublane_count, _BASE_K)

  def _get_input_sharding(self) -> jax.sharding.NamedSharding:
    """Returns the input sharding: replicated, a full input on every device."""
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    return jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec(None, None, None)  # pyrefly: ignore[bad-argument-type]
    )

  def generate_inputs(self) -> tuple[jnp.ndarray, ...]:
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    dtype = dtypes.parse_dtype(self.config.dtype)
    shape = self._get_input_shape()
    sharding = self._get_input_sharding()

    key = jax.random.PRNGKey(self.config.seed)

    generate_data = jax.jit(
        lambda k: utils.random_normal_array(k, shape, dtype),
        out_shardings=sharding,
    )
    data = generate_data(key)

    return (data,)

  def run_op(self, data) -> jnp.ndarray:
    if self._jit_fn is None:
      raise ValueError("JIT function not initialized.")
    return self._jit_fn(data)

  def _get_first_replica_group_devices(self) -> list[jax.Device]:
    """Returns the devices of the first replica group, derived from the JAX mesh."""
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")

    sharding_axes = self._get_sharding_axes()
    sharding_axes_set = (
        {sharding_axes}
        if isinstance(sharding_axes, str)
        else set(sharding_axes)
    )
    indexer = tuple(
        slice(None) if axis in sharding_axes_set else slice(0, 1)
        for axis in self.mesh.axis_names
    )
    return list(self.mesh.devices[indexer].flatten())

  def _get_shard_size_bytes(self) -> int:
    """Returns the per-device input size in bytes (S), from the input shape."""
    itemsize = jnp.dtype(dtypes.parse_dtype(self.config.dtype)).itemsize
    return math.prod(self._get_input_shape()) * itemsize

  def _get_transfer_size_bytes_per_device(
      self, rank: int, participating_ranks: int
  ) -> float:
    """Returns one device's collective transfer size in bytes (bus bytes).

    Symbols used by the per-op formulas: S = `_get_shard_size_bytes()`,
    R = rank and P = participating_ranks (see `ReplicaGroupInfo`).
    Topology-neutral op math: it never applies a chip or host factor. The
    topology base scales it to its reporting scope in `get_total_bytes()`.

    Args:
      rank: Number of devices in one replica group.
      participating_ranks: Number of peers reached over the measured link.
    """
    raise NotImplementedError(
        "Subclasses must implement _get_transfer_size_bytes_per_device"
    )


class IciCollectiveBenchmark(
    BaseCollectiveBenchmark[TIciConfig], Generic[TIciConfig]
):
  """Base class for collectives over the ICI mesh of a single slice."""

  Config = IciCollectivesParams
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("dtype", report.format_str),
      ("mesh_shape", report.format_str),
      ("device_placement", report.format_str),
      ("sharding_strategy", report.format_str),
      ("matrix_dim", report.format_str),
      ("shard_size_mib", report.format_2f),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_bandwidth_per_chip_gb_s", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_bandwidth_per_chip_gb_s", report.format_2f),
  )

  def __init__(
      self,
      config: TIciConfig,
      hardware_spec: system.HardwareSpec,
      mesh: Optional[jax.sharding.Mesh] = None,
      xprof_config: Optional[base.XprofConfig] = None,
  ):
    super().__init__(
        config=config,
        hardware_spec=hardware_spec,
        mesh=mesh,
        xprof_config=xprof_config,
    )
    self.sharding_strategy = None

  def _build_mesh_devices(self, mesh_shape: list[int]) -> np.ndarray:
    """Returns the mesh device array per `config.device_placement`."""
    if self.config.device_placement == DevicePlacement.ID_SORTED:
      return np.asarray(sorted(jax.devices(), key=lambda d: d.id)).reshape(
          mesh_shape
      )
    return mesh_utils.create_device_mesh(mesh_shape, devices=jax.devices())

  def _build_mesh(self) -> None:
    mesh_shape_str = self.config.mesh_shape
    if mesh_shape_str is not None:
      try:
        mesh_shape = [int(i) for i in mesh_shape_str.split("x")]
        mesh_devices = self._build_mesh_devices(mesh_shape)
      except (ValueError, RuntimeError) as e:
        print(
            f"Warning: Invalid mesh_shape '{mesh_shape_str}'. Falling back to"
            f" original mesh. Error: {e}"
        )
      else:
        axis_names = tuple(f"d_{i}" for i in range(len(mesh_shape)))
        self.mesh = jax.sharding.Mesh(mesh_devices, axis_names)

    if self.mesh is None:
      raise ValueError("Mesh not initialized.")

    self.sharding_strategy = self.config.sharding_strategy

  def _get_sharding_axes(self):
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    if self.mesh.axis_names[0] == "device":
      return self.mesh.axis_names[0]

    if self.sharding_strategy is not None:
      try:
        sharding_dims = [int(i) for i in self.sharding_strategy.split("x")]
      except ValueError as e:
        print(
            "Warning: Failed to parse sharding_strategy"
            f" '{self.sharding_strategy}'. Falling back to all mesh axes."
            f" Error: {e}"
        )
      else:
        if len(sharding_dims) != len(self.mesh.shape):
          print(
              "Warning: Failed to parse sharding_strategy"
              f" '{self.sharding_strategy}': length does not match mesh shape"
              f" '{self.mesh.shape}'. Falling back to all mesh axes."
          )
        else:
          return tuple(
              name
              for i, name in enumerate(self.mesh.axis_names)
              if sharding_dims[i] > 1
          )

    return tuple(self.mesh.axis_names)

  def _get_devices_per_chip_in_replica_group(
      self, replica_group_devices: Sequence[jax.Device]
  ) -> int:
    """Returns how many devices of the same chip are in one replica group.

    Args:
      replica_group_devices: Devices of one replica group.

    Returns:
      1 for parallel replica groups (one core per chip per group) and for
      single-device-per-chip hardware; devices_per_chip for non-parallel
      replica groups, where all cores of a chip are in the same group.
    """
    devices_per_chip = self.hardware_spec.devices_per_chip
    # HLO replica_group ids are logical, so decide one-core-per-chip from the
    # mesh devices' core_on_chip.
    if (
        devices_per_chip > 1
        and len(replica_group_devices) > 1
        and len({d.core_on_chip for d in replica_group_devices}) == 1
    ):
      return 1
    return devices_per_chip

  def _get_replica_group_info(self) -> ReplicaGroupInfo:
    """Classifies the replica groups of the mesh.

    Derived from the first replica group; every group of the regular meshes
    built here has the same size and core mapping.
    """
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")

    first_group_devices = self._get_first_replica_group_devices()
    rank = len(first_group_devices)

    devices_per_chip = self.hardware_spec.devices_per_chip
    devices_per_chip_in_replica_group = (
        self._get_devices_per_chip_in_replica_group(first_group_devices)
    )
    if devices_per_chip > 1 and devices_per_chip_in_replica_group == 1:
      return ReplicaGroupInfo(
          rank=rank,
          participating_ranks=max(rank - 1, 1),
          group_type=ReplicaGroupType.PARALLEL,
      )
    return ReplicaGroupInfo(
        rank=rank,
        participating_ranks=max(rank - devices_per_chip, 1),
        group_type=ReplicaGroupType.NON_PARALLEL,
    )

  def _get_sending_devices_per_chip(self, group_type: ReplicaGroupType) -> int:
    """Returns how many devices of one chip send their own data concurrently.

    Scales per-device transfer bytes to per-chip bytes. Parallel replica
    groups run one group per core at the same time, so every core sends.
    Non-parallel replica groups put all cores of a chip in one group, which
    receive each remote shard once and share it die-to-die, so the chip is
    counted once.

    Args:
      group_type: How the replica group maps onto the cores of its chips.
    """
    if group_type == ReplicaGroupType.PARALLEL:
      return self.hardware_spec.devices_per_chip
    return 1

  def get_total_bytes(self) -> float:
    """Returns the per-chip transfer size in bytes."""
    info = self._get_replica_group_info()
    return self._get_transfer_size_bytes_per_device(
        rank=info.rank, participating_ranks=info.participating_ranks
    ) * self._get_sending_devices_per_chip(info.group_type)

  def get_workload_metadata(self) -> dict[str, Any]:
    """Calculate static collective transfer metadata (bytes moved, replica group)."""
    info = self._get_replica_group_info()
    return {
        "shard_size_mib": self._get_shard_size_bytes() / (1024 * 1024),
        "transfer_size_per_chip_mib": self.get_total_bytes() / (1024 * 1024),
        "replica_group_type": info.group_type.value,
        "replica_group_rank": info.rank,
        **self._get_matrix_dim_metadata(),
    }

  def calculate_throughput_metrics(
      self, latency_ms: float, prefix: constants.TimingDomain
  ) -> dict[str, Any]:
    latency_s = latency_ms / 1000.0
    if self._get_replica_group_info().rank > 1:
      if latency_s == 0:
        bandwidth_gb_s = float("inf")
      else:
        bandwidth_gb_s = self.get_total_bytes() / (latency_s * 1e9)
    else:
      bandwidth_gb_s = 0.0

    return {
        f"{prefix}_bandwidth_per_chip_gb_s": bandwidth_gb_s,
    }

  def _get_topology_devices(self) -> Sequence[jax.Device]:
    """Returns every device in the ICI topology."""
    return jax.devices()

  def get_peak_ici_bandwidth_per_chip(self) -> Optional[float]:
    """Returns the op's theoretical ICI peak, or None (with a warning) if N/A.

    The peak comes from `_ici_peak_bandwidth_per_chip_gb_s()`. It is not
    modeled (and `*_roofline_efficiency_pct` is omitted) for:
      - Missing ICI spec.
      - Non-TPU devices without chip coordinates.
      - Multi-slice runs (cross-slice traffic uses DCN).
      - Replica groups on a single chip (die-to-die only).
      - Replica groups whose chips are uneven or do not form a contiguous box.
    """
    ici = self.hardware_spec.ici
    # The replica group whose bandwidth is measured.
    replica_group_devices = self._get_first_replica_group_devices()
    # Every device in the job; the replica group is a subset of it.
    topology_devices = self._get_topology_devices()
    try:
      if ici is None:  # `HardwareSpec.ici` is Optional; shipped specs set it.
        raise ValueError(f"no ICI spec for {self.hardware_spec.name}")
      if any(getattr(d, "coords", None) is None for d in topology_devices):
        raise ValueError("devices have no physical chip coordinates (non-TPU)")
      if (
          len({platform.get_device_slice_index(d) for d in topology_devices})
          > 1
      ):
        raise ValueError(
            "multi-slice run; cross-slice traffic uses DCN, not ICI"
        )
      geometry = IciReplicaGroupGeometry.from_chip_coords(
          rank=len(replica_group_devices),
          devices_per_chip_in_group=(
              self._get_devices_per_chip_in_replica_group(
                  replica_group_devices
              )
          ),
          group_chip_coords=[d.coords for d in replica_group_devices],
          topology_dims=platform.bounding_box_dims(
              [d.coords for d in topology_devices]
          ),
          wraparound_rule=ici.wraparound_rule,
      )
      return self._ici_peak_bandwidth_per_chip_gb_s(
          geometry, ici.link_bandwidth_per_direction_gb_s
      )
    except ValueError as e:
      logging.warning(
          "Skipping %s *_roofline_efficiency_pct: %s.", self.name, e
      )
      return None

  def _ici_peak_bandwidth_per_chip_gb_s(
      self,
      geometry: IciReplicaGroupGeometry,
      link_bandwidth_per_direction_gb_s: float,
  ) -> float:
    """Returns the op's theoretical ICI peak per chip (GB/s) for `geometry`.

    Required when `roofline_mode` is `RooflineMode.NETWORK_ICI`.

    Args:
      geometry: Geometry of the measured replica group.
      link_bandwidth_per_direction_gb_s: Per-link ICI bandwidth per direction.
    """
    raise NotImplementedError(
        f"{type(self).__name__} sets RooflineMode.NETWORK_ICI but does not"
        " implement _ici_peak_bandwidth_per_chip_gb_s()."
    )


class IciLinkCountRooflineMixin(
    IciCollectiveBenchmark[TIciConfig], Generic[TIciConfig]
):
  """ICI roofline of all-gather-style collectives (AG, RS, AR).

  Their peak is `link_count_peak_bandwidth_per_chip_gb_s`. List it in place
  of `IciCollectiveBenchmark` as the topology base.
  """

  roofline_mode: constants.RooflineMode = constants.RooflineMode.NETWORK_ICI

  def _ici_peak_bandwidth_per_chip_gb_s(
      self,
      geometry: IciReplicaGroupGeometry,
      link_bandwidth_per_direction_gb_s: float,
  ) -> float:
    return link_count_peak_bandwidth_per_chip_gb_s(
        geometry, link_bandwidth_per_direction_gb_s
    )


class DcnCollectiveBenchmark(
    BaseCollectiveBenchmark[TDcnConfig], Generic[TDcnConfig]
):
  """Base class for collectives over the DCN mesh across slices."""

  Config = DcnCollectivesParams
  derive_chip_bandwidth: bool = False
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("dtype", report.format_str),
      ("matrix_dim", report.format_str),
      ("shard_size_mib", report.format_2f),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_bandwidth_per_host_gbps", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_bandwidth_per_host_gbps", report.format_2f),
  )

  def setup(self):
    if self.config.min_duration_s != 0:
      raise ValueError(
          "DCN collectives require min_duration_s=0; "
          "host-local stopping times can differ."
      )
    super().setup()

  def _build_mesh(self) -> None:
    devices = jax.devices()
    device_key = lambda d: (*d.coords, int(d.core_on_chip))
    slice_ids = sorted({platform.get_device_slice_index(d) for d in devices})
    if len(slice_ids) < 2:
      raise ValueError(
          f"{type(self).__name__} requires at least 2 slices for DCN "
          f"collectives, but found {len(slice_ids)} slice(s) "
          f"(slice_ids={slice_ids})."
      )
    slices = [
        sorted(
            [d for d in devices if platform.get_device_slice_index(d) == sid],
            key=device_key,
        )
        for sid in slice_ids
    ]
    slice_counts = {sid: len(s) for sid, s in zip(slice_ids, slices)}
    if len(set(slice_counts.values())) > 1:
      raise ValueError(
          "All slices must have the same number of devices, but got "
          f"per-slice device counts: {slice_counts}."
      )
    self.mesh = jax.sharding.Mesh(
        np.array(slices, dtype=object), ("dcn", "ici")
    )

  def _get_sharding_axes(self):
    return "dcn"

  def _op_scope(self) -> contextlib.AbstractContextManager[Any]:
    return contextlib.nullcontext()

  @property
  def xprof_disable_host_tracer(self) -> bool:
    return True

  def match_xprof_op_fallback(self, event: dict[str, Any]) -> bool:
    """Matches all on-device XLA HLO ops when MARKER metadata is stripped.

    MegaScale cross-slice lowering strips `OpMetadata` (`tf_op`) and emits
    topology- and shape-dependent HLO ops (`pad`, `send`, `recv`, `send-done`,
    `recv-done`, `loop fusion`, `slice`, `data formatting`, etc.). Every
    `XLA Ops` event carries a non-empty `hlo_category`, while `XLA TraceMe`
    (`barrier-cores`), `XLA Modules`, `_counters_`, and `/host:CPU` events do
    not.
    """
    if event.get("ph", "X") != "X":
      return False
    hlo_category = event.get("args", {}).get("hlo_category")
    return isinstance(hlo_category, str) and bool(hlo_category.strip())

  def _get_replica_group_rank(self) -> int:
    """Returns the number of slices in one replica group."""
    return len(self._get_first_replica_group_devices())

  def get_total_bytes(self) -> float:
    """Returns the per-device transfer size in bytes.

    Each local device sends its own data over DCN, so
    `calculate_throughput_metrics()` scales this to per-host bandwidth.
    """
    rank = self._get_replica_group_rank()
    return self._get_transfer_size_bytes_per_device(
        rank=rank, participating_ranks=max(rank - 1, 1)
    )

  def get_workload_metadata(self) -> dict[str, Any]:
    """Calculate static DCN collective transfer metadata."""
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    return {
        "shard_size_mib": self._get_shard_size_bytes() / (1024 * 1024),
        "transfer_size_per_device_mib": self.get_total_bytes() / (1024 * 1024),
        "replica_group_rank": self._get_replica_group_rank(),
        **self._get_matrix_dim_metadata(),
    }

  def calculate_throughput_metrics(
      self, latency_ms: float, prefix: constants.TimingDomain
  ) -> dict[str, Any]:
    latency_s = latency_ms / 1000.0
    per_device_gbps = self.get_total_bytes() * 8.0 / (latency_s * 1e9)
    return {
        f"{prefix}_bandwidth_per_host_gbps": (
            per_device_gbps * jax.local_device_count()
        ),
    }


class AllReduceOpMixin(
    BaseCollectiveBenchmark[TCollectiveConfig], Generic[TCollectiveConfig]
):
  """All-reduce op logic shared by any topology base.

  Provides reduce_op validation, the run identifier, the jitted all-reduce and
  its per-device transfer size on the base class's replicated input. List it
  before the topology base, whose config must include `AllReduceParamsMixin`.
  The topology base builds `self.mesh` in `_build_mesh()`, returns its
  collective axes from `_get_sharding_axes()` and scales the per-device
  transfer size to its reporting scope in `get_total_bytes()`.

  `_setup_jit_fn()` wraps the op in the MARKER named scope and `zero_crop`
  directly instead of using `_op_scope()`, since `zero_crop` is ICI-only, so
  `DcnAllReduceBenchmark` overrides `_setup_jit_fn()`; the rest of this mixin
  is reusable as is.
  """

  def _get_reduce_op(self) -> ReduceOp:
    config = self.config
    if not isinstance(config, AllReduceParamsMixin):
      raise TypeError(
          f"{type(self).__name__} requires a config that subclasses"
          f" AllReduceParamsMixin, got {type(config).__name__}."
      )
    return config.reduce_op

  def setup(self):
    op = self._get_reduce_op()
    if op not in _REDUCE_OP_MAP:
      raise ValueError(
          f"Invalid reduce_op '{op}'. "
          f"Must be one of {ReduceOp.supported_options_str()}"
      )
    super().setup()

  def get_run_identifier(self) -> str:
    dim = self.config.matrix_dim
    op = self._get_reduce_op()
    return f"dim_{dim}_op_{op}"

  def _setup_jit_fn(self):
    sharding_axes = self._get_sharding_axes()
    op_fn = _REDUCE_OP_MAP[self._get_reduce_op()]

    @jax.jit
    def all_reduce_sharded(x):
      def f(a):
        with jax.named_scope(constants.MARKER):
          # Insert the custom call to prevent result from being a live out buffer
          return zero_crop(op_fn(a, axis_name=sharding_axes))

      return jax.shard_map(
          f,
          mesh=self.mesh,
          in_specs=jax.sharding.PartitionSpec(None, None, None),
          out_specs=jax.sharding.PartitionSpec(None, None, None),
          check_vma=False,
      )(x)

    self._jit_fn = all_reduce_sharded

  def _get_transfer_size_bytes_per_device(
      self, rank: int, participating_ranks: int
  ) -> float:
    """2*S*P/R: a reduce-scatter then an all-gather, each moving S*P/R."""
    return (
        2 * self._get_shard_size_bytes() * participating_ranks / max(rank, 1)
    )


@registry.benchmark_registry.register("all_reduce")
class AllReduceBenchmark(
    AllReduceOpMixin[AllReduceParams],
    IciLinkCountRooflineMixin[AllReduceParams],
):
  """Benchmarks latency and bandwidth of all-reduce collective ops across devices."""

  Config = AllReduceParams
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("dtype", report.format_str),
      ("reduce_op", report.format_str),
      ("mesh_shape", report.format_str),
      ("device_placement", report.format_str),
      ("sharding_strategy", report.format_str),
      ("matrix_dim", report.format_str),
      ("shard_size_mib", report.format_2f),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_bandwidth_per_chip_gb_s", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_bandwidth_per_chip_gb_s", report.format_2f),
  )


@registry.benchmark_registry.register("dcn_all_reduce")
class DcnAllReduceBenchmark(
    AllReduceOpMixin[DcnAllReduceParams],
    DcnCollectiveBenchmark[DcnAllReduceParams],
):
  """Benchmarks multi-slice DCN AllReduce latency and bandwidth."""

  Config = DcnAllReduceParams
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("dtype", report.format_str),
      ("reduce_op", report.format_str),
      ("matrix_dim", report.format_str),
      ("shard_size_mib", report.format_2f),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_bandwidth_per_host_gbps", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_bandwidth_per_host_gbps", report.format_2f),
  )

  def post_run_processing(self, outputs: Any, run_index: int) -> None:
    """Synchronizes hosts after each timed run to prevent step overlap."""
    del outputs
    # Runs outside t0..t1 in BaseRunExecutor and WindowedRunExecutor.
    multihost_utils.sync_global_devices(f"{self.name}:measure:{run_index}")

  def _setup_jit_fn(self):
    sharding_axes = self._get_sharding_axes()
    op_fn = _REDUCE_OP_MAP[self._get_reduce_op()]

    @jax.jit
    def all_reduce_sharded(x):
      def f(a):
        with self._op_scope():
          return op_fn(a, axis_name=sharding_axes)

      return jax.shard_map(
          f,
          mesh=self.mesh,
          in_specs=jax.sharding.PartitionSpec(None, None, None),
          out_specs=jax.sharding.PartitionSpec(None, None, None),
          check_vma=False,
      )(x)

    self._jit_fn = all_reduce_sharded


class AllGatherOpMixin(
    BaseCollectiveBenchmark[TCollectiveConfig], Generic[TCollectiveConfig]
):
  """All-gather op logic shared by any topology base.

  Provides the replicated input, the jitted tiled all-gather (scoped by the
  topology's `_op_scope()`) and its per-device transfer size. List it before
  the topology base. The topology base builds `self.mesh` in `_build_mesh()`,
  returns its collective axes from `_get_sharding_axes()` and scales the
  per-device transfer size to its reporting scope in `get_total_bytes()`.
  """

  def _setup_jit_fn(self):
    sharding_axes = self._get_sharding_axes()

    @jax.jit
    def all_gather_sharded(x):
      def f(a):
        with self._op_scope():
          return jax.lax.all_gather(
              a,
              axis_name=sharding_axes,
              tiled=True,
          )

      return jax.shard_map(
          f,
          mesh=self.mesh,
          in_specs=jax.sharding.PartitionSpec(None, None, None),
          out_specs=jax.sharding.PartitionSpec(None, None, None),
          check_vma=False,
      )(x)

    self._jit_fn = all_gather_sharded

  def _get_transfer_size_bytes_per_device(
      self, rank: int, participating_ranks: int
  ) -> float:
    """S*P: each device receives one full shard from every peer."""
    del rank  # Unused.
    return self._get_shard_size_bytes() * participating_ranks


@registry.benchmark_registry.register("all_gather")
class AllGatherBenchmark(
    AllGatherOpMixin[IciCollectivesParams],
    IciLinkCountRooflineMixin[IciCollectivesParams],
):
  """Benchmarks the latency and bandwidth of jax.lax.all_gather across devices."""


@registry.benchmark_registry.register("dcn_all_gather")
class DcnAllGatherBenchmark(
    AllGatherOpMixin[DcnCollectivesParams],
    DcnCollectiveBenchmark[DcnCollectivesParams],
):
  """Benchmarks multi-slice DCN AllGather latency and bandwidth."""

  def post_run_processing(self, outputs: Any, run_index: int) -> None:
    """Synchronizes hosts after each timed run to prevent step overlap."""
    del outputs
    # Runs outside t0..t1 in BaseRunExecutor and WindowedRunExecutor.
    multihost_utils.sync_global_devices(f"{self.name}:measure:{run_index}")


class AllToAllOpMixin(
    BaseCollectiveBenchmark[TCollectiveConfig], Generic[TCollectiveConfig]
):
  """All-to-all op logic shared by any topology base.

  Provides the jitted tiled all-to-all (scoped by the topology's
  `_op_scope()`) on the base class's replicated input, requires `matrix_dim`
  to be a multiple of the replica-group size (the base class floors it and
  reports `requested_matrix_dim`) and the per-device transfer size: every rank
  splits its local buffer into `rank` chunks along axis 0 and sends one chunk
  to each peer reached over the measured link, i.e. `P/R` of the buffer
  (`(R - 1)/R` on DCN). List it before the topology base.
  """

  _SPLITS_MATRIX_DIM = True

  def _setup_jit_fn(self):
    sharding_axes = self._get_sharding_axes()

    @jax.jit
    def all_to_all_sharded(x):
      def f(a):
        with self._op_scope():
          return jax.lax.all_to_all(
              a,
              axis_name=sharding_axes,
              split_axis=0,
              concat_axis=0,
              tiled=True,
          )

      return jax.shard_map(
          f,
          mesh=self.mesh,
          in_specs=jax.sharding.PartitionSpec(None, None, None),
          out_specs=jax.sharding.PartitionSpec(None, None, None),
          check_vma=False,
      )(x)

    self._jit_fn = all_to_all_sharded

  def _get_transfer_size_bytes_per_device(
      self, rank: int, participating_ranks: int
  ) -> float:
    """S*P/R: each device sends one S/R chunk to every peer."""
    return self._get_shard_size_bytes() * participating_ranks / max(rank, 1)


@registry.benchmark_registry.register("all_to_all")
class AllToAllBenchmark(
    AllToAllOpMixin[IciCollectivesParams],
    IciCollectiveBenchmark[IciCollectivesParams],
):
  """Benchmarks the latency and bandwidth of jax.lax.all_to_all across devices.

  The theoretical ICI peak (and its derivation) is in
  `all_to_all_peak_bandwidth_per_chip_gb_s`.
  """

  roofline_mode: constants.RooflineMode = constants.RooflineMode.NETWORK_ICI

  def _ici_peak_bandwidth_per_chip_gb_s(
      self,
      geometry: IciReplicaGroupGeometry,
      link_bandwidth_per_direction_gb_s: float,
  ) -> float:
    return all_to_all_peak_bandwidth_per_chip_gb_s(
        geometry, link_bandwidth_per_direction_gb_s
    )

  def _get_sending_devices_per_chip(self, group_type: ReplicaGroupType) -> int:
    # In All-to-All, every (source_rank -> dest_rank) chunk is distinct, so all
    # devices_per_chip cores on a chip independently transmit their own outbound
    # inter-chip data in both parallel and non-parallel replica group modes.
    del group_type
    return self.hardware_spec.devices_per_chip


@registry.benchmark_registry.register("dcn_all_to_all")
class DcnAllToAllBenchmark(
    AllToAllOpMixin[DcnCollectivesParams],
    DcnCollectiveBenchmark[DcnCollectivesParams],
):
  """Benchmarks multi-slice DCN AllToAll latency and bandwidth.

  Each device splits its `(matrix_dim, sublane_count, 128)` buffer into `num_slices`
  chunks along axis 0 and exchanges one chunk with the device at the same ICI
  position in every other slice, so it sends `(num_slices - 1) / num_slices`
  of its buffer over DCN. When `matrix_dim` is not divisible by `num_slices`,
  `setup()` floors it down to `(matrix_dim // num_slices) * num_slices` and
  reports the original value as `requested_matrix_dim`.
  Per-host bandwidth sums all local devices, since each one sends its own data.
  """

  Config = DcnCollectivesParams


@registry.benchmark_registry.register("reduce_scatter", is_experimental=True)
class ReduceScatterBenchmark(
    IciLinkCountRooflineMixin[ReduceScatterParams]
):
  """[EXPERIMENTAL] Benchmarks the latency and bandwidth of jax.lax.psum_scatter across devices.

  Each device reduces its replicated `(matrix_dim, sublane_count, 128)` input across the
  replica group and keeps one `(matrix_dim / R, sublane_count, 128)` chunk of the result,
  so `matrix_dim` must be a multiple of R (the base class floors it).
  """

  Config = ReduceScatterParams
  _SPLITS_MATRIX_DIM = True

  def _setup_jit_fn(self):
    sharding_axes = self._get_sharding_axes()

    @jax.jit
    def reduce_scatter_sharded(x):
      def f(a):
        with jax.named_scope(constants.MARKER):
          return jax.lax.psum_scatter(
              a,
              axis_name=sharding_axes,
              tiled=True,
          )

      return jax.shard_map(
          f,
          mesh=self.mesh,
          in_specs=jax.sharding.PartitionSpec(None, None, None),
          out_specs=jax.sharding.PartitionSpec(sharding_axes, None, None),
          check_vma=False,
      )(x)

    self._jit_fn = reduce_scatter_sharded

  def match_xprof_op_fallback(self, event: dict[str, Any]) -> bool:
    """Matches the collective XLA compiled for the reduce-scatter.

    Used only when the trace has no MARKER events. A reduce_scatter program
    has only this one collective, so timing it gives the cost of the requested
    reduce-scatter. Offloaded ops match only on `call-done`, the same event the
    MARKER path times. The patterns below were observed on TPU7x.

    Args:
      event: One XProf trace event.

    Returns:
      Whether the event is the reduce-scatter's collective.
    """
    name = event.get("name", "")
    # 1. SparseCore-offloaded reduce-scatter whose call-done lost MARKER
    #    (`reduce-scatter.4/.5.cloned.1.call-done`, larger inputs).
    if name.startswith("reduce-scatter.") and name.endswith("call-done"):
      return True
    # 2. Tiny input (one output row per device, R >= 16) compiled as an
    #    offloaded all-reduce + slice (`all-reduce.3.cloned.1.call-done`).
    if name.startswith("all-reduce.") and name.endswith("call-done"):
      return True
    # 3. Tiny input with R <= 8 compiled as a TensorCore all-reduce + slice
    #    (`all-reduce` or `all-reduce.<N>`).
    if name == "all-reduce":
      return True
    suffix = name.removeprefix("all-reduce.")
    return suffix != name and suffix.isdigit()

  def _get_transfer_size_bytes_per_device(
      self, rank: int, participating_ranks: int
  ) -> float:
    """S*P/R: each device receives one S/R chunk to reduce from every peer."""
    return self._get_shard_size_bytes() * participating_ranks / max(rank, 1)
