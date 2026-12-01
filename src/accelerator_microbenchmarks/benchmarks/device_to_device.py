"""Device-to-Device (D2D) transfer performance microbenchmark."""

import dataclasses
from typing import Any, Callable, Optional, Sequence

from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.core import utils
import jax
import jax.numpy as jnp
import numpy as np


class TransferDirection(constants.ParamEnum):
  """Transfer direction for device-to-device benchmarks."""

  UNI = "uni"
  BI = "bi"


@dataclasses.dataclass
class DeviceToDeviceParams(
    base.DataSizeParamsMixin, base.SingleDtypeBenchmarkParams
):
  """YAML / CLI configuration specification (NO src/dst fields)."""

  # generate_inputs() sizes the payload with itemsize bytes per element.
  ALLOW_SUB_BYTE_DTYPES = False

  direction: TransferDirection = dataclasses.field(
      default=TransferDirection.UNI,
      metadata={
          "help": (
              "Transfer direction mode ('uni' for unidirectional, 'bi' for"
              " bidirectional)."
          )
      },
  )
  seed: int = dataclasses.field(
      default=0,
      metadata={"min": 0, "help": "Random seed for tensor initialization."},
  )

  def __post_init__(self):
    super().__post_init__()
    itemsize = jnp.dtype(dtypes.parse_dtype(self.dtype)).itemsize
    num_bytes = self.data_size_bytes
    if num_bytes == 0 or num_bytes % itemsize:
      raise ValueError(
          f"data_size={self.data_size} ({num_bytes} bytes) must be a positive"
          f" whole number of {self.dtype} elements ({itemsize} bytes each)."
      )

  def expand_test_cases(self) -> Sequence["DeviceToDeviceTestCaseParams"]:
    """1-to-many sweep: generates a DeviceToDeviceTestCaseParams for each (src, dst) pair."""
    device_ids = sorted(d.id for d in jax.devices())
    base_kwargs = dataclasses.asdict(self)
    cases = []
    for src in device_ids:
      for dst in device_ids:
        if src == dst:
          continue
        cases.append(
            DeviceToDeviceTestCaseParams(
                **base_kwargs,
                src_device_id=src,
                dst_device_id=dst,
            )
        )
    return cases


@dataclasses.dataclass
class DeviceToDeviceTestCaseParams(DeviceToDeviceParams):
  """Concrete execution config for a single (src, dst) pair."""

  src_device_id: int = dataclasses.field(
      default=0,
      metadata={
          "min": 0,
          "help": "Source device, as jax.Device.id (global across hosts).",
      },
  )
  dst_device_id: int = dataclasses.field(
      default=1,
      metadata={
          "min": 0,
          "help": "Destination device, as jax.Device.id (global across hosts).",
      },
  )

  def __post_init__(self):
    super().__post_init__()
    if self.src_device_id == self.dst_device_id:
      raise ValueError(
          f"src_device_id and dst_device_id must differ (both are"
          f" {self.src_device_id})."
      )


@registry.benchmark_registry.register("device_to_device")
class DeviceToDeviceBenchmark(base.BaseBenchmark[DeviceToDeviceTestCaseParams]):
  """Benchmarks Device-to-Device (D2D) transfer bandwidth using ppermute."""

  Config = DeviceToDeviceParams
  derive_chip_bandwidth: bool = False
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("dtype", report.format_str),
      ("direction", report.format_str),
      ("src_device_id", report.format_str),
      ("dst_device_id", report.format_str),
      ("data_size", report.format_str),
      ("data_size_bytes", report.format_str),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_bandwidth_per_device_gb_s", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_bandwidth_per_device_gb_s", report.format_2f),
  )
  REPORT_FORMATTERS = (
      report.format_standard_table,
      report.format_device_matrix,
  )

  def __init__(
      self,
      config: DeviceToDeviceTestCaseParams,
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
    self._jit_fn = None
    self._dst_device: Optional[jax.Device] = None

  def get_device_to_measure(self) -> jax.Device:
    """Returns the destination JAX Device to observe in D2D transfers."""
    if self._dst_device is None:
      raise ValueError("setup() has not been called.")
    return self._dst_device

  @property
  def requires_multihost_sync(self) -> bool:
    """Device-to-Device transfers measure a specific target chip on one host."""
    return True

  def get_run_identifier(self) -> str:
    src = self.config.src_device_id
    dst = self.config.dst_device_id
    direction = str(self.config.direction)
    return f"d2d_{src}_to_{dst}_{direction}_{self.config.data_size}"

  def setup(self):
    # Mesh order only names positions: each run is one src -> dst transfer
    # between two fixed devices. Sorting by id makes the mesh read in
    # jax.devices() order. Ids are not contiguous on multi-slice, so pairs are
    # always looked up by id and never used as mesh positions directly.
    devices = sorted(jax.devices(), key=lambda d: d.id)
    self.mesh = jax.sharding.Mesh(np.asarray(devices), ("x",))
    mesh_pos_by_id = {d.id: pos for pos, d in enumerate(devices)}

    src_id = self.config.src_device_id
    dst_id = self.config.dst_device_id
    missing = [i for i in (src_id, dst_id) if i not in mesh_pos_by_id]
    if missing:
      raise ValueError(
          f"Device id(s) {missing} not found; available jax.Device.id values:"
          f" {sorted(mesh_pos_by_id)}."
      )
    # ppermute takes positions along the mesh axis, not device ids.
    src_mesh_pos = mesh_pos_by_id[src_id]
    dst_mesh_pos = mesh_pos_by_id[dst_id]
    src_device = devices[src_mesh_pos]
    self._dst_device = devices[dst_mesh_pos]
    print(
        "[D2D Transfer] src"
        f" {platform.DeviceIdentity.from_device(src_device)} -> dst"
        f" {platform.DeviceIdentity.from_device(self._dst_device)}"
    )
    is_bi = self.config.direction == TransferDirection.BI

    perm = [(src_mesh_pos, dst_mesh_pos)]
    if is_bi:
      perm.append((dst_mesh_pos, src_mesh_pos))

    def ppermute_kernel(val):
      with jax.named_scope(constants.MARKER):
        return jax.lax.ppermute(val, axis_name="x", perm=perm)

    sharded_kernel = jax.shard_map(
        ppermute_kernel,
        mesh=self.mesh,
        in_specs=jax.sharding.PartitionSpec("x", None),
        out_specs=jax.sharding.PartitionSpec("x", None),
        check_vma=False,
    )
    self._jit_fn = jax.jit(sharded_kernel)

  def generate_inputs(self) -> tuple[jnp.ndarray, ...]:
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")

    num_devices = len(jax.devices())
    size_bytes = int(self.config.data_size_bytes)
    dtype = dtypes.parse_dtype(self.config.dtype)
    itemsize = jnp.dtype(dtype).itemsize

    num_elements = size_bytes // itemsize
    shape = (num_devices, num_elements)
    sharding = jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec("x", None)
    )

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

  def get_workload_metadata(self) -> dict[str, Any]:
    return {"data_size_bytes": self.config.data_size_bytes}

  def get_total_bytes(self) -> float:
    size_bytes = self.config.data_size_bytes
    is_bi = self.config.direction == TransferDirection.BI
    data_factor = 2.0 if is_bi else 1.0
    return float(size_bytes * data_factor)

  def calculate_throughput_metrics(
      self, latency_ms: float, prefix: constants.TimingDomain
  ) -> dict[str, Any]:
    total_bytes = self.get_total_bytes()
    latency_s = latency_ms / 1000.0

    if latency_s == 0:
      bandwidth_gb_s = float("inf")
    else:
      bandwidth_gb_s = total_bytes / (latency_s * 1e9)

    return {
        f"{prefix}_bandwidth_per_device_gb_s": bandwidth_gb_s,
    }
