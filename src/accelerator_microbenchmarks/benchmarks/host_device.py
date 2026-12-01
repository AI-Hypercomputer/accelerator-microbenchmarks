"""Host-to-Device and Device-to-Host transfer performance benchmarks."""

import dataclasses
import logging
import math
from typing import Any, Callable, Optional, Sequence

from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import units
from accelerator_microbenchmarks.core import utils
import jax
import jax.numpy as jnp
import numpy as np

from tpu_sync.api.jax import kv_cache_manager

# Minor (lane) dimension of the 2D/3D transfer buffers.
_COLUMNS = 128
# Mesh axis name used to shard the transfer buffer across local devices.
_DEVICE_AXIS = "device"


class TransferBackend(constants.ParamEnum):
  """Host<->device transfer implementation under test.

  Attributes:
    JAX: Standard JAX transfers (`jax.device_put` / `jax.device_get`).
    TPU_SYNC: `tpu_sync` `KVCacheManager` DMA transfers between NUMA-local
      pinned host staging buffers and device HBM.
  """

  JAX = "jax"
  TPU_SYNC = "tpu_sync"


@dataclasses.dataclass
class HostDeviceParams(
    base.DataSizeParamsMixin,
    base.ScopeParamsMixin,
    base.SingleDtypeBenchmarkParams,
):
  """Parameters for Host-to-Device and Device-to-Host benchmarks."""

  # rows_per_device and get_total_bytes() count itemsize bytes per element,
  # while tpu_sync DMAs the packed on-device size.
  ALLOW_SUB_BYTE_DTYPES = False

  data_size: units.ByteSize = dataclasses.field(
      default=units.ByteSize("64MiB"),
      metadata={
          "help": (
              "Transfer payload size per device: a whole number with an IEC"
              " unit (B, KiB, MiB, GiB, TiB), e.g. '4KiB', '64MiB', '1GiB'."
              f" Must be a whole number of {_COLUMNS}-element rows of dtype."
          ),
      },
  )
  transfer_backend: TransferBackend = dataclasses.field(
      default=TransferBackend.TPU_SYNC,
      metadata={
          "help": (
              "Transfer implementation: 'jax' (jax.device_put/device_get) or"
              " 'tpu_sync' (tpu_sync KVCacheManager DMA over pinned host"
              " memory)."
          )
      },
  )
  scope: constants.Scope = dataclasses.field(
      default=constants.Scope.HOST,
      metadata={
          "help": (
              "Target measurement scope: 'device' (single local device), 'chip'"
              " (all devices on one local chip), or 'host' (all local devices)."
          ),
      },
  )

  def __post_init__(self):
    super().__post_init__()
    # The transfer buffers hold whole rows of _COLUMNS elements per device, so
    # any other size would be rounded down and misreport the bytes moved.
    itemsize = jnp.dtype(dtypes.parse_dtype(self.dtype)).itemsize
    row_bytes = _COLUMNS * itemsize
    num_bytes = self.data_size_bytes
    if num_bytes == 0 or num_bytes % row_bytes:
      raise ValueError(
          f"data_size={self.data_size} ({num_bytes} bytes) must be a positive"
          f" multiple of {row_bytes} bytes per device (whole rows of"
          f" {_COLUMNS} {self.dtype} elements, {itemsize} bytes each)."
      )


class _HostDeviceBenchmark(base.BaseBenchmark[HostDeviceParams]):
  """Shared buffer layout, metrics, and tpu_sync lifecycle for H2D/D2H."""

  Config = HostDeviceParams  # pylint: disable=invalid-name
  derive_chip_bandwidth: bool = False
  # Data moves between host buffers and each local device only; no ICI.
  requires_ici: bool = False
  roofline_mode: constants.RooflineMode = (
      constants.RooflineMode.HOST_DEVICE_LINK
  )
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("dtype", report.format_str),
      ("transfer_backend", report.format_str),
      ("scope", report.format_str),
      ("local_index", report.format_str),
      ("num_devices", report.format_str),
      ("data_size", report.format_str),
      ("data_size_bytes", report.format_str),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_bandwidth_per_device_gb_s", report.format_2f),
      ("wall_clock_bandwidth_per_chip_gb_s", report.format_2f),
      ("wall_clock_bandwidth_per_host_gb_s", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_bandwidth_per_device_gb_s", report.format_2f),
      ("xprof_bandwidth_per_chip_gb_s", report.format_2f),
      ("xprof_bandwidth_per_host_gb_s", report.format_2f),
  )

  kv_manager: Optional[kv_cache_manager.KVCacheManager] = None
  device_array: Optional[jax.Array] = None
  sharding: Optional[jax.sharding.NamedSharding] = None

  @property
  def xprof_target_host_cpu(self) -> bool:
    # Host<->device DMA transfers are annotated on the /host:CPU plane.
    return True

  @property
  def use_tpu_sync(self) -> bool:
    return self.config.transfer_backend == TransferBackend.TPU_SYNC

  def get_devices_to_measure(self) -> list[jax.Device]:
    """Returns the local JAX devices that participate in the transfer."""
    return self.get_devices_for_scope()

  @property
  def num_transfer_devices(self) -> int:
    return len(self.get_devices_to_measure())

  @property
  def rows_per_device(self) -> int:
    itemsize = jnp.dtype(dtypes.parse_dtype(self.config.dtype)).itemsize
    return self.config.data_size_bytes // itemsize // _COLUMNS

  def get_buffer_shape(self) -> tuple[int, ...]:
    """Returns the global shape of the transfer buffer.

    For `tpu_sync`, `KVCacheManager` treats axis 0 of each device shard as the
    block axis (`block_bytes = shard_bytes / shard_shape[0]`), so the buffer
    gets a leading singleton axis and is sharded along axis 1: each device
    shard is `(1, rows_per_device, 128)` and a single block holds the full
    per-device payload.
    """
    rows = self.num_transfer_devices * self.rows_per_device
    if self.use_tpu_sync:
      return (1, rows, _COLUMNS)
    return (rows, _COLUMNS)

  def get_partition_spec(self) -> jax.sharding.PartitionSpec:
    if self.use_tpu_sync:
      return jax.sharding.PartitionSpec(None, _DEVICE_AXIS, None)
    return jax.sharding.PartitionSpec(_DEVICE_AXIS, None)

  def get_run_identifier(self) -> str:
    return (
        f"{self.config.transfer_backend}_scope_{self.config.scope}"
        f"_idx_{self.config.local_index}_size_{self.config.data_size}"
    )

  def setup(self):
    self.mesh = jax.sharding.Mesh(
        np.array(self.get_devices_to_measure()), axis_names=(_DEVICE_AXIS,)
    )
    self.sharding = jax.sharding.NamedSharding(
        self.mesh, self.get_partition_spec()
    )
    self._probe_exact_on_device_size()
    if self.use_tpu_sync:
      self.device_array = self._make_device_array(self._make_host_shard())
      # One block per device shard covers the full per-device payload, so the
      # host staging pool is allocated, NUMA first-touched, and pinned once.
      self.kv_manager = kv_cache_manager.KVCacheManager(
          kv_caches=[self.device_array],
          local_control_port=0,
          host_blocks_to_allocate=1,
          unsafe_skip_buffer_lock=True,
      )

  def teardown(self) -> None:
    """Releases the pinned host staging pool and device buffer."""
    # Drop the KVCacheManager before the device buffer it references.
    self.kv_manager = None
    if self.device_array is not None:
      try:
        if not self.device_array.is_deleted():
          self.device_array.delete()
      finally:
        self.device_array = None

  def _shard_shape(self) -> tuple[int, ...]:
    """Returns the shape of one device shard of the transfer buffer."""
    if self.use_tpu_sync:
      return (1, self.rows_per_device, _COLUMNS)
    return (self.rows_per_device, _COLUMNS)

  def _make_host_shard(self) -> np.ndarray:
    """Returns a random host payload with the shape of one device shard."""
    dtype = dtypes.parse_dtype(self.config.dtype)
    return utils.random_bits_array(self._shard_shape(), dtype)

  def _probe_exact_on_device_size(self) -> None:
    """Checks that one device shard occupies `data_size` bytes, then releases it.

    The reported size and bandwidth count `data_size` bytes per device. An
    accelerator may pad a buffer on device depending on its dtype and shape,
    and `tpu_sync` transfers the whole on-device buffer, so a padded buffer
    would move more bytes than reported. Because the on-device size depends
    only on shard shape and dtype (not contents), probing one zero-filled shard
    in setup() covers both directions and both backends.

    Raises:
      ValueError: If the on-device size of the probe shard is not `data_size`
        bytes.
    """
    dtype = dtypes.parse_dtype(self.config.dtype)
    device = self.get_devices_to_measure()[0]
    probe = jax.device_put(np.zeros(self._shard_shape(), dtype), device)
    try:
      num_bytes = self.config.data_size_bytes
      on_device_bytes = probe.addressable_shards[
          0
      ].data.on_device_size_in_bytes()
      if on_device_bytes != num_bytes:
        raise ValueError(
            f"data_size={self.config.data_size} ({num_bytes} bytes) cannot be"
            " transferred exactly with"
            f" transfer_backend='{self.config.transfer_backend}': the"
            f" {tuple(probe.shape)} {self.config.dtype} buffer occupies"
            f" {on_device_bytes} bytes on device {device}. Use a data_size"
            " that the device stores without padding."
        )
    finally:
      probe.delete()

  def _make_device_array(self, host_shard: np.ndarray) -> jax.Array:
    """Builds the sharded device buffer by placing `host_shard` on each device.

    Reusing a single host shard for every device keeps peak host memory at the
    per-device payload size instead of the full global buffer size.

    Args:
      host_shard: Host payload with the shape of one device shard.

    Returns:
      A ready, sharded device array of shape `get_buffer_shape()`.

    Raises:
      ValueError: If setup() has not run.
    """
    if self.sharding is None:
      raise ValueError("setup() must be called before creating device arrays.")
    shards = [
        jax.device_put(host_shard, device)
        for device in self.get_devices_to_measure()
    ]
    return jax.make_array_from_single_device_arrays(
        self.get_buffer_shape(), self.sharding, shards
    ).block_until_ready()

  def _require_kv_manager(self) -> kv_cache_manager.KVCacheManager:
    if self.kv_manager is None:
      raise ValueError(
          "KVCacheManager is not initialized; call setup() before run_op()."
      )
    return self.kv_manager

  def get_total_bytes(self) -> float:
    """Returns the total bytes moved across all participating devices."""
    return float(self.config.data_size_bytes * self.num_transfer_devices)

  def get_workload_metadata(self) -> dict[str, Any]:
    return {
        "num_devices": self.num_transfer_devices,
        "data_size_bytes": self.config.data_size_bytes,
    }

  def get_peak_host_link_bandwidth(self) -> float | None:
    """Returns the host link peak (GB/s) for the devices at `config.scope`.

    The host PCIe link belongs to the chip and is shared by all of its
    devices, so the peak is the per-chip link bandwidth times the number of
    chips the measured devices span (`ceil(num_devices / devices_per_chip)`,
    the same `devices_per_chip` the scope bandwidths are derived with). A
    single device transferring alone (`scope="device"`) is therefore bounded
    by its full chip link. The peak applies to both transfer backends;
    host-side limits (root complex, NUMA, host DRAM) are not modeled.

    Returns:
      The peak bandwidth in decimal GB/s, or None (with a warning) when the
      hardware spec has no PCIe host link.
    """
    pcie = self.hardware_spec.pcie if self.hardware_spec is not None else None
    if pcie is None:
      logging.warning(
          "No PCIe host link bandwidth in the hardware spec; skipping"
          " host-link roofline analysis."
      )
      return None
    num_chips = math.ceil(
        len(self.get_devices_to_measure()) / self.hardware_spec.devices_per_chip
    )
    return pcie.bandwidth_per_direction_gb_s * num_chips

  def calculate_throughput_metrics(
      self, latency_ms: float, prefix: constants.TimingDomain
  ) -> dict[str, Any]:
    total_bytes = self.get_total_bytes()
    latency_s = latency_ms / 1000.0
    if latency_s == 0:
      bandwidth_gb_s = float("inf")
    else:
      bandwidth_gb_s = total_bytes / (latency_s * 1e9)
    return self.scope_bandwidth_metrics(prefix, bandwidth_gb_s)


@registry.benchmark_registry.register("host_to_device")
class HostToDeviceBenchmark(_HostDeviceBenchmark):
  """Benchmarks Host-to-Device transfer bandwidth."""

  def setup(self):
    super().setup()
    if self.use_tpu_sync:
      # Populate the pinned host staging buffer with the random payload.
      self._require_kv_manager().d2h([0], [0], [1]).Await()

  def generate_inputs(self) -> tuple[Any, ...]:
    if self.use_tpu_sync:
      return (self.device_array,)
    dtype = dtypes.parse_dtype(self.config.dtype)
    host_data = utils.random_bits_array(self.get_buffer_shape(), dtype)
    return (host_data,)

  def run_op(self, *args, **kwargs) -> Optional[jax.Array]:
    if self.use_tpu_sync:
      kv_manager = self._require_kv_manager()
      with jax.profiler.TraceAnnotation(constants.MARKER):
        # Await() blocks until the DMA into every device shard completes.
        kv_manager.h2d([0], [0], [1]).Await()
      return self.device_array

    # args[0] is host_data
    with jax.profiler.TraceAnnotation(constants.MARKER):
      # jax.device_put is asynchronous and returns immediately upon dispatch.
      # Calling block_until_ready() inside the TraceAnnotation context manager
      # forces the host thread to wait until the DMA transfer completes before
      # the profiler marker exits. Without this, the MARKER annotation only
      # measures the microsecond dispatch time rather than the transfer,
      # causing xprof_timing to calculate an artificially inflated bandwidth.
      arr = jax.device_put(args[0], self.sharding)
      return arr.block_until_ready()


@registry.benchmark_registry.register("device_to_host")
class DeviceToHostBenchmark(_HostDeviceBenchmark):
  """Benchmarks Device-to-Host transfer bandwidth."""

  host_data: Optional[np.ndarray] = None

  def setup(self):
    super().setup()
    if not self.use_tpu_sync:
      # Host payload reused to rebuild the source device array every run.
      self.host_data = self._make_host_shard()

  def teardown(self) -> None:
    self.host_data = None
    super().teardown()

  def reset_data(self, *inputs, **kwargs) -> tuple[Any, ...]:
    if self.use_tpu_sync:
      # KVCacheManager.d2h DMAs into its own host staging buffer and never
      # populates the jax.Array host-value cache, so the source is reusable.
      return inputs
    # jax.device_get caches the host copy on the array; transfer a fresh array
    # every run so each measurement performs a real D2H copy.
    arr = inputs[0] if inputs else None
    if arr is not None:
      arr.delete()
    return self.generate_inputs()

  def generate_inputs(self) -> tuple[Any, ...]:
    if self.use_tpu_sync:
      return (self.device_array,)
    if self.host_data is None:
      raise ValueError("setup() must be called before generate_inputs().")
    return (self._make_device_array(self.host_data),)

  def run_op(self, *args, **kwargs) -> Optional[np.ndarray]:
    if self.use_tpu_sync:
      kv_manager = self._require_kv_manager()
      with jax.profiler.TraceAnnotation(constants.MARKER):
        # Await() blocks until the DMA from every device shard completes.
        kv_manager.d2h([0], [0], [1]).Await()
      return None

    with jax.profiler.TraceAnnotation(constants.MARKER):
      return jax.device_get(args[0])
