"""Unit tests for host_device.py that requires TPU devices."""

import itertools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks.benchmarks import host_device
from accelerator_microbenchmarks.core import (
    base,
)
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import system
import jax
import jax.numpy as jnp
import numpy as np


class DeviceToHostBenchmarkTest(parameterized.TestCase):
  """Unit tests for DeviceToHostBenchmark."""

  def setUp(self):
    super().setUp()
    self.mock_mesh = jax.sharding.Mesh(
        np.array(jax.devices()), axis_names=("device",)
    )
    # Use small runs for testing to limit memory. data_size is per device,
    # so pin a single device to keep the expected shapes below.
    self.params = {
        "data_size": "4MiB",
        "num_runs": 2,
        "warmup_tries": 1,
        "transfer_backend": "jax",
        "scope": "device",
    }

  def is_array_on_tpu(self, my_array):
    """Checks if any device associated with the array is a TPU."""
    device_set = my_array.devices()

    if not device_set:
      # Array has no associated devices, so not on TPU.
      return False

    for device in device_set:
      # Check for TPU using various attributes
      if hasattr(device, "platform") and "tpu" in device.platform.lower():
        return True
      if "Tpu" in type(device).__name__:
        return True
      if hasattr(device, "device_kind") and "tpu" in device.device_kind.lower():
        return True

    return False

  def test_reset_data(self):
    """Verify reset_data deletes the old array and allocates a new one."""
    if "tpu" not in jax.devices()[0].platform:
      self.fail("This test is meaninglesss on CPU.")

    d2h_params = {
        k: v
        for k, v in self.params.items()
        if k not in ("num_runs", "warmup_tries")
    }
    config = host_device.HostDeviceParams(**d2h_params)
    self.bm = host_device.DeviceToHostBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.bm.setup()
    self.bm.inputs = list(self.bm.generate_inputs())

    old_array = self.bm.inputs[0]
    self.assertFalse(old_array.is_deleted())

    new_inputs = self.bm.reset_data(*self.bm.inputs)

    # The old array should be deleted
    self.assertTrue(old_array.is_deleted())

    # The new array should be a valid, active JAX Array in HBM
    new_array = new_inputs[0]
    self.assertIsInstance(new_array, jax.Array)
    self.assertFalse(new_array.is_deleted())
    self.assertEqual(new_array.shape, (16384, 128))
    self.assertEqual(new_array.dtype, jnp.bfloat16)
    if not self.is_array_on_tpu(new_array):
      self.fail("New array is not on TPU.")

  def test_run_resets_data(self):
    """Verify that run() actually calls reset_data() to replace and delete arrays."""
    if "tpu" not in jax.devices()[0].platform:
      self.fail("This test is meaninglesss on CPU.")

    # Capture the array returned by generate_inputs
    d2h_params = {
        k: v
        for k, v in self.params.items()
        if k not in ("num_runs", "warmup_tries")
    }
    config = host_device.HostDeviceParams(**d2h_params)
    self.bm = host_device.DeviceToHostBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    original_generate_inputs = self.bm.generate_inputs
    generated_arrays = []

    def wrapped_generate_inputs(**params):
      res = original_generate_inputs(**params)
      generated_arrays.extend(res)
      return res

    self.bm.generate_inputs = wrapped_generate_inputs
    # Run the benchmark
    result = self.bm.run()
    self.assertGreater(
        result.metrics["wall_clock_bandwidth_per_device_gb_s"], 0.0
    )
    self.assertIn("wall_clock_bandwidth_per_host_gb_s", result.metrics)
    self.assertIsNone(result.metrics["wall_clock_bandwidth_per_host_gb_s"])
    self.assertIn("wall_clock_bandwidth_per_chip_gb_s", result.metrics)
    self.assertIsNone(result.metrics["wall_clock_bandwidth_per_chip_gb_s"])

    # If reset_data() was executed, the generated array must have been deleted
    self.assertGreater(len(generated_arrays), 1)
    old_array = generated_arrays[0]
    self.assertTrue(old_array.is_deleted(), "Old array was not reset.")

  # 32768 is not included as it will run into timeout errors.
  # Forge tests have limited time for each test.
  @parameterized.named_parameters([
      {"testcase_name": "8GB", "data_size": "8GiB"},
      {"testcase_name": "16GB", "data_size": "16GiB"},
  ])
  def test_large_data_sizes(self, data_size):
    """Verify setup, generate_inputs, and run_op with large sizes (8GB, 16GB)."""
    devices = jax.devices()
    if devices[0].device_kind != "TPU7x" or jax.devices()[0].platform != "tpu":
      print("Skipping test for non-TPU7x devices.")
      self.skipTest("This test is a corner case for TPU v7x.")

    params = {
        "data_size": data_size,
        "num_runs": 20,
        "warmup_tries": 2,
        "transfer_backend": "jax",
        "scope": "device",
    }
    d2h_params = {
        k: v for k, v in params.items() if k not in ("num_runs", "warmup_tries")
    }
    config = host_device.HostDeviceParams(**d2h_params)
    self.bm = host_device.DeviceToHostBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
    )
    self.bm.setup()
    inputs = self.bm.generate_inputs()

    dtype = dtypes.parse_dtype(config.dtype)
    itemsize = jnp.dtype(dtype).itemsize
    num_elements = config.data_size_bytes // itemsize
    expected_shape = (num_elements // 128, 128)

    out = self.bm.run_op(*inputs)
    self.assertIsInstance(out, np.ndarray)
    self.assertEqual(out.shape, expected_shape)
    self.assertEqual(out.dtype, dtype)


class HostToDeviceBenchmarkTest(parameterized.TestCase):
  """Unit tests for HostToDeviceBenchmark on physical TPU hardware."""

  def setUp(self):
    super().setUp()
    self.mock_mesh = jax.sharding.Mesh(
        np.array(jax.devices()), axis_names=("device",)
    )
    self.patcher = mock.patch(
        "accelerator_microbenchmarks.core.profiler.upload_xprof_trace",
        return_value="http://mock_xprof_url",
    )
    self.patcher.start()
    self.addCleanup(self.patcher.stop)

  def tearDown(self):
    super().tearDown()
    jax.clear_caches()

  def test_h2d_bandwidth_below_theoretical_max_v7x(self):
    """Verify H2D bandwidth from XProf timing on TPU v7x is < 60 GB/s."""
    devices = jax.devices()
    if (
        not devices
        or jax.devices()[0].platform != "tpu"
        or devices[0].device_kind != "TPU7x"
    ):
      self.skipTest("This test requires TPU v7x hardware.")

    params = {
        "data_size": "8GiB",
        "num_runs": 10,
        "warmup_tries": 2,
        "dtype": "float32",
        "transfer_backend": "jax",
        "scope": "device",
    }
    config = host_device.HostDeviceParams(**params)
    bm = host_device.HostToDeviceBenchmark(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        mesh=self.mock_mesh,
        xprof_config=base.XprofConfig(xprof_timing=True),
    )
    bm.setup()
    result = bm.run()

    self.assertIn("xprof_bandwidth_per_device_gb_s", result.metrics)
    self.assertIn("xprof_bandwidth_per_host_gb_s", result.metrics)
    self.assertIsNone(result.metrics["xprof_bandwidth_per_host_gb_s"])
    self.assertIn("xprof_bandwidth_per_chip_gb_s", result.metrics)
    self.assertIsNone(result.metrics["xprof_bandwidth_per_chip_gb_s"])
    print(f"result: {result}")
    bandwidth_gb_s = result.metrics["xprof_bandwidth_per_device_gb_s"]
    print(f"bandwidth_gb_s: {bandwidth_gb_s}")
    self.assertGreater(bandwidth_gb_s, 0.0)
    # Theoretical maximum PCIe Gen5 bandwidth for v7x is 60 GB/s
    self.assertLess(
        bandwidth_gb_s,
        60.0,
        f"Measured H2D bandwidth {bandwidth_gb_s:.2f} GB/s exceeds theoretical"
        " max 60 GB/s.",
    )
    self.assertGreater(
        bandwidth_gb_s,
        0.0,
        f"Measured H2D bandwidth {bandwidth_gb_s:.2f} GB/s is below"
        " min 0.0 GB/s.",
    )


# Theoretical maximum per-device PCIe Gen5 x16 bandwidth on TPU v7x.
_PCIE_MAX_GB_S = 60.0

_TRANSFER_CASES = tuple(
    {
        "testcase_name": f"{direction}_{backend}_{scope}",
        "bm_cls": bm_cls,
        "transfer_backend": backend,
        "scope": scope,
    }
    for (direction, bm_cls), backend, scope in itertools.product(
        (
            ("h2d", host_device.HostToDeviceBenchmark),
            ("d2h", host_device.DeviceToHostBenchmark),
        ),
        ("tpu_sync", "jax"),
        ("device", "chip", "host"),
    )
)

_TPU_SYNC_CASES = tuple(
    case for case in _TRANSFER_CASES if case["transfer_backend"] == "tpu_sync"
)

_HOST_SCOPE_CASES = tuple(
    case for case in _TRANSFER_CASES if case["scope"] == "host"
)

# (data_size, dtype, must_be_exact). A TPU may pad a small device buffer
# depending on its dtype, shape and generation. 4KiB must always be stored
# without padding; the other sizes may be padded, and then must be rejected.
_SMALL_SIZE_CASES = tuple(
    {
        **case,
        "testcase_name": f"{case['testcase_name']}_{data_size}_{dtype}",
        "data_size": data_size,
        "dtype": dtype,
        "must_be_exact": must_be_exact,
    }
    for case, (data_size, dtype, must_be_exact) in itertools.product(
        _HOST_SCOPE_CASES,
        (
            ("4KiB", "int8", True),
            ("4KiB", "bfloat16", True),
            ("4KiB", "float32", True),
            ("256B", "bfloat16", False),
            ("1536B", "float32", False),
        ),
    )
)


class TransferBackendTpuTest(parameterized.TestCase):
  """Covers transfer_backend x scope for H2D and D2H on TPU."""

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != "tpu":
      self.skipTest("This test requires TPU hardware.")
    self.enter_context(
        mock.patch(
            "accelerator_microbenchmarks.core.profiler.upload_xprof_trace",
            return_value="http://mock_xprof_url",
        )
    )

  def tearDown(self):
    super().tearDown()
    jax.clear_caches()

  def _make_benchmark(self, bm_cls, xprof_timing=False, **params):
    config = host_device.HostDeviceParams(**params)
    bm = bm_cls(
        config=config,
        hardware_spec=system.TPU7X_HARDWARE_SPEC,
        xprof_config=base.XprofConfig(xprof_timing=xprof_timing),
    )
    self.addCleanup(bm.teardown)
    return bm

  def _expected_devices(self, scope: str, local_index: int = 0):
    local_devices = list(jax.local_devices())
    resolved = constants.Scope(scope)
    if resolved == constants.Scope.DEVICE:
      return [local_devices[local_index]]
    if resolved == constants.Scope.CHIP:
      chips_by_coords: dict[tuple[int, ...], list[jax.Device]] = {}
      for dev in local_devices:
        chips_by_coords.setdefault(tuple(dev.coords), []).append(dev)
      return list(chips_by_coords.values())[local_index]
    return local_devices

  def _assert_bandwidth_in_range(self, metrics, key, num_devices=1):
    self.assertIn(key, metrics)
    bandwidth_gb_s = metrics[key]
    max_bw = _PCIE_MAX_GB_S * num_devices
    self.assertGreater(bandwidth_gb_s, 0.0)
    self.assertLess(
        bandwidth_gb_s,
        max_bw,
        f"{key}={bandwidth_gb_s:.2f} GB/s exceeds the theoretical PCIe max"
        f" {max_bw} GB/s.",
    )

  def _assert_derived_scopes(self, metrics, prefix, scope, num_devices):
    """Asserts derived average-share smaller scopes and None larger scopes."""
    active_bw = metrics[f"{prefix}_bandwidth_per_{scope}_gb_s"]
    devices_per_chip = system.TPU7X_HARDWARE_SPEC.devices_per_chip
    if scope == "device":
      self.assertIsNone(metrics[f"{prefix}_bandwidth_per_chip_gb_s"])
      self.assertIsNone(metrics[f"{prefix}_bandwidth_per_host_gb_s"])
    elif scope == "chip":
      self.assertAlmostEqual(
          metrics[f"{prefix}_bandwidth_per_device_gb_s"],
          active_bw / devices_per_chip,
      )
      self.assertIsNone(metrics[f"{prefix}_bandwidth_per_host_gb_s"])
    else:
      per_dev = active_bw / num_devices
      self.assertAlmostEqual(
          metrics[f"{prefix}_bandwidth_per_device_gb_s"], per_dev
      )
      self.assertAlmostEqual(
          metrics[f"{prefix}_bandwidth_per_chip_gb_s"],
          per_dev * devices_per_chip,
      )

  @parameterized.named_parameters(*_TPU_SYNC_CASES)
  def test_tpu_sync_setup_allocates_block_major_kv_cache(
      self, bm_cls, transfer_backend, scope
  ):
    """setup() builds a real KVCacheManager over (1, rows, 128) shards."""
    bm = self._make_benchmark(
        bm_cls,
        data_size="64MiB",
        transfer_backend=transfer_backend,
        scope=scope,
    )
    bm.setup()
    devices = self._expected_devices(scope)
    self.assertIsInstance(
        bm.kv_manager, host_device.kv_cache_manager.KVCacheManager
    )
    self.assertEqual(list(bm.mesh.devices.flat), devices)
    rows = bm.rows_per_device
    self.assertEqual(bm.device_array.shape, (1, len(devices) * rows, 128))
    self.assertEqual(
        bm.device_array.sharding.spec,
        jax.sharding.PartitionSpec(None, "device", None),
    )
    self.assertEqual(bm.device_array.devices(), set(devices))
    for shard in bm.device_array.addressable_shards:
      self.assertEqual(shard.data.shape, (1, rows, 128))
      self.assertIn("tpu", shard.device.platform.lower())

  @parameterized.named_parameters(*_TPU_SYNC_CASES)
  def test_tpu_sync_run_op_repeats(self, bm_cls, transfer_backend, scope):
    """Repeated transfers reuse the registered buffer without deleting it."""
    bm = self._make_benchmark(
        bm_cls,
        data_size="64MiB",
        transfer_backend=transfer_backend,
        scope=scope,
    )
    bm.setup()
    inputs = bm.generate_inputs()
    for _ in range(3):
      inputs = bm.reset_data(*inputs)
      jax.block_until_ready(bm.run_op(*inputs))
    self.assertIs(inputs[0], bm.device_array)
    self.assertFalse(bm.device_array.is_deleted())

  def _device_buffer(self, bm) -> jax.Array:
    """Returns the device buffer that `bm` transfers, after `bm.setup()`."""
    if bm.use_tpu_sync:
      return bm.device_array
    (inp,) = bm.generate_inputs()
    # jax D2H transfers from a device array; jax H2D transfers into one.
    buffer = inp if isinstance(inp, jax.Array) else bm.run_op(inp)
    self.addCleanup(buffer.delete)
    return buffer

  @parameterized.named_parameters(*_SMALL_SIZE_CASES)
  def test_small_data_size_is_exact_or_rejected(
      self, bm_cls, transfer_backend, scope, data_size, dtype, must_be_exact
  ):
    """A small size is never transferred with a padded device buffer."""
    bm = self._make_benchmark(
        bm_cls,
        data_size=data_size,
        dtype=dtype,
        transfer_backend=transfer_backend,
        scope=scope,
    )
    num_bytes = bm.config.data_size_bytes
    try:
      bm.setup()
      device_buffer = self._device_buffer(bm)
    except ValueError as e:
      print(f"{bm.get_run_identifier()} {dtype} rejected: {e}")
      if must_be_exact:
        self.fail(f"{data_size} {dtype} must be stored without padding: {e}")
      self.assertRegex(
          str(e),
          rf"^data_size={data_size} \({num_bytes} bytes\) cannot be"
          rf" transferred exactly with transfer_backend='{transfer_backend}'",
      )
      self.assertIsNone(bm.kv_manager)
      self.assertIsNone(bm.device_array)
      return
    print(f"{bm.get_run_identifier()} {dtype} is stored without padding.")
    self.assertLen(
        device_buffer.addressable_shards, len(self._expected_devices(scope))
    )
    for shard in device_buffer.addressable_shards:
      self.assertEqual(shard.data.nbytes, num_bytes)
      self.assertEqual(shard.data.on_device_size_in_bytes(), num_bytes)

  @parameterized.named_parameters(*_HOST_SCOPE_CASES)
  def test_run_kib_data_size(self, bm_cls, transfer_backend, scope):
    """run() transfers a KiB payload and reports its exact size."""
    bm = self._make_benchmark(
        bm_cls,
        data_size="4KiB",
        num_runs=5,
        warmup_tries=2,
        transfer_backend=transfer_backend,
        scope=scope,
    )
    result = bm.run()
    print(f"{bm.get_run_identifier()}: {result.metrics}")
    self.assertEqual(result.metadata.params["data_size"], "4KiB")
    self.assertEqual(result.metrics["data_size_bytes"], 4096)
    self.assertGreater(
        result.metrics[f"wall_clock_bandwidth_per_{scope}_gb_s"], 0.0
    )
    self.assertIsNone(bm.kv_manager)
    self.assertIsNone(bm.device_array)

  @parameterized.named_parameters(*_TRANSFER_CASES)
  def test_run_wall_clock(self, bm_cls, transfer_backend, scope):
    """run() reports sane active-scope bandwidth and releases resources."""
    bm = self._make_benchmark(
        bm_cls,
        data_size="256MiB",
        num_runs=5,
        warmup_tries=2,
        transfer_backend=transfer_backend,
        scope=scope,
    )
    result = bm.run()
    expected_devices = self._expected_devices(scope)
    self._assert_bandwidth_in_range(
        result.metrics,
        f"wall_clock_bandwidth_per_{scope}_gb_s",
        num_devices=len(expected_devices),
    )
    self._assert_derived_scopes(
        result.metrics, "wall_clock", scope, len(expected_devices)
    )
    self.assertLen(expected_devices, result.metrics["num_devices"])
    self.assertEqual(
        result.metadata.params["transfer_backend"], transfer_backend
    )
    self.assertEqual(result.metadata.params["scope"], scope)
    # run() must always release the pinned host staging pool.
    self.assertIsNone(bm.kv_manager)
    self.assertIsNone(bm.device_array)

  @parameterized.named_parameters(*_TPU_SYNC_CASES)
  def test_tpu_sync_run_xprof(self, bm_cls, transfer_backend, scope):
    """XProf parses the /host:CPU MARKER events for tpu_sync transfers."""
    devices = jax.devices()
    if devices[0].device_kind != "TPU7x":
      self.skipTest("This test requires TPU v7x hardware.")
    bm = self._make_benchmark(
        bm_cls,
        xprof_timing=True,
        data_size="1GiB",
        num_runs=10,
        warmup_tries=2,
        transfer_backend=transfer_backend,
        scope=scope,
    )
    self.assertTrue(bm.xprof_target_host_cpu)
    result = bm.run()
    print(f"{bm.get_run_identifier()}: {result.metrics}")
    expected_devices = self._expected_devices(scope)
    self._assert_bandwidth_in_range(
        result.metrics,
        f"xprof_bandwidth_per_{scope}_gb_s",
        num_devices=len(expected_devices),
    )
    self._assert_derived_scopes(
        result.metrics, "xprof", scope, len(expected_devices)
    )
    self.assertIsNone(bm.kv_manager)

  @parameterized.named_parameters(
      ("h2d", host_device.HostToDeviceBenchmark),
      ("d2h", host_device.DeviceToHostBenchmark),
  )
  def test_tpu_sync_sweep_points_release_pinned_memory(self, bm_cls):
    """Back-to-back sweep points must not accumulate pinned host memory."""
    for _ in range(3):
      bm = self._make_benchmark(
          bm_cls,
          data_size="1GiB",
          num_runs=2,
          warmup_tries=1,
          transfer_backend="tpu_sync",
          scope="host",
      )
      bm.run()
      self.assertIsNone(bm.kv_manager)
      self.assertIsNone(bm.device_array)

  @parameterized.named_parameters(
      ("h2d_device_nonzero", host_device.HostToDeviceBenchmark, "device"),
      ("d2h_chip_nonzero", host_device.DeviceToHostBenchmark, "chip"),
  )
  def test_nonzero_local_index_tpu_execution(self, bm_cls, scope):
    """Non-zero local_index targets the requested TPU device or chip."""
    local_devices = list(jax.local_devices())
    chips_by_coords: dict[tuple[int, ...], list[jax.Device]] = {}
    for dev in local_devices:
      chips_by_coords.setdefault(tuple(dev.coords), []).append(dev)
    num_units = (
        len(local_devices) if scope == "device" else len(chips_by_coords)
    )
    if num_units < 2:
      self.skipTest(f"Non-zero local_index for {scope} requires >= 2 units.")
    local_index = min(3 if scope == "chip" else 7, num_units - 1)
    bm = self._make_benchmark(
        bm_cls,
        data_size="64MiB",
        num_runs=3,
        warmup_tries=1,
        transfer_backend="tpu_sync",
        scope=scope,
        local_index=local_index,
    )
    bm.setup()
    expected_devices = self._expected_devices(scope, local_index=local_index)
    self.assertEqual(bm.get_devices_to_measure(), expected_devices)
    self.assertEqual(bm.device_array.devices(), set(expected_devices))
    self.assertNotIn(local_devices[0], bm.device_array.devices())
    result = bm.run()
    self.assertEqual(result.metadata.params["local_index"], local_index)
    self._assert_bandwidth_in_range(
        result.metrics,
        f"wall_clock_bandwidth_per_{scope}_gb_s",
        num_devices=len(expected_devices),
    )


if __name__ == "__main__":
  absltest.main()
