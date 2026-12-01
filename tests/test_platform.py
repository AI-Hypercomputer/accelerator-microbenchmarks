"""Unit tests for core/platform.py."""

import types
from unittest import mock

from absl.testing import absltest
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import system


class PlatformTest(absltest.TestCase):
  """Unit tests for platform.py."""

  def test_get_package_version_from_module_attribute(self):
    """Verify _get_package_version resolves version from module __version__."""
    mock_mod = mock.MagicMock()
    mock_mod.__version__ = "0.4.30"
    with mock.patch.object(
        platform.importlib, "import_module", return_value=mock_mod
    ):
      version = platform._get_package_version("jax")
      self.assertEqual(version, "0.4.30")

  def test_get_package_version_from_metadata(self):
    """Verify _get_package_version falls back to importlib.metadata."""
    mock_mod = mock.MagicMock(spec=[])
    with mock.patch.object(
        platform.importlib, "import_module", return_value=mock_mod
    ), mock.patch.object(
        platform.importlib.metadata, "version", return_value="0.4.30"
    ) as mock_meta:
      version = platform._get_package_version("jax")
      self.assertEqual(version, "0.4.30")
      mock_meta.assert_called_once_with("jax")

  def test_get_package_version_with_fallback_pkg_names(self):
    """Verify _get_package_version tries fallback package names."""
    with mock.patch.object(
        platform.importlib,
        "import_module",
        side_effect=ImportError("No module"),
    ):

      def mock_metadata_version(pkg):
        if pkg == "libtpu":
          raise platform.importlib.metadata.PackageNotFoundError()
        if pkg == "libtpu-nightly":
          return "0.1.dev20240101"
        raise platform.importlib.metadata.PackageNotFoundError()

      with mock.patch.object(
          platform.importlib.metadata,
          "version",
          side_effect=mock_metadata_version,
      ):
        version = platform._get_package_version("libtpu", "libtpu-nightly")
        self.assertEqual(version, "0.1.dev20240101")

  def test_get_package_version_unknown_fallback(self):
    """Verify _get_package_version returns 'unknown' when all resolution fails."""
    with mock.patch.object(
        platform.importlib,
        "import_module",
        side_effect=ImportError("No module"),
    ), mock.patch.object(
        platform.importlib.metadata,
        "version",
        side_effect=platform.importlib.metadata.PackageNotFoundError(),
    ):
      version = platform._get_package_version("nonexistent_pkg")
      self.assertEqual(version, "unknown")

  def test_get_package_version_broad_exception_handling(self):
    """Verify _get_package_version handles unexpected exceptions gracefully."""
    with mock.patch.object(
        platform.importlib, "import_module", side_effect=Exception("unexpected")
    ), mock.patch.object(
        platform.importlib.metadata,
        "version",
        side_effect=Exception("unexpected"),
    ):
      version = platform._get_package_version("faulty_pkg")
      self.assertEqual(version, "unknown")

  def test_get_platform_info_success(self):
    """Verify get_platform_info returns complete metadata PlatformInfo dataclass."""
    mock_device = mock.MagicMock()
    mock_device.platform = "tpu"
    mock_device.device_kind = "TPU v7x"
    mock_device.coords = (0, 0, 0)
    mock_device.slice_index = 0

    with mock.patch("jax.distributed.initialize") as mock_dist_init, mock.patch(
        "jax.default_backend", return_value="tpu"
    ), mock.patch("jax.devices", return_value=[mock_device]), mock.patch(
        "jax.local_devices", return_value=[mock_device]
    ), mock.patch(
        "jax.device_count", return_value=4
    ), mock.patch(
        "jax.local_device_count", return_value=4
    ), mock.patch(
        "jax.process_count", return_value=1
    ), mock.patch(
        "jax.process_index", return_value=0
    ), mock.patch.object(
        platform.py_platform, "python_version", return_value="3.11.0"
    ), mock.patch.object(
        platform, "_get_package_version"
    ) as mock_pkg_version:
      mock_pkg_version.side_effect = lambda mod, *fallbacks: {
          "jax": "0.4.30",
          "jaxlib": "0.4.30",
          "libtpu": "0.1.dev20240101",
      }.get(mod, "unknown")

      desc = platform.get_platform_info()

      mock_dist_init.assert_called_once()
      self.assertIsInstance(desc, platform.PlatformInfo)
      self.assertEqual(desc.tpu_type, system.TpuVersion.TPU7X)
      self.assertEqual(desc.topology, "1x1x1")
      self.assertEqual(desc.total_devices, 4)
      self.assertEqual(desc.local_devices, 4)
      self.assertEqual(desc.process_count, 1)
      self.assertEqual(desc.process_index, 0)
      self.assertEqual(desc.slice_count, 1)
      self.assertEqual(desc.slice_index, 0)
      self.assertEqual(desc.python_version, "3.11.0")
      self.assertEqual(desc.jax_version, "0.4.30")
      self.assertEqual(desc.jaxlib_version, "0.4.30")
      self.assertEqual(desc.libtpu_version, "0.1.dev20240101")

  def test_get_platform_info_multi_slice(self):
    """Verify slice count, local slice index and per-slice topology."""
    # Two 2x2x1 tpu7x slices; both slices reuse the same chip coordinates.
    devices = []
    for slice_index in range(2):
      for x in range(2):
        for y in range(2):
          for core in range(2):
            dev = mock.MagicMock()
            dev.device_kind = "TPU7x"
            dev.coords = (x, y, 0)
            dev.core_on_chip = core
            dev.slice_index = slice_index
            devices.append(dev)
    local_devices = [d for d in devices if d.slice_index == 1][:4]

    with mock.patch("jax.distributed.initialize"), mock.patch(
        "jax.default_backend", return_value="tpu"
    ), mock.patch("jax.devices", return_value=devices), mock.patch(
        "jax.local_devices", return_value=local_devices
    ), mock.patch(
        "jax.device_count", return_value=len(devices)
    ), mock.patch(
        "jax.local_device_count", return_value=len(local_devices)
    ), mock.patch(
        "jax.process_count", return_value=4
    ), mock.patch(
        "jax.process_index", return_value=2
    ):
      desc = platform.get_platform_info()

    self.assertEqual(desc.tpu_type, system.TpuVersion.TPU7X)
    self.assertEqual(desc.topology, "2x2x1")
    self.assertEqual(desc.total_devices, 16)
    self.assertEqual(desc.slice_count, 2)
    self.assertEqual(desc.slice_index, 1)

  def test_get_device_slice_index_defaults_to_zero_when_missing(self):
    """Verify devices without a slice_index attribute (e.g. CPU) default to 0."""
    dev_missing = mock.MagicMock(spec=[])
    self.assertEqual(platform.get_device_slice_index(dev_missing), 0)

    dev_tpu = mock.MagicMock()
    dev_tpu.slice_index = 3
    self.assertEqual(platform.get_device_slice_index(dev_tpu), 3)

  def test_get_slice_count_empty_raises(self):
    """Verify _get_slice_count raises ValueError on empty device sequence."""
    with self.assertRaisesRegex(ValueError, "no devices provided"):
      platform._get_slice_count([])

  def test_get_local_slice_index_empty_raises(self):
    """Verify _get_local_slice_index raises RuntimeError when local_devices is empty."""
    with self.assertRaisesRegex(RuntimeError, "No local TPU devices"):
      platform._get_local_slice_index([])

  def test_get_local_slice_index_spans_slices_raises(self):
    """Verify local devices from more than one slice raise RuntimeError."""
    dev_0 = mock.MagicMock()
    dev_0.slice_index = 0
    dev_1 = mock.MagicMock()
    dev_1.slice_index = 1
    with self.assertRaisesRegex(RuntimeError, "span multiple slices"):
      platform._get_local_slice_index([dev_0, dev_1])

  def test_get_platform_info_distributed_init_failure_ignored(self):
    """Verify get_platform_info proceeds if distributed.initialize fails."""
    mock_device = mock.MagicMock()
    mock_device.platform = "tpu"
    mock_device.device_kind = "TPU v6e"
    mock_device.coords = (0, 0, 0)
    mock_device.slice_index = 0

    with mock.patch(
        "jax.distributed.initialize",
        side_effect=Exception("Not in distributed cluster"),
    ), mock.patch("jax.default_backend", return_value="tpu"), mock.patch(
        "jax.devices", return_value=[mock_device]
    ), mock.patch(
        "jax.local_devices", return_value=[mock_device]
    ), mock.patch(
        "jax.device_count", return_value=1
    ), mock.patch(
        "jax.local_device_count", return_value=1
    ), mock.patch(
        "jax.process_count", return_value=1
    ), mock.patch(
        "jax.process_index", return_value=0
    ):
      desc = platform.get_platform_info()
      self.assertIsInstance(desc, platform.PlatformInfo)
      self.assertEqual(desc.tpu_type, system.TpuVersion.V6E)
      self.assertEqual(desc.total_devices, 1)

  def test_get_platform_info_cpu_raises(self):
    """Verify get_platform_info raises RuntimeError on non-TPU backend."""
    mock_device = mock.MagicMock()
    mock_device.platform = "cpu"
    mock_device.device_kind = "cpu"

    with mock.patch("jax.distributed.initialize"), mock.patch(
        "jax.default_backend", return_value="cpu"
    ), mock.patch("jax.devices", return_value=[mock_device]):
      with self.assertRaisesRegex(
          RuntimeError, "TPUMS requires TPU accelerator"
      ):
        platform.get_platform_info()

  def test_get_platform_info_error_not_masked(self):
    """Verify unexpected exceptions outside jax.devices() are not masked."""
    mock_device = mock.MagicMock()
    mock_device.platform = "tpu"
    mock_device.device_kind = "TPU v7x"
    mock_device.coords = (0, 0, 0)
    mock_device.slice_index = 0

    with mock.patch("jax.distributed.initialize"), mock.patch(
        "jax.default_backend", return_value="tpu"
    ), mock.patch("jax.devices", return_value=[mock_device]), mock.patch(
        "jax.local_devices", return_value=[mock_device]
    ), mock.patch(
        "jax.device_count", side_effect=ValueError("Simulated device failure")
    ):
      with self.assertRaises(ValueError) as cm:
        platform.get_platform_info()
      self.assertIn("Simulated device failure", str(cm.exception))

  def test_get_platform_info_device_exception_raises_runtime_error(self):
    """Verify get_platform_info wraps general exceptions in RuntimeError."""
    with mock.patch("jax.distributed.initialize"), mock.patch(
        "jax.default_backend", return_value="tpu"
    ), mock.patch(
        "jax.devices", side_effect=Exception("PJRT initialization error")
    ):
      with self.assertRaises(RuntimeError) as cm:
        platform.get_platform_info()
      self.assertIn(
          "TPU runtime environment is not properly initialized",
          str(cm.exception),
      )

  def test_get_platform_info_backend_exception_raises_runtime_error(
      self,
  ):
    """Verify get_platform_info wraps default_backend exceptions in RuntimeError."""
    with mock.patch("jax.distributed.initialize"), mock.patch(
        "jax.default_backend",
        side_effect=Exception("PJRT initialization error"),
    ):
      with self.assertRaises(RuntimeError) as cm:
        platform.get_platform_info()
      self.assertIn(
          "TPU runtime environment is not properly initialized",
          str(cm.exception),
      )

  def test_get_platform_info_no_devices_raises(self):
    """Verify get_platform_info raises RuntimeError when devices list is empty."""
    with mock.patch("jax.distributed.initialize"), mock.patch(
        "jax.default_backend", return_value="tpu"
    ), mock.patch("jax.devices", return_value=[]):
      with self.assertRaisesRegex(
          RuntimeError, "no TPU devices were discovered"
      ):
        platform.get_platform_info()

  def test_get_platform_info_missing_device_kind_raises(self):
    """Verify get_platform_info raises RuntimeError when device_kind is missing."""
    mock_dev = mock.MagicMock(spec=[])  # no device_kind attribute
    with mock.patch("jax.distributed.initialize"), mock.patch(
        "jax.default_backend", return_value="tpu"
    ), mock.patch("jax.devices", return_value=[mock_dev]):
      with self.assertRaisesRegex(
          RuntimeError, "missing a valid 'device_kind'"
      ):
        platform.get_platform_info()

  def test_get_topology_v6e(self):
    """Verify _get_topology strips trivial 3rd dimension for 2D mesh."""
    devices = []
    for x in range(2):
      for y in range(4):
        dev = mock.MagicMock()
        dev.coords = (x, y, 0)
        dev.slice_index = 0
        devices.append(dev)
    self.assertEqual(
        platform._get_topology(devices, topology_dimension=2), "2x4"
    )

  def test_get_topology_v6e_large_simulated(self):
    """Verify _get_topology handles simulated 16x16 2D mesh."""
    devices = []
    for x in range(16):
      for y in range(16):
        dev = mock.MagicMock()
        dev.coords = (x, y, 0)
        dev.slice_index = 0
        devices.append(dev)
    self.assertEqual(
        platform._get_topology(devices, topology_dimension=2), "16x16"
    )

  def test_get_topology_v7x(self):
    """Verify _get_topology preserves 3D format for 3D topology."""
    devices = []
    for x in range(2):
      for y in range(2):
        for _ in range(2):
          dev = mock.MagicMock()
          dev.coords = (x, y, 0)
          dev.slice_index = 0
          devices.append(dev)
    self.assertEqual(
        platform._get_topology(devices, topology_dimension=3), "2x2x1"
    )

  def test_get_topology_v7x_large_simulated(self):
    """Verify _get_topology handles simulated 4x4x4 3D mesh."""
    devices = []
    for x in range(4):
      for y in range(4):
        for z in range(4):
          dev = mock.MagicMock()
          dev.coords = (x, y, z)
          dev.slice_index = 0
          devices.append(dev)
    self.assertEqual(
        platform._get_topology(devices, topology_dimension=3), "4x4x4"
    )

  def test_get_topology_filters_to_single_slice(self):
    """Verify _get_topology bounds a single slice's devices."""
    slice_0_dev = mock.MagicMock()
    slice_0_dev.coords = (0, 0, 0)
    slice_0_dev.slice_index = 0
    slice_1_dev = mock.MagicMock()
    slice_1_dev.coords = (3, 3, 0)
    slice_1_dev.slice_index = 1
    self.assertEqual(
        platform._get_topology(
            [slice_0_dev, slice_1_dev], topology_dimension=3
        ),
        "1x1x1",
    )

  def test_get_topology_fallback_unknown(self):
    """Verify _get_topology returns unknown for invalid/missing coordinates."""
    # Empty devices list
    self.assertEqual(
        platform._get_topology([], topology_dimension=2), "unknown"
    )

    # Missing coords attribute
    dev_no_coords = mock.MagicMock(spec=[])
    self.assertEqual(
        platform._get_topology([dev_no_coords], topology_dimension=2),
        "unknown",
    )

    # None coords
    dev_none_coords = mock.MagicMock()
    dev_none_coords.coords = None
    dev_none_coords.slice_index = 0
    self.assertEqual(
        platform._get_topology([dev_none_coords], topology_dimension=2),
        "unknown",
    )

    # Mismatched dimension lengths
    dev_2d = mock.MagicMock()
    dev_2d.coords = (0, 0)
    dev_2d.slice_index = 0
    dev_3d = mock.MagicMock()
    dev_3d.coords = (0, 0, 0)
    dev_3d.slice_index = 0
    self.assertEqual(
        platform._get_topology([dev_2d, dev_3d], topology_dimension=3),
        "unknown",
    )


class DeviceIdentityTest(absltest.TestCase):

  def test_tpu_device(self):
    """TPU devices report their chip coords and core."""
    tpu_dev = types.SimpleNamespace(
        process_index=1, id=5, coords=(0, 1, 0), core_on_chip=1
    )
    ident = platform.DeviceIdentity.from_device(tpu_dev)
    self.assertEqual(
        ident,
        platform.DeviceIdentity(
            device_id=5, process_index=1, coords=(0, 1, 0), core_on_chip=1
        ),
    )
    self.assertEqual(
        ident.to_dict(),
        {
            "process_index": 1,
            "device_id": 5,
            "coords": [0, 1, 0],
            "core_on_chip": 1,
        },
    )
    self.assertEqual(
        str(ident), "Device 5 (Host 1, coords (0, 1, 0), core 1)"
    )

  def test_device_without_tpu_fields(self):
    """CPU/GPU devices have no coords or core_on_chip, which become None."""
    cpu_dev = types.SimpleNamespace(process_index=0, id=2)
    ident = platform.DeviceIdentity.from_device(cpu_dev)
    self.assertEqual(
        ident.to_dict(),
        {
            "process_index": 0,
            "device_id": 2,
            "coords": None,
            "core_on_chip": None,
        },
    )
    self.assertEqual(str(ident), "Device 2 (Host 0, coords None, core None)")


class BoundingBoxDimsTest(absltest.TestCase):

  def test_box_at_origin(self):
    self.assertEqual(
        platform.bounding_box_dims([(0, 0, 0), (1, 1, 0)]), (2, 2, 1)
    )

  def test_box_with_offset(self):
    self.assertEqual(
        platform.bounding_box_dims([(2, 0, 0), (3, 1, 0)]), (2, 2, 1)
    )

  def test_empty_coords_raises(self):
    with self.assertRaisesRegex(ValueError, "no chip coordinates"):
      platform.bounding_box_dims([])

  def test_mixed_axis_counts_raises(self):
    with self.assertRaisesRegex(ValueError, "different numbers of axes"):
      platform.bounding_box_dims([(0, 0, 0), (1, 1)])


if __name__ == "__main__":
  absltest.main()
