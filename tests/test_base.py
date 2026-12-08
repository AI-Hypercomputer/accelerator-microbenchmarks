"""Unit tests for the BaseBenchmark execution loop on CPU."""

import contextlib
import csv
import dataclasses
import enum
import io
import json
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import profiler
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.core import system
from accelerator_microbenchmarks.tests import test_report_utils
import jax
import jax.numpy as jnp
import numpy as np

# Set CPU backend for fast testing without TPU requirements
jax.config.update("jax_platform_name", "cpu")

_SUB_BYTE = frozenset({dtypes.DType.INT4, dtypes.DType.FLOAT4_E2M1FN})
_NON_FLOATING = frozenset({
    dtypes.DType.BOOL,
    dtypes.DType.INT4,
    dtypes.DType.INT8,
    dtypes.DType.INT16,
    dtypes.DType.INT32,
    dtypes.DType.INT64,
    dtypes.DType.UINT8,
    dtypes.DType.COMPLEX64,
})


def _dtype_names(exclude: frozenset[dtypes.DType] = frozenset()) -> str:
  """Returns the DType values not in `exclude`, as listed in dtype errors."""
  # The enum's content and order are pinned by test_dtypes.py. Expected subsets
  # exclude explicitly named members rather than reusing the code under test
  # (e.g. `dtypes_matching` or `dtypes.is_sub_byte_dtype`).
  return ", ".join(d for d in dtypes.DType if d not in exclude)


_ALL_DTYPE_NAMES = _dtype_names()
_NON_SUB_BYTE_DTYPE_NAMES = _dtype_names(_SUB_BYTE)
_FLOATING_DTYPE_NAMES = _dtype_names(_NON_FLOATING)


class _Color(constants.ParamEnum):
  """Sample ParamEnum used to exercise the shared base class."""

  RED = "red"
  GREEN = "green"


class DummyBenchmark(base.BaseBenchmark):
  """A dummy benchmark for testing the BaseBenchmark class."""

  def __init__(
      self,
      config=None,
      hardware_spec=None,
      mesh=None,
      xprof_config=None,
  ):
    if config is None:
      config = base.BaseBenchmarkParams()
    if hardware_spec is None:
      hardware_spec = system.get_hardware_spec(system.TpuVersion.TPU7X)
    super().__init__(
        config=config,
        hardware_spec=hardware_spec,
        mesh=mesh,
        xprof_config=xprof_config,
    )

  def run_op(self, x):
    return x * 2.0

  def generate_inputs(self, **_params):
    return (jnp.ones((10, 10)),)

  def get_total_bytes(self, **_params):
    return 400.0

  def calculate_throughput_metrics(
      self, latency_ms: float, prefix: constants.TimingDomain
  ):
    del latency_ms, prefix
    return {}


class BaseBenchmarkParamsTest(parameterized.TestCase):
  """Tests for BaseBenchmarkParams configuration and expansion contract."""

  def test_expand_test_cases_default_identity(self):
    """Verifies default 1-to-1 identity mapping: returns [self]."""
    params = base.BaseBenchmarkParams(warmup_tries=5, num_runs=20)
    cases = params.expand_test_cases()
    self.assertLen(cases, 1)
    self.assertIs(cases[0], params)
    self.assertEqual(cases[0].warmup_tries, 5)
    self.assertEqual(cases[0].num_runs, 20)

  def test_expand_test_cases_subclass_inheritance(self):
    """Verifies subclasses without override inherit the [self] identity contract."""

    @dataclasses.dataclass
    class CustomConfig(base.BaseBenchmarkParams):
      custom_flag: str = "test"

    cfg = CustomConfig(warmup_tries=3, custom_flag="hello")
    cases = cfg.expand_test_cases()
    self.assertLen(cases, 1)
    self.assertIs(cases[0], cfg)
    self.assertEqual(cases[0].custom_flag, "hello")

  def test_warmup_tries_negative_raises_error(self):
    """Verifies that warmup_tries < 0 raises ValueError."""
    with self.assertRaises(ValueError):
      base.BaseBenchmarkParams(warmup_tries=-5)

  def test_num_runs_negative_raises_error(self):
    """Verifies that num_runs < 0 raises ValueError."""
    with self.assertRaises(ValueError):
      base.BaseBenchmarkParams(num_runs=-2)

  def test_min_duration_s_negative_raises_error(self):
    """Verifies that min_duration_s < 0 raises ValueError."""
    with self.assertRaises(ValueError):
      base.BaseBenchmarkParams(min_duration_s=-2.0)

  def test_custom_min_max_and_enum_validation(self):
    """Verifies min, max, and enum validation on custom subclass."""

    class SampleEnum(constants.ParamEnum):
      ALPHA = "alpha"
      BETA = "beta"

    @dataclasses.dataclass
    class CustomParams(base.BaseBenchmarkParams):
      score: int = dataclasses.field(
          default=5,
          metadata={"min": 1, "max": 10},
      )
      mode: SampleEnum = dataclasses.field(default=SampleEnum.ALPHA)

    # Valid string enum conversion
    cfg = CustomParams(score=8, mode="beta")
    self.assertEqual(cfg.score, 8)
    self.assertEqual(cfg.mode, SampleEnum.BETA)

    # Below min
    with self.assertRaisesRegex(ValueError, "score must be >= 1"):
      CustomParams(score=0)

    # Above max
    with self.assertRaisesRegex(ValueError, "score must be <= 10"):
      CustomParams(score=11)

    # Invalid enum (including None)
    for invalid_mode in ("gamma", None):
      with self.assertRaisesRegex(ValueError, f"Invalid mode '{invalid_mode}'"):
        CustomParams(mode=invalid_mode)

    # Non-integer values (including None and bool) on int fields are rejected
    for invalid_score in (None, True, 4.0, "4"):
      with self.assertRaisesRegex(ValueError, "score must be an integer >= 1"):
        CustomParams(score=invalid_score)

    # Numpy integers are normalized to Python int and checked against bounds
    cfg_np = CustomParams(score=np.int64(7))
    self.assertIs(type(cfg_np.score), int)
    self.assertEqual(cfg_np.score, 7)

    # Test _validate_bounds() independently
    cfg_direct = CustomParams(score=5)
    cfg_direct.score = 0
    with self.assertRaisesRegex(ValueError, "score must be >= 1"):
      cfg_direct._validate_bounds()  # pylint: disable=protected-access

    # Test _parse_param_values() independently
    cfg_direct.score = 5
    cfg_direct.mode = "gamma"
    with self.assertRaisesRegex(ValueError, "Invalid mode 'gamma'"):
      cfg_direct._parse_param_values()  # pylint: disable=protected-access

  def test_only_param_type_fields_are_parsed(self):
    """Verifies parsing is opt-in: only ParamType fields are parsed."""

    class Label(str):
      """A str subclass that is not a ParamType."""

    class Upper(constants.ParamType, str):
      """A ParamType that upper-cases and rejects empty values."""

      @classmethod
      def parse(cls, raw, *, param_name):
        if not raw:
          raise ValueError(f"{param_name}: must not be empty")
        return cls(str(raw).upper())

    @dataclasses.dataclass
    class CustomParams(base.BaseBenchmarkParams):
      label: Label = Label("x")
      upper: Upper = Upper("X")

    cfg = CustomParams(label="raw", upper="abc")
    self.assertIs(type(cfg.label), str)
    self.assertEqual(cfg.label, "raw")
    self.assertIsInstance(cfg.upper, Upper)
    self.assertEqual(cfg.upper, "ABC")
    with self.assertRaisesRegex(ValueError, "^upper: must not be empty$"):
      CustomParams(upper="")

  def test_is_param_type(self):
    """Verifies is_param_type() recognizes ParamType subclasses only."""
    self.assertTrue(base.is_param_type(constants.Scope))
    self.assertFalse(base.is_param_type(str))
    self.assertFalse(base.is_param_type(int))
    self.assertFalse(base.is_param_type("units.ByteSize"))

  def test_dtype_constraints_apply_per_field(self):
    """Verifies each dtype field is checked against its own constraint."""

    @dataclasses.dataclass
    class CustomParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {
          "dtype": (jnp.bfloat16,),
          "in_dtype": (jnp.floating,),
      }
      in_dtype: dtypes.DType | str = base.dtype_field(default="bfloat16")
      out_dtype: dtypes.DType | str = base.dtype_field(default="bfloat16")

    CustomParams(in_dtype="float32", out_dtype="int8")
    with self.assertRaisesRegex(
        ValueError,
        r"^dtype: Unsupported dtype 'float32'\. Supported dtypes for dtype:"
        r" bfloat16$",
    ):
      CustomParams(dtype="float32")
    with self.assertRaisesRegex(
        ValueError,
        rf"^in_dtype: Unsupported dtype 'int8'\. Supported dtypes for"
        rf" in_dtype: {_FLOATING_DTYPE_NAMES}$",
    ):
      CustomParams(in_dtype="int8")
    # Unconstrained dtype fields still get the parse_dtype checks.
    with (
        jax.enable_x64(False),
        self.assertRaisesRegex(
            ValueError, "^out_dtype: .*jax_enable_x64 is off"
        ),
    ):
      CustomParams(out_dtype="int64")
    with self.assertRaisesRegex(
        ValueError,
        rf"^out_dtype: Invalid dtype 'ones'\. Supported dtypes for out_dtype:"
        rf" {_ALL_DTYPE_NAMES}$",
    ):
      CustomParams(out_dtype="ones")
    with self.assertRaisesRegex(
        ValueError,
        rf"^out_dtype: Invalid dtype None\. Supported dtypes for out_dtype:"
        rf" {_ALL_DTYPE_NAMES}$",
    ):
      CustomParams(out_dtype=None)

  @parameterized.parameters(
      # A valid JAX dtype that is not a DType member.
      "uint16",
      # Names have no aliases and are case-sensitive.
      "bf16",
      "BFLOAT16",
  )
  def test_dtype_field_rejects_non_member_names(self, dtype_str):
    """Verifies names that are not DType values list the field's dtypes."""
    with self.assertRaisesRegex(
        ValueError,
        rf"^dtype: Invalid dtype '{dtype_str}'\. Supported dtypes"
        rf" for dtype: {_ALL_DTYPE_NAMES}$",
    ):
      base.SingleDtypeBenchmarkParams(dtype=dtype_str)

  @parameterized.named_parameters(
      ("np_dtype", np.dtype("float32"), r"dtype\('float32'\)"),
      ("jnp_scalar_type", jnp.float32, r"<class 'jax\.numpy\.float32'>"),
  )
  def test_dtype_field_rejects_non_string_values(self, value, value_regex):
    """Verifies non-string values raise ValueError."""
    with self.assertRaisesRegex(
        ValueError,
        rf"^dtype: Invalid dtype {value_regex}\. Supported dtypes for dtype:"
        rf" {_ALL_DTYPE_NAMES}$",
    ):
      base.SingleDtypeBenchmarkParams(dtype=value)

  def test_dtype_field_coerced_to_dtype_member(self):
    """Verifies dtype fields hold DType members that behave like strings."""

    @dataclasses.dataclass
    class CustomParams(base.SingleDtypeBenchmarkParams):
      out_dtype: dtypes.DType | str = base.dtype_field(default="int8")

    for params in (
        CustomParams(dtype="float32"),
        CustomParams(dtype=dtypes.DType.FLOAT32),
    ):
      with self.subTest(dtype=repr(params.dtype)):
        self.assertIs(params.dtype, dtypes.DType.FLOAT32)
        # String defaults are coerced too.
        self.assertIs(params.out_dtype, dtypes.DType.INT8)
        self.assertIsInstance(params.dtype, str)
        self.assertEqual(params.dtype, "float32")
        self.assertEqual(f"{params.dtype}", "float32")
        self.assertEqual(
            json.loads(json.dumps(dataclasses.asdict(params)))["dtype"],
            "float32",
        )

  def test_dtype_field_64_bit_accepted_with_x64(self):
    """Verifies 64-bit members are accepted once jax_enable_x64 is on."""
    with jax.enable_x64(True):
      params = base.SingleDtypeBenchmarkParams(dtype="int64")
    self.assertIs(params.dtype, dtypes.DType.INT64)

  def test_allowed_dtypes(self):
    """Verifies allowed_dtypes expands DTYPE_CONSTRAINTS to DType members."""

    @dataclasses.dataclass
    class CustomParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {"dtype": (jnp.float32, jnp.integer)}
      out_dtype: dtypes.DType | str = base.dtype_field(default="bfloat16")

    self.assertEqual(
        CustomParams.allowed_dtypes("dtype"),
        (
            dtypes.DType.INT4,
            dtypes.DType.INT8,
            dtypes.DType.INT16,
            dtypes.DType.INT32,
            dtypes.DType.INT64,
            dtypes.DType.UINT8,
            dtypes.DType.FLOAT32,
        ),
    )
    self.assertEqual(
        CustomParams.allowed_dtypes("out_dtype"), tuple(dtypes.DType)
    )

  @parameterized.parameters("num_runs", "not_a_field")
  def test_allowed_dtypes_rejects_non_dtype_field(self, field_name):
    """Verifies allowed_dtypes only accepts dtype field names."""
    with self.assertRaisesRegex(
        ValueError,
        rf"^SingleDtypeBenchmarkParams\.{field_name} is not a dtype field\.$",
    ):
      base.SingleDtypeBenchmarkParams.allowed_dtypes(field_name)

  def test_subclass_dtype_constraints_replace_parent(self):
    """Verifies a subclass's DTYPE_CONSTRAINTS replaces its parent's."""

    @dataclasses.dataclass
    class ParentParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {"dtype": (jnp.bfloat16,)}

    @dataclasses.dataclass
    class ChildParams(ParentParams):
      DTYPE_CONSTRAINTS = {"dtype": (jnp.float32,)}

    self.assertEqual(
        ChildParams.allowed_dtypes("dtype"), (dtypes.DType.FLOAT32,)
    )
    with self.assertRaisesRegex(
        ValueError,
        r"^dtype: Unsupported dtype 'bfloat16'\. Supported dtypes for dtype:"
        r" float32$",
    ):
      ChildParams()

  @parameterized.named_parameters(
      ("no_member", (jnp.uint16,), True, "matches no allowed DType member"),
      ("empty", (), True, "matches no allowed DType member"),
      (
          "sub_byte_only",
          (jnp.int4, jnp.float4_e2m1fn),
          False,
          "matches no allowed DType member",
      ),
  )
  def test_dtype_constraints_invalid_entry_raises(
      self, constraint, allow_sub_byte, error_regex
  ):
    """Verifies misconfigured DTYPE_CONSTRAINTS entries raise TypeError."""

    @dataclasses.dataclass
    class CustomParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {"dtype": constraint}
      ALLOW_SUB_BYTE_DTYPES = allow_sub_byte

    # `allowed_dtypes()` raises too, so `cli.py` fails at parser construction
    # instead of registering a flag with no valid choices.
    with self.assertRaisesRegex(TypeError, error_regex):
      CustomParams.allowed_dtypes("dtype")
    with self.assertRaisesRegex(TypeError, error_regex):
      CustomParams()

  def test_dtype_constraints_non_dtype_key_raises(self):
    """Verifies a DTYPE_CONSTRAINTS key that is not a dtype field raises."""

    @dataclasses.dataclass
    class TypoParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {"dtpye": (jnp.floating,)}

    @dataclasses.dataclass
    class NonDtypeFieldParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {"num_runs": (jnp.floating,)}

    for params_cls, key in (
        (TypoParams, "dtpye"),
        (NonDtypeFieldParams, "num_runs"),
    ):
      with self.subTest(key=key):
        with self.assertRaisesRegex(
            TypeError,
            rf"^{params_cls.__name__}.DTYPE_CONSTRAINTS names non-dtype"
            rf" fields: \['{key}'\]",
        ):
          params_cls()

  def test_allow_sub_byte_dtypes(self):
    """Verifies ALLOW_SUB_BYTE_DTYPES gates sub-byte dtypes, per class."""

    @dataclasses.dataclass
    class NoSubByteParams(base.SingleDtypeBenchmarkParams):
      ALLOW_SUB_BYTE_DTYPES = False
      out_dtype: dtypes.DType | str = base.dtype_field(default="bfloat16")

    @dataclasses.dataclass
    class ChildParams(NoSubByteParams):
      pass

    # Allowed by default.
    params = base.SingleDtypeBenchmarkParams(dtype="int4")
    self.assertEqual(params.dtype, "int4")
    # Byte-sized dtypes are unaffected by the flag.
    for dtype in ("int8", "bool", "float8_e4m3fn"):
      NoSubByteParams(dtype=dtype, out_dtype=dtype)
    # Every dtype field is checked, and subclasses inherit the flag.
    for params_cls, field, dtype in (
        (NoSubByteParams, "dtype", "int4"),
        (NoSubByteParams, "out_dtype", "float4_e2m1fn"),
        (ChildParams, "dtype", "int4"),
    ):
      with self.subTest(cls=params_cls.__name__, field=field):
        with self.assertRaisesRegex(
            ValueError,
            rf"^{field}: Unsupported sub-byte dtype '{dtype}'\..*"
            rf"{params_cls.__name__} counts itemsize .*\. Supported dtypes"
            rf" for {field}: {_NON_SUB_BYTE_DTYPE_NAMES}$",
        ):
          params_cls(**{field: dtype})

  def test_allowed_dtypes_excludes_sub_byte_unless_allowed(self):
    """Verifies allowed_dtypes honors ALLOW_SUB_BYTE_DTYPES."""

    @dataclasses.dataclass
    class NoSubByteParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {"dtype": (jnp.integer, jnp.floating)}
      ALLOW_SUB_BYTE_DTYPES = False
      out_dtype: dtypes.DType | str = base.dtype_field(default="bfloat16")

    # Must not go through `parse_dtype`, which rejects 64-bit names without
    # x64 (allowed_dtypes() runs when the CLI parser is built).
    with jax.enable_x64(False):
      self.assertEqual(
          ", ".join(NoSubByteParams.allowed_dtypes("dtype")),
          _dtype_names(_SUB_BYTE | {dtypes.DType.BOOL, dtypes.DType.COMPLEX64}),
      )
      self.assertEqual(
          ", ".join(NoSubByteParams.allowed_dtypes("out_dtype")),
          _NON_SUB_BYTE_DTYPE_NAMES,
      )
    self.assertIn(
        dtypes.DType.INT4,
        base.SingleDtypeBenchmarkParams.allowed_dtypes("dtype"),
    )

  def test_sub_byte_error_blames_constraint_before_sub_byte_flag(self):
    """Verifies DTYPE_CONSTRAINTS errors take precedence over sub-byte ones."""

    @dataclasses.dataclass
    class CustomParams(base.SingleDtypeBenchmarkParams):
      DTYPE_CONSTRAINTS = {"dtype": (jnp.floating,)}
      ALLOW_SUB_BYTE_DTYPES = False

    supported = "Supported dtypes for dtype: " + _dtype_names(
        _NON_FLOATING | _SUB_BYTE
    )
    with self.assertRaisesRegex(
        ValueError, rf"^dtype: Unsupported dtype 'int4'\. {supported}$"
    ):
      CustomParams(dtype="int4")
    with self.assertRaisesRegex(
        ValueError,
        rf"^dtype: Unsupported sub-byte dtype 'float4_e2m1fn'\. .*"
        rf" {supported}$",
    ):
      CustomParams(dtype="float4_e2m1fn")

  def test_only_dtype_field_fields_are_validated(self):
    """Verifies dtype fields are marked by dtype_field(), not by name."""

    @dataclasses.dataclass
    class CustomParams(base.BaseBenchmarkParams):
      foo_dtype: str = "not_a_dtype"
      precision: dtypes.DType | str = base.dtype_field(default="bfloat16")

    params = CustomParams()
    self.assertEqual(params.foo_dtype, "not_a_dtype")
    fields = {f.name: f for f in dataclasses.fields(CustomParams)}
    self.assertTrue(base.is_dtype_field(fields["precision"]))
    self.assertFalse(base.is_dtype_field(fields["foo_dtype"]))
    with self.assertRaisesRegex(
        ValueError, "^precision: Invalid dtype 'not_a_dtype'"
    ):
      CustomParams(precision="not_a_dtype")

  def test_dtype_field_keeps_metadata(self):
    """Verifies dtype_field() keeps the given metadata, e.g. CLI help."""

    @dataclasses.dataclass
    class CustomParams(base.BaseBenchmarkParams):
      in_dtype: dtypes.DType | str = base.dtype_field(
          default="float32", metadata={"help": "Input dtype."}
      )

    (field,) = [
        f for f in dataclasses.fields(CustomParams) if f.name == "in_dtype"
    ]
    self.assertEqual(field.default, "float32")
    self.assertEqual(field.metadata["help"], "Input dtype.")


class ParamEnumTest(absltest.TestCase):
  """Tests for the shared ParamEnum base class."""

  def test_supported_options_str(self):
    """Verifies values are joined in declaration order."""
    self.assertEqual(_Color.supported_options_str(), "red, green")

  def test_member_is_str(self):
    """Verifies members interpolate as their value, without a `__str__`."""
    self.assertEqual(f"{_Color.RED}", "red")
    self.assertEqual(_Color.RED, "red")

  def test_coerces_from_raw_string(self):
    """Verifies a ParamEnum field is coerced by BaseBenchmarkParams."""

    @dataclasses.dataclass
    class ColorParams(base.BaseBenchmarkParams):
      color: _Color = dataclasses.field(default=_Color.RED)

    cfg = ColorParams(color="green")
    self.assertIs(cfg.color, _Color.GREEN)


class BaseBenchmarkTest(absltest.TestCase):
  """Tests for the BaseBenchmark class."""

  def setUp(self):
    super().setUp()
    self._platform_patcher = mock.patch(
        "accelerator_microbenchmarks.core.platform.get_platform_info",
        return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
    )
    self._platform_patcher.start()
    self.mock_load_trace, self.mock_print = (
        test_report_utils.patch_xprof_trace_loading(self)
    )

  def tearDown(self):
    self._platform_patcher.stop()
    super().tearDown()

  def test_base_benchmark_default_roofline_mode(self):
    """Verifies BaseBenchmark defaults to RooflineMode.NONE."""
    self.assertEqual(
        base.BaseBenchmark.roofline_mode, constants.RooflineMode.NONE
    )
    bm = DummyBenchmark()
    self.assertEqual(bm.roofline_mode, constants.RooflineMode.NONE)

  def test_calculate_metrics_iqr(self):
    bm = DummyBenchmark()
    # Deliberately introduce outliers
    times_ms = [10.0, 11.0, 10.5, 9.5, 100.0, 0.1, 10.2]
    metrics = bm.calculate_metrics(times_ms)

    # 100.0 and 0.1 should be filtered out by IQR
    # Left with [10.0, 11.0, 10.5, 9.5, 10.2] -> mean should be ~10.24
    self.assertGreater(metrics["wall_clock_avg_ms"], 9.0)
    self.assertLess(metrics["wall_clock_avg_ms"], 12.0)

  def test_init_without_mesh(self):
    bm = DummyBenchmark()
    self.assertIsNone(bm.mesh)
    self.assertEqual(bm.config.warmup_tries, 10)
    self.assertEqual(bm.config.num_runs, 10)
    self.assertIsNone(bm._jit_fn)  # pylint: disable=protected-access

  def test_init_with_mesh(self):
    mock_mesh = jax.sharding.Mesh(
        np.array(jax.devices()), axis_names=("device",)
    )
    bm = DummyBenchmark(mesh=mock_mesh)
    self.assertEqual(bm.mesh, mock_mesh)

  def test_create_default_mesh(self):
    bm = DummyBenchmark()
    mesh = bm._create_default_mesh()  # pylint: disable=protected-access
    self.assertIsInstance(mesh, jax.sharding.Mesh)
    self.assertEqual(mesh.axis_names, ("device",))

  def test_calculate_metrics_empty(self):
    bm = DummyBenchmark()
    metrics = bm.calculate_metrics([])
    self.assertEqual(metrics["wall_clock_avg_ms"], 0.0)

  def test_run_orchestration(self):
    """Tests the full run orchestration of the BaseBenchmark."""

    params = {
        "warmup_tries": 2,
        "num_runs": 5,
        "dtype": "float32",
    }

    config = base.SingleDtypeBenchmarkParams(**params)
    hw_spec = system.get_hardware_spec(system.TpuVersion.TPU7X)
    bm = DummyBenchmark(config=config, hardware_spec=hw_spec)
    result = bm.run()

    self.assertEqual(result.metadata.benchmark_name, "DummyBenchmark")
    self.assertEqual(result.metrics["actual_runs"], 5)
    self.assertIsNotNone(result.metadata.platform_info)
    self.assertEqual(result.metadata.hardware_spec, hw_spec)
    self.assertIsNone(result.metadata.xprof_config)
    self.assertLen(result.timings.wall_clock.durations_ms, 5)
    self.assertIsNone(result.timings.xprof)
    # XProf run counts are omitted entirely when xprof_timing is disabled.
    self.assertNotIn("xprof_captured_runs", result.metrics)
    self.assertNotIn("xprof_expected_runs", result.metrics)

    # Validate Roofline values are NOT computed by default for NONE mode
    self.assertNotIn(
        "roofline_tflops_limit_per_device",
        result.metrics,
    )
    self.assertNotIn(
        "wall_clock_compute_roofline_efficiency_pct",
        result.metrics,
    )
    self.assertNotIn("peak_hbm_bw_per_device_gb_s", result.metrics)
    self.assertNotIn(
        "wall_clock_memory_roofline_efficiency_pct",
        result.metrics,
    )

  def test_run_calls_teardown_on_success(self):
    """Verifies run() calls teardown() exactly once after a successful run."""
    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    )
    with mock.patch.object(bm, "teardown") as mock_teardown:
      result = bm.run()
    self.assertIsInstance(result, base.BenchmarkResult)
    mock_teardown.assert_called_once_with()

  def test_run_calls_teardown_when_run_raises(self):
    """Verifies run() calls teardown() and re-raises when _run() fails."""
    bm = DummyBenchmark()
    with (
        mock.patch.object(
            bm, "_run", side_effect=RuntimeError("run failed")
        ) as mock_run,
        mock.patch.object(bm, "teardown") as mock_teardown,
    ):
      with self.assertRaisesRegex(RuntimeError, "run failed"):
        bm.run()
    mock_run.assert_called_once_with()
    mock_teardown.assert_called_once_with()

  def test_default_get_arithmetic_intensity_raises_not_implemented_error(self):
    """Tests that BaseBenchmark.get_arithmetic_intensity raises NotImplementedError by default."""
    bm = DummyBenchmark()
    with self.assertRaisesRegex(
        NotImplementedError,
        "DummyBenchmark must implement get_arithmetic_intensity",
    ):
      bm.get_arithmetic_intensity()

  def test_run_orchestration_with_compute_mode(self):
    """Tests run orchestration when roofline_mode is COMPUTE."""

    class ComputeDummyBenchmark(DummyBenchmark):
      roofline_mode = constants.RooflineMode.COMPUTE

      def get_arithmetic_intensity(self) -> float:
        return 1.0

      def calculate_metrics(self, times_ms: list[float]) -> dict[str, Any]:
        metrics = super().calculate_metrics(times_ms)
        metrics["wall_clock_tflops_per_device"] = 50.0
        return metrics

    params = {
        "warmup_tries": 2,
        "num_runs": 5,
        "dtype": "float32",
    }
    config = base.SingleDtypeBenchmarkParams(**params)
    hw_spec = system.get_hardware_spec(system.TpuVersion.TPU7X)
    bm = ComputeDummyBenchmark(config=config, hardware_spec=hw_spec)
    result = bm.run()

    self.assertIn(
        "roofline_tflops_limit_per_device",
        result.metrics,
    )
    self.assertIn(
        "wall_clock_compute_roofline_efficiency_pct",
        result.metrics,
    )
    self.assertIn("peak_hbm_bw_per_device_gb_s", result.metrics)
    self.assertNotIn(
        "wall_clock_memory_roofline_efficiency_pct",
        result.metrics,
    )

  @mock.patch("jax.profiler.trace")
  def test_xprof_naming_with_identifier(self, mock_trace):
    """Tests XProf directory naming when get_run_identifier is non-empty."""

    class BenchmarkWithId(DummyBenchmark):

      def get_run_identifier(self) -> str:
        return "test_id_42"

    mock_trace.return_value = contextlib.nullcontext()

    params = {
        "warmup_tries": 1,
        "num_runs": 1,
    }

    config = base.BaseBenchmarkParams(**params)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    bm = BenchmarkWithId(config=config, xprof_config=xprof_config)
    bm.run()

    mock_trace.assert_called_once()
    called_path = mock_trace.call_args[0][0]
    self.assertIn("BenchmarkWithId_test_id_42_", called_path)
    self.assertTrue(called_path.startswith("/tmp/test_xprof/"))

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_run_with_xprof_timing(
      self, mock_trace, mock_upload, mock_parse_durations
  ):
    """Tests that benchmark uses XProf durations for derived metrics only."""
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = "http://mock_xprof_url"
    # Mock XProf durations to be exactly 5.0 ms
    mock_parse_durations.return_value = [5.0, 5.0, 5.0, 5.0, 5.0]

    params = {
        "warmup_tries": 1,
        "num_runs": 5,
    }

    config = base.BaseBenchmarkParams(**params)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    bm = DummyBenchmark(config=config, xprof_config=xprof_config)
    result = bm.run()

    # Assert that the base metrics retain the host timings (not 5.0 ms)
    self.assertNotEqual(result.metrics.get("wall_clock_avg_ms"), 5.0)
    self.assertNotEqual(result.metrics.get("wall_clock_p50_ms"), 5.0)

    # Assert XProf metrics correctly reflect the mocked XProf durations
    self.assertEqual(result.metrics["xprof_avg_ms"], 5.0)
    self.assertEqual(
        result.metrics["xprof_url"],
        "http://mock_xprof_url",
    )
    self.assertEqual(result.metadata.xprof_config, xprof_config)
    self.assertEqual(result.timings.xprof.durations_ms, [5.0] * 5)
    self.assertEqual(result.timings.xprof.measured_device, "process_0/TPU:0")
    self.assertEqual(
        result.timings.xprof.metrics_per_local_device,
        {
            "process_0/TPU:0": {
                "p50_ms": 5.0,
                "avg_ms": 5.0,
                "p90_ms": 5.0,
                "std_ms": 0.0,
            }
        },
    )

    mock_upload.assert_called_once()
    self.mock_load_trace.assert_called_once()
    mock_parse_durations.assert_called_once()

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_apply_xprof_timing_and_sync_host_cpu_override(
      self, mock_trace, mock_upload, mock_parse_durations
  ):
    """Tests that xprof_target_host_cpu=True passes local_device_id=None."""

    class HostCpuBenchmark(DummyBenchmark):

      @property
      def xprof_target_host_cpu(self) -> bool:
        return True

    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = "http://mock_xprof_url"
    mock_parse_durations.return_value = [2.0]

    params = {
        "warmup_tries": 1,
        "num_runs": 1,
    }
    config = base.BaseBenchmarkParams(**params)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    bm = HostCpuBenchmark(config=config, xprof_config=xprof_config)
    result = bm.run()

    mock_parse_durations.assert_called_once()
    self.assertIsNone(
        mock_parse_durations.call_args.kwargs.get("local_device_id")
    )
    self.assertEqual(result.timings.xprof.durations_ms, [2.0])
    self.assertIsNone(result.timings.xprof.measured_device)
    self.assertIsNone(result.timings.xprof.metrics_per_local_device)

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_apply_xprof_timing_and_sync_empty_durations_fallback(
      self, mock_trace, mock_upload, mock_parse_durations
  ):
    """Tests that empty XProf durations set xprof metrics to None while keeping host timings."""
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.return_value = []  # Empty durations

    params = {
        "warmup_tries": 1,
        "num_runs": 1,
    }
    config = base.BaseBenchmarkParams(**params)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    bm = DummyBenchmark(config=config, xprof_config=xprof_config)
    result = bm.run()

    mock_parse_durations.assert_called_once()
    self.assertIsNone(result.metrics["xprof_avg_ms"])
    self.assertIsNone(result.metrics["xprof_p50_ms"])
    # No XProf data: neither a measured device nor zero-filled device stats.
    self.assertEqual(result.timings.xprof.durations_ms, [])
    self.assertIsNone(result.timings.xprof.measured_device)
    self.assertIsNone(result.timings.xprof.metrics_per_local_device)
    self.assertGreater(result.metrics["wall_clock_avg_ms"], 0.0)
    self.assertEqual(result.metrics["xprof_captured_runs"], 0)
    self.assertEqual(result.metrics["xprof_expected_runs"], 1)

  @mock.patch("jax.experimental.multihost_utils.broadcast_one_to_all")
  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  @mock.patch("jax.process_index")
  def test_apply_xprof_timing_and_sync_with_multihost_sync(
      self,
      mock_process_index,
      mock_trace,
      mock_upload,
      mock_parse_durations,
      mock_broadcast,
  ):
    """Tests requires_multihost_sync=True (e.g., asymmetric D2D): non-owner hosts use broadcast metrics."""

    class MultihostBenchmark(DummyBenchmark):

      @property
      def requires_multihost_sync(self) -> bool:
        return True

      def get_device_to_measure(self):
        mock_device = mock.Mock()
        mock_device.id = 0
        mock_device.process_index = 0  # Host 0 is the owner
        mock_device.local_hardware_id = 0
        return mock_device

    mock_process_index.return_value = 1  # Current host is Host 1 (non-owner)
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = "http://mock_xprof_url"
    mock_broadcast.side_effect = [
        np.array([3, 0], dtype=np.int32),
        np.array([4.0, 4.1, 4.5], dtype=np.float32),
    ]

    params = {
        "warmup_tries": 1,
        "num_runs": 3,
    }
    config = base.BaseBenchmarkParams(**params)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    bm = MultihostBenchmark(config=config, xprof_config=xprof_config)
    result = bm.run()

    # When requires_multihost_sync=True (e.g. Device-to-Device asymmetric
    # benchmarks), only the owner host parses the trace; non-owner hosts
    # skip local trace parsing and use broadcast durations.
    mock_parse_durations.assert_not_called()
    self.assertEqual(mock_broadcast.call_count, 2)
    self.assertAlmostEqual(result.metrics["xprof_avg_ms"], 4.2, places=4)
    self.assertAlmostEqual(result.metrics["xprof_p50_ms"], 4.1, places=4)
    # Captured run count is derived from the broadcast owner durations
    # (the non-owner's local parse is skipped).
    self.assertEqual(result.metrics["xprof_captured_runs"], 3)
    self.assertEqual(result.timings.xprof.measured_device, "process_0/TPU:0")
    self.assertIsNone(result.timings.xprof.metrics_per_local_device)

    with self.subTest(
        "value_error_propagates_in_measured_device_or_first_mode"
    ):
      bm_first = DummyBenchmark(config=config, xprof_config=xprof_config)
      with mock.patch.object(
          bm_first.executor,
          "get_xprof_durations",
          side_effect=ValueError("unequal steps"),
      ):
        with self.assertRaisesRegex(ValueError, "unequal steps"):
          bm_first.run()

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  @mock.patch("jax.process_index")
  def test_apply_xprof_timing_and_sync_without_multihost_sync(
      self,
      mock_process_index,
      mock_trace,
      mock_upload,
      mock_parse_durations,
  ):
    """Tests requires_multihost_sync=False (e.g., Collectives): each host parses its trace locally."""

    class MultihostBenchmark(DummyBenchmark):

      @property
      def requires_multihost_sync(self) -> bool:
        # Each host parses its local trace without cross-host sync
        return False

    mock_process_index.return_value = 1  # Current host is Host 1
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = "http://mock_xprof_url"
    mock_parse_durations.return_value = [3.5, 3.5, 3.5]

    params = {
        "warmup_tries": 1,
        "num_runs": 3,
    }
    config = base.BaseBenchmarkParams(**params)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    bm = MultihostBenchmark(config=config, xprof_config=xprof_config)
    result = bm.run()

    # When requires_multihost_sync=False (e.g., Collective symmetric
    # benchmarks), even though hosts exchange data during execution, each host
    # parses its own local XProf trace for its local device without invoking
    # cross-host metric broadcast.
    mock_parse_durations.assert_called_once()
    self.assertEqual(result.metrics["xprof_avg_ms"], 3.5)
    self.assertEqual(result.metrics["xprof_captured_runs"], 3)
    self.assertEqual(result.metrics["xprof_expected_runs"], 3)

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_xprof_truncation_recorded_and_warned(
      self, mock_trace, mock_upload, mock_parse_durations
  ):
    """Tests captured < expected runs are recorded and a warning is printed."""
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.return_value = [2.0, 2.0, 2.0]

    config = base.BaseBenchmarkParams(warmup_tries=1, num_runs=10)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    bm = DummyBenchmark(config=config, xprof_config=xprof_config)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      result = bm.run()

    self.assertEqual(result.metrics["actual_runs"], 10)
    self.assertEqual(result.metrics["xprof_captured_runs"], 3)
    self.assertEqual(result.metrics["xprof_expected_runs"], 10)
    self.assertIn("Warning: XProf captured 3/10 traced runs", buf.getvalue())

  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_xprof_zero_captured_runs_not_reported_as_truncation(
      self, mock_trace, mock_upload
  ):
    """Tests parse failures / no events warn as 'no durations', not truncation."""
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )

    for case_name, parse_kwargs in (
        ("parse_exception", {"side_effect": RuntimeError("bad trace")}),
        ("no_matching_events", {"return_value": []}),
    ):
      with self.subTest(case_name):
        bm = DummyBenchmark(
            config=base.BaseBenchmarkParams(warmup_tries=1, num_runs=4),
            xprof_config=xprof_config,
        )
        buf = io.StringIO()
        with (
            mock.patch.object(
                profiler.XprofTrace,
                "device_step_durations_ms",
                autospec=True,
                **parse_kwargs,
            ),
            contextlib.redirect_stdout(buf),
        ):
          result = bm.run()
        if case_name == "parse_exception":
          test_report_utils.assert_swallowed_xprof_parse_error(
              self, self.mock_print
          )

        self.assertEqual(result.metrics["xprof_captured_runs"], 0)
        self.assertEqual(result.metrics["xprof_expected_runs"], 4)
        self.assertIsNone(result.metrics["xprof_p50_ms"])
        self.assertIn(
            "Warning: No XProf durations parsed for 4 traced runs",
            buf.getvalue(),
        )
        self.assertNotIn("truncated trace", buf.getvalue())

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_xprof_captured_more_than_expected_raises(
      self, mock_trace, mock_upload, mock_parse_durations
  ):
    """Tests more parsed durations than traced runs raises instead of passing."""
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.return_value = [2.0] * 5

    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=1, num_runs=2),
        xprof_config=base.XprofConfig(
            xprof_timing=True, xprof_dir="/tmp/test_xprof"
        ),
    )
    with self.assertRaisesRegex(
        RuntimeError, r"XProf parsed 5 durations for 2 traced runs"
    ):
      bm.run()

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_xprof_run_counts_saved_to_summary_csv_and_detailed_json(
      self, mock_trace, mock_upload, mock_parse_durations
  ):
    """Tests xprof run counts are exported to summary.csv and detailed.json."""
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.return_value = [2.0, 2.0]

    config = base.BaseBenchmarkParams(warmup_tries=1, num_runs=4)
    xprof_config = base.XprofConfig(
        xprof_timing=True, xprof_dir="/tmp/test_xprof"
    )
    result = DummyBenchmark(config=config, xprof_config=xprof_config).run()

    output_dir = self.create_tempdir().full_path
    report.save_output([result], output_dir=output_dir)

    summary_path = os.path.join(output_dir, "summary.csv")
    with open(summary_path, newline="") as f:
      summary_rows = list(csv.DictReader(f))
    self.assertLen(summary_rows, 1)
    self.assertEqual(summary_rows[0]["xprof_captured_runs"], "2")
    self.assertEqual(summary_rows[0]["xprof_expected_runs"], "4")
    with open(os.path.join(output_dir, "detailed.json")) as f:
      detailed = json.load(f)
    measurement = detailed[0]
    self.assertEqual(measurement["metrics"]["xprof_captured_runs"], 2)
    self.assertEqual(measurement["metrics"]["xprof_expected_runs"], 4)

  @mock.patch("jax.experimental.multihost_utils.broadcast_one_to_all")
  @mock.patch("jax.experimental.multihost_utils.process_allgather")
  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  @mock.patch("jax.process_index")
  def test_run_with_global_slowest_per_step_computes_identical_metrics_and_bandwidth_on_non_owner_host(
      self,
      mock_process_index,
      mock_trace,
      mock_upload,
      mock_parse_durations,
      mock_allgather,
      mock_broadcast,
  ):
    """Verifies global_slowest_per_step runs on all hosts, skips broadcast, and derives bandwidth from p50."""

    class MultihostCollectiveDummyBenchmark(DummyBenchmark):
      """Dummy collective benchmark with bandwidth metrics."""

      def calculate_throughput_metrics(
          self, latency_ms: float, prefix: constants.TimingDomain
      ):
        return {f"{prefix}_bandwidth_per_chip_gb_s": 1000.0 / latency_ms}

    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]
    mock_process_index.return_value = 1  # Non-owner host
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.side_effect = (
        lambda _trace, local_device_id=0: [8.0, 20.0, 28.0]
        if local_device_id == 0
        else [10.0, 18.0, 30.0]
    )
    mock_allgather.side_effect = [
        np.array([[0, 3], [0, 3]], dtype=np.int32),
        np.array([[10.0, 20.0, 30.0], [15.0, 25.0, 20.0]], dtype=np.float32),
    ]

    bm = MultihostCollectiveDummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir="/tmp/test_xprof",
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )
    with mock.patch.object(
        jax, "local_devices", return_value=fake_devs
    ):
      result = bm.run()

    mock_broadcast.assert_not_called()
    self.assertEqual(mock_allgather.call_count, 2)
    self.assertAlmostEqual(result.metrics["xprof_p50_ms"], 25.0, places=4)
    self.assertAlmostEqual(
        result.metrics["xprof_avg_ms"],
        70.0 / 3.0,
        places=4,
    )
    self.assertAlmostEqual(
        result.metrics["xprof_bandwidth_per_chip_gb_s"],
        40.0,
        places=4,
    )
    self.assertEqual(result.timings.xprof.durations_ms, [15.0, 25.0, 30.0])
    self.assertIsNone(result.timings.xprof.measured_device)
    # Per-local-device entries are latency-only and keyed by this host.
    self.assertEqual(
        {
            dev: entry["p50_ms"]
            for dev, entry in (
                result.timings.xprof.metrics_per_local_device.items()
            )
        },
        {"process_1/TPU:0": 20.0, "process_1/TPU:1": 18.0},
    )
    self.assertCountEqual(
        result.timings.xprof.metrics_per_local_device["process_1/TPU:0"],
        ["p50_ms", "avg_ms", "p90_ms", "std_ms"],
    )

  @mock.patch("jax.experimental.multihost_utils.process_allgather")
  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_run_with_global_slowest_per_step_parse_failed_emits_none_metrics_across_hosts(
      self,
      mock_trace,
      mock_upload,
      mock_parse_durations,
      mock_allgather,
  ):
    """Verifies PARSE_FAILED status on any host sets all XProf latency and bandwidth metrics to None."""

    class BandwidthDummyBenchmark(DummyBenchmark):

      def calculate_throughput_metrics(
          self, latency_ms: float, prefix: constants.TimingDomain
      ):
        return {f"{prefix}_bandwidth_per_chip_gb_s": 1000.0 / latency_ms}

    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.return_value = [15.0, 25.0, 30.0]
    mock_allgather.side_effect = [np.array([[0, 3], [1, 0]], dtype=np.int32)]

    bm = BandwidthDummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir="/tmp/test_xprof",
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )
    with mock.patch.object(
        jax, "local_devices", return_value=fake_devs
    ):
      result = bm.run()

    self.assertIsNone(result.metrics["xprof_p50_ms"])
    self.assertIsNone(result.metrics["xprof_avg_ms"])
    self.assertIsNone(result.metrics["xprof_p90_ms"])
    self.assertIsNone(result.metrics["xprof_std_ms"])
    self.assertIsNone(result.metrics["xprof_bandwidth_per_chip_gb_s"])

  @mock.patch("jax.experimental.multihost_utils.process_allgather")
  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_run_with_global_slowest_per_step_propagates_unequal_step_count_value_error(
      self,
      mock_trace,
      mock_upload,
      mock_parse_durations,
      mock_allgather,
  ):
    """Verifies _apply_xprof_timing_and_sync propagates ValueError under GLOBAL_SLOWEST_PER_STEP."""
    fake_devs = [
        mock.MagicMock(local_hardware_id=0),
        mock.MagicMock(local_hardware_id=1),
    ]
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.return_value = [15.0, 25.0, 30.0]
    mock_allgather.side_effect = [np.array([[0, 3], [0, 2]], dtype=np.int32)]

    bm = DummyBenchmark(
        config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir="/tmp/test_xprof",
            device_timing_aggregation=constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
    )
    with mock.patch.object(
        jax, "local_devices", return_value=fake_devs
    ):
      with self.assertRaisesRegex(ValueError, "Unequal XProf step counts"):
        bm.run()

  def test_xprof_config_immutability(self):
    """Verifies that XprofConfig is frozen and immutable."""
    cfg = base.XprofConfig(xprof_timing=True, xprof_dir="/tmp/test")
    with self.assertRaises(dataclasses.FrozenInstanceError):
      cfg.xprof_timing = False

  def test_xprof_config_disabled_metadata_none(self):
    """Verifies that xprof_timing=False results in xprof_config is None."""
    xprof_config = base.XprofConfig(xprof_timing=False, xprof_dir="/tmp/test")
    bm = DummyBenchmark(xprof_config=xprof_config)
    result = bm.run()
    self.assertIsNone(result.metadata.xprof_config)

  def test_base_benchmark_default_xprof_config(self):
    """Verifies that BaseBenchmark defaults xprof_config to XprofConfig instance."""
    bm = DummyBenchmark()
    self.assertIsInstance(bm.xprof_config, base.XprofConfig)
    self.assertFalse(bm.xprof_config.xprof_timing)
    self.assertEqual(bm.xprof_config.xprof_dir, "/tmp/tensorboard")
    self.assertEqual(bm.get_devices_to_measure(), list(jax.local_devices()))
    self.assertEqual(
        bm.get_xprof_device_timing_aggregation(),
        constants.XprofDeviceTimingAggregation.MEASURED_DEVICE_OR_FIRST,
    )

  def test_get_device_to_measure_defaults_to_first_device_to_measure(self):
    """Tests get_device_to_measure() returns get_devices_to_measure()[0]."""
    devs = [mock.MagicMock(id=i) for i in range(4)]

    class NarrowedBenchmark(DummyBenchmark):

      def get_devices_to_measure(self) -> list[jax.Device]:
        return devs[2:]

    with mock.patch.object(jax, "local_devices", return_value=devs):
      # Default: get_devices_to_measure() is all local devices.
      bm = DummyBenchmark()
      self.assertEqual(bm.get_devices_to_measure(), devs)
      self.assertIs(bm.get_device_to_measure(), devs[0])
      # Subclass narrowing get_devices_to_measure() is inherited.
      narrowed = NarrowedBenchmark()
      self.assertIs(narrowed.get_device_to_measure(), devs[2])

  def test_run_metadata_env_flags(self):
    """Tests BaseBenchmark.run() captures runtime flags or defaults to empty."""
    # When flags are populated in os.environ
    env_vars = {
        "XLA_FLAGS": "--xla_test_flag=1",
        "LIBTPU_INIT_ARGS": "--tpu_test_arg=2",
    }
    with mock.patch.dict(os.environ, env_vars, clear=False):
      bm = DummyBenchmark()
      result = bm.run()
      self.assertEqual(result.metadata.xla_flags, "--xla_test_flag=1")
      self.assertEqual(result.metadata.libtpu_init_args, "--tpu_test_arg=2")

    # When flags are unset in os.environ
    with mock.patch.dict(os.environ):
      os.environ.pop("XLA_FLAGS", None)
      os.environ.pop("LIBTPU_INIT_ARGS", None)
      bm = DummyBenchmark()
      result = bm.run()
      self.assertEqual(result.metadata.xla_flags, "")
      self.assertEqual(result.metadata.libtpu_init_args, "")

  def test_derive_chip_metrics_with_chip_bandwidth_enabled(self):
    """Tests derive_chip_metrics derives chip bandwidth when derive_chip_bandwidth=True."""
    hw_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=2,
    )
    bm = DummyBenchmark(hardware_spec=hw_spec)
    self.assertTrue(bm.derive_chip_bandwidth)

    metrics = {"wall_clock_bandwidth_per_device_gb_s": 100.0}
    derived = bm.derive_chip_metrics(metrics)
    self.assertIn("wall_clock_bandwidth_per_device_gb_s", derived)
    self.assertIn("wall_clock_bandwidth_per_chip_gb_s", derived)
    self.assertEqual(derived["wall_clock_bandwidth_per_chip_gb_s"], 200.0)

    # If wall_clock_bandwidth_per_device_gb_s is None, chip bw is also None
    metrics_none = {"wall_clock_bandwidth_per_device_gb_s": None}
    derived_none = bm.derive_chip_metrics(metrics_none)
    self.assertIn("wall_clock_bandwidth_per_device_gb_s", derived_none)
    self.assertIn("wall_clock_bandwidth_per_chip_gb_s", derived_none)
    self.assertIsNone(derived_none["wall_clock_bandwidth_per_chip_gb_s"])

    # If wall_clock_bandwidth_per_chip_gb_s is already present, keep it
    metrics_existing = {
        "wall_clock_bandwidth_per_device_gb_s": 100.0,
        "wall_clock_bandwidth_per_chip_gb_s": 300.0,
    }
    derived_existing = bm.derive_chip_metrics(metrics_existing)
    self.assertEqual(
        derived_existing["wall_clock_bandwidth_per_chip_gb_s"], 300.0
    )

  def test_derive_chip_metrics_with_chip_bandwidth_disabled(self):
    """Tests derive_chip_metrics does NOT derive chip bandwidth when derive_chip_bandwidth=False."""

    class NoChipBwBenchmark(DummyBenchmark):
      derive_chip_bandwidth = False

    hw_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=2,
    )
    bm = NoChipBwBenchmark(hardware_spec=hw_spec)
    self.assertFalse(bm.derive_chip_bandwidth)

    metrics = {"wall_clock_bandwidth_per_device_gb_s": 100.0}
    derived = bm.derive_chip_metrics(metrics)
    self.assertIn("wall_clock_bandwidth_per_device_gb_s", derived)
    self.assertNotIn("wall_clock_bandwidth_per_chip_gb_s", derived)

  def test_derive_chip_metrics_tflops(self):
    """Tests derive_chip_metrics derives tflops_per_chip from tflops_per_device."""
    hw_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X,
        devices_per_chip=2,
    )
    bm = DummyBenchmark(hardware_spec=hw_spec)

    metrics = {"wall_clock_tflops_per_device": 150.0}
    derived = bm.derive_chip_metrics(metrics)
    self.assertIn("wall_clock_tflops_per_device", derived)
    self.assertIn("wall_clock_tflops_per_chip", derived)
    self.assertEqual(derived["wall_clock_tflops_per_chip"], 300.0)

    # If wall_clock_tflops_per_device is None, tflops_per_chip is also None
    metrics_none = {"wall_clock_tflops_per_device": None}
    derived_none = bm.derive_chip_metrics(metrics_none)
    self.assertIn("wall_clock_tflops_per_device", derived_none)
    self.assertIn("wall_clock_tflops_per_chip", derived_none)
    self.assertIsNone(derived_none["wall_clock_tflops_per_chip"])

    # If wall_clock_tflops_per_chip is already present, it is not overwritten
    metrics_existing = {
        "wall_clock_tflops_per_device": 150.0,
        "wall_clock_tflops_per_chip": 400.0,
    }
    derived_existing = bm.derive_chip_metrics(metrics_existing)
    self.assertEqual(derived_existing["wall_clock_tflops_per_chip"], 400.0)

  def test_apply_xprof_timing_and_sync_fallback_schema_cleanliness(self):
    """Tests that xprof timing fallback to None does not pollute unrelated benchmark metrics."""

    class BenchmarkWithNoChipBw(DummyBenchmark):
      derive_chip_bandwidth = False

      @property
      def requires_multihost_sync(self) -> bool:
        return False

      def calculate_throughput_metrics(self, latency_ms: float, prefix: str):
        del latency_ms
        return {f"{prefix}_bandwidth_per_device_gb_s": 50.0}

    bm = BenchmarkWithNoChipBw()
    metrics = {"wall_clock_bandwidth_per_device_gb_s": 50.0}
    # pylint: disable=protected-access
    # Simulate empty duration fallback (synced_avg = 0.0)
    result_metrics, _ = bm._apply_xprof_timing_and_sync(metrics)

    # Wall clock throughput remains intact!
    self.assertEqual(
        result_metrics["wall_clock_bandwidth_per_device_gb_s"], 50.0
    )
    # XProf throughput is set to None on fallback
    self.assertIn("xprof_bandwidth_per_device_gb_s", result_metrics)
    self.assertIsNone(result_metrics["xprof_bandwidth_per_device_gb_s"])
    self.assertNotIn("xprof_bandwidth_per_chip_gb_s", result_metrics)
    self.assertNotIn("xprof_tflops_per_device", result_metrics)

  @mock.patch.object(
      profiler.XprofTrace, "device_step_durations_ms", autospec=True
  )
  @mock.patch(
      "accelerator_microbenchmarks.core.profiler.upload_xprof_trace"
  )
  @mock.patch("jax.profiler.trace")
  def test_xprof_timings_by_mode(
      self, mock_trace, mock_upload, mock_parse_durations
  ):
    """Verifies one trace load per run and timings.xprof per mode."""

    class SingleDeviceDummyBenchmark(DummyBenchmark):
      """Overrides get_devices_to_measure like HBMBandwidthBenchmark."""

      def get_device_to_measure(self):
        return jax.local_devices()[1]

      def get_devices_to_measure(self):
        return [self.get_device_to_measure()]

    fake_devs = [
        mock.MagicMock(process_index=0, local_hardware_id=0),
        mock.MagicMock(process_index=0, local_hardware_id=1),
    ]
    mock_trace.return_value = contextlib.nullcontext()
    mock_upload.return_value = None
    mock_parse_durations.side_effect = (
        lambda _trace, local_device_id: [2.0, 2.0, 2.0]
        if local_device_id == 0
        else [4.0, 4.0, 4.0]
    )

    def run(benchmark_cls, aggregation):
      self.mock_load_trace.reset_mock()
      mock_parse_durations.reset_mock()
      result = benchmark_cls(
          config=base.BaseBenchmarkParams(warmup_tries=0, num_runs=3),
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              xprof_dir="/tmp/test_xprof",
              device_timing_aggregation=aggregation,
          ),
      ).run()
      # Parse-once: one trace load shared by every per-device parse.
      self.mock_load_trace.assert_called_once()
      return result

    with mock.patch.object(jax, "local_devices", return_value=fake_devs):
      res_first = run(
          DummyBenchmark,
          constants.XprofDeviceTimingAggregation.MEASURED_DEVICE_OR_FIRST,
      )
      self.assertEqual(mock_parse_durations.call_count, 2)
      res_slowest = run(
          DummyBenchmark,
          constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_DEVICE,
      )
      self.assertEqual(mock_parse_durations.call_count, 2)
      res_single = run(
          SingleDeviceDummyBenchmark,
          constants.XprofDeviceTimingAggregation.MEASURED_DEVICE_OR_FIRST,
      )
      mock_parse_durations.assert_called_once()

    self.assertEqual(res_first.timings.xprof.measured_device, "process_0/TPU:0")
    self.assertEqual(res_first.timings.xprof.durations_ms, [2.0, 2.0, 2.0])
    self.assertEqual(
        res_slowest.timings.xprof.measured_device, "process_0/TPU:1"
    )
    self.assertEqual(res_slowest.timings.xprof.durations_ms, [4.0, 4.0, 4.0])
    self.assertEqual(
        res_single.timings.xprof.measured_device, "process_0/TPU:1"
    )
    self.assertEqual(res_single.timings.xprof.durations_ms, [4.0, 4.0, 4.0])
    expected_per_local_device = {
        "process_0/TPU:0": {
            "p50_ms": 2.0,
            "avg_ms": 2.0,
            "p90_ms": 2.0,
            "std_ms": 0.0,
        },
        "process_0/TPU:1": {
            "p50_ms": 4.0,
            "avg_ms": 4.0,
            "p90_ms": 4.0,
            "std_ms": 0.0,
        },
    }
    for result in (res_first, res_slowest):
      self.assertEqual(
          result.timings.xprof.metrics_per_local_device,
          expected_per_local_device,
      )
    # get_devices_to_measure() override: a one-entry map for the target device.
    self.assertEqual(
        res_single.timings.xprof.metrics_per_local_device,
        {"process_0/TPU:1": expected_per_local_device["process_0/TPU:1"]},
    )

    output_dir = self.create_tempdir().full_path
    report.save_output([res_first], output_dir=output_dir)
    with open(os.path.join(output_dir, "detailed.json")) as f:
      detailed = json.load(f)[0]
    self.assertEqual(
        detailed["timings"]["xprof"],
        {
            "durations_ms": [2.0, 2.0, 2.0],
            "measured_device": "process_0/TPU:0",
            "metrics_per_local_device": expected_per_local_device,
        },
    )
    self.assertLen(detailed["timings"]["wall_clock"]["durations_ms"], 3)

  def test_get_devices_to_measure_rejects_non_local_devices(self):
    """Verifies per-device collection raises on a device of another process."""

    class RemoteDeviceDummyBenchmark(DummyBenchmark):

      def get_devices_to_measure(self):
        return [mock.MagicMock(local_hardware_id=0)]

    bm = RemoteDeviceDummyBenchmark(
        xprof_config=base.XprofConfig(xprof_timing=True)
    )
    with self.assertRaisesRegex(ValueError, "not local to process"):
      bm.executor.get_xprof_durations("/tmp/fake")

  def test_device_timing_aggregation_validation(self):
    """Verifies supported_device_timing_aggregations and validation behavior."""

    agg = constants.XprofDeviceTimingAggregation

    class HostCpuDummyBenchmark(DummyBenchmark):

      @property
      def xprof_target_host_cpu(self) -> bool:
        return True

    class MultihostSyncDummyBenchmark(DummyBenchmark):

      @property
      def requires_multihost_sync(self) -> bool:
        return True

    class SingleDeviceDummyBenchmark(DummyBenchmark):

      @property
      def supported_device_timing_aggregations(
          self,
      ) -> frozenset[constants.XprofDeviceTimingAggregation]:
        return frozenset({agg.MEASURED_DEVICE_OR_FIRST})

    # Even on a 1-device CPU backend, a multi-device benchmark supports all 3.
    self.assertLen(jax.local_devices(), 1)
    default_bm = DummyBenchmark()
    self.assertEqual(
        default_bm.supported_device_timing_aggregations, frozenset(agg)
    )
    for aggregation in agg:
      bm = DummyBenchmark(
          xprof_config=base.XprofConfig(
              xprof_timing=True, device_timing_aggregation=aggregation
          )
      )
      bm._validate_device_timing_aggregation()  # pylint: disable=protected-access

    for benchmark_cls, error_regex in (
        (
            HostCpuDummyBenchmark,
            (
                r"does not support xprof_device_timing_aggregation=.*;"
                r" supported: measured_device_or_first \(XProf timing measures"
                r" /host:CPU, not per-device kernels\)\."
            ),
        ),
        (
            MultihostSyncDummyBenchmark,
            (
                r"does not support xprof_device_timing_aggregation=.*;"
                r" supported: measured_device_or_first \(results are already"
                r" synced across hosts via owner broadcast\)\."
            ),
        ),
        (
            SingleDeviceDummyBenchmark,
            (
                r"does not support xprof_device_timing_aggregation=.*;"
                r" supported: measured_device_or_first\."
            ),
        ),
    ):
      bm_first = benchmark_cls(
          xprof_config=base.XprofConfig(
              xprof_timing=True,
              device_timing_aggregation=agg.MEASURED_DEVICE_OR_FIRST,
          )
      )
      self.assertEqual(
          bm_first.supported_device_timing_aggregations,
          frozenset({agg.MEASURED_DEVICE_OR_FIRST}),
      )
      bm_first._validate_device_timing_aggregation()  # pylint: disable=protected-access

      for unsupported in (
          agg.LOCAL_SLOWEST_DEVICE,
          agg.LOCAL_SLOWEST_PER_STEP,
          agg.GLOBAL_SLOWEST_PER_STEP,
      ):
        with self.subTest(f"{benchmark_cls.__name__}_{unsupported}"):
          bm = benchmark_cls(
              xprof_config=base.XprofConfig(
                  xprof_timing=True, device_timing_aggregation=unsupported
              )
          )
          with self.assertRaisesRegex(ValueError, error_regex):
            bm._validate_device_timing_aggregation()  # pylint: disable=protected-access

  @mock.patch("jax.profiler.trace")
  def test_run_validates_device_timing_aggregation_only_with_xprof_timing(
      self, mock_trace
  ):
    """Verifies run() rejects an unsupported aggregation before setup, only with XProf."""

    class MultihostSyncDummyBenchmark(DummyBenchmark):

      @property
      def requires_multihost_sync(self) -> bool:
        return True

    mock_trace.return_value = contextlib.nullcontext()
    config = base.BaseBenchmarkParams(warmup_tries=0, num_runs=1)
    aggregation = constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP
    MultihostSyncDummyBenchmark(
        config=config,
        xprof_config=base.XprofConfig(
            xprof_timing=False, device_timing_aggregation=aggregation
        ),
    ).run()

    bm = MultihostSyncDummyBenchmark(
        config=config,
        xprof_config=base.XprofConfig(
            xprof_timing=True,
            xprof_dir="/tmp/test_xprof",
            device_timing_aggregation=aggregation,
        ),
    )
    with (
        mock.patch.object(bm, "setup") as mock_setup,
        self.assertRaisesRegex(ValueError, "synced across hosts"),
    ):
      bm.run()
    mock_setup.assert_not_called()

  def test_scope_params_mixin_defaults_and_validation(self):
    """Tests ScopeParamsMixin defaults, override, and non-negative integer validation."""

    @dataclasses.dataclass
    class DefaultScopedParams(base.ScopeParamsMixin, base.BaseBenchmarkParams):
      pass

    @dataclasses.dataclass
    class HostDefaultParams(base.ScopeParamsMixin, base.BaseBenchmarkParams):
      scope: constants.Scope = constants.Scope.HOST

    self.assertFalse(
        issubclass(base.ScopeParamsMixin, base.BaseBenchmarkParams)
    )

    p_default = DefaultScopedParams()
    self.assertEqual(p_default.scope, constants.Scope.DEVICE)
    self.assertEqual(p_default.local_index, 0)

    p_chip = DefaultScopedParams(scope="chip", local_index=2)
    self.assertEqual(p_chip.scope, constants.Scope.CHIP)
    self.assertEqual(p_chip.local_index, 2)

    p_host = HostDefaultParams()
    self.assertEqual(p_host.scope, constants.Scope.HOST)
    self.assertEqual(p_host.local_index, 0)

    p_host_to_dev = HostDefaultParams(scope="device", local_index=3)
    self.assertEqual(p_host_to_dev.scope, constants.Scope.DEVICE)
    self.assertEqual(p_host_to_dev.local_index, 3)

    with self.assertRaisesRegex(ValueError, "local_index must be >= 0"):
      DefaultScopedParams(local_index=-1)

    with self.assertRaisesRegex(
        ValueError, "local_index must be an integer >= 0"
    ):
      DefaultScopedParams(local_index=True)

  def test_get_devices_for_scope(self):
    """Tests get_devices_for_scope across scopes, local_index, and chip grouping."""

    @dataclasses.dataclass
    class ScopedParams(base.ScopeParamsMixin, base.BaseBenchmarkParams):
      pass

    tpu7x_spec = system.HardwareSpec(
        name=system.TpuVersion.TPU7X, devices_per_chip=2
    )
    v6e_spec = system.HardwareSpec(
        name=system.TpuVersion.V6E, devices_per_chip=1
    )

    def make_bm(
        scope: constants.Scope = constants.Scope.DEVICE,
        local_index: int = 0,
        hardware_spec: system.HardwareSpec | None = tpu7x_spec,
    ) -> DummyBenchmark:
      bm = DummyBenchmark(
          config=ScopedParams(scope=scope, local_index=local_index),
          hardware_spec=hardware_spec or tpu7x_spec,
      )
      if hardware_spec is None:
        bm.hardware_spec = None
      return bm

    tpu7x_devs = [
        mock.MagicMock(id=i, coords=(i // 2, 0, 0), core_on_chip=i % 2)
        for i in range(4)
    ]

    # 1. Dual-die (devices_per_chip=2, e.g. TPU7x) across scopes and local_index
    with mock.patch.object(jax, "local_devices", return_value=tpu7x_devs):
      self.assertEqual(
          make_bm(constants.Scope.DEVICE).get_devices_for_scope(),
          tpu7x_devs[:1],
      )
      self.assertEqual(
          make_bm(
              constants.Scope.DEVICE, local_index=3
          ).get_devices_for_scope(),
          [tpu7x_devs[3]],
      )
      self.assertEqual(
          make_bm(constants.Scope.CHIP).get_devices_for_scope(),
          tpu7x_devs[:2],
      )
      self.assertEqual(
          make_bm(constants.Scope.CHIP, local_index=1).get_devices_for_scope(),
          tpu7x_devs[2:4],
      )
      self.assertEqual(
          make_bm(constants.Scope.HOST).get_devices_for_scope(),
          tpu7x_devs,
      )

      # Out-of-range local_index raises loudly without clamping
      with self.assertRaisesRegex(
          ValueError, "local_index 4 out of range for scope='device'"
      ):
        make_bm(constants.Scope.DEVICE, local_index=4).get_devices_for_scope()
      with self.assertRaisesRegex(
          ValueError, "local_index 2 out of range for scope='chip'"
      ):
        make_bm(constants.Scope.CHIP, local_index=2).get_devices_for_scope()
      with self.assertRaisesRegex(
          ValueError, "local_index must be 0 when scope='host', got 1"
      ):
        make_bm(constants.Scope.HOST, local_index=1).get_devices_for_scope()

    # Real PJRT TpuDevice exposes `coords` as a list[int].
    tpu7x_list_devs = [
        mock.MagicMock(id=i, coords=[i // 2, 0, 0], core_on_chip=i % 2)
        for i in range(4)
    ]
    with mock.patch.object(jax, "local_devices", return_value=tpu7x_list_devs):
      self.assertEqual(
          make_bm(constants.Scope.CHIP).get_devices_for_scope(),
          tpu7x_list_devs[:2],
      )

    # 2. Reordered / interleaved local_devices groups by `coords` in encounter
    # order instead of blindly slicing `local_devices[:devices_per_chip]`.
    interleaved_devs = [
        tpu7x_devs[0],  # chip (0, 0, 0), core 0
        tpu7x_devs[2],  # chip (1, 0, 0), core 0
        tpu7x_devs[1],  # chip (0, 0, 0), core 1
        tpu7x_devs[3],  # chip (1, 0, 0), core 1
    ]
    with mock.patch.object(jax, "local_devices", return_value=interleaved_devs):
      selected = make_bm(constants.Scope.CHIP).get_devices_for_scope()
      self.assertEqual(selected, [tpu7x_devs[0], tpu7x_devs[1]])
      self.assertEqual({d.coords for d in selected}, {(0, 0, 0)})
      self.assertEqual(
          make_bm(constants.Scope.CHIP, local_index=1).get_devices_for_scope(),
          [tpu7x_devs[2], tpu7x_devs[3]],
      )

    chip1_first_devs = [
        tpu7x_devs[3],  # chip (1, 0, 0), core 1
        tpu7x_devs[0],  # chip (0, 0, 0), core 0
        tpu7x_devs[2],  # chip (1, 0, 0), core 0
        tpu7x_devs[1],  # chip (0, 0, 0), core 1
    ]
    with mock.patch.object(jax, "local_devices", return_value=chip1_first_devs):
      selected_chip1 = make_bm(constants.Scope.CHIP).get_devices_for_scope()
      self.assertEqual(selected_chip1, [tpu7x_devs[3], tpu7x_devs[2]])
      self.assertEqual({d.coords for d in selected_chip1}, {(1, 0, 0)})

    # 3. Single-die (devices_per_chip=1, e.g. v6e and coords-less CPU devices)
    v6e_devs = [
        mock.MagicMock(id=i, coords=(i, 0, 0), core_on_chip=0) for i in range(4)
    ]
    with mock.patch.object(jax, "local_devices", return_value=v6e_devs):
      self.assertEqual(
          make_bm(
              constants.Scope.CHIP, hardware_spec=v6e_spec
          ).get_devices_for_scope(),
          v6e_devs[:1],
      )
      self.assertEqual(
          make_bm(
              constants.Scope.CHIP, local_index=2, hardware_spec=v6e_spec
          ).get_devices_for_scope(),
          [v6e_devs[2]],
      )
    cpu_devs = [mock.MagicMock(spec=["id"], id=i) for i in range(4)]
    with mock.patch.object(jax, "local_devices", return_value=cpu_devs):
      self.assertEqual(
          make_bm(
              constants.Scope.CHIP, hardware_spec=v6e_spec
          ).get_devices_for_scope(),
          cpu_devs[:1],
      )
      self.assertEqual(
          make_bm(
              constants.Scope.CHIP, local_index=2, hardware_spec=v6e_spec
          ).get_devices_for_scope(),
          [cpu_devs[2]],
      )

    # 4. hardware_spec=None raises on Scope.CHIP, succeeds on DEVICE and HOST
    with mock.patch.object(jax, "local_devices", return_value=tpu7x_devs):
      self.assertEqual(
          make_bm(
              constants.Scope.DEVICE, hardware_spec=None
          ).get_devices_for_scope(),
          tpu7x_devs[:1],
      )
      self.assertEqual(
          make_bm(
              constants.Scope.HOST, hardware_spec=None
          ).get_devices_for_scope(),
          tpu7x_devs,
      )
      with self.assertRaisesRegex(
          ValueError, "scope='chip' requires a non-None hardware_spec"
      ):
        make_bm(
            constants.Scope.CHIP, hardware_spec=None
        ).get_devices_for_scope()

    # 5. Mismatched chip device count (len != devices_per_chip) raises
    # ValueError.
    incomplete_chip_devs = [
        tpu7x_devs[0],
        tpu7x_devs[1],
        tpu7x_devs[2],  # chip (1, 0, 0) missing core 1
    ]
    with mock.patch.object(
        jax, "local_devices", return_value=incomplete_chip_devs
    ):
      with self.assertRaisesRegex(
          ValueError, "has 1 local device\\(s\\), expected devices_per_chip=2"
      ):
        make_bm(constants.Scope.CHIP).get_devices_for_scope()

    oversized_chip_devs = [
        mock.MagicMock(id=i, coords=(0, 0, 0), core_on_chip=i) for i in range(3)
    ]
    with mock.patch.object(
        jax, "local_devices", return_value=oversized_chip_devs
    ):
      with self.assertRaisesRegex(
          ValueError, "has 3 local device\\(s\\), expected devices_per_chip=2"
      ):
        make_bm(constants.Scope.CHIP).get_devices_for_scope()

    # 6. Missing config.scope, empty local_devices, and unsupported scope
    with mock.patch.object(jax, "local_devices", return_value=tpu7x_devs):
      with self.assertRaises(AttributeError):
        DummyBenchmark().get_devices_for_scope()

      bm_bad_scope = make_bm(constants.Scope.DEVICE)
      bm_bad_scope.config.scope = "rack"  # pyrefly: ignore[bad-assignment]
      with self.assertRaisesRegex(ValueError, "Unsupported scope"):
        bm_bad_scope.get_devices_for_scope()

    with mock.patch.object(jax, "local_devices", return_value=[]):
      with self.assertRaisesRegex(ValueError, "No local JAX devices available"):
        make_bm(constants.Scope.DEVICE).get_devices_for_scope()

  def test_scope_bandwidth_metrics_and_xprof_fallback(self):
    """Tests scope_bandwidth_metrics derives smaller scopes and mirrors None on XProf fallback."""

    @dataclasses.dataclass
    class ScopedParams(base.ScopeParamsMixin, base.BaseBenchmarkParams):
      scope: constants.Scope = constants.Scope.HOST

    class ScopedBenchmark(DummyBenchmark):
      derive_chip_bandwidth = False

      def get_devices_to_measure(self) -> list[jax.Device]:
        return self.get_devices_for_scope()

      def calculate_throughput_metrics(
          self, latency_ms: float, prefix: constants.TimingDomain
      ):
        del latency_ms
        return self.scope_bandwidth_metrics(prefix, 240.0)

    tpu7x_devs = [
        mock.MagicMock(id=i, coords=(i // 2, 0, 0), core_on_chip=i % 2)
        for i in range(8)
    ]
    v6e_devs = [
        mock.MagicMock(id=i, coords=(i, 0, 0), core_on_chip=0) for i in range(8)
    ]
    with mock.patch.object(jax, "local_devices", return_value=tpu7x_devs):
      # 1. tpu7x (devices_per_chip=2, 8 local devices)
      bm_tpu7x_dev = ScopedBenchmark(
          config=ScopedParams(scope=constants.Scope.DEVICE),
          hardware_spec=system.TPU7X_HARDWARE_SPEC,
      )
      bm_tpu7x_chip = ScopedBenchmark(
          config=ScopedParams(scope=constants.Scope.CHIP),
          hardware_spec=system.TPU7X_HARDWARE_SPEC,
      )
      bm_tpu7x = ScopedBenchmark(
          config=ScopedParams(scope=constants.Scope.HOST),
          hardware_spec=system.TPU7X_HARDWARE_SPEC,
      )
      self.assertEqual(
          bm_tpu7x_dev.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK,
              50.0,
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": 50.0,
              "wall_clock_bandwidth_per_chip_gb_s": None,
              "wall_clock_bandwidth_per_host_gb_s": None,
          },
      )
      self.assertEqual(
          bm_tpu7x_chip.scope_bandwidth_metrics(
              constants.TimingDomain.XPROF, 100.0
          ),
          {
              "xprof_bandwidth_per_device_gb_s": 50.0,
              "xprof_bandwidth_per_chip_gb_s": 100.0,
              "xprof_bandwidth_per_host_gb_s": None,
          },
      )
      self.assertEqual(
          bm_tpu7x.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK, 240.0
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": 30.0,
              "wall_clock_bandwidth_per_chip_gb_s": 60.0,
              "wall_clock_bandwidth_per_host_gb_s": 240.0,
          },
      )

      # 2. hardware_spec=None raises on CHIP, succeeds on DEVICE, and on HOST
      # derives per_device while leaving per_chip None.
      bm_no_spec_chip = ScopedBenchmark(
          config=ScopedParams(scope=constants.Scope.CHIP),
      )
      bm_no_spec_chip.hardware_spec = None
      with self.assertRaisesRegex(
          ValueError, "scope='chip' requires a non-None hardware_spec"
      ):
        bm_no_spec_chip.scope_bandwidth_metrics(
            constants.TimingDomain.WALL_CLOCK, 60.0
        )
      bm_no_spec_dev = ScopedBenchmark(
          config=ScopedParams(scope=constants.Scope.DEVICE),
      )
      bm_no_spec_dev.hardware_spec = None
      self.assertEqual(
          bm_no_spec_dev.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK,
              60.0,
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": 60.0,
              "wall_clock_bandwidth_per_chip_gb_s": None,
              "wall_clock_bandwidth_per_host_gb_s": None,
          },
      )

      bm_no_spec_host = ScopedBenchmark(
          config=ScopedParams(scope=constants.Scope.HOST),
      )
      bm_no_spec_host.hardware_spec = None
      self.assertEqual(
          bm_no_spec_host.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK, 240.0
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": 30.0,
              "wall_clock_bandwidth_per_chip_gb_s": None,
              "wall_clock_bandwidth_per_host_gb_s": 240.0,
          },
      )

      # 3. None and float("inf") preservation
      self.assertEqual(
          bm_tpu7x.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK, None
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": None,
              "wall_clock_bandwidth_per_chip_gb_s": None,
              "wall_clock_bandwidth_per_host_gb_s": None,
          },
      )
      self.assertEqual(
          bm_tpu7x_chip.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK,
              float("inf"),
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": float("inf"),
              "wall_clock_bandwidth_per_chip_gb_s": float("inf"),
              "wall_clock_bandwidth_per_host_gb_s": None,
          },
      )
      self.assertEqual(
          bm_tpu7x.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK,
              float("inf"),
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": float("inf"),
              "wall_clock_bandwidth_per_chip_gb_s": float("inf"),
              "wall_clock_bandwidth_per_host_gb_s": float("inf"),
          },
      )

      # 4. Config without scope raises AttributeError
      with self.assertRaises(AttributeError):
        DummyBenchmark().scope_bandwidth_metrics(
            constants.TimingDomain.WALL_CLOCK, 10.0
        )

      # 5. Empty XProf durations fallback mirrors all three wall_clock scope
      # keys to xprof_bandwidth_per_{device,chip,host}_gb_s = None.
      wc_metrics = bm_tpu7x.calculate_metrics([10.0, 10.0])
      # pylint: disable=protected-access
      fallback_metrics, _ = bm_tpu7x._apply_xprof_timing_and_sync(
          dict(wc_metrics)
      )
      self.assertEqual(
          fallback_metrics["wall_clock_bandwidth_per_device_gb_s"], 30.0
      )
      self.assertEqual(
          fallback_metrics["wall_clock_bandwidth_per_chip_gb_s"], 60.0
      )
      self.assertEqual(
          fallback_metrics["wall_clock_bandwidth_per_host_gb_s"], 240.0
      )
      for s in constants.Scope:
        key = f"xprof_bandwidth_per_{s.value}_gb_s"
        self.assertIn(key, fallback_metrics)
        self.assertIsNone(fallback_metrics[key])

    # 6. v6e (devices_per_chip=1, 8 local devices)
    with mock.patch.object(jax, "local_devices", return_value=v6e_devs):
      bm_v6e = ScopedBenchmark(
          config=ScopedParams(scope=constants.Scope.CHIP),
          hardware_spec=system.V6E_HARDWARE_SPEC,
      )
      self.assertEqual(
          bm_v6e.scope_bandwidth_metrics(
              constants.TimingDomain.WALL_CLOCK, 60.0
          ),
          {
              "wall_clock_bandwidth_per_device_gb_s": 60.0,
              "wall_clock_bandwidth_per_chip_gb_s": 60.0,
              "wall_clock_bandwidth_per_host_gb_s": None,
          },
      )


if __name__ == "__main__":
  absltest.main()
