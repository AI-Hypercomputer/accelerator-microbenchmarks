"""Unit tests for the TPUMS CLI (cli.py)."""

import argparse
import dataclasses
import io
import json
import os
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks import cli
from accelerator_microbenchmarks.benchmarks import attention
from accelerator_microbenchmarks.benchmarks import collectives
from accelerator_microbenchmarks.benchmarks import device_to_device
from accelerator_microbenchmarks.benchmarks import hbm
from accelerator_microbenchmarks.benchmarks import matmul
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import config
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import runner
from accelerator_microbenchmarks.tests import test_report_utils
import jax

# The DType values `gemm` accepts, in declaration order (pinned by
# test_dtypes.py), as listed in dtype error messages: every member except the
# non-numeric bool and complex64 and 64-bit int64 and float64 (excluded by its
# `DTYPE_CONSTRAINTS`). Named explicitly instead of reusing the code under test.
_GEMM_REJECTED_DTYPES = frozenset({
    dtypes.DType.BOOL,
    dtypes.DType.COMPLEX64,
    dtypes.DType.INT64,
    dtypes.DType.FLOAT64,
})
_GEMM_DTYPE_NAMES = ", ".join(
    d for d in dtypes.DType if d not in _GEMM_REJECTED_DTYPES
)
# The DType values `hbm` and the reduction collectives accept: every member
# except bool and complex64 (excluded by their `DTYPE_CONSTRAINTS`) and the
# sub-byte int4 and float4_e2m1fn (`ALLOW_SUB_BYTE_DTYPES = False`). Named
# explicitly instead of reusing the code under test.
_HBM_REJECTED_DTYPES = frozenset({
    dtypes.DType.BOOL,
    dtypes.DType.COMPLEX64,
    dtypes.DType.INT4,
    dtypes.DType.FLOAT4_E2M1FN,
})
_BYTE_NUMERIC_DTYPE_NAMES = ", ".join(
    d for d in dtypes.DType if d not in _HBM_REJECTED_DTYPES
)


class TestCli(parameterized.TestCase):
  """Unit tests for cli.py."""

  def test_help_menu(self):
    """Verifies that top-level help menu renders correctly."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      cli.run([])
      output = fake_out.getvalue()
      self.assertIn("usage: tpums", output)
      self.assertIn("platform", output)
      self.assertIn("benchmark", output)

  @mock.patch(
      "accelerator_microbenchmarks.core.platform.get_platform_info",
      return_value=test_report_utils.DEFAULT_TEST_PLATFORM_INFO,
  )
  def test_platform_describe(self, mock_platform_desc):
    """Verifies that `tpums platform describe` outputs valid platform JSON."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      cli.run(["platform", "describe"])
      output = fake_out.getvalue()
      data = json.loads(output)
      self.assertIsInstance(data, dict)
      expected_keys = {
          "tpu_type",
          "topology",
          "total_devices",
          "local_devices",
          "process_count",
          "process_index",
          "slice_count",
          "slice_index",
          "python_version",
          "jax_version",
          "jaxlib_version",
          "libtpu_version",
      }
      self.assertEqual(set(data.keys()), expected_keys)
      self.assertEqual(data["tpu_type"], "tpu7x")
      self.assertEqual(data["topology"], "2x2x1")
      self.assertEqual(data["slice_count"], 1)
      self.assertEqual(data["slice_index"], 0)
      self.assertIsInstance(data["total_devices"], int)
      self.assertIsInstance(data["local_devices"], int)
      self.assertIsInstance(data["process_count"], int)
      self.assertIsInstance(data["process_index"], int)
      self.assertIsInstance(data["python_version"], str)
      self.assertIsInstance(data["jax_version"], str)
      self.assertIsInstance(data["jaxlib_version"], str)
      self.assertIsInstance(data["libtpu_version"], str)

  def test_platform_describe_runtime_error_exits(self):
    """Verifies that `tpums platform describe` outputs to stderr and exits on RuntimeError."""
    with mock.patch.object(
        platform,
        "get_platform_info",
        side_effect=RuntimeError(
            "TPU runtime environment is not properly initialized"
        ),
    ):
      with mock.patch.object(sys, "stderr", new=io.StringIO()) as fake_err:
        with self.assertRaises(SystemExit) as cm:
          cli.run(["platform", "describe"])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn(
            "Error: TPU runtime environment is not properly initialized",
            fake_err.getvalue(),
        )

  def test_benchmark_list(self):
    """Verifies that `tpums benchmark list` outputs JSON list of tasks."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      cli.run(["benchmark", "list"])
      output = fake_out.getvalue()
      data = json.loads(output)
      self.assertIsInstance(data, list)
      tasks = [item["task"] for item in data]
      self.assertIn("gemm", tasks)
      self.assertIn("hbm", tasks)
      self.assertIn("all_reduce", tasks)
      self.assertIn("device_to_device", tasks)

  def test_benchmark_list_default_excludes_experimental(self):
    """Verifies default `tpums benchmark list` omits experimental benchmarks."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      cli.run(["benchmark", "list"])
    data = json.loads(fake_out.getvalue())
    tasks = [item["task"] for item in data]
    self.assertIn("gemm", tasks)
    self.assertNotIn("gemm_throttling", tasks)
    self.assertNotIn("gemm_generalized", tasks)
    for item in data:
      self.assertEqual(set(item.keys()), {"task"})

  def test_benchmark_list_include_experimental(self):
    """Verifies `--include_experimental` lists and tags experimental tasks."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      cli.run(["benchmark", "list", "--include_experimental"])
    data = json.loads(fake_out.getvalue())
    stability_by_task = {item["task"]: item["stability"] for item in data}
    self.assertEqual(stability_by_task["gemm"], "stable")
    self.assertEqual(stability_by_task["gemm_throttling"], "experimental")
    self.assertNotIn("gemm_generalized", stability_by_task)
    tasks = [item["task"] for item in data]
    self.assertEqual(tasks, sorted(tasks))

  def test_benchmark_run_parser_registers_experimental_tasks(self):
    """Verifies every benchmark, incl. experimental, parses under `run`."""
    parser = cli.create_parser()
    for name in registry.benchmark_registry.list_benchmark_names(
        include_experimental=True
    ):
      with self.subTest(name=name):
        args, _ = parser.parse_known_args(["benchmark", "run", name])
        self.assertEqual(args.task, name)
    # Aliases (e.g. `gemm_generalized` for `gemm`) are not `run` subcommands.
    with mock.patch.object(sys, "stderr", new=io.StringIO()):
      with self.assertRaises(SystemExit):
        parser.parse_known_args(["benchmark", "run", "gemm_generalized"])

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_hbm(self, mock_run_benchmarks):
    """Verifies that `tpums benchmark run hbm` parses args and calls runner."""
    cli.run([
        "benchmark",
        "run",
        "hbm",
        "--num_elements",
        "134217728",
        "--dtype",
        "bfloat16",
    ])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    tasks = kwargs["tasks"]
    self.assertEqual(len(tasks), 1)
    task_name, task_config = tasks[0]
    self.assertEqual(task_name, "hbm")
    self.assertEqual(task_config.num_elements, 134217728)
    self.assertEqual(task_config.dtype, "bfloat16")

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_gemm(self, mock_run_benchmarks):
    """Verifies that `tpums benchmark run gemm` parses args and calls runner."""
    cli.run(["benchmark", "run", "gemm", "-m", "1024", "-n", "512", "-k", "256"])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    tasks = kwargs["tasks"]
    self.assertEqual(len(tasks), 1)
    task_name, task_config = tasks[0]
    self.assertEqual(task_name, "gemm")
    self.assertEqual(task_config.m, 1024)
    self.assertEqual(task_config.n, 512)
    self.assertEqual(task_config.k, 256)

  _BENCHMARK_RUN_ENUM_CASES = (
      tuple(
          (
              f"all_reduce_{op.name.lower()}",
              "all_reduce",
              "--reduce_op",
              op.value,
              "reduce_op",
              op,
          )
          for op in collectives.ReduceOp
      )
      + tuple(
          (
              f"hbm_{op.name.lower()}",
              "hbm",
              "--op_type",
              op.value,
              "op_type",
              op,
          )
          for op in hbm.HBMKernelOp
      )
      + tuple(
          (
              f"device_to_device_{direction.name.lower()}",
              "device_to_device",
              "--direction",
              direction.value,
              "direction",
              direction,
          )
          for direction in device_to_device.TransferDirection
      )
  )

  @parameterized.named_parameters(*_BENCHMARK_RUN_ENUM_CASES)
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_existing_enum_types(
      self,
      task_name,
      flag_name,
      flag_val,
      attr_name,
      expected_enum_val,
      mock_run_benchmarks,
  ):
    """Verifies benchmark run accepts and coerces all existing enum flags.

    Checks that runner.run_benchmarks receives a task config with the
    correct enum type and value.
    """
    cli.run(["benchmark", "run", task_name, flag_name, flag_val])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    resolved_task, task_config = kwargs["tasks"][0]
    self.assertEqual(resolved_task, task_name)
    self.assertEqual(getattr(task_config, attr_name), expected_enum_val)
    self.assertIsInstance(
        getattr(task_config, attr_name), type(expected_enum_val)
    )

  @parameterized.named_parameters(
      ("all_reduce_invalid_op", "all_reduce", "--reduce_op", "invalid_op"),
      ("all_reduce_wrong_casing", "all_reduce", "--reduce_op", "SUM"),
      ("hbm_invalid_op", "hbm", "--op_type", "invalid_kernel"),
      ("hbm_wrong_casing", "hbm", "--op_type", "SCALE"),
      (
          "device_to_device_invalid_direction",
          "device_to_device",
          "--direction",
          "invalid_dir",
      ),
      (
          "device_to_device_wrong_casing",
          "device_to_device",
          "--direction",
          "BI",
      ),
  )
  def test_benchmark_run_invalid_enum_raises(
      self, task_name, flag_name, invalid_val
  ):
    """Verifies that non-canonical or invalid enum values are rejected."""
    with self.assertRaises(SystemExit):
      cli.run(["benchmark", "run", task_name, flag_name, invalid_val])

  def test_benchmark_run_gemm_help_excludes_dtype(self):
    """Verifies that `tpums benchmark run gemm --help` does not expose --dtype."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      with self.assertRaises(SystemExit) as cm:
        cli.run(["benchmark", "run", "gemm", "--help"])
      self.assertEqual(cm.exception.code, 0)
      help_text = fake_out.getvalue()
      self.assertIn("--in_dtype", help_text)
      self.assertIn("--out_dtype", help_text)
      self.assertNotIn("--dtype ", help_text)

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config(self, mock_run_benchmarks):
    """Verifies that `tpums benchmark run-config` calls runner.run_benchmarks."""
    fake_config = self.create_tempfile(content="""
benchmark:
  name: gemm
  params:
    warmup_tries: 1
    num_runs: 1
""")
    config_path = fake_config.full_path
    cli.run(
        ["benchmark", "run-config", config_path, "--output_dir", "test_out"]
    )
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertEqual(kwargs["output_dir"], "test_out")
    self.assertEqual(kwargs["config_path"], config_path)
    self.assertNotEmpty(kwargs["tasks"])

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_model_preset_sets_only_benchmark_fields(
      self, mock_run_benchmarks
  ):
    """Verifies run-config applies only the preset fields the benchmark defines."""
    fake_config = self.create_tempfile(content="""
benchmark:
  name: attention_flashed
  model_preset: LLM-200B
  params:
    head_dim: 64
""")
    cli.run(["benchmark", "run-config", fake_config.full_path])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    # LLM-200B also defines fields such as `layers` that AttentionParams lacks.
    self.assertEqual(
        kwargs["tasks"],
        [(
            "attention_flashed",
            attention.AttentionParams(
                seq_len=16384, num_q_heads=128, num_kv_heads=8, head_dim=64
            ),
        )],
    )

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_model_preset_keeps_unknown_params_error(
      self, mock_run_benchmarks
  ):
    """Verifies an unknown key in `params:` still raises with a model preset."""
    fake_config = self.create_tempfile(content="""
benchmark:
  name: attention_flashed
  model_preset: LLM-200B
  params:
    layers: 2
""")
    with self.assertRaisesRegex(TypeError, "unexpected keyword argument"):
      cli.run(["benchmark", "run-config", fake_config.full_path])
    mock_run_benchmarks.assert_not_called()

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_with_unknown_flags(self, mock_run_benchmarks):
    """Verifies that unknown flags (e.g. Borg infrastructure flags) are ignored."""
    fake_config = self.create_tempfile(content="""
benchmark:
  name: gemm
  params:
    warmup_tries: 1
    num_runs: 1
""")
    config_path = fake_config.full_path
    # Trailing unknown flags
    cli.run([
        "benchmark",
        "run-config",
        config_path,
        "--output_dir",
        "test_out",
        "--deepsea_wrap=1",
        "--unknown_flag=foo",
    ])
    mock_run_benchmarks.assert_called_once()

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_with_xla_flags_file_path(
      self, mock_run_benchmarks
  ):
    """Verifies that `benchmark run-config` passes xla_flags_file_path to runner."""
    fake_config = self.create_tempfile(content="""
benchmark:
  name: gemm
  params:
    warmup_tries: 1
    num_runs: 1
""")
    fake_flags = self.create_tempfile(content="gemm:\n  flags: []\n")
    config_path = fake_config.full_path
    cli.run([
        "benchmark",
        "run-config",
        config_path,
        "--xla_flags_file_path",
        fake_flags.full_path,
    ])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertEqual(kwargs["xla_flags_file_path"], fake_flags.full_path)

  @parameterized.named_parameters(
      (
          "negative_warmup_tries",
          """
benchmark:
  name: gemm
  params:
    warmup_tries: -1
""",
          "warmup_tries must be >= 0",
      ),
      (
          "zero_matrix_dim",
          """
benchmark:
  name: all_reduce
  params:
    matrix_dim: 0
""",
          "matrix_dim must be >= 1",
      ),
  )
  def test_benchmark_run_config_out_of_bounds_validation_raises(
      self, config_yaml, expected_error_msg
  ):
    """Verifies out-of-bounds parameters in YAML config raise ValueError."""
    fake_config = self.create_tempfile(content=config_yaml)
    with self.assertRaisesRegex(ValueError, expected_error_msg):
      cli.run(["benchmark", "run-config", fake_config.full_path])

  @parameterized.named_parameters(
      (
          "all_reduce_invalid_op",
          """
benchmark:
  name: all_reduce
  params:
    reduce_op: invalid_op
""",
          "Invalid reduce_op 'invalid_op'",
      ),
      (
          "all_reduce_wrong_casing",
          """
benchmark:
  name: all_reduce
  params:
    reduce_op: SUM
""",
          "Invalid reduce_op 'SUM'",
      ),
      (
          "hbm_invalid_op",
          """
benchmark:
  name: hbm
  params:
    op_type: invalid_kernel
""",
          "Invalid op_type 'invalid_kernel'",
      ),
      (
          "hbm_wrong_casing",
          """
benchmark:
  name: hbm
  params:
    op_type: SCALE
""",
          "Invalid op_type 'SCALE'",
      ),
      (
          "device_to_device_invalid_direction",
          """
benchmark:
  name: device_to_device
  params:
    direction: invalid_direction
""",
          "Invalid direction 'invalid_direction'",
      ),
      (
          "device_to_device_wrong_casing",
          """
benchmark:
  name: device_to_device
  params:
    direction: BI
""",
          "Invalid direction 'BI'",
      ),
      (
          "attention_invalid_mode",
          """
benchmark:
  name: attention_flashed
  params:
    mode: invalid_mode
""",
          "Invalid mode 'invalid_mode'",
      ),
      (
          "attention_wrong_casing",
          """
benchmark:
  name: attention_flashed
  params:
    mode: FWD
""",
          "Invalid mode 'FWD'",
      ),
  )
  def test_benchmark_run_config_invalid_enum_raises(
      self, config_yaml, expected_error_msg
  ):
    """Verifies that invalid enum values in YAML config raise ValueError."""
    fake_config = self.create_tempfile(content=config_yaml)
    with self.assertRaisesRegex(ValueError, expected_error_msg):
      cli.run(["benchmark", "run-config", fake_config.full_path])

  @parameterized.named_parameters(
      (
          "attention_unsupported_dtype",
          """
benchmark:
  name: attention_flashed
  params:
    dtype: float16
""",
          (
              r"^dtype: Unsupported dtype 'float16'\. Supported dtypes for"
              r" dtype: bfloat16, float32$"
          ),
      ),
      (
          "hbm_dtype_typo",
          """
benchmark:
  name: hbm
  params:
    dtype: bf16
""",
          (
              rf"^dtype: Invalid dtype 'bf16'\. Supported dtypes for dtype:"
              rf" {_BYTE_NUMERIC_DTYPE_NAMES}$"
          ),
      ),
      (
          "gemm_in_dtype_typo",
          """
benchmark:
  name: gemm
  params:
    in_dtype: fp8
""",
          (
              rf"^in_dtype: Invalid dtype 'fp8'\. Supported dtypes for"
              rf" in_dtype: {_GEMM_DTYPE_NAMES}$"
          ),
      ),
      (
          "hbm_64_bit_dtype",
          """
benchmark:
  name: hbm
  params:
    dtype: float64
""",
          "^dtype: JAX canonicalizes dtype 'float64' to 'float32'",
      ),
      (
          "gemm_64_bit_in_dtype",
          """
benchmark:
  name: gemm
  params:
    in_dtype: int64
""",
          "^in_dtype: JAX canonicalizes dtype 'int64' to 'int32'",
      ),
      (
          # One invalid sweep value aborts the whole run before any case runs.
          "all_reduce_sweep_with_one_unsupported_dtype",
          """
benchmark:
  name: all_reduce
  sweep:
    dtype: [bfloat16, complex64]
""",
          (
              rf"^dtype: Unsupported dtype 'complex64'\. Supported dtypes for"
              rf" dtype: {_BYTE_NUMERIC_DTYPE_NAMES}$"
          ),
      ),
  )
  @mock.patch.object(runner, "run_benchmarks", autospec=True)
  def test_benchmark_run_config_invalid_dtype_raises_before_running(
      self, config_yaml, expected_error_msg, mock_run_benchmarks
  ):
    """Verifies invalid dtypes in YAML fail at config load, before any run."""
    fake_config = self.create_tempfile(content=config_yaml)
    with jax.enable_x64(False), self.assertRaisesRegex(
        ValueError, expected_error_msg
    ):
      cli.run(["benchmark", "run-config", fake_config.full_path])
    mock_run_benchmarks.assert_not_called()

  @mock.patch.object(runner, "run_benchmarks", autospec=True)
  def test_benchmark_run_invalid_dtype_flag_raises_before_running(
      self, mock_run_benchmarks
  ):
    """Verifies an invalid `--dtype` CLI flag fails before any run."""
    with jax.enable_x64(False), self.assertRaisesRegex(
        ValueError, "^dtype: JAX canonicalizes dtype 'float64' to 'float32'"
    ):
      cli.run(["benchmark", "run", "hbm", "--dtype", "float64"])
    mock_run_benchmarks.assert_not_called()

  @parameterized.named_parameters(
      ("hbm_typo", "hbm", "--dtype", "bf16", _BYTE_NUMERIC_DTYPE_NAMES),
      ("gemm_in_dtype_typo", "gemm", "--in_dtype", "fp8", _GEMM_DTYPE_NAMES),
  )
  @mock.patch.object(runner, "run_benchmarks", autospec=True)
  def test_benchmark_run_invalid_dtype_choice_exits(
      self, task_name, flag_name, invalid_val, choices, mock_run_benchmarks
  ):
    """Verifies argparse rejects dtypes outside the field's allowed dtypes."""
    with mock.patch.object(sys, "stderr", new=io.StringIO()) as fake_err:
      with self.assertRaises(SystemExit) as cm:
        cli.run(["benchmark", "run", task_name, flag_name, invalid_val])
    self.assertEqual(cm.exception.code, 2)
    error = fake_err.getvalue()
    self.assertIn(f"argument {flag_name}: invalid choice:", error)
    self.assertIn(invalid_val, error)
    # Python versions differ in how argparse quotes the choices.
    self.assertIn(choices, error.replace("'", ""))
    mock_run_benchmarks.assert_not_called()

  def test_benchmark_run_help_lists_dtype_choices(self):
    """Verifies `--help` lists a dtype flag's allowed dtypes and default."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      with self.assertRaises(SystemExit):
        cli.run(["benchmark", "run", "hbm", "--help"])
    output = fake_out.getvalue()
    choices = _BYTE_NUMERIC_DTYPE_NAMES.replace(", ", ",")
    self.assertIn(f"--dtype {{{choices}}}", output)
    # Help text may wrap anywhere, so compare with normalized whitespace.
    self.assertIn("(default: bfloat16)", " ".join(output.split()))

  def test_dtype_flag_choices_match_allowed_dtypes(self):
    """Verifies every dtype flag's choices are its field's allowed_dtypes()."""
    cli.create_parser()  # Registers every benchmark.
    tasks = registry.benchmark_registry.list_benchmark_names(
        include_experimental=True, include_aliases=False
    )
    self.assertNotEmpty(tasks)
    for task_name in tasks:
      config_cls = registry.benchmark_registry.get_benchmark(task_name).Config
      parser = argparse.ArgumentParser()
      cli.add_dataclass_arguments(parser, config_cls)
      choices_by_dest = {
          action.dest: action.choices
          for action in parser._actions  # pylint: disable=protected-access
      }
      for field in dataclasses.fields(config_cls):
        if not base.is_dtype_field(field):
          continue
        with self.subTest(task=task_name, field=field.name):
          self.assertEqual(
              choices_by_dest[field.name],
              [d.value for d in config_cls.allowed_dtypes(field.name)],
          )

  @mock.patch.object(runner, "run_benchmarks", autospec=True)
  def test_benchmark_run_gemm_accepts_sub_byte_in_dtype(
      self, mock_run_benchmarks
  ):
    """Verifies gemm, which allows sub-byte dtypes, accepts `int4`."""
    cli.run(["benchmark", "run", "gemm", "--in_dtype", "int4"])
    ((_, task_config),) = mock_run_benchmarks.call_args.kwargs["tasks"]
    self.assertIs(task_config.in_dtype, dtypes.DType.INT4)

  _BENCHMARK_RUN_CONFIG_ENUM_CASES = (
      tuple(
          (
              f"all_reduce_{op.name.lower()}",
              f"""
benchmark:
  name: all_reduce
  params:
    reduce_op: {op.value}
""",
              "all_reduce",
              "reduce_op",
              op,
          )
          for op in collectives.ReduceOp
      )
      + tuple(
          (
              f"hbm_{op.name.lower()}",
              f"""
benchmark:
  name: hbm
  params:
    op_type: {op.value}
""",
              "hbm",
              "op_type",
              op,
          )
          for op in hbm.HBMKernelOp
      )
      + tuple(
          (
              f"device_to_device_{direction.name.lower()}",
              f"""
benchmark:
  name: device_to_device
  params:
    direction: {direction.value}
""",
              "device_to_device",
              "direction",
              direction,
          )
          for direction in device_to_device.TransferDirection
      )
      + tuple(
          (
              f"attention_flashed_{mode.name.lower()}",
              f"""
benchmark:
  name: attention_flashed
  params:
    mode: {mode.value}
""",
              "attention_flashed",
              "mode",
              mode,
          )
          for mode in attention.AttentionMode
      )
  )

  @parameterized.named_parameters(*_BENCHMARK_RUN_CONFIG_ENUM_CASES)
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_existing_enum_types(
      self,
      config_yaml,
      expected_task_name,
      attr_name,
      expected_enum_val,
      mock_run_benchmarks,
  ):
    """Verifies benchmark run accepts and coerces all existing enum flags.

    Checks that runner.run_benchmarks receives a task config with the
    correct enum type and value.
    """
    fake_config = self.create_tempfile(content=config_yaml)
    cli.run(["benchmark", "run-config", fake_config.full_path])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    task_name, task_config = kwargs["tasks"][0]
    self.assertEqual(task_name, expected_task_name)
    self.assertEqual(getattr(task_config, attr_name), expected_enum_val)
    self.assertIsInstance(
        getattr(task_config, attr_name), type(expected_enum_val)
    )

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_with_common_flags(self, mock_run_benchmarks):
    """Verifies that `benchmark run` passes output_dir and primitive xprof flags to runner."""
    cli.run([
        "benchmark",
        "run",
        "gemm",
        "--output_dir",
        "/tmp/custom_results",
        "--xprof_dir",
        "/tmp/custom_profile",
        "--xprof_timing",
        "-m",
        "128",
        "-n",
        "128",
        "-k",
        "128",
    ])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertEqual(kwargs["output_dir"], "/tmp/custom_results")
    self.assertTrue(kwargs["xprof_timing"])
    self.assertEqual(kwargs["xprof_dir"], "/tmp/custom_profile")

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_without_xprof_timing(self, mock_run_benchmarks):
    """Verifies that `benchmark run` without --xprof_timing passes default primitive flags."""
    cli.run([
        "benchmark",
        "run",
        "gemm",
        "-m",
        "128",
        "-n",
        "128",
        "-k",
        "128",
    ])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertFalse(kwargs["xprof_timing"])
    self.assertEqual(kwargs["xprof_dir"], "/tmp/tensorboard")

  @parameterized.named_parameters(
      ("flag_set", ["--standalone_host_init"], True),
      ("flag_omitted", [], False),
  )
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_standalone_host_init(
      self, extra_flags, expected, mock_run_benchmarks
  ):
    """Verifies that `benchmark run` forwards --standalone_host_init."""
    cli.run(
        ["benchmark", "run", "gemm", "-m", "128", "-n", "128", "-k", "128"]
        + extra_flags
    )
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertIs(kwargs["standalone_host_init"], expected)

  @parameterized.named_parameters(
      ("yaml_true", "  standalone_host_init: true\n", [], True),
      ("yaml_false", "  standalone_host_init: false\n", [], False),
      ("omitted", "", [], False),
      ("cli_flag", "", ["--standalone_host_init"], True),
      (
          "cli_flag_overrides_yaml_false",
          "  standalone_host_init: false\n",
          ["--standalone_host_init"],
          True,
      ),
  )
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_standalone_host_init(
      self, yaml_snippet, extra_flags, expected, mock_run_benchmarks
  ):
    """Verifies standalone_host_init resolution for benchmark run-config."""
    config_yaml = (
        "benchmark:\n"
        "  name: gemm\n"
        f"{yaml_snippet}"
        "  params:\n"
        "    warmup_tries: 1\n"
        "    num_runs: 1\n"
    )
    fake_config = self.create_tempfile(content=config_yaml)
    cli.run(["benchmark", "run-config", fake_config.full_path] + extra_flags)
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertIs(kwargs["standalone_host_init"], expected)
    # The `benchmark:`-level key must not leak into the benchmark Config
    # dataclass.
    _, task_config = kwargs["tasks"][0]
    self.assertFalse(hasattr(task_config, "standalone_host_init"))

  @parameterized.named_parameters(
      (
          "yaml_xprof_true",
          """
benchmark:
  name: gemm
  xprof_timing: true
  params:
    warmup_tries: 1
    num_runs: 1
""",
          [],
          True,
      ),
      (
          "yaml_xprof_false",
          """
benchmark:
  name: gemm
  xprof_timing: false
  params:
    warmup_tries: 1
    num_runs: 1
""",
          [],
          False,
      ),
      (
          "yaml_xprof_omitted",
          """
benchmark:
  name: gemm
  params:
    warmup_tries: 1
    num_runs: 1
""",
          [],
          False,
      ),
      (
          "cli_flag_ignored",
          """
benchmark:
  name: gemm
  params:
    warmup_tries: 1
    num_runs: 1
""",
          ["--xprof_timing"],
          False,
      ),
  )
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_xprof_timing(
      self,
      config_yaml,
      extra_flags,
      expected_xprof_timing,
      mock_run_benchmarks,
  ):
    """Verifies xprof_timing resolution for benchmark run-config."""
    fake_config = self.create_tempfile(content=config_yaml)
    cli.run(["benchmark", "run-config", fake_config.full_path] + extra_flags)
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertIs(kwargs["xprof_timing"], expected_xprof_timing)

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_xprof_timing_enabled(self, mock_run_benchmarks):
    """Verifies `benchmark run gemm --xprof_timing` passes xprof_timing=True."""
    cli.run(["benchmark", "run", "gemm", "--xprof_timing"])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertIs(kwargs["xprof_timing"], True)

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_xprof_timing_default(self, mock_run_benchmarks):
    """Verifies `benchmark run gemm` without flag passes xprof_timing=False."""
    cli.run(["benchmark", "run", "gemm"])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertIs(kwargs["xprof_timing"], False)

  @parameterized.named_parameters(
      ("dcn_all_reduce", "dcn_all_reduce"),
      ("dcn_all_to_all", "dcn_all_to_all"),
  )
  @mock.patch.object(os, "execvpe")
  def test_maybe_reexec_for_op_env_reexecs_when_env_differs(
      self, task_name, mock_execvpe
  ):
    """Verifies _maybe_reexec_for_op_env re-execs when op_flags.yaml env differs."""
    with mock.patch.dict(os.environ, {}, clear=True):
      cli._maybe_reexec_for_op_env([{"name": task_name}])  # pylint: disable=protected-access
    mock_execvpe.assert_called_once_with(
        sys.orig_argv[0],
        sys.orig_argv,
        {
            "GLIBC_TUNABLES": "glibc.pthread.rseq=0",
            cli._REEXEC_SENTINEL: "1",  # pylint: disable=protected-access
        },
    )

  @parameterized.named_parameters(
      ("no_op_env_all_reduce", "all_reduce", {}),
      ("no_op_env_gemm", "gemm", {}),
      (
          "already_matches_dcn_all_reduce",
          "dcn_all_reduce",
          {"GLIBC_TUNABLES": "glibc.pthread.rseq=0"},
      ),
      (
          "already_matches_dcn_all_to_all",
          "dcn_all_to_all",
          {"GLIBC_TUNABLES": "glibc.pthread.rseq=0"},
      ),
      (
          "sentinel_set_dcn_all_reduce",
          "dcn_all_reduce",
          {cli._REEXEC_SENTINEL: "1"},  # pylint: disable=protected-access
      ),
      (
          "sentinel_set_dcn_all_to_all",
          "dcn_all_to_all",
          {cli._REEXEC_SENTINEL: "1"},  # pylint: disable=protected-access
      ),
  )
  @mock.patch.object(os, "execvpe")
  def test_maybe_reexec_for_op_env_noop(
      self, task_name, initial_env, mock_execvpe
  ):
    """Verifies _maybe_reexec_for_op_env is a no-op when not needed."""
    with mock.patch.dict(os.environ, initial_env, clear=True):
      cli._maybe_reexec_for_op_env([{"name": task_name}])  # pylint: disable=protected-access
    mock_execvpe.assert_not_called()

  @parameterized.named_parameters(
      ("run_dcn_all_reduce", "run", "dcn_all_reduce"),
      ("run_config_dcn_all_reduce", "run-config", "dcn_all_reduce"),
      ("run_dcn_all_to_all", "run", "dcn_all_to_all"),
      ("run_config_dcn_all_to_all", "run-config", "dcn_all_to_all"),
  )
  @mock.patch.object(runner, "run_benchmarks")
  @mock.patch.object(cli, "_maybe_reexec_for_op_env")
  def test_run_invokes_maybe_reexec_before_run_benchmarks(
      self, action, task, mock_reexec, mock_run_benchmarks
  ):
    """Verifies cli.run calls _maybe_reexec_for_op_env before run_benchmarks."""
    calls = mock.Mock()
    calls.attach_mock(mock_reexec, "reexec")
    calls.attach_mock(mock_run_benchmarks, "run_benchmarks")
    if action == "run":
      cli.run(["benchmark", "run", task])
      mock_reexec.assert_called_once_with(
          [{"name": task}], None, tpu_version=None
      )
    else:
      fake_config = self.create_tempfile(
          content=f"benchmark:\n  name: {task}\n"
      )
      cli.run(["benchmark", "run-config", fake_config.full_path])
      mock_reexec.assert_called_once_with(
          [{"name": task}],
          None,
          config_path=fake_config.full_path,
          tpu_version=None,
      )
    self.assertEqual(
        [c[0] for c in calls.mock_calls], ["reexec", "run_benchmarks"]
    )

  @parameterized.named_parameters(
      ("gemm_generalized", "gemm_generalized"),
      ("hbm_bandwidth", "hbm_bandwidth"),
  )
  def test_benchmark_run_config_resolves_registered_aliases(self, alias_name):
    """Verifies run-config resolves aliases in op_flags without warnings."""
    fake_config = self.create_tempfile(
        content=f"benchmark:\n  name: {alias_name}\n"
    )
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(
            runner, "get_op_flags_and_env", wraps=runner.get_op_flags_and_env
        ) as mock_get_op_flags,
        mock.patch.object(
            runner, "run_benchmarks", autospec=True
        ) as mock_run_benchmarks,
        self.assertNoLogs(level="WARNING"),
    ):
      cli.run(["benchmark", "run-config", fake_config.full_path])

    mock_get_op_flags.assert_called_once_with(
        [{"name": alias_name}], xla_flags_file_path=None
    )
    mock_run_benchmarks.assert_called_once()
    task_names = [
        name for name, _ in mock_run_benchmarks.call_args.kwargs["tasks"]
    ]
    self.assertEqual(task_names, [alias_name])

  def test_maybe_reexec_for_op_env_resolves_registered_alias(self):
    """Verifies _maybe_reexec_for_op_env resolves aliases to canonical keys."""
    cli.create_parser()  # Ensures all benchmarks and aliases are registered.
    fake_flags = self.create_tempfile(
        content="gemm:\n  flags: []\n  env:\n    TEST_OP_ENV: '1'\n"
    )
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(os, "execvpe", autospec=True) as mock_execvpe,
        self.assertNoLogs(level="WARNING"),
    ):
      cli._maybe_reexec_for_op_env(  # pylint: disable=protected-access
          [{"name": "gemm_generalized"}],
          xla_flags_file_path=fake_flags.full_path,
      )

    mock_execvpe.assert_called_once_with(
        sys.orig_argv[0],
        sys.orig_argv,
        {
            "TEST_OP_ENV": "1",
            cli._REEXEC_SENTINEL: "1",  # pylint: disable=protected-access
        },
    )

  def test_benchmark_run_help_lists_tasks(self):
    """Verifies that `tpums benchmark run --help` lists supported benchmark tasks."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      with self.assertRaises(SystemExit) as cm:
        cli.run(["benchmark", "run", "--help"])
      self.assertEqual(cm.exception.code, 0)
      output = fake_out.getvalue()
      self.assertIn("Supported Tasks", output)
      self.assertIn("gemm", output)
      self.assertIn("all_reduce", output)
      self.assertIn("hbm", output)
      normalized = " ".join(output.split())
      self.assertIn("gemm Run gemm benchmark.", normalized)
      self.assertIn(
          "gemm_throttling [experimental] Run gemm_throttling benchmark.",
          normalized,
      )

  def test_benchmark_run_help_all_registered_tasks(self):
    """Verifies that `tpums benchmark run <task> --help` outputs parameter help for all tasks."""
    cli.create_parser()  # Loads all benchmarks regardless of test order.
    tasks = registry.benchmark_registry.list_benchmark_names(
        include_experimental=True, include_aliases=False
    )
    for task_name in tasks:
      with self.subTest(task=task_name):
        bench_cls = registry.benchmark_registry.get_benchmark(task_name)
        with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
          with self.assertRaises(SystemExit) as cm:
            cli.run(["benchmark", "run", task_name, "--help"])
          self.assertEqual(cm.exception.code, 0)
          output = fake_out.getvalue()
          self.assertIn(f"usage: tpums benchmark run {task_name}", output)
          self.assertIn(f"{bench_cls.Config.__name__} parameters:", output)
          for field in dataclasses.fields(bench_cls.Config):
            self.assertIn(f"--{field.name}", output)
            self.assertIn(
                "help",
                field.metadata,
                f"Field '{field.name}' in benchmark '{task_name}' is missing"
                " 'help' metadata.",
            )
            self.assertNotEmpty(
                field.metadata["help"],
                f"Field '{field.name}' in benchmark '{task_name}' has empty"
                " 'help' metadata.",
            )
            first_words = " ".join(field.metadata["help"].split()[:2])
            self.assertIn(
                first_words,
                output,
                f"Help text for parameter '{field.name}' in benchmark"
                f" '{task_name}' missing from help output.",
            )

  def test_all_registered_dtype_constraints_and_defaults_valid(self):
    """Verifies every registered Config's DTYPE_CONSTRAINTS and default dtypes."""
    tasks = registry.benchmark_registry.list_benchmark_names(
        include_experimental=True, include_aliases=False
    )
    for task_name in tasks:
      with self.subTest(task=task_name):
        config_cls = registry.benchmark_registry.get_benchmark(task_name).Config
        kwargs = (
            {"min_duration_s": 1.0}
            if issubclass(config_cls, config.SoakingExecutionParamsMixin)
            else {}
        )
        # __post_init__ -> _validate_dtypes checks that every DTYPE_CONSTRAINTS
        # key is a dtype_field() and every default dtype satisfies its
        # constraints.
        config_cls(**kwargs)

  @parameterized.named_parameters(
      ("true", "true", True),
      ("false", "false", False),
      ("mixed_case", "True", True),
      ("equals_form", "=true", True),
  )
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_boolean_flag(
      self, flag_value, expected, mock_run_benchmarks
  ):
    """Verifies boolean flags accept explicit true/false values."""
    if flag_value.startswith("="):
      argv = ["benchmark", "run", "gemm", f"--transpose_a{flag_value}"]
    else:
      argv = ["benchmark", "run", "gemm", "--transpose_a", flag_value]
    cli.run(argv)
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    _, task_config = kwargs["tasks"][0]
    self.assertIs(task_config.transpose_a, expected)

  @parameterized.named_parameters(
      ("invalid_token", ["--transpose_a", "maybe"]),
      # `yes` was accepted before this CL replaced simple_parsing; the narrower
      # true/false token set is intentional.
      ("legacy_yes_token", ["--transpose_a", "yes"]),
      # Bare `--transpose_a` no longer implies True; a value is now required.
      ("bare_flag", ["--transpose_a"]),
  )
  def test_benchmark_run_boolean_flag_rejected_values(self, extra_argv):
    """Verifies unsupported boolean values exit rather than silently pass."""
    with self.assertRaises(SystemExit):
      cli.run(["benchmark", "run", "gemm"] + extra_argv)

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_boolean_flag_defaults(self, mock_run_benchmarks):
    """Verifies omitted boolean flags keep their scalar dataclass defaults."""
    cli.run(["benchmark", "run", "gemm"])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    _, task_config = kwargs["tasks"][0]
    self.assertIs(task_config.transpose_a, False)
    self.assertIs(task_config.transpose_b, False)

  def test_boolean_flag_accepts_multiple_values(self):
    """Verifies booleans parse into a list for parameter sweeps.

    `parse_cli_configs` expands multi-element lists into a Cartesian product
    sweep; this test verifies the underlying argparse tokenization directly.
    """
    parser = cli.create_parser()
    args = parser.parse_args(
        ["benchmark", "run", "gemm", "--transpose_a", "true", "false"]
    )
    self.assertEqual(args.transpose_a, [True, False])

  def test_benchmark_run_boolean_flag_help(self):
    """Verifies boolean flags advertise their value form and default."""
    with mock.patch.object(sys, "stdout", new=io.StringIO()) as fake_out:
      with self.assertRaises(SystemExit):
        cli.run(["benchmark", "run", "gemm", "--help"])
      output = fake_out.getvalue()
      self.assertIn("--transpose_a {true,false}", output)
      self.assertIn("(default: False)", output)
      self.assertNotIn("--no-transpose_a", output)

  def test_invalid_command_exits(self):
    """Verifies that invalid subcommands raise SystemExit."""
    with self.assertRaises(SystemExit):
      cli.run(["invalid_command"])

  @parameterized.named_parameters(
      (
          "single_combination",
          ["benchmark", "run", "gemm", "-m", "512"],
          [("gemm", matmul.GemmParams(m=512))],
      ),
      (
          "gemm_int_and_bool_sweep",
          [
              "benchmark",
              "run",
              "gemm",
              "-m",
              "1024",
              "2048",
              "-n",
              "512",
              "1024",
              "--transpose_a",
              "true",
              "false",
          ],
          [
              ("gemm", matmul.GemmParams(m=1024, n=512, transpose_a=True)),
              ("gemm", matmul.GemmParams(m=1024, n=512, transpose_a=False)),
              ("gemm", matmul.GemmParams(m=1024, n=1024, transpose_a=True)),
              ("gemm", matmul.GemmParams(m=1024, n=1024, transpose_a=False)),
              ("gemm", matmul.GemmParams(m=2048, n=512, transpose_a=True)),
              ("gemm", matmul.GemmParams(m=2048, n=512, transpose_a=False)),
              ("gemm", matmul.GemmParams(m=2048, n=1024, transpose_a=True)),
              ("gemm", matmul.GemmParams(m=2048, n=1024, transpose_a=False)),
          ],
      ),
      (
          "all_reduce_int_and_enum_sweep",
          [
              "benchmark",
              "run",
              "all_reduce",
              "--reduce_op",
              "sum",
              "max",
              "--matrix_dim",
              "1024",
              "2048",
          ],
          [
              (
                  "all_reduce",
                  collectives.AllReduceParams(
                      matrix_dim=1024, reduce_op=collectives.ReduceOp.SUM
                  ),
              ),
              (
                  "all_reduce",
                  collectives.AllReduceParams(
                      matrix_dim=1024, reduce_op=collectives.ReduceOp.MAX
                  ),
              ),
              (
                  "all_reduce",
                  collectives.AllReduceParams(
                      matrix_dim=2048, reduce_op=collectives.ReduceOp.SUM
                  ),
              ),
              (
                  "all_reduce",
                  collectives.AllReduceParams(
                      matrix_dim=2048, reduce_op=collectives.ReduceOp.MAX
                  ),
              ),
          ],
      ),
      (
          "device_to_device_byte_size_and_enum_sweep",
          [
              "benchmark",
              "run",
              "device_to_device",
              "--direction",
              "uni",
              "bi",
              "--data_size",
              "512MiB",
              "1GiB",
          ],
          [
              (
                  "device_to_device",
                  device_to_device.DeviceToDeviceParams(
                      data_size="512MiB",
                      direction=device_to_device.TransferDirection.UNI,
                  ),
              ),
              (
                  "device_to_device",
                  device_to_device.DeviceToDeviceParams(
                      data_size="512MiB",
                      direction=device_to_device.TransferDirection.BI,
                  ),
              ),
              (
                  "device_to_device",
                  device_to_device.DeviceToDeviceParams(
                      data_size="1GiB",
                      direction=device_to_device.TransferDirection.UNI,
                  ),
              ),
              (
                  "device_to_device",
                  device_to_device.DeviceToDeviceParams(
                      data_size="1GiB",
                      direction=device_to_device.TransferDirection.BI,
                  ),
              ),
          ],
      ),
      (
          "hbm_int_and_str_sweep",
          [
              "benchmark",
              "run",
              "hbm",
              "--num_elements",
              "1024",
              "2048",
              "--dtype",
              "bfloat16",
              "float32",
          ],
          [
              (
                  "hbm",
                  hbm.HBMBandwidthParams(dtype="bfloat16", num_elements=1024),
              ),
              (
                  "hbm",
                  hbm.HBMBandwidthParams(dtype="bfloat16", num_elements=2048),
              ),
              (
                  "hbm",
                  hbm.HBMBandwidthParams(dtype="float32", num_elements=1024),
              ),
              (
                  "hbm",
                  hbm.HBMBandwidthParams(dtype="float32", num_elements=2048),
              ),
          ],
      ),
  )
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_parameter_sweep(
      self, argv, expected_tasks, mock_run_benchmarks
  ):
    """Verifies `benchmark run` expands single and multi-value flags."""
    cli.run(argv)
    mock_run_benchmarks.assert_called_once()
    self.assertEqual(
        mock_run_benchmarks.call_args.kwargs["tasks"], expected_tasks
    )

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_sweep_validates_bounds_on_all_combinations(
      self, mock_run_benchmarks
  ):
    """Verifies `benchmark run` raises ValueError if any swept value violates bounds."""
    with self.assertRaisesRegex(ValueError, "m must be >= 1"):
      cli.run(["benchmark", "run", "gemm", "-m", "1024", "0"])
    mock_run_benchmarks.assert_not_called()

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_byte_size_without_unit_reports_hint(
      self, mock_run_benchmarks
  ):
    """Verifies a unitless --data_size fails with the ByteSize hint, not argparse's."""
    with self.assertRaisesRegex(ValueError, r"data_size: .*write '4096B'"):
      cli.run(["benchmark", "run", "device_to_device", "--data_size", "4096"])
    mock_run_benchmarks.assert_not_called()

  @parameterized.named_parameters(
      ("measured_device_or_first", "measured_device_or_first"),
      ("local_slowest_device", "local_slowest_device"),
      ("local_slowest_per_step", "local_slowest_per_step"),
      ("global_slowest_per_step", "global_slowest_per_step"),
  )
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_config_with_xprof_device_timing_aggregation(
      self, device_timing_aggregation, mock_run_benchmarks
  ):
    """Verifies that xprof_device_timing_aggregation in YAML is forwarded to runner.run_benchmarks."""
    fake_config = self.create_tempfile(content=f"""
benchmark:
  name: gemm_throttling
  xprof_timing: true
  xprof_device_timing_aggregation: {device_timing_aggregation}
  params:
    warmup_tries: 1
    min_duration_s: 1.0
""")
    cli.run(["benchmark", "run-config", fake_config.full_path])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertEqual(
        kwargs["xprof_device_timing_aggregation"], device_timing_aggregation
    )

  @parameterized.named_parameters(
      ("measured_device_or_first", "measured_device_or_first"),
      ("local_slowest_device", "local_slowest_device"),
      ("local_slowest_per_step", "local_slowest_per_step"),
      ("global_slowest_per_step", "global_slowest_per_step"),
  )
  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_xprof_device_timing_aggregation(
      self, device_timing_aggregation, mock_run_benchmarks
  ):
    """Verifies that --xprof_device_timing_aggregation on benchmark run is forwarded."""
    cli.run([
        "benchmark",
        "run",
        "gemm",
        f"--xprof_device_timing_aggregation={device_timing_aggregation}",
    ])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertEqual(
        kwargs["xprof_device_timing_aggregation"], device_timing_aggregation
    )

  @mock.patch.object(runner, "run_benchmarks")
  def test_benchmark_run_tpu_version_forwarded(self, mock_run_benchmarks):
    """Verifies --tpu_version is forwarded to runner.run_benchmarks."""
    cli.run([
        "benchmark",
        "run",
        "gemm",
        "--tpu_version",
        "tpu7x",
        "-m",
        "1024",
    ])
    mock_run_benchmarks.assert_called_once()
    _, kwargs = mock_run_benchmarks.call_args
    self.assertEqual(kwargs["tpu_version"], "tpu7x")
    _, task_config = kwargs["tasks"][0]
    self.assertEqual(task_config.m, 1024)


if __name__ == "__main__":
  absltest.main()
