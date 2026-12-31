"""Unit tests for config.py."""

import dataclasses
import os
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks.benchmarks import benchmark_loader
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import config
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import csv_loader
from accelerator_microbenchmarks.core import registry


# Config path prefixes (relative to `configs/`) excluded from the generic config
# checks below.
_EXCLUDED_CONFIG_PREFIXES: tuple[str, ...] = ()


def _find_all_benchmark_configs() -> list[tuple[str, str]]:
  """Discovers all benchmark YAML config files packaged in test runfiles or repo."""
  configs_dir = os.path.normpath(
      os.path.join(os.path.dirname(__file__), "..", "..", "configs")
  )
  if not os.path.isdir(configs_dir):
    raise FileNotFoundError(f"Benchmark configs not found at {configs_dir}.")

  discovered = []
  for root, _, files in os.walk(configs_dir):
    for f in sorted(files):
      if not f.endswith(".yaml") or "op_flags" in f:
        continue
      full_path = os.path.join(root, f)
      rel_path = os.path.relpath(full_path, configs_dir)
      if rel_path.replace(os.sep, "/").startswith(_EXCLUDED_CONFIG_PREFIXES):
        continue
      test_name = rel_path.translate(
          str.maketrans(dict.fromkeys(f"{os.sep}.-", "_"))
      )
      discovered.append((test_name, full_path))
  return sorted(discovered, key=lambda x: x[0])


class ConfigTest(parameterized.TestCase):
  """Unit tests for config.py."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    benchmark_loader.load_all_benchmarks()

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.TemporaryDirectory()

  def tearDown(self):
    self.test_dir.cleanup()
    super().tearDown()

  def test_expand_sweep_no_sweep(self):
    """Simple expansion without sweeps."""
    base_params = {"a": 1, "b": 2}
    expanded = config.expand_sweep(base_params, None)

    self.assertLen(expanded, 1)
    self.assertEqual(expanded[0], {"a": 1, "b": 2})

  def test_expand_sweep_sweep_list(self):
    """Sweeps with explicit lists of values."""
    base_params = {"a": 1}
    sweep_spec = {"b": [2, 3]}
    expanded = config.expand_sweep(base_params, sweep_spec)

    self.assertLen(expanded, 2)
    self.assertEqual(expanded[0], {"a": 1, "b": 2})
    self.assertEqual(expanded[1], {"a": 1, "b": 3})

  def test_expand_sweep_range_multiplier(self):
    """Sweeps with range using multiplier."""
    base_params = {"a": 1}
    sweep_spec = {"b": {"start": 2, "end": 8, "multiplier": 2}}
    expanded = config.expand_sweep(base_params, sweep_spec)

    # b will be [2, 4, 8]
    self.assertLen(expanded, 3)
    self.assertEqual(expanded[0], {"a": 1, "b": 2})
    self.assertEqual(expanded[1], {"a": 1, "b": 4})
    self.assertEqual(expanded[2], {"a": 1, "b": 8})

  def test_expand_sweep_range_increase_by(self):
    """Sweeps with range using increase_by."""
    base_params = {"a": 1}
    sweep_spec = {"b": {"start": 2, "end": 5, "increase_by": 1}}
    expanded = config.expand_sweep(base_params, sweep_spec)

    # b will be [2, 3, 4, 5]
    self.assertLen(expanded, 4)
    self.assertEqual(expanded[0], {"a": 1, "b": 2})
    self.assertEqual(expanded[1], {"a": 1, "b": 3})
    self.assertEqual(expanded[2], {"a": 1, "b": 4})
    self.assertEqual(expanded[3], {"a": 1, "b": 5})

  def test_expand_sweep_range_start_greater_than_end_raises_error(self):
    """Verifies that range sweep with start > end raises ValueError."""
    base_params = {"a": 1}
    sweep_spec = {"b": {"start": 5, "end": 2}}
    with self.assertRaises(ValueError) as ctx:
      config.expand_sweep(base_params, sweep_spec)
    self.assertIn("start (5) > end (2)", str(ctx.exception))

    # Also verify that start == end is valid and does not raise
    valid_sweep = {"b": {"start": 5, "end": 5}}
    expanded = config.expand_sweep(base_params, valid_sweep)
    self.assertLen(expanded, 1)
    self.assertEqual(expanded[0], {"a": 1, "b": 5})

  @parameterized.named_parameters(
      ("multiplier", {"start": "16MiB", "end": "4GiB", "multiplier": 4}),
      ("increase_by", {"start": "1KiB", "end": "4KiB", "increase_by": 1}),
  )
  def test_expand_sweep_range_non_numeric_bounds_raises_error(self, spec):
    """Verifies range bounds must be numbers; other values are listed."""
    with self.assertRaisesRegex(ValueError, "needs numeric start/end"):
      config.expand_sweep({}, {"data_size": spec})

  def test_expand_sweep_combinatorial_explosion(self):
    """Capping combinations to prevent explosion."""
    base_params = {}
    sweep_spec = {
        "a": list(range(10)),
        "b": list(range(10)),
        "c": list(range(20)),
    }
    # Total combinations = 10 * 10 * 20 = 2000
    # Capped at 1000
    expanded = config.expand_sweep(base_params, sweep_spec)
    self.assertLen(expanded, 1000)

  @mock.patch.object(csv_loader, "load_cases_from_csv", spec_set=True)
  def test_load_config_with_sweeps(self, mock_load_csv):
    """Test loading a single-benchmark config with sweeps."""
    del mock_load_csv
    yaml_content = """
benchmark:
  name: all_reduce
  params:
    param1: 100
  sweep:
    param2: [1, 2]
"""
    config_path = os.path.join(self.test_dir.name, "config_sweep.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    expanded = config.load_config(config_path)

    self.assertLen(expanded, 2)
    self.assertEqual(expanded[0]["name"], "all_reduce")
    self.assertEqual(expanded[0]["param1"], 100)
    self.assertEqual(expanded[0]["param2"], 1)

    self.assertEqual(expanded[1]["name"], "all_reduce")
    self.assertEqual(expanded[1]["param2"], 2)

  def test_load_config_with_model_preset(self):
    """Verifies a model preset supplies only the fields the benchmark defines."""
    yaml_content = """
benchmark:
  name: transformer_layer_moe
  model_preset: LLM-36B
"""
    config_path = os.path.join(self.test_dir.name, "config_model_preset.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    expanded = config.load_config(config_path)

    # LLM-36B also defines fields such as `layers`, which
    # TransformerLayerParams lacks.
    self.assertEqual(
        expanded, [{"name": "transformer_layer_moe", "model_dim": 7168}]
    )

  @mock.patch.object(csv_loader, "load_cases_from_csv", spec_set=True)
  def test_load_config_with_cases_from_csv(self, mock_load_csv):
    """Test loading a config with external cases from CSV."""
    mock_load_csv.return_value = [
        {"m": 128, "n": 128, "k": 128},
        {"m": 256, "n": 256, "k": 256},
    ]
    yaml_content = """
benchmark:
  name: gemm
  params:
    in_dtype: float32
  cases_from_csv: shapes.csv
"""
    config_path = os.path.join(self.test_dir.name, "config_csv.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    expanded = config.load_config(config_path)

    self.assertLen(expanded, 2)
    self.assertEqual(expanded[0]["name"], "gemm")
    self.assertEqual(expanded[0]["in_dtype"], "float32")
    self.assertEqual(expanded[0]["m"], 128)
    self.assertEqual(expanded[1]["name"], "gemm")
    self.assertEqual(expanded[1]["m"], 256)

  def test_load_config_missing_benchmark_raises_error(self):
    """Verifies that missing benchmark task name raises ValueError."""
    yaml_content = """
warmup_tries: 2
num_runs: 10
"""
    config_path = os.path.join(self.test_dir.name, "config_missing.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("must define a 'benchmark:' mapping", str(ctx.exception))

  def test_load_config_with_cases(self):
    """Test loading a config with explicit cases list."""
    yaml_content = """
benchmark:
  name: gemm
  params:
    warmup_tries: 2
    in_dtype: bfloat16
  cases:
    - m: 4096
      n: 4096
      k: 4096
    - m: 8192
      n: 8192
      k: 8192
"""
    config_path = os.path.join(self.test_dir.name, "config_cases.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    expanded = config.load_config(config_path)

    self.assertLen(expanded, 2)
    self.assertEqual(expanded[0]["name"], "gemm")
    self.assertEqual(expanded[0]["warmup_tries"], 2)
    self.assertEqual(expanded[0]["in_dtype"], "bfloat16")
    self.assertEqual(expanded[0]["m"], 4096)
    self.assertEqual(expanded[0]["n"], 4096)
    self.assertEqual(expanded[0]["k"], 4096)

    self.assertEqual(expanded[1]["name"], "gemm")
    self.assertEqual(expanded[1]["warmup_tries"], 2)
    self.assertEqual(expanded[1]["in_dtype"], "bfloat16")
    self.assertEqual(expanded[1]["m"], 8192)
    self.assertEqual(expanded[1]["n"], 8192)
    self.assertEqual(expanded[1]["k"], 8192)

  def test_load_config_cases_not_a_list_raises_error(self):
    """Verifies that non-list cases raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  cases: "not_a_list"
"""
    config_path = os.path.join(self.test_dir.name, "config_cases_invalid.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("to be a list", str(ctx.exception))

  def test_load_config_cases_item_not_a_dict_raises_error(self):
    """Verifies that non-dict items in cases raise ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  cases:
    - "not_a_dict"
"""
    config_path = os.path.join(
        self.test_dir.name, "config_cases_item_invalid.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("to be a dict", str(ctx.exception))

  def test_load_config_four_stage_precedence(self):
    """Verifies deterministic 4-stage parameter precedence.

    Stage 1: Model Preset (LLM-36B defaults)
    Stage 2: params: (baseline & explicit overrides over preset)
    Stage 3: cases: (per-case parameter overrides)
    Stage 4: sweep: (Cartesian product variations across resolved cases)
    """
    yaml_content = """
benchmark:
  name: attention_flashed
  model_preset: LLM-36B
  params:
    warmup_tries: 2
    num_runs: 5
    dtype: bfloat16
    seq_len: 4096
  cases:
    - head_dim: 64
    - head_dim: 256
  sweep:
    causal: [true, false]
"""
    config_path = os.path.join(self.test_dir.name, "config_precedence.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    expanded = config.load_config(config_path)

    # 2 cases * 2 sweep choices = 4 total configurations
    self.assertLen(expanded, 4)

    # Point 0: Case 0 (head_dim=64), causal=True
    self.assertEqual(expanded[0]["name"], "attention_flashed")
    self.assertEqual(expanded[0]["num_q_heads"], 56)  # Stage 1: from LLM-36B
    self.assertEqual(
        expanded[0]["seq_len"], 4096
    )  # Stage 2: params override (was 8192)
    self.assertEqual(expanded[0]["warmup_tries"], 2)  # Stage 2: params
    self.assertEqual(
        expanded[0]["head_dim"], 64
    )  # Stage 3: case 0 override (was 128)
    self.assertIs(expanded[0]["causal"], True)  # Stage 4: sweep

    # Point 1: Case 0 (head_dim=64), causal=False
    self.assertEqual(expanded[1]["head_dim"], 64)
    self.assertIs(expanded[1]["causal"], False)

    # Point 2: Case 1 (head_dim=256), causal=True
    self.assertEqual(expanded[2]["head_dim"], 256)  # Stage 3: case 1 override
    self.assertIs(expanded[2]["causal"], True)

    # Point 3: Case 1 (head_dim=256), causal=False
    self.assertEqual(expanded[3]["head_dim"], 256)
    self.assertIs(expanded[3]["causal"], False)

  def test_load_config_mutual_exclusion_cases_and_cases_from_csv_raises_error(
      self,
  ):
    """Verifies that specifying both cases and cases_from_csv raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  cases:
    - m: 1024
  cases_from_csv: shapes.csv
"""
    config_path = os.path.join(self.test_dir.name, "config_mutual_excl.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn(
        "cannot specify both 'cases' and 'cases_from_csv'", str(ctx.exception)
    )

  @parameterized.named_parameters(
      (
          "reserved_key",
          """
benchmark:
  name: gemm
  sweep:
    name: [gemm_a, gemm_b]
""",
          "reserved key(s)",
          None,
      ),
      (
          "params_collision",
          """
benchmark:
  name: gemm
  params:
    m: 1024
  sweep:
    m: [1024, 2048]
""",
          "collide with keys in 'params'",
          None,
      ),
      (
          "cases_collision",
          """
benchmark:
  name: gemm
  cases:
    - m: 1024
      n: 512
  sweep:
    m: [1024, 2048]
""",
          "collide with keys in 'cases'",
          None,
      ),
      (
          "cases_from_csv_collision",
          """
benchmark:
  name: gemm
  cases_from_csv: shapes.csv
  sweep:
    m: [1024, 2048]
""",
          "collide with keys in 'cases_from_csv'",
          [{"m": 1024, "n": 1024}],
      ),
  )
  def test_load_config_sweep_key_collision_raises_error(
      self, yaml_content, expected_error_msg, mock_csv_cases
  ):
    """Verifies sweep key collisions raise ValueError."""
    config_path = os.path.join(self.test_dir.name, "config_collision.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with mock.patch.object(
        csv_loader,
        "load_cases_from_csv",
        spec_set=True,
        return_value=mock_csv_cases or [],
    ):
      with self.assertRaises(ValueError) as ctx:
        config.load_config(config_path)
    self.assertIn(expected_error_msg, str(ctx.exception))

  def test_load_config_sweep_overrides_model_preset(self):
    """Verifies that sweep can override and sweep parameters defined in model_preset."""
    yaml_content = """
benchmark:
  name: attention_flashed
  model_preset: LLM-36B
  params:
    warmup_tries: 2
    num_runs: 5
    dtype: bfloat16
  sweep:
    seq_len: [2048, 4096]
"""
    config_path = os.path.join(
        self.test_dir.name, "config_sweep_model_preset.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    expanded = config.load_config(config_path)
    self.assertLen(expanded, 2)
    self.assertEqual(expanded[0]["seq_len"], 2048)
    self.assertEqual(expanded[1]["seq_len"], 4096)
    # Ensure other model preset defaults are preserved
    self.assertEqual(expanded[0]["head_dim"], 128)
    self.assertEqual(expanded[1]["head_dim"], 128)

  def test_load_config_model_preset_keeps_unknown_params_key(self):
    """Verifies only preset fields are filtered, not keys written in `params:`."""
    yaml_content = """
benchmark:
  name: attention_flashed
  model_preset: LLM-36B
  params:
    head_dim: 64
    not_a_field: 1
"""
    config_path = os.path.join(self.test_dir.name, "config_preset_fields.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    expanded = config.load_config(config_path)

    self.assertEqual(
        expanded,
        [{
            "name": "attention_flashed",
            "seq_len": 8192,
            "num_q_heads": 56,
            "num_kv_heads": 56,
            "head_dim": 64,
            "not_a_field": 1,
        }],
    )

  def test_load_config_model_preset_without_matching_field_raises_error(self):
    """Verifies a preset that sets no field of the benchmark raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  model_preset: LLM-36B
  params:
    m: 2
"""
    config_path = os.path.join(self.test_dir.name, "config_preset_unused.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaisesRegex(
        ValueError,
        "Model preset 'LLM-36B' sets no parameter of benchmark 'gemm'; remove"
        " 'model_preset:'",
    ):
      config.load_config(config_path)

  def test_load_config_model_preset_unregistered_benchmark_raises_error(self):
    """Verifies a preset on an unregistered benchmark raises KeyError."""
    yaml_content = """
benchmark:
  name: not_a_benchmark
  model_preset: LLM-36B
"""
    config_path = os.path.join(
        self.test_dir.name, "config_preset_unregistered.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaisesRegex(KeyError, "'not_a_benchmark' not found"):
      config.load_config(config_path)

  def test_load_config_unrecognized_key_in_benchmark_raises_error(self):
    """Verifies that unrecognized keys directly under benchmark raise ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  warmup_tries: 2
"""
    config_path = os.path.join(
        self.test_dir.name, "config_unrecognized_key.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn(
        "Unrecognized key(s) in 'benchmark' mapping", str(ctx.exception)
    )
    self.assertIn(
        "Baseline execution parameters should be placed under 'params:'",
        str(ctx.exception),
    )

  def test_load_config_unknown_model_preset_raises_error(self):
    """Verifies that an unknown model preset raises ValueError."""
    yaml_content = """
benchmark:
  name: swiglu
  model_preset: NONEXISTENT_MODEL
"""
    config_path = os.path.join(
        self.test_dir.name, "config_unknown_model_preset.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn(
        "Unknown model preset 'NONEXISTENT_MODEL'", str(ctx.exception)
    )

  def test_benchmark_key_enum(self):
    """Verifies all BenchmarkKey enum values."""
    self.assertEqual(config.BenchmarkKey.NAME, "name")
    self.assertEqual(config.BenchmarkKey.MODEL_PRESET, "model_preset")
    self.assertEqual(config.BenchmarkKey.PARAMS, "params")
    self.assertEqual(config.BenchmarkKey.CASES, "cases")
    self.assertEqual(config.BenchmarkKey.CASES_FROM_CSV, "cases_from_csv")
    self.assertEqual(config.BenchmarkKey.SWEEP, "sweep")
    self.assertEqual(config.BenchmarkKey.XPROF_TIMING, "xprof_timing")
    self.assertEqual(
        config.BenchmarkKey.XPROF_DEVICE_TIMING_AGGREGATION,
        "xprof_device_timing_aggregation",
    )
    self.assertEqual(
        config.BenchmarkKey.STANDALONE_HOST_INIT, "standalone_host_init"
    )
    self.assertEqual(
        {k.value for k in config.BenchmarkKey},
        {
            "name",
            "model_preset",
            "params",
            "cases",
            "cases_from_csv",
            "sweep",
            "xprof_timing",
            "xprof_device_timing_aggregation",
            "standalone_host_init",
        },
    )

  def test_load_config_params_not_a_dict_raises_error(self):
    """Verifies that non-dict params raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  params: "not_a_dict"
"""
    config_path = os.path.join(
        self.test_dir.name, "config_params_not_dict.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("Expected 'params' in benchmark", str(ctx.exception))
    self.assertIn("to be a dict", str(ctx.exception))

  def test_load_config_params_reserved_key_raises_error(self):
    """Verifies that params containing reserved keys raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  params:
    sweep:
      m: [1024]
"""
    config_path = os.path.join(
        self.test_dir.name, "config_params_reserved.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("reserved key(s)", str(ctx.exception))

  def test_load_config_sweep_invalid_type_raises_error(self):
    """Verifies that non-dict sweep raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  sweep: "not_a_dict"
"""
    config_path = os.path.join(
        self.test_dir.name, "config_sweep_invalid_type.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("Expected 'sweep' in benchmark", str(ctx.exception))
    self.assertIn("to be a non-empty dict", str(ctx.exception))

  def test_load_config_sweep_empty_mapping_raises_error(self):
    """Verifies that empty sweep mapping raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm
  sweep: {}
"""
    config_path = os.path.join(self.test_dir.name, "config_sweep_empty.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("Expected 'sweep' in benchmark", str(ctx.exception))
    self.assertIn("to be a non-empty dict", str(ctx.exception))

  @parameterized.named_parameters(
      ("true", "xprof_timing: true\n", True),
      ("false", "xprof_timing: false\n", False),
      ("omitted", "", None),
  )
  def test_load_config_root_xprof_timing_extracted(
      self, xprof_snippet, expected
  ):
    """Verifies that root xprof_timing is extracted into base params."""
    yaml_content = (
        "benchmark:\n"
        "  name: gemm\n"
        f"{'  ' + xprof_snippet if xprof_snippet else ''}"
        "  params:\n"
        "    warmup_tries: 1\n"
    )
    config_path = os.path.join(self.test_dir.name, "config_xprof.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)
    expanded = config.load_config(config_path)
    self.assertNotEmpty(expanded)
    self.assertEqual(expanded[0].get("xprof_timing"), expected)

  @parameterized.named_parameters(
      ("in_params", "params:\n  xprof_timing: true\n"),
      ("in_sweep", "sweep:\n  xprof_timing: [true, false]\n"),
      ("in_cases", "cases:\n  - m: 1024\n    xprof_timing: true\n"),
  )
  def test_load_config_xprof_timing_reserved_key_raises_error(self, snippet):
    """Verifies reserved key xprof_timing in config sections raises error."""
    yaml_content = "benchmark:\n  name: gemm\n" + "".join(
        f"  {line}\n" for line in snippet.splitlines()
    )
    config_path = os.path.join(
        self.test_dir.name, "config_reserved_xprof_timing.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("reserved key(s)", str(ctx.exception))
    self.assertIn("xprof_timing", str(ctx.exception))

  @parameterized.named_parameters(
      ("string_false", '"false"'),
      ("string_true", '"true"'),
      ("integer", "1"),
  )
  def test_load_config_xprof_timing_non_bool_raises_error(self, value):
    """Verifies non-bool xprof_timing at benchmark root raises ValueError."""
    yaml_content = f"""
benchmark:
  name: gemm
  xprof_timing: {value}
  params:
    m: 1024
"""
    config_path = os.path.join(
        self.test_dir.name, "config_invalid_xprof_timing.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("Expected 'xprof_timing' in benchmark", str(ctx.exception))
    self.assertIn("to be a bool", str(ctx.exception))

  @parameterized.named_parameters(
      ("true", "benchmark:\n  name: gemm\n  standalone_host_init: true\n", True),
      (
          "false",
          "benchmark:\n  name: gemm\n  standalone_host_init: false\n",
          False,
      ),
      ("omitted", "benchmark:\n  name: gemm\n", None),
  )
  def test_load_config_benchmark_level_standalone_host_init_extracted(
      self, yaml_content, expected
  ):
    """Verifies `benchmark:`-level standalone_host_init lands in base params."""
    config_path = os.path.join(self.test_dir.name, "config_standalone_host.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)
    expanded = config.load_config(config_path)
    self.assertNotEmpty(expanded)
    self.assertEqual(expanded[0].get("standalone_host_init"), expected)

  @parameterized.named_parameters(
      ("in_params", "params:\n  standalone_host_init: true\n"),
      ("in_sweep", "sweep:\n  standalone_host_init: [true, false]\n"),
  )
  def test_load_config_standalone_host_init_reserved_key_raises_error(
      self, snippet
  ):
    """Verifies reserved key standalone_host_init in config sections raises."""
    yaml_content = "benchmark:\n  name: gemm\n" + "".join(
        f"  {line}\n" for line in snippet.splitlines()
    )
    config_path = os.path.join(
        self.test_dir.name, "config_reserved_standalone_host.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn("reserved key(s)", str(ctx.exception))
    self.assertIn("standalone_host_init", str(ctx.exception))

  @parameterized.named_parameters(
      ("string_true", '"true"'),
      ("integer", "1"),
  )
  def test_load_config_standalone_host_init_non_bool_raises_error(
      self, value
  ):
    """Verifies non-bool `benchmark:`-level standalone_host_init raises."""
    yaml_content = f"""
benchmark:
  name: gemm
  standalone_host_init: {value}
  params:
    m: 1024
"""
    config_path = os.path.join(
        self.test_dir.name, "config_invalid_standalone_host.yaml"
    )
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)

    with self.assertRaises(ValueError) as ctx:
      config.load_config(config_path)
    self.assertIn(
        "Expected 'standalone_host_init' in benchmark", str(ctx.exception)
    )
    self.assertIn("to be a bool", str(ctx.exception))

  @parameterized.named_parameters(_find_all_benchmark_configs())
  def test_all_configs_load_successfully(self, config_path):
    """Verifies that every YAML config loads and expands successfully."""
    real_load_csv = csv_loader.load_cases_from_csv

    def _load_csv_for_test(csv_path):
      if not os.path.exists(csv_path) and not csv_path.startswith(
          ("http://", "https://")
      ):
        rel_resolved = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..", csv_path)
        )
        if os.path.exists(rel_resolved):
          return real_load_csv(rel_resolved)
      return real_load_csv(csv_path)

    with mock.patch.object(
        csv_loader, "load_cases_from_csv", side_effect=_load_csv_for_test
    ):
      expanded = config.load_config(config_path)
    self.assertNotEmpty(expanded)
    for item in expanded:
      self.assertIn("name", item)
      params = dict(item)
      name = params.pop("name")
      params.pop("xprof_timing", None)
      params.pop("xprof_device_timing_aggregation", None)
      bench_cls = registry.benchmark_registry.get_benchmark(name)
      bench_cls.Config(**params)

  @parameterized.named_parameters(
      (
          "measured_device_or_first",
          "xprof_device_timing_aggregation: measured_device_or_first\n",
          "measured_device_or_first",
      ),
      (
          "local_slowest_device",
          "xprof_device_timing_aggregation: local_slowest_device\n",
          "local_slowest_device",
      ),
      (
          "local_slowest_per_step",
          "xprof_device_timing_aggregation: local_slowest_per_step\n",
          "local_slowest_per_step",
      ),
      (
          "global_slowest_per_step",
          "xprof_device_timing_aggregation: global_slowest_per_step\n",
          "global_slowest_per_step",
      ),
      ("omitted", "", None),
  )
  def test_load_config_xprof_device_timing_aggregation(
      self, mode_snippet, expected
  ):
    """Verifies that root xprof_device_timing_aggregation is validated and extracted."""
    yaml_content = (
        "benchmark:\n"
        "  name: gemm_generalized\n"
        f"{'  ' + mode_snippet if mode_snippet else ''}"
        "  params:\n"
        "    warmup_tries: 1\n"
    )
    config_path = os.path.join(self.test_dir.name, "config_xprof_mode.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)
    expanded = config.load_config(config_path)
    self.assertEqual(
        expanded[0].get("xprof_device_timing_aggregation"), expected
    )

  def test_load_config_invalid_xprof_device_timing_aggregation_raises(self):
    """Verifies invalid xprof_device_timing_aggregation raises ValueError."""
    yaml_content = """
benchmark:
  name: gemm_generalized
  xprof_device_timing_aggregation: bogus_mode
  params:
    m: 1024
"""
    config_path = os.path.join(self.test_dir.name, "config_bad_xprof_mode.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
      f.write(yaml_content)
    with self.assertRaises(ValueError):
      config.load_config(config_path)

  def test_soaking_execution_params_mixin_validation(self):
    """Verifies soaking mixin defaults, pulse-field isolation, and bounds."""

    @dataclasses.dataclass
    class DummySoakParams(
        config.SoakingExecutionParamsMixin, base.BaseBenchmarkParams
    ):
      pass

    default_cfg = DummySoakParams(min_duration_s=120.0)
    self.assertEqual(default_cfg.min_duration_s, 120.0)
    self.assertEqual(default_cfg.samples_per_run, 25)
    soak_fields = {f.name for f in dataclasses.fields(DummySoakParams)}
    self.assertNotIn("num_cycles", soak_fields)
    self.assertNotIn("idle_s", soak_fields)
    self.assertNotIn("num_cycles", dataclasses.asdict(default_cfg))
    self.assertNotIn("idle_s", dataclasses.asdict(default_cfg))

    valid_cfg = DummySoakParams(samples_per_run=10, min_duration_s=60.0)
    self.assertEqual(valid_cfg.samples_per_run, 10)
    self.assertEqual(valid_cfg.min_duration_s, 60.0)

    with self.assertRaisesRegex(
        ValueError, "min_duration_s must be > 0.0 for soaking benchmarks."
    ):
      DummySoakParams()

    with self.assertRaisesRegex(
        ValueError, "min_duration_s must be > 0.0 for soaking benchmarks."
    ):
      DummySoakParams(min_duration_s=0.0)

    with self.assertRaisesRegex(ValueError, "samples_per_run must be >= 1"):
      DummySoakParams(min_duration_s=10.0, samples_per_run=0)

  def test_pulse_execution_params_mixin_validation(self):
    """Verifies pulse mixin defaults, field isolation, and bounds."""

    @dataclasses.dataclass
    class DummyPulseParams(
        config.PulseExecutionParamsMixin, base.BaseBenchmarkParams
    ):
      pass

    pulse_default = DummyPulseParams()
    self.assertEqual(pulse_default.num_cycles, 10)
    self.assertEqual(pulse_default.idle_s, 0.05)
    self.assertEqual(pulse_default.min_duration_s, 0.0)
    pulse_fields = {f.name for f in dataclasses.fields(DummyPulseParams)}
    self.assertNotIn("samples_per_run", pulse_fields)
    self.assertNotIn("samples_per_run", dataclasses.asdict(pulse_default))

    two_cycles_with_soak = DummyPulseParams(num_cycles=2, min_duration_s=5.0)
    self.assertEqual(two_cycles_with_soak.num_cycles, 2)
    self.assertEqual(two_cycles_with_soak.min_duration_s, 5.0)

    with self.assertRaisesRegex(ValueError, "num_cycles must be >= 2"):
      DummyPulseParams(num_cycles=1, min_duration_s=0.0)

    with self.assertRaisesRegex(ValueError, "num_cycles must be >= 2"):
      DummyPulseParams(min_duration_s=10.0, num_cycles=1)

    with self.assertRaisesRegex(ValueError, "idle_s must be >= 0.0"):
      DummyPulseParams(min_duration_s=10.0, idle_s=-0.1)

  def test_collective_configs_xprof_device_timing_aggregation(self):
    """Verifies collective configs set global_slowest_per_step on multi-host ICI, local_slowest_per_step on DCN all-reduce and all-gather, and None on single-host ICI."""
    configs_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "configs")
    )
    tpu7x_collectives = (
        "all_gather.yaml",
        "all_reduce.yaml",
        "all_to_all.yaml",
        "reduce_scatter.yaml",
    )
    v6e_collectives = (
        "all_gather.yaml",
        "all_reduce.yaml",
        "all_to_all.yaml",
        "reduce_scatter.yaml",
    )
    suites = (
        (
            "tpu7x",
            ("2x2x2", "2x2x4", "2x4x4", "4x4x4"),
            tpu7x_collectives,
            constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
        ("tpu7x", ("2x2x1",), tpu7x_collectives, None),
        (
            "tpu7x",
            ("2x2x1",),
            ("dcn_all_reduce.yaml", "dcn_all_gather.yaml"),
            constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP,
        ),
        (
            "v6e",
            ("2x4", "4x4", "4x8", "8x8", "8x16", "16x16"),
            v6e_collectives,
            constants.XprofDeviceTimingAggregation.GLOBAL_SLOWEST_PER_STEP,
        ),
        ("v6e", ("2x2",), v6e_collectives, None),
        (
            "v6e",
            ("2x2",),
            ("dcn_all_reduce.yaml",),
            constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP,
        ),
    )
    for platform_dir, topologies, filenames, expected_mode in suites:
      for topo in topologies:
        for filename in filenames:
          path = os.path.join(configs_root, platform_dir, topo, filename)
          expanded = config.load_config(path)
          self.assertNotEmpty(expanded, f"Empty config at {path}")
          for task in expanded:
            self.assertEqual(
                task.get("xprof_device_timing_aggregation"),
                expected_mode,
                "Expected"
                f" xprof_device_timing_aggregation={expected_mode!r} in"
                f" {platform_dir}/{topo}/{filename}",
            )

  def test_dcn_all_gather_config_enables_xprof_local_slowest_per_step(self):
    """Verifies dcn_all_gather config uses xprof_timing + local_slowest."""
    config_path = os.path.normpath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "configs",
            "tpu7x",
            "2x2x1",
            "dcn_all_gather.yaml",
        )
    )
    expanded = config.load_config(config_path)
    self.assertNotEmpty(expanded)
    for task in expanded:
      self.assertTrue(task.get("xprof_timing"))
      self.assertEqual(
          task.get("xprof_device_timing_aggregation"),
          constants.XprofDeviceTimingAggregation.LOCAL_SLOWEST_PER_STEP,
      )
      self.assertEqual(task.get("min_duration_s", 0.0), 0.0)


if __name__ == "__main__":
  absltest.main()
