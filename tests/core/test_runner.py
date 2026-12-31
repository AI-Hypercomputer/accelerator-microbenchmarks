"""Unit tests for the benchmark execution runner (runner.py)."""

import io
import os
import sys
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks.benchmarks import benchmark_loader
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import platform
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import runner
from accelerator_microbenchmarks.core import system
import yaml


class TestRunner(parameterized.TestCase):
  """Unit tests for runner.py."""

  def setUp(self):
    super().setUp()
    self.orig_environ = dict(os.environ)
    # Clear relevant env vars to ensure clean test state
    os.environ.pop("LIBTPU_INIT_ARGS", None)
    self.temp_dir = tempfile.TemporaryDirectory()
    self.flags_file_path = os.path.join(
        self.temp_dir.name, "test_op_flags.yaml"
    )

    # Create a dummy op_flags.yaml
    self.test_flags = {
        "test_op_flags_only": {
            "flags": [
                "--flag_a=true",
                "--flag_b=123",
            ],
        },
        "test_op_dict": {
            "flags": ["--flag_c=false"],
            "env": {
                "SOME_ENV_VAR": "some_value",
                "ANOTHER_VAR": "456",
            },
        },
        "all_reduce": {
            "flags": [
                "--mapped_flag=true",
            ],
        },
    }
    with open(self.flags_file_path, "w") as f:
      yaml.dump(self.test_flags, f)

  def tearDown(self):
    # Restore original environment
    os.environ.clear()
    os.environ.update(self.orig_environ)
    self.temp_dir.cleanup()
    super().tearDown()

  def test_set_xla_flags_no_configs(self):
    with self.assertRaises(ValueError):
      runner.set_xla_flags([], self.flags_file_path)

  def test_set_xla_flags_no_name(self):
    with self.assertRaises(KeyError):
      runner.set_xla_flags([{"matrix_dim": 512}], self.flags_file_path)

  def test_set_xla_flags_multiple_benchmarks(self):
    with self.assertRaisesRegex(ValueError, "Multiple benchmarks in config"):
      runner.set_xla_flags(
          [{"name": "benchmark_1"}, {"name": "benchmark_2"}],
          self.flags_file_path,
      )

  def test_set_xla_flags_flags_only_config(self):
    runner.set_xla_flags([{"name": "test_op_flags_only"}], self.flags_file_path)
    self.assertEqual(
        os.environ.get("LIBTPU_INIT_ARGS"), "--flag_a=true --flag_b=123"
    )

  def test_set_xla_flags_preserves_existing_libtpu_init_args(self):
    os.environ["LIBTPU_INIT_ARGS"] = "--existing_flag=true"
    runner.set_xla_flags([{"name": "test_op_flags_only"}], self.flags_file_path)
    self.assertEqual(
        os.environ.get("LIBTPU_INIT_ARGS"),
        "--flag_a=true --flag_b=123 --existing_flag=true",
    )

  def test_set_xla_flags_existing_libtpu_init_args_takes_precedence(self):
    os.environ["LIBTPU_INIT_ARGS"] = "--flag_a=false"
    runner.set_xla_flags([{"name": "test_op_flags_only"}], self.flags_file_path)
    self.assertEqual(
        os.environ.get("LIBTPU_INIT_ARGS"),
        "--flag_a=false --flag_b=123",
    )

  def test_set_xla_flags_dict_config(self):
    runner.set_xla_flags([{"name": "test_op_dict"}], self.flags_file_path)
    self.assertEqual(os.environ.get("LIBTPU_INIT_ARGS"), "--flag_c=false")
    self.assertEqual(os.environ.get("SOME_ENV_VAR"), "some_value")
    self.assertEqual(os.environ.get("ANOTHER_VAR"), "456")

  def test_set_xla_flags_direct_name(self):
    # all_reduce should directly match all_reduce flags
    runner.set_xla_flags([{"name": "all_reduce"}], self.flags_file_path)
    self.assertEqual(os.environ.get("LIBTPU_INIT_ARGS"), "--mapped_flag=true")

  def test_set_xla_flags_unmatched_name(self):
    runner.set_xla_flags([{"name": "unknown_op"}], self.flags_file_path)
    self.assertNotIn("LIBTPU_INIT_ARGS", os.environ)

  def test_set_xla_flags_missing_file(self):
    with self.assertRaises(FileNotFoundError):
      runner.set_xla_flags(
          [{"name": "test_op_flags_only"}], "non_existent_file.yaml"
      )
    self.assertNotIn("LIBTPU_INIT_ARGS", os.environ)

  def test_validate_op_flags_yaml_files(self):
    """Validates all op_flags YAML files using get_op_flags_and_env."""
    repo_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
    op_flags_files = [
        "src/accelerator_microbenchmarks/op_flags.yaml",
    ]
    for rel_path in op_flags_files:
      flags_path = os.path.join(repo_root, rel_path)
      with open(flags_path, "r") as f:
        op_flags = yaml.safe_load(f)
      for op_name in op_flags:
        flags, _ = runner.get_op_flags_and_env(
            [{"name": op_name}], xla_flags_file_path=flags_path
        )
        self.assertNotEmpty(flags)

  def test_op_flags_yaml_keys_match_benchmark_registry(self):
    """Verifies op_flags.yaml keys match registered benchmarks."""
    benchmark_loader.load_all_benchmarks()
    repo_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
    flags_path = os.path.join(
        repo_root, "src/accelerator_microbenchmarks/op_flags.yaml"
    )
    with open(flags_path, "r", encoding="utf-8") as f:
      op_flags = yaml.safe_load(f)
    self.assertIsInstance(op_flags, dict)

    reg = registry.benchmark_registry
    primary = set(reg.list_benchmark_names(include_experimental=True))
    stable = set(reg.list_benchmark_names(include_experimental=False))
    aliases = (
        set(
            reg.list_benchmark_names(
                include_experimental=True, include_aliases=True
            )
        )
        - primary
    )

    stale_keys = sorted(set(op_flags) - primary)
    self.assertEmpty(
        stale_keys, f"op_flags.yaml has unregistered/alias keys: {stale_keys}"
    )
    missing_stable = sorted(stable - set(op_flags))
    self.assertEmpty(
        missing_stable,
        f"Stable benchmarks missing from op_flags.yaml: {missing_stable}",
    )

    for alias in sorted(aliases):
      canonical = reg.resolve_name(alias)
      if canonical in op_flags:
        with self.subTest(alias=alias, canonical=canonical):
          with self.assertNoLogs(level="WARNING"):
            alias_res = runner.get_op_flags_and_env([{"name": alias}], None)
            canon_res = runner.get_op_flags_and_env([{"name": canonical}], None)
          self.assertNotEmpty(alias_res[0])
          self.assertEqual(alias_res, canon_res)

  @parameterized.named_parameters(
      ("unknown_op", "unknown_op", "unknown_op"),
      ("missing_alias", "gemm_generalized", "gemm"),
  )
  def test_get_op_flags_and_env_warns_on_missing_benchmark(
      self, benchmark_name, expected_name
  ):
    """Verifies missing op_flags entries log a warning."""
    benchmark_loader.load_all_benchmarks()
    with self.assertLogs(level="WARNING") as log_ctx:
      result = runner.get_op_flags_and_env(
          [{"name": benchmark_name}], self.flags_file_path
      )
    self.assertEqual(result, ([], {}))
    logged = "\n".join(log_ctx.output)
    self.assertIn(self.flags_file_path, logged)
    self.assertIn(f"'{expected_name}'", logged)

  def test_set_xla_flags_host_to_device(self):
    """Verifies that this fix does not break the original google3 path."""
    runner.set_xla_flags([{"name": "host_to_device"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS")
    self.assertIsNotNone(init_args)
    self.assertIn("--xla_tpu_dvfs_p_state=7", init_args)
    self.assertEqual(os.environ.get("TPU_PREMAPPED_BUFFER_SIZE"), "68719476736")
    self.assertEqual(
        os.environ.get("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
        "68719476736",
    )

  def test_get_op_flags_and_env_mapped_and_empty(self):
    """Verifies name mapping and empty/unknown benchmark handling."""
    flags_list, env_dict = runner.get_op_flags_and_env(
        [{"name": "reduce_scatter"}], None
    )
    self.assertIn(
        "--xla_tpu_enable_sparse_core_reduce_scatter_v2=true", flags_list
    )
    self.assertEqual(env_dict, {})

    self.assertEqual(
        runner.get_op_flags_and_env([{"name": ""}], self.flags_file_path),
        ([], {}),
    )
    self.assertEqual(
        runner.get_op_flags_and_env(
            [{"name": "unknown_op"}], self.flags_file_path
        ),
        ([], {}),
    )

  def test_get_op_flags_and_env_format_mismatch(self):
    """Verifies that get_op_flags_and_env raises ValueError on format mismatches."""
    bad_yaml_path = os.path.join(self.temp_dir.name, "bad_op_flags.yaml")
    invalid_cases = [
        (yaml.dump(["--not-a-dict"]), "expected a dict"),
        (yaml.dump({"all_reduce": ["--legacy-list-flag"]}), "expected a dict"),
        (yaml.dump({"all_reduce": {"flags": [], "bad": 1}}), "Unexpected keys"),
        (yaml.dump({"all_reduce": {"flags": "--str"}}), "Invalid 'flags'"),
        (yaml.dump({"all_reduce": {"env": ["FOO=BAR"]}}), "Invalid 'env'"),
        ("all_reduce:\n  flags: [\n", "Invalid YAML syntax"),
    ]
    for content, expected_err in invalid_cases:
      with open(bad_yaml_path, "w") as f:
        f.write(content)
      with self.assertRaisesRegex(ValueError, expected_err):
        runner.get_op_flags_and_env([{"name": "all_reduce"}], bad_yaml_path)

  def test_set_xla_flags_all_reduce(self):
    """Verifies that all_reduce maps to all_reduce flags in op_flags.yaml."""
    runner.set_xla_flags([{"name": "all_reduce"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS")
    self.assertIsNotNone(init_args)
    self.assertIn("--xla_jf_debug_level=3", init_args)

  def test_set_xla_flags_dcn_all_reduce(self):
    """Verifies dcn_all_reduce resolves unified flags and env in op_flags.yaml."""
    os.environ.pop("LIBTPU_INIT_ARGS", None)
    os.environ.pop("GLIBC_TUNABLES", None)
    runner.set_xla_flags([{"name": "dcn_all_reduce"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS", "")
    self.assertIn("--xla_tpu_use_enhanced_launch_barrier=false", init_args)
    self.assertIn("--enable_megascale_profiler=false", init_args)
    self.assertIn(
        "--megascale_grpc_premap_memory_bytes=137438953472", init_args
    )
    self.assertEqual(os.environ.get("GLIBC_TUNABLES"), "glibc.pthread.rseq=0")

  def test_set_xla_flags_dcn_all_gather(self):
    """Verifies dcn_all_gather resolves unified flags and env in op_flags.yaml."""
    os.environ.pop("LIBTPU_INIT_ARGS", None)
    os.environ.pop("GLIBC_TUNABLES", None)
    runner.set_xla_flags([{"name": "dcn_all_gather"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS", "")
    self.assertIn("--xla_tpu_use_enhanced_launch_barrier=false", init_args)
    self.assertIn("--megascale_max_reduction_shard_size=16777216", init_args)
    self.assertIn(
        "--megascale_grpc_premap_memory_bytes=137438953472", init_args
    )
    self.assertIn("--enable_megascale_profiler=false", init_args)
    self.assertEqual(os.environ.get("GLIBC_TUNABLES"), "glibc.pthread.rseq=0")

  def test_set_xla_flags_dcn_all_to_all(self):
    """Verifies dcn_all_to_all resolves tuned flags and env in op_flags.yaml."""
    os.environ.pop("LIBTPU_INIT_ARGS", None)
    os.environ.pop("GLIBC_TUNABLES", None)
    runner.set_xla_flags([{"name": "dcn_all_to_all"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS", "")
    expected_flags = (
        "--xla_tpu_enable_async_all_to_all=true",
        "--megascale_max_reduction_shard_size=8388608",
        "--megascale_grpc_premap_memory_bytes=137438953472",
        "--megascale_grpc_dynamic_lb_max_outstanding_bytes=67108864",
        "--megascale_enable_grpc_xprof_profiler=false",
        "--megascale_grpc_enable_xor_tracer=false",
        "--megascale_grpc_enable_numa_aware_transmit=false",
        "--xla_tpu_use_enhanced_launch_barrier=true",
        "--megascale_grpc_num_channels=8",
        "--megascale_grpc_dynamic_lb=true",
    )
    for flag in expected_flags:
      self.assertIn(flag, init_args)
    self.assertNotIn("--megascale_chunk_size", init_args)
    self.assertEqual(os.environ.get("GLIBC_TUNABLES"), "glibc.pthread.rseq=0")

  def test_set_xla_flags_default_path_google3(self):
    """Verifies that set_xla_flags resolves canonical benchmark names."""
    os.environ.pop("LIBTPU_INIT_ARGS", None)
    runner.set_xla_flags([{"name": "gemm"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS")
    self.assertIsNotNone(init_args)
    self.assertIn("--xla_tpu_vmem_scavenging_mode=NONE", init_args)

    os.environ.pop("LIBTPU_INIT_ARGS", None)
    runner.set_xla_flags([{"name": "hbm"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS")
    self.assertIsNotNone(init_args)
    self.assertIn("--xla_jf_bounds_check=false", init_args)

    os.environ.pop("LIBTPU_INIT_ARGS", None)
    runner.set_xla_flags([{"name": "reduce_scatter"}], None)
    init_args = os.environ.get("LIBTPU_INIT_ARGS")
    self.assertIsNotNone(init_args)
    self.assertIn("--xla_tpu_enable_reduce_scatter_offload_tracing=true", init_args)
    self.assertIn(
        "--xla_tpu_enable_sparse_core_hierarchical_reduce_scatter=true",
        init_args,
    )
    self.assertIn(
        "--xla_tpu_enable_reduce_scatter_span_buffer_utilization_optimization"
        "=true",
        init_args,
    )
    self.assertIn(
        "--xla_tpu_enable_3d_reduce_scatter_decomposer=false", init_args
    )

  def test_set_xla_flags_copybara_path(self):
    """Verifies that set_xla_flags works with the path used post-copybara."""
    copybara_flags_path = os.path.join(
        os.path.dirname(runner.__file__), "..", "op_flags.yaml"
    )
    runner.set_xla_flags([{"name": "all_reduce"}], copybara_flags_path)
    init_args = os.environ.get("LIBTPU_INIT_ARGS")
    self.assertIsNotNone(init_args)
    self.assertIn("--xla_jf_debug_level=3", init_args)

  def test_init_jax_distributed(self):
    with mock.patch.object(runner.jax.distributed, "initialize") as mock_init:
      runner.init_jax_distributed()
      mock_init.assert_called_once()

  def test_init_jax_distributed_skips_coordinator_for_standalone_host(self):
    with mock.patch.object(runner.jax.distributed, "initialize") as mock_init:
      runner.init_jax_distributed(distributed=False)
      mock_init.assert_not_called()

  def test_init_jax_distributed_propagates_devices_error(self):
    with (
        mock.patch.object(runner.jax.distributed, "initialize", autospec=True),
        mock.patch.object(
            runner.jax,
            "devices",
            autospec=True,
            side_effect=RuntimeError("coordinator timeout"),
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, "coordinator timeout"):
        runner.init_jax_distributed()

  # Fake registry for the standalone-init tests: `requires_ici` per name.
  _FAKE_REQUIRES_ICI = {
      "gemm": False,
      "hbm": False,
      "all_reduce": True,
      "device_to_device": True,
  }

  def _fake_get_benchmark(self, name):
    return mock.MagicMock(
        requires_ici=self._FAKE_REQUIRES_ICI[name], __name__=name
    )

  def _run_benchmarks_with_stages_mocked(self, task_names, **kwargs):
    """Runs run_benchmarks for `task_names` with TPU-touching stages mocked.

    Returns the ordered list of init stages invoked and the captured stdout.
    """
    calls = []
    params = base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    with mock.patch.object(
        runner, "set_xla_flags", side_effect=lambda *a, **k: calls.append("xla")
    ), mock.patch.object(
        runner.standalone_host,
        "configure_standalone_host",
        side_effect=lambda: calls.append("standalone_host"),
    ), mock.patch.object(
        runner,
        "init_jax_distributed",
        side_effect=lambda **kw: calls.append(
            "jax" if kw.get("distributed", True) else "jax_local"
        ),
    ), mock.patch.object(
        runner.platform,
        "get_platform_info",
        return_value=mock.MagicMock(tpu_type=system.TpuVersion.TPU7X),
    ), mock.patch.object(
        runner.system, "get_hardware_spec"
    ), mock.patch.object(
        runner.benchmark_loader, "load_all_benchmarks"
    ), mock.patch.object(
        runner.registry.benchmark_registry,
        "get_benchmark",
        side_effect=self._fake_get_benchmark,
    ), mock.patch.object(
        runner.report, "report_results"
    ), mock.patch.object(
        sys, "stdout", new=io.StringIO()
    ) as fake_out:
      runner.run_benchmarks(
          tasks=[(name, params) for name in task_names],
          output_dir=self.temp_dir.name,
          **kwargs,
      )
    return calls, fake_out.getvalue()

  def test_run_benchmarks_standalone_host_init_off_by_default(self):
    """Without the flag, standalone host configuration is never applied."""
    calls, _ = self._run_benchmarks_with_stages_mocked(["gemm"])
    self.assertEqual(calls, ["xla", "jax"])

  def test_run_benchmarks_standalone_host_init_order(self):
    """Standalone host env is applied after op_flags and before JAX init."""
    calls, _ = self._run_benchmarks_with_stages_mocked(
        ["gemm", "hbm"], standalone_host_init=True
    )
    self.assertEqual(calls, ["xla", "standalone_host", "jax_local"])

  def test_run_benchmarks_standalone_host_init_rejects_requires_ici(self):
    """Benchmarks with `requires_ici` raise before any TPU init is touched."""
    with self.assertRaises(ValueError) as ctx:
      self._run_benchmarks_with_stages_mocked(
          ["gemm", "device_to_device", "all_reduce"], standalone_host_init=True
      )
    message = str(ctx.exception)
    self.assertIn(
        "standalone_host_init is not supported for"
        " ['all_reduce', 'device_to_device']",
        message,
    )
    self.assertIn("inter-device (ICI)", message)
    self.assertNotIn("gemm", message)

  def test_run_benchmarks_standalone_host_init_raises_before_configure(self):
    """The ValueError fires before configure_standalone_host and JAX init."""
    calls = []
    params = base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    with mock.patch.object(
        runner, "set_xla_flags", side_effect=lambda *a, **k: calls.append("xla")
    ), mock.patch.object(
        runner.standalone_host,
        "configure_standalone_host",
        side_effect=lambda: calls.append("standalone_host"),
    ), mock.patch.object(
        runner,
        "init_jax_distributed",
        side_effect=lambda **kw: calls.append("jax"),
    ), mock.patch.object(
        runner.benchmark_loader, "load_all_benchmarks"
    ), mock.patch.object(
        runner.registry.benchmark_registry,
        "get_benchmark",
        side_effect=self._fake_get_benchmark,
    ):
      with self.assertRaises(ValueError):
        runner.run_benchmarks(
            tasks=[("all_reduce", params)],
            output_dir=self.temp_dir.name,
            standalone_host_init=True,
        )
    self.assertEqual(calls, ["xla"])

  def test_requires_ici_defaults_to_true_on_base_benchmark(self):
    """Fail-closed: a benchmark that does not opt out is treated as needing ICI."""

    class _Unmarked(base.BaseBenchmark):

      def run_op(self, *args, **kwargs):
        return None

    class _OptedOut(base.BaseBenchmark):
      requires_ici = False

      def run_op(self, *args, **kwargs):
        return None

    self.assertTrue(base.BaseBenchmark.requires_ici)
    self.assertTrue(_Unmarked.requires_ici)
    self.assertFalse(_OptedOut.requires_ici)

  def test_run_benchmarks(self):
    """Verifies that run_benchmarks executes typed benchmark tasks."""
    dummy_params = base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    mock_platform = platform.PlatformInfo(
        tpu_type=system.TpuVersion.TPU7X,
        topology="2x2x1",
        total_devices=4,
        local_devices=4,
        process_count=1,
        process_index=0,
        slice_count=1,
        slice_index=0,
        python_version="3.11.0",
        jax_version="0.4.30",
        jaxlib_version="0.4.30",
        libtpu_version="0.1.dev20240101",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.object(
          runner.benchmark_loader, "load_all_benchmarks"
      ) as mock_load_all:
        with mock.patch.object(runner, "set_xla_flags") as mock_set_xla:
          with mock.patch.object(
              runner, "init_jax_distributed"
          ) as mock_init_jax:
            with mock.patch.object(
                runner.platform, "get_platform_info", return_value=mock_platform
            ):
              with mock.patch.object(runner, "export_to_mlcompass"):
                with mock.patch.object(
                    runner.registry.benchmark_registry, "get_benchmark"
                ) as mock_get_benchmark:
                  mock_bench_instance = mock.MagicMock()
                  mock_metadata = base.BenchmarkMetadata(
                      benchmark_name="dummy",
                      test_name="dummy_test",
                      start_time="now",
                      end_time="then",
                      params={},
                      platform_info=mock_platform,
                      hardware_spec=system.TPU7X_HARDWARE_SPEC,
                  )
                  mock_bench_instance.run.return_value = base.BenchmarkResult(
                      metadata=mock_metadata,
                      metrics={"avg_ms": 1.0},
                      timings=base.BenchmarkTimings(
                          wall_clock=base.WallClockTimings(durations_ms=[1.0])
                      ),
                  )
                  mock_bench_instance.get_run_identifier.return_value = "run_1"
                  mock_bench_cls = mock.MagicMock(
                      return_value=mock_bench_instance,
                      __name__="MockBenchmark",
                  )
                  mock_get_benchmark.return_value = mock_bench_cls

                  results = runner.run_benchmarks(
                      tasks=[("dummy", dummy_params)],
                      output_dir=tmpdir,
                  )
                  self.assertEqual(len(results), 1)
                  self.assertTrue(
                      os.path.exists(os.path.join(tmpdir, "summary.csv"))
                  )
                  self.assertTrue(
                      os.path.exists(os.path.join(tmpdir, "detailed.json"))
                  )
                  mock_load_all.assert_called_once()
                  mock_set_xla.assert_called_once_with(
                      [{"name": "dummy"}], xla_flags_file_path=None
                  )
                  mock_get_benchmark.assert_called_once_with(
                      "dummy", generation="tpu7x"
                  )
                  mock_init_jax.assert_called_once()
                  mock_bench_instance.run.assert_called_once()

  def test_run_benchmarks_with_xprof(self):
    dummy_params = base.BaseBenchmarkParams(
        warmup_tries=1,
        num_runs=1,
    )
    mock_platform = platform.PlatformInfo(
        tpu_type=system.TpuVersion.V6E,
        topology="2x4",
        total_devices=8,
        local_devices=8,
        process_count=1,
        process_index=0,
        slice_count=1,
        slice_index=0,
        python_version="3.11.0",
        jax_version="0.4.30",
        jaxlib_version="0.4.30",
        libtpu_version="0.1.dev20240101",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.object(runner, "set_xla_flags"):
        with mock.patch.object(runner, "init_jax_distributed"):
          with mock.patch.object(
              runner.platform, "get_platform_info", return_value=mock_platform
          ):
            with mock.patch.object(runner, "export_to_mlcompass") as mock_export:
              with mock.patch.object(
                  runner.registry.benchmark_registry, "get_benchmark"
              ) as mock_get_benchmark:
                mock_bench_instance = mock.MagicMock()
                mock_metadata = base.BenchmarkMetadata(
                    benchmark_name="dummy",
                    test_name="dummy_test",
                    start_time="now",
                    end_time="then",
                    params={},
                    platform_info=mock_platform,
                    hardware_spec=system.V6E_HARDWARE_SPEC,
                )
                mock_bench_instance.run.return_value = base.BenchmarkResult(
                    metadata=mock_metadata,
                    metrics={"avg_ms": 1.0},
                    timings=base.BenchmarkTimings(
                        wall_clock=base.WallClockTimings(durations_ms=[1.0])
                    ),
                )
                mock_bench_instance.get_run_identifier.return_value = "run_1"
                mock_bench_cls = mock.MagicMock(
                    return_value=mock_bench_instance,
                    __name__="MockBenchmark",
                )
                mock_get_benchmark.return_value = mock_bench_cls

                expected_xprof_cfg = base.XprofConfig(
                    xprof_timing=True, xprof_dir="/tmp/custom_xprof"
                )
                runner.run_benchmarks(
                    tasks=[("dummy", dummy_params)],
                    output_dir=tmpdir,
                    xprof_timing=True,
                    xprof_dir="/tmp/custom_xprof",
                )
                mock_bench_cls.assert_called_once_with(
                    config=dummy_params,
                    hardware_spec=system.V6E_HARDWARE_SPEC,
                    xprof_config=expected_xprof_cfg,
                )
                mock_export.assert_called_once()

  def _make_mock_v6e_benchmark_cls(self, *, benchmark_raises: bool = False):
    """Builds a mock v6e PlatformInfo and autospecced benchmark class."""
    mock_platform = platform.PlatformInfo(
        tpu_type=system.TpuVersion.V6E,
        topology="4x8",
        total_devices=32,
        local_devices=4,
        process_count=8,
        process_index=0,
        slice_count=1,
        slice_index=0,
        python_version="3.11.0",
        jax_version="0.4.30",
        jaxlib_version="0.4.30",
        libtpu_version="0.1.dev20240101",
    )
    mock_bench_instance = mock.create_autospec(
        base.BaseBenchmark, instance=True
    )
    if benchmark_raises:
      mock_bench_instance.run.side_effect = RuntimeError("benchmark failed")
    else:
      mock_bench_instance.run.return_value = base.BenchmarkResult(
          metadata=base.BenchmarkMetadata(
              benchmark_name="dummy",
              test_name="dummy_test",
              start_time="now",
              end_time="then",
              params={},
              platform_info=mock_platform,
              hardware_spec=system.V6E_HARDWARE_SPEC,
          ),
          metrics={"avg_ms": 1.0},
          timings=base.BenchmarkTimings(
              wall_clock=base.WallClockTimings(durations_ms=[1.0])
          ),
      )
    mock_bench_instance.get_run_identifier.return_value = "run_1"
    mock_bench_cls = mock.create_autospec(base.BaseBenchmark)
    mock_bench_cls.return_value = mock_bench_instance
    mock_bench_cls.requires_ici = False
    return mock_platform, mock_bench_cls

  def _patch_run_benchmarks_deps(
      self,
      *,
      process_count,
      process_idx,
      platform_info,
      benchmark_cls,
      calls=None,
  ):
    """Patches run_benchmarks external dependencies with autospecced mocks."""
    self.enter_context(
        mock.patch.object(runner, "set_xla_flags", autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            runner.standalone_host, "configure_standalone_host", autospec=True
        )
    )
    self.enter_context(
        mock.patch.object(runner, "init_jax_distributed", autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            runner.jax,
            "process_count",
            autospec=True,
            return_value=process_count,
        )
    )
    self.enter_context(
        mock.patch.object(
            runner.jax,
            "process_index",
            autospec=True,
            return_value=process_idx,
        )
    )
    self.enter_context(
        mock.patch.object(
            runner.platform,
            "get_platform_info",
            autospec=True,
            return_value=platform_info,
        )
    )
    mock_report = self.enter_context(
        mock.patch.object(runner.report, "report_results", autospec=True)
    )
    mock_sync = self.enter_context(
        mock.patch.object(
            runner.multihost_utils, "sync_global_devices", autospec=True
        )
    )
    if calls is not None:
      mock_report.side_effect = (
          lambda results, output_dir=None, print_table=True: calls.append(
              "report"
          )
      )
      mock_sync.side_effect = lambda name: calls.append(f"sync:{name}")
    self.enter_context(
        mock.patch.object(
            runner.registry.benchmark_registry,
            "get_benchmark",
            autospec=True,
            return_value=benchmark_cls,
        )
    )
    mocks = {"report": mock_report, "sync": mock_sync}
    return mocks

  @parameterized.named_parameters(
      dict(
          testcase_name="multihost_process_0",
          process_count=4,
          process_idx=0,
          standalone_host_init=False,
          benchmark_raises=False,
          expected_calls=["report", "sync:tpums_run_complete"],
      ),
      dict(
          testcase_name="multihost_nonzero_process",
          process_count=4,
          process_idx=2,
          standalone_host_init=False,
          benchmark_raises=False,
          expected_calls=["report", "sync:tpums_run_complete"],
      ),
      dict(
          testcase_name="multihost_empty_results",
          process_count=4,
          process_idx=2,
          standalone_host_init=False,
          benchmark_raises=True,
          expected_calls=["sync:tpums_run_complete"],
      ),
      dict(
          testcase_name="single_host",
          process_count=1,
          process_idx=0,
          standalone_host_init=False,
          benchmark_raises=False,
          expected_calls=["report"],
      ),
      dict(
          testcase_name="standalone_host_init",
          process_count=4,
          process_idx=0,
          standalone_host_init=True,
          benchmark_raises=False,
          expected_calls=["report"],
      ),
  )
  def test_run_benchmarks_multihost_barrier(
      self,
      process_count,
      process_idx,
      standalone_host_init,
      benchmark_raises,
      expected_calls,
  ):
    """Verifies cross-host sync_global_devices gating and ordering."""
    dummy_params = base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    mock_platform, mock_bench_cls = self._make_mock_v6e_benchmark_cls(
        benchmark_raises=benchmark_raises
    )
    calls = []
    self._patch_run_benchmarks_deps(
        process_count=process_count,
        process_idx=process_idx,
        platform_info=mock_platform,
        benchmark_cls=mock_bench_cls,
        calls=calls,
    )

    runner.run_benchmarks(
        tasks=[("dummy", dummy_params)],
        output_dir=self.create_tempdir().full_path,
        standalone_host_init=standalone_host_init,
    )
    self.assertEqual(calls, expected_calls)

  def test_run_benchmarks_with_xla_flags_file_path(self):
    """Verifies that run_benchmarks passes xla_flags_file_path to set_xla_flags."""
    dummy_params = base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    mock_platform = platform.PlatformInfo(
        tpu_type=system.TpuVersion.TPU7X,
        topology="2x2x1",
        total_devices=4,
        local_devices=4,
        process_count=1,
        process_index=0,
        slice_count=1,
        slice_index=0,
        python_version="3.11.0",
        jax_version="0.4.30",
        jaxlib_version="0.4.30",
        libtpu_version="0.1.dev20240101",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.object(runner, "set_xla_flags") as mock_set_xla:
        with mock.patch.object(runner, "init_jax_distributed"):
          with mock.patch.object(runner, "export_to_mlcompass"):
            with mock.patch.object(
                runner.platform, "get_platform_info", return_value=mock_platform
            ):
              with mock.patch.object(
                  runner.registry.benchmark_registry, "get_benchmark"
              ) as mock_get_benchmark:
                mock_bench_instance = mock.MagicMock()
                mock_metadata = base.BenchmarkMetadata(
                    benchmark_name="dummy",
                    test_name="dummy_test",
                    start_time="now",
                    end_time="then",
                    params={},
                    platform_info=mock_platform,
                    hardware_spec=system.TPU7X_HARDWARE_SPEC,
                )
                mock_bench_instance.run.return_value = base.BenchmarkResult(
                    metadata=mock_metadata,
                    metrics={"avg_ms": 1.0},
                    timings=base.BenchmarkTimings(
                        wall_clock=base.WallClockTimings(durations_ms=[1.0])
                    ),
                )
                mock_bench_cls = mock.MagicMock(return_value=mock_bench_instance)
                mock_get_benchmark.return_value = mock_bench_cls

                runner.run_benchmarks(
                    tasks=[("dummy", dummy_params)],
                    output_dir=tmpdir,
                    xla_flags_file_path="/tmp/custom_op_flags.yaml",
                )
                mock_set_xla.assert_called_once_with(
                    [{"name": "dummy"}],
                    xla_flags_file_path="/tmp/custom_op_flags.yaml",
                )
  def test_run_benchmarks_handles_exception(self):
    dummy_params = base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    mock_platform = platform.PlatformInfo(
        tpu_type=system.TpuVersion.TPU7X,
        topology="2x2x1",
        total_devices=4,
        local_devices=4,
        process_count=1,
        process_index=0,
        slice_count=1,
        slice_index=0,
        python_version="3.11.0",
        jax_version="0.4.30",
        jaxlib_version="0.4.30",
        libtpu_version="0.1.dev20240101",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.object(runner, "set_xla_flags"):
        with mock.patch.object(runner, "init_jax_distributed"):
          with mock.patch.object(
              runner.platform, "get_platform_info", return_value=mock_platform
          ):
            with mock.patch.object(
                runner.registry.benchmark_registry, "get_benchmark"
            ) as mock_get_benchmark:
              mock_bench_instance = mock.MagicMock()
              mock_bench_instance.run.side_effect = RuntimeError("Kernel failed")
              mock_bench_cls = mock.MagicMock(
                  return_value=mock_bench_instance,
                  __name__="MockBenchmark",
              )
              mock_get_benchmark.return_value = mock_bench_cls

              results = runner.run_benchmarks(
                  tasks=[("dummy", dummy_params)],
                  output_dir=tmpdir,
              )
              self.assertEqual(results, [])

  def test_run_benchmarks_print_table(self):
    """Verifies that run_benchmarks passes print_table to report.report_results."""
    dummy_params = base.BaseBenchmarkParams(warmup_tries=1, num_runs=1)
    mock_platform = platform.PlatformInfo(
        tpu_type=system.TpuVersion.TPU7X,
        topology="2x2x1",
        total_devices=4,
        local_devices=4,
        process_count=1,
        process_index=0,
        slice_count=1,
        slice_index=0,
        python_version="3.11.0",
        jax_version="0.4.30",
        jaxlib_version="0.4.30",
        libtpu_version="0.1.dev20240101",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.object(runner, "set_xla_flags"):
        with mock.patch.object(runner, "init_jax_distributed"):
          with mock.patch.object(
              runner.platform, "get_platform_info", return_value=mock_platform
          ):
            with mock.patch.object(runner, "export_to_mlcompass"):
              with mock.patch(
                  "accelerator_microbenchmarks.core.registry.benchmark_registry.get_benchmark"
            ) as mock_get_benchmark:
                with mock.patch.object(
                    runner.report, "report_results"
                ) as mock_report_results:
                  mock_bench_instance = mock.MagicMock()
                  mock_metadata = base.BenchmarkMetadata(
                      benchmark_name="dummy",
                      test_name="dummy_test",
                      start_time="now",
                      end_time="then",
                      params={},
                      platform_info=mock_platform,
                      hardware_spec=system.TPU7X_HARDWARE_SPEC,
                  )
                  mock_result = base.BenchmarkResult(
                      metadata=mock_metadata,
                      metrics={"avg_ms": 1.0},
                      timings=base.BenchmarkTimings(
                          wall_clock=base.WallClockTimings(durations_ms=[1.0])
                      ),
                  )
                  mock_bench_instance.run.return_value = mock_result
                  mock_bench_instance.get_run_identifier.return_value = "run_1"
                  mock_bench_cls = mock.MagicMock(
                      return_value=mock_bench_instance,
                      __name__="MockBenchmark",
                  )
                  mock_get_benchmark.return_value = mock_bench_cls

                  # Test print_table=True
                  runner.run_benchmarks(
                      tasks=[("dummy", dummy_params)],
                      output_dir=tmpdir,
                      print_table=True,
                  )
                  mock_report_results.assert_called_once_with(
                      [mock_result],
                      output_dir=tmpdir,
                      print_table=True,
                  )

                  mock_report_results.reset_mock()

                  # Test print_table=False
                  runner.run_benchmarks(
                      tasks=[("dummy", dummy_params)],
                      output_dir=tmpdir,
                      print_table=False,
                  )
                  mock_report_results.assert_called_once_with(
                      [mock_result],
                      output_dir=tmpdir,
                      print_table=False,
                  )

  def test_run_benchmarks_applies_param_defaults(self):
    """Verifies run_benchmarks applies registered generation param_defaults without clobbering explicit values."""
    default_params = base.BaseBenchmarkParams()
    explicit_params = base.BaseBenchmarkParams(warmup_tries=7, num_runs=9)
    explicit_default_val_params = base.BaseBenchmarkParams(
        warmup_tries=0, num_runs=10
    )
    mock_platform = platform.PlatformInfo(
        tpu_type=system.TpuVersion.TPU7X,
        topology="2x2x1",
        total_devices=4,
        local_devices=4,
        process_count=1,
        process_index=0,
        slice_count=1,
        slice_index=0,
        python_version="3.11.0",
        jax_version="0.4.30",
        jaxlib_version="0.4.30",
        libtpu_version="0.1.dev20240101",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.object(runner, "set_xla_flags"):
        with mock.patch.object(runner, "init_jax_distributed"):
          with mock.patch.object(
              runner.platform, "get_platform_info", return_value=mock_platform
          ):
            with mock.patch.object(runner, "export_to_mlcompass"):
              with mock.patch.object(
                  runner.registry.benchmark_registry, "get_benchmark"
              ) as mock_get_benchmark:
                with mock.patch.object(
                    runner.registry.benchmark_registry,
                    "get_param_defaults",
                    return_value={"warmup_tries": 5, "num_runs": 12},
                ):
                  mock_bench_instance = mock.MagicMock()
                  mock_metadata = base.BenchmarkMetadata(
                      benchmark_name="dummy",
                      test_name="dummy_test",
                      start_time="now",
                      end_time="then",
                      params={},
                      platform_info=mock_platform,
                      hardware_spec=system.TPU7X_HARDWARE_SPEC,
                  )
                  mock_bench_instance.run.return_value = base.BenchmarkResult(
                      metadata=mock_metadata,
                      metrics={"avg_ms": 1.0},
                      timings=base.BenchmarkTimings(
                          wall_clock=base.WallClockTimings(durations_ms=[1.0])
                      ),
                  )
                  mock_bench_instance.get_run_identifier.return_value = "run_1"
                  mock_bench_cls = mock.MagicMock(
                      return_value=mock_bench_instance,
                      __name__="MockBenchmark",
                  )
                  mock_get_benchmark.return_value = mock_bench_cls

                  runner.run_benchmarks(
                      tasks=[
                          ("dummy", default_params),
                          ("dummy", explicit_params),
                          ("dummy", explicit_default_val_params),
                      ],
                      output_dir=tmpdir,
                      print_table=False,
                  )
                  self.assertEqual(mock_bench_cls.call_count, 3)
                  first_cfg = mock_bench_cls.call_args_list[0].kwargs["config"]
                  second_cfg = mock_bench_cls.call_args_list[1].kwargs["config"]
                  third_cfg = mock_bench_cls.call_args_list[2].kwargs["config"]
                  self.assertEqual(first_cfg.warmup_tries, 5)
                  self.assertEqual(first_cfg.num_runs, 12)
                  self.assertEqual(second_cfg.warmup_tries, 7)
                  self.assertEqual(second_cfg.num_runs, 9)
                  # Explicitly passed 0 and 10 (even though 10 == field default)
                  # are preserved over generation defaults.
                  self.assertEqual(third_cfg.warmup_tries, 0)
                  self.assertEqual(third_cfg.num_runs, 10)


if __name__ == "__main__":
  absltest.main()
