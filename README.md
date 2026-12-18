# TPUMS: TPU Microbenchmark Suite

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/) [![JAX](https://img.shields.io/badge/JAX-0.12+-red.svg)](https://github.com/google/jax) [![Hardware](https://img.shields.io/badge/Hardware-TPU7x%20(Ironwood)%20%7C%20TPU%20v6e%20(Trillium)-orange.svg)](https://cloud.google.com/tpu)

**TPUMS (TPU Microbenchmark Suite)** is a modular, high-fidelity benchmarking
and profiling framework designed to evaluate the compute, memory, and
interconnect performance of Cloud TPUs (currently targeting **TPU7x (Ironwood)**
[`tpu7x`] and **TPU v6e (Trillium)** [`v6e`]) using JAX.

---

<a id="overview"></a>
## Overview

**TPUMS** provides a standardized, end-to-end benchmarking framework to measure,
validate, and track the hardware performance of Cloud TPUs from single chips to
multi-host and multi-slice topologies:

- **Consistent, Reproducible Measurement**: Eliminates measurement noise by
    automatically handling compilation warmup, device synchronization, and
    repeatable timing loops.
- **Hardware-Accurate Roofline Insights**: Captures both host wall-clock and
    on-device XProf hardware metrics, comparing achieved **TFLOPS** and **GB/s**
    directly against theoretical hardware limits (**%**).
- **Flexible Sweeps & Structured Reporting**: Runs single benchmarks,
    interactive CLI parameter sweeps, or large YAML/CSV parameter sweeps and
    exports structured CSV and JSON reports for dashboards and regression
    tracking.

<a id="core-capabilities-matrix"></a>
### Core Capabilities Matrix

| Subsystem | Benchmark Suite | Operations & Scope | Key Metrics Reported |
| :--- | :--- | :--- | :--- |
| **Compute** | **Matrix Multiplication (GEMM)** | Dense matrix multiplication ($$C = \alpha (A \times B) + \beta C$$) across configurable data types | • Compute Throughput (**TFLOPS**) & Utilization (**%**)<br>• Effective HBM Bandwidth (**GB/s**) & Utilization (**%**)<br>• Compute Roofline Efficiency (**%**)<br>• Compute Latency (**ms**) |
| **Memory (HBM)** | **HBM Memory Bandwidth** | High Bandwidth Memory STREAM operations (Copy, Scale, Add, Triad, Read-Only, Write-Only) | • Memory Bandwidth (**GB/s**)<br>• Memory Roofline Efficiency (**%**)<br>• Memory Access Latency (**ms**) |
| **Host I/O (PCIe)** | **Host-to-Device (H2D)**<br>**Device-to-Host (D2H)** | Host CPU memory to/from accelerator HBM data transfers | • PCIe Transfer Bandwidth (**GB/s**)<br>• Host Link Roofline Efficiency (**%**)<br>• Transfer Latency (**ms**) |
| **Interconnect (ICI)** | **Device-to-Device (D2D)** | Data transfers between each device pair, over ICI (different chips) or die-to-die (same chip) | • D2D Link Bandwidth (**GB/s**)<br>• Pairwise N × N Device Bandwidth Matrix<br>• Transfer Latency (**ms**) |
| **Collectives (ICI)** | **All-Gather**<br>**All-Reduce**<br>**All-to-All** | Distributed intra-slice collective communication across multi-chip ICI topologies | • Collective Bus Bandwidth (**GB/s**)<br>• ICI Roofline Efficiency (**%**, `all_to_all`)<br>• Collective Step Latency (**ms**) |
| **Multi-Slice Collectives (DCN)** | **DCN All-Reduce**<br>**DCN All-Gather**<br>**DCN All-to-All** | Cross-slice collective communication over Data Center Network (DCN) | • Host DCN Bus Bandwidth (**Gbit/s**)<br>• Collective Step Latency (**ms**) |

---

<a id="quickstart"></a>
## ⚡ Quickstart

Get up and running on your accelerator environment in seconds.

<a id="prerequisites"></a>
### Prerequisites

- **Hardware**: A Cloud TPU VM or GKE TPU container (`tpu7x` or `v6e`).
- **Python**: Python `3.12+`.

<a id="1-installation"></a>
### 1. Installation

Clone the repository and install in editable mode within your Python
environment:

```bash
git clone https://github.com/AI-Hypercomputer/accelerator-microbenchmarks.git
cd accelerator-microbenchmarks
pip install -e .
```

<a id="2-inspect-accelerator-hardware--environment"></a>
### 2. Inspect Accelerator Hardware & Environment

Verify your TPU environment and detect active topology, chip count, and runtime
libraries:

```bash
tpums platform describe
```

*Example output on Cloud TPU `tpu7x`:*

```json
{
  "tpu_type": "tpu7x",
  "topology": "2x2x1",
  "total_devices": 8,
  "local_devices": 8,
  "process_count": 1,
  "process_index": 0,
  "slice_count": 1,
  "slice_index": 0,
  "python_version": "3.12.14",
  "jax_version": "0.12.0",
  "jaxlib_version": "0.12.0",
  "libtpu_version": "0.0.41"
}
```

<a id="3-run-your-first-benchmark"></a>
### 3. Run Your First Benchmark

Execute an HBM memory bandwidth sweep across multiple array sizes (`256 MiB` to
`2048 MiB` total traffic) directly from the command line without writing any
configuration files:

```bash
tpums benchmark run hbm --xprof_timing --op_type copy --num_elements 67108864 134217728 268435456 536870912 --dtype bfloat16 --scope device
```

<a id="4-console-output-preview"></a>
### 4. Console Output Preview

TPUMS formats results into a clean, aligned summary banner:

```text
================================================================================================================================================================================================================================================================================================================
Benchmark Results (HBMBandwidthBenchmark)
================================================================================================================================================================================================================================================================================================================
   dtype op_type  scope local_index num_devices num_elements data_size_mib wall_clock_p50_ms wall_clock_bandwidth_per_device_gb_s wall_clock_bandwidth_per_chip_gb_s wall_clock_bandwidth_per_host_gb_s xprof_p50_ms xprof_bandwidth_per_device_gb_s xprof_bandwidth_per_chip_gb_s xprof_bandwidth_per_host_gb_s
bfloat16    copy device           0           1     67108864        256.00            0.2788                               962.86                                  -                                  -       0.0835                         3214.91                             -                             -
bfloat16    copy device           0           1    134217728        512.00            0.3596                              1492.96                                  -                                  -       0.1669                         3216.35                             -                             -
bfloat16    copy device           0           1    268435456       1024.00            0.4889                              2196.43                                  -                                  -       0.3316                         3238.06                             -                             -
bfloat16    copy device           0           1    536870912       2048.00            0.8582                              2502.18                                  -                                  -       0.6642                         3233.08                             -                             -
================================================================================================================================================================================================================================================================================================================
```

---

<a id="cli-reference"></a>
## 🛠️ CLI Reference

The `tpums` executable provides a structured resource-action CLI organized into
two functional categories:

- **Discovery & Inspection Utilities**:
    - `tpums platform describe`
    - `tpums benchmark list`
    - `tpums benchmark run <benchmark_name> --help`
- **Benchmark Execution Modes**:
    - `tpums benchmark run` (interactive single-benchmark or parameter sweep
        run)
    - `tpums benchmark run-config` (config-driven multi-case or parameter sweep
        run)

```text
tpums
├── platform
│   └── describe                        # Query hardware topology, device count, and versions
└── benchmark
    ├── list                            # List all registered, production-ready benchmarks
    ├── run <benchmark_name> [options]  # Mode 1: Run a single benchmark or interactive parameter sweep via CLI flags
    └── run-config <path.yaml>          # Mode 2: Run multi-case tests or parameter sweeps defined in YAML
```

<a id="1-discovery--environment-inspection"></a>
### 1. Discovery & Environment Inspection

Query hardware topology, list available benchmarks, or inspect
benchmark-specific CLI parameters before executing a run:

```bash
# 1. Query TPU hardware topology, chip count, and JAX/libtpu versions
tpums platform describe

# 2. List all registered, production-ready benchmarks
tpums benchmark list
tpums benchmark list --include_experimental  # Also list experimental ones

# 3. Inspect typed CLI flags, per-field allowed choices (e.g. dtypes), and defaults
# tpums benchmark run <benchmark_name> --help
tpums benchmark run gemm --help
```

<a id="2-interactive-single-benchmark-runs-tpums-benchmark-run"></a>
### 2. Interactive Benchmark & Sweep Runs (`tpums benchmark run`)

Execute benchmarks with typed arguments directly passed to the command line:

```bash
# 1. HBM Memory Bandwidth on Device 0 (STREAM copy kernel)
tpums benchmark run hbm --xprof_timing --op_type copy --num_elements 134217728 --dtype bfloat16 --scope device

# 2. Matrix Multiplication (GEMM 4096 x 4096 x 4096)
tpums benchmark run gemm --xprof_timing --m 4096 --k 4096 --n 4096 --in_dtype bfloat16 --out_dtype bfloat16

# 3. Host-to-Device (PCIe) Transfer Latency & Bandwidth on device 0 via tpu-sync
#    (--transfer_backend jax|tpu_sync; --scope device|chip|host)
tpums benchmark run host_to_device --xprof_timing --data_size 256MiB --dtype bfloat16 --transfer_backend tpu_sync --scope device --local_index 0

# 4. Device-to-Host (PCIe) Transfer Latency & Bandwidth on all local devices
tpums benchmark run device_to_host --xprof_timing --data_size 256MiB --dtype bfloat16 --transfer_backend tpu_sync --scope host

# 5. Device-to-device (D2D) transfer across all pairs
tpums benchmark run device_to_device --xprof_timing --data_size 1GiB --direction uni --dtype bfloat16

# 6. Multi-Device All-Reduce Collective
#    - tpu7x (2x2x1, 8 logical devices): --mesh_shape 2x2x2 --sharding_strategy 2x2x1
#    - v6e   (2x2,   4 logical devices): --mesh_shape 2x2   --sharding_strategy 2x2
tpums benchmark run all_reduce --xprof_timing --mesh_shape 2x2x2 --sharding_strategy 2x2x1 --matrix_dim 8192 --dtype bfloat16 --reduce_op sum
```

#### Interactive CLI Parameter Sweeps

Pass multiple space-separated values to any flag in `tpums benchmark run` to
expand and run their **Cartesian product** in a single invocation:

```bash
# 1. Numeric + DType Sweep (HBM: 2 num_elements × 2 dtypes = 4 runs)
tpums benchmark run hbm --num_elements 134217728 268435456 --dtype bfloat16 float32

# 2. Enum + Integer Dimension Sweep (All-Reduce: 2 ops × 2 dims = 4 runs)
tpums benchmark run all_reduce --reduce_op sum max --matrix_dim 1024 2048

# 3. Boolean + Dimension Sweep (GEMM: 2 m × 2 n × 2 transpose_a = 8 runs)
tpums benchmark run gemm -m 1024 2048 -n 512 1024 --transpose_a true false
```

> [!NOTE]
> CLI parameter sweeps are capped at **1,000 combinations** per invocation.

<a id="3-config-driven-benchmark--sweep-runs-tpums-benchmark-run-config"></a>
### 3. Config-Driven Benchmark & Sweep Runs (`tpums benchmark run-config`)

Execute multi-case test lists, parameter sweeps, and profiling sessions defined
in YAML:

```bash
tpums benchmark run-config configs/sample_configs/parameter_sweep.yaml \
    --xprof_dir /tmp/tensorboard \
    --output_dir results/
```

<a id="4-common-execution-flags"></a>
### 4. Common Execution Flags (`run` & `run-config`)

- **XProf Hardware Timing & Trace Capture**:
    1. **Enable XProf Timing (`--xprof_timing` / `xprof_timing: true`)**:
        - **Interactive CLI (`tpums benchmark run`)**: Pass `--xprof_timing`
            directly on the command line.
        - **YAML Config (`tpums benchmark run-config`)**: Set
            `xprof_timing: true` inside the YAML `benchmark:` block.
    2. **Set Trace Output Directory (`--xprof_dir <path>`, optional)**:
        Directory to save TensorBoard and XProf hardware trace files
        (`.trace.json.gz` and `.xplane.pb`). Supports local POSIX paths and
        Google Cloud Storage (`gs://`) URIs (both supported for Pathways
        single-controller profiling; polls for Pathways worker
        `server-*.<n>.<m>.xplane.pb` profiles and converts them to Chrome
        trace events with pure protobuf, reading `gs://` traces through
        `google.cloud.storage` when installed or falling back to
        `gcloud storage`). Defaults to `/tmp/tensorboard`; **only active when
        XProf timing is enabled**.
    3. **Device Timing Aggregation (`--xprof_device_timing_aggregation <mode>` /
        `xprof_device_timing_aggregation: <mode>`, optional)**: Controls how
        XProf kernel durations are aggregated across devices into a per-step
        series:
        - `measured_device_or_first` *(default)*: Uses the device returned by
            `get_device_to_measure()` (defaults to
            `get_devices_to_measure()[0]`, i.e. local device `TPU:0` unless the
            benchmark narrows its participating devices; multi-device `hbm`
            scopes promote this default to `local_slowest_device`).
        - `local_slowest_device`: Selects the local device with the highest
            median kernel duration.
        - `local_slowest_per_step`: Takes the slowest (maximum) kernel duration
            across measured local devices on this host at each step.
        - `global_slowest_per_step`: Takes the slowest (maximum) kernel duration
            across all devices on all hosts at each step.
        - **Supported modes**: Multi-device TPU benchmarks (`gemm`, collectives,
            compute ops, and multi-device `hbm` scopes) support all four.
            Single-device `hbm` scopes (`scope=device`, or `scope=chip` on
            single-die TPUs), `device_to_device` (whose owner host's series is
            broadcast to all hosts), and host-timed `host_to_device` and
            `device_to_host` support only `measured_device_or_first`. An
            unsupported mode fails at benchmark start with a `ValueError`.
        - **Choosing a mode**: `global_slowest_per_step` is intended for
            multi-host ICI collectives, where all devices finish each step
            together and every host reports the same completion time. Canonical
            multi-slice `dcn_all_reduce` and `dcn_all_gather` configs default
            to `local_slowest_per_step` (per-step max across each host's local
            devices) because DCN runs independent per-coordinate host rings with
            higher variance where a global per-step max under-reports typical
            host bandwidth (`global_slowest_per_step` remains supported when a
            single cluster-wide worst-step headline is desired). For independent
            per-device workloads (`gemm`, compute ops, multi-device `hbm`),
            per-step maxima over unsynchronized devices give an upper (tail)
            estimate; prefer `local_slowest_device` there.
- **Report Output, Compiler Flags & Hardware Selection**:
    - **`--output_dir <path>`**: Directory to save `summary.csv` and
        `detailed.json` (defaults to `results/`).
    - **`--xla_flags_file_path <path>`**: Optional path to a custom YAML file
        overriding default per-benchmark XLA / compiler runtime flags.
    - **`--tpu_version <gen>`**: Optional TPU generation identifier (e.g.
        `tpu7x`, `v6e`) used to select generation-specific XLA flags and
        parameter defaults (validated against the detected TPU generation at
        runtime).
- **Standalone Host Init (`--standalone_host_init` /
    `standalone_host_init: true` under `benchmark:`, optional)**: Initializes
    this host as a standalone 1-host topology inside a multi-host topology
    (skips SliceBuilder, disables the cross-host launch barrier and SparseCore
    copy offloading, does not start the JAX distributed coordinator) so that a
    benchmark can be used for node-local diagnostics without the other hosts of
    the topology participating. ICI routing is not configured in this mode
    (neither intra- nor inter-host), so it is limited to benchmarks that do not
    require ICI (`requires_ici = False`, e.g. `gemm`, `gemm_throttling`,
    `gemm_pulse`, `gemm_chained`, `gemm_quantized`, `hbm`, `host_to_device`, and
    `device_to_host`); other benchmarks raise an error. Off by default; has no
    effect on normal single- or multi-host runs. Relies on internal `libtpu`
    flags (`--deepsea_hal_test_*`) that are not a stable public interface and
    may change across `libtpu` versions.

---

<a id="configuration-and-sweeps"></a>
## ⚙️ Configuration & Parameter Sweeps

While `tpums benchmark run` supports quick interactive CLI sweeps across
space-separated flag values, YAML configuration files
(`tpums benchmark run-config`) allow defining reproducible benchmark
configurations, multi-case test lists, geometric/arithmetic parameter sweeps,
and CSV shape tables.

<a id="1-structure-of-a-benchmark-config"></a>
### 1. Structure of a Benchmark Config

Configuration files define a top-level `benchmark:` mapping containing:

- **`name:` (`<benchmark_name>`)** — Target benchmark name (e.g., `gemm`, `hbm`,
    `all_reduce`; see [Benchmark Catalog](#benchmark-catalog)).
- **`model_preset:`** *(optional)* — Predefined LLM architecture preset
    (`LLM-36B`, `LLM-100B`, `LLM-200B`, or `LLM-400B`) supplying baseline model
    dimensions before `params:`. Only the preset fields that are parameters of
    the benchmark are applied (e.g. `seq_len` and `head_dim` for
    `attention_flashed`); a preset that sets no parameter of the benchmark
    (e.g. on `gemm`) is rejected.
- **`xprof_timing:`** *(optional)* — Boolean (`true` / `false`) to enable XProf
    hardware trace collection and device timing analysis.
- **`xprof_device_timing_aggregation:`** *(optional)* — Device timing
    aggregation mode when `xprof_timing: true` (`measured_device_or_first`
    [default], `local_slowest_device`, `local_slowest_per_step`, or
    `global_slowest_per_step`).
- **`standalone_host_init:`** *(optional)* — Boolean (`true` / `false`, default
    `false`) to initialize this host standalone inside a multi-host topology for
    node-local diagnostics (see
    [Common Execution Flags](#4-common-execution-flags)).
- **`params:`** *(optional)* — Baseline execution parameters shared across all
    generated runs.
- **`cases:` / `cases_from_csv:` / `sweep:`** *(optional)* — Case override and
    parameter sweep generators.

```yaml
benchmark:
  name: gemm                      # Target <benchmark_name>
  xprof_timing: true              # Enable hardware trace timing and XProf capture

  # 1. Optional model preset (e.g. `model_preset: LLM-200B` on `attention_flashed`;
  #    `gemm` takes no preset field) supplies Stage 1 defaults

  # 2. Baseline parameters shared across all generated executions
  params:
    warmup_tries: 2
    num_runs: 10
    out_dtype: bfloat16

  # 3. Per-case parameter overrides (or load from CSV via `cases_from_csv: configs/shapes/matrix_shapes.csv`)
  cases:
    - m: 1024
      k: 4096
      n: 4096
    - m: 2048
      k: 4096
      n: 8192

  # 4. Cartesian product sweep applied across every case above (2 cases × 2 dtypes = 4 runs)
  sweep:
    in_dtype: [bfloat16, float8_e4m3fn]
```

**Parameter Precedence & Evaluation Order (4 Stages):**

1. **`model_preset:`** *(optional)* — Loads predefined LLM architecture
    defaults (`LLM-36B`, `LLM-100B`, `LLM-200B`, `LLM-400B`) for the parameters
    the benchmark defines.
2. **`params:`** — Defines baseline parameters shared across all generated runs
    (overrides `model_preset:` defaults).
3. **`cases:` or `cases_from_csv:`** — Applies per-case parameter overrides on
    top of `params:`.
4. **`sweep:`** — Expands each case across the Cartesian product of all
    specified sweep axes *(sweep keys must be disjoint from keys defined in
    `params:` and `cases:` / `cases_from_csv:`)*.

Run the configuration with:

```bash
tpums benchmark run-config <path_to_config.yaml>
```

<a id="2-explicit-test-cases-cases"></a>
### 2. Explicit Test Cases (`cases:`)

Use `cases:` to define an explicit list of specific parameter configurations to
benchmark. Each entry in `cases:` inherits all shared baseline options from
`params:` and overrides only the keys specified in that entry (entries can
override the same keys or different subsets of keys):

```yaml
benchmark:
  name: gemm
  params:
    warmup_tries: 2
    num_runs: 5
    in_dtype: bfloat16
    out_dtype: bfloat16
  cases:
    - m: 1024
      k: 1024
      n: 1024
    - m: 2048
      k: 4096
      n: 8192
```

<a id="3-bulk-case-ingestion-via-csv-cases_from_csv"></a>
### 3. Bulk Case Ingestion via CSV (`cases_from_csv:`)

To benchmark large sets of parameter combinations from external tables or
workloads, TPUMS can ingest test cases directly from a CSV file via
`cases_from_csv:`. Just like `cases:`, each row in the CSV is treated as an
individual benchmark case that inherits shared baseline options from `params:`
while overriding the columns specified in the CSV header (for example, `m`, `k`,
`n` matrix dimensions):

```yaml
benchmark:
  name: gemm
  params:
    warmup_tries: 2
    num_runs: 5
    in_dtype: bfloat16
    out_dtype: bfloat16
  cases_from_csv: configs/shapes/matrix_shapes.csv
```

**Example CSV (`configs/shapes/matrix_shapes.csv`):**

```csv
m,k,n
512,512,512
1024,2048,2048
2048,4096,4096
```

<a id="4-parameter-sweeps-sweep"></a>
### 4. Parameter Sweeps (`sweep:`)

Unlike `cases:` (which runs an explicit list of individual configurations), the
`sweep:` block automatically generates the **Cartesian product** across all
specified parameter lists or geometric/arithmetic ranges:

- **Discrete Value Sweep:** Test specific matrix dimensions, sharding
    strategies, or operations:

    ```yaml
    benchmark:
      name: all_reduce
      params:
        warmup_tries: 2
        num_runs: 5
        dtype: bfloat16
        mesh_shape: 2x2x2
      sweep:
        sharding_strategy: ["2x2x1", "2x2x2"]
        matrix_dim: [1024, 2048, 4096, 8192]
    ```

- **Geometric (`multiplier:`) & Arithmetic (`increase_by:`) Range Sweeps:**
    Automatically scale numeric values from `start` to `end` by multiplying
    (`multiplier > 1`) or adding (`increase_by > 0`; defaults to `1` when
    `multiplier` is omitted):

    ```yaml
    benchmark:
      name: hbm
      params:
        warmup_tries: 5
        num_runs: 20
        dtype: bfloat16
      sweep:
        op_type: ["copy", "scale", "add", "triad"]
        num_elements:
          start: 134217728    # 128M elements (256 MiB per array in bfloat16)
          end: 1073741824     # 1G elements (2 GiB per array in bfloat16)
          multiplier: 2       # Or use `increase_by: 134217728` for linear steps
    ```

> [!NOTE]
> Each YAML `sweep:` expansion is capped at **1,000 combinations** per case.

---

<a id="benchmark-catalog"></a>
## 📊 Benchmark Catalog

TPUMS provides microbenchmarks across core accelerator subsystems. Select any
benchmark name (`<benchmark_name>`) below to view its detailed parameter
specifications, default values, and metric formulas in
**[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**:

| Subsystem | Benchmark Suite | Benchmark Name (`<benchmark_name>`) | Topology Support |
| :--- | :--- | :--- | :--- |
| **Compute** | Matrix Multiplication (GEMM) | [`gemm`](docs/BENCHMARKS.md#21-matrix-multiplication-gemm) | **Single-Host Only** |
| **Memory (HBM)** | HBM Memory Bandwidth | [`hbm`](docs/BENCHMARKS.md#22-hbm-memory-bandwidth-hbm) | **Single-Host Only** |
| **Host I/O (PCIe)** | Host-to-Device (H2D)<br>Device-to-Host (D2H) | [`host_to_device`](docs/BENCHMARKS.md#23-host-io-bandwidth-host_to_device-device_to_host)<br>[`device_to_host`](docs/BENCHMARKS.md#23-host-io-bandwidth-host_to_device-device_to_host) | **Single-Host Only** |
| **Interconnect (ICI)** | Device-to-Device (D2D) | [`device_to_device`](docs/BENCHMARKS.md#24-inter-chip-interconnect-device_to_device) | **Single-Host & Multi-Host** |
| **Collectives (ICI)** | All-Gather<br>All-Reduce<br>All-to-All | [`all_gather`](docs/BENCHMARKS.md#25-collective-communications-all_reduce-all_gather-all_to_all)<br>[`all_reduce`](docs/BENCHMARKS.md#25-collective-communications-all_reduce-all_gather-all_to_all)<br>[`all_to_all`](docs/BENCHMARKS.md#25-collective-communications-all_reduce-all_gather-all_to_all) | **Single-Host & Multi-Host** |
| **Multi-Slice Collectives (DCN)** | DCN All-Reduce<br>DCN All-Gather<br>DCN All-to-All | [`dcn_all_reduce`](docs/BENCHMARKS.md#26-multi-slice-dcn-collectives-dcn_all_reduce-dcn_all_gather-dcn_all_to_all)<br>[`dcn_all_gather`](docs/BENCHMARKS.md#26-multi-slice-dcn-collectives-dcn_all_reduce-dcn_all_gather-dcn_all_to_all)<br>[`dcn_all_to_all`](docs/BENCHMARKS.md#26-multi-slice-dcn-collectives-dcn_all_reduce-dcn_all_gather-dcn_all_to_all) | **Multi-Slice (DCN)** |

For experimental benchmarks (including thermal soaking/pulsing, chained
determinism, and quantized GEMM benchmarks, Reduce-Scatter, 2D
activation/normalization ops, RoPE, quantization kernels, `simple_add`,
FlashAttention, and MoE Transformer layers), see
**[Experimental Benchmarks in `docs/BENCHMARKS.md`](docs/BENCHMARKS.md#3-experimental-benchmarks)**.

To list all registered benchmarks or inspect CLI flags for a specific
`<benchmark_name>`:

```bash
# List all registered benchmarks
tpums benchmark list
tpums benchmark list --include_experimental  # Also list experimental ones

# View full parameter definitions and defaults for a specific benchmark:
# tpums benchmark run <benchmark_name> --help
tpums benchmark run gemm --help
```

> [!TIP]
> **Single-Host, Multi-Host & Multi-Slice Platform Selection
> (`configs/<tpu_type>/<topology>/`)**:
>
> Ready-to-run YAML configurations are organized under
> `configs/<tpu_type>/<topology>/<benchmark_name>.yaml` and are executed
> according to the target topology:
>
> - **Single-Host Topologies (e.g., `tpu7x` `2x2x1`, `v6e` `2x2` or `2x4` on
>     `ct6e-standard-8t`)**: Run directly on a **Cloud TPU VM**
>     (`tpums benchmark run-config configs/v6e/2x2/gemm.yaml` or
>     `configs/tpu7x/2x2x1/all_reduce.yaml`) or on **GKE**.
> - **Multi-Host Topologies (e.g., `tpu7x` `2x2x2`+, `v6e` `2x4` on
>     `ct6e-standard-4t` / `4x4`+)**: Require multi-host coordination across all
>     hosts in the topology (such as on **GKE**—see
>     **[Running on GKE & Platform Automation](#platform-automation)** below).
> - **Multi-Slice (DCN) Topologies (`>= 2` slices, e.g., `2 × tpu7x 2x2x1` or
>     `2 × v6e 2x2`)**: Required for `dcn_all_reduce`, `dcn_all_gather`, and
>     `dcn_all_to_all`
>     (`configs/tpu7x/2x2x1/dcn_all_reduce.yaml`,
>     `configs/tpu7x/2x2x1/dcn_all_gather.yaml`,
>     `configs/tpu7x/2x2x1/dcn_all_to_all.yaml`,
>     `configs/v6e/2x2/dcn_all_reduce.yaml`), launched across slices on **GKE**
>     or a multi-slice TPU environment.

---

<a id="results-profiling-and-output"></a>
## 📈 Results, Profiling & Output Formats

<a id="wall-clock-vs-xprof-timing-metrics"></a>
### Wall Clock vs. XProf Timing Metrics

TPUMS captures timing data across two distinct domains to provide full
visibility into end-to-end framework execution versus raw on-device accelerator
performance:

- **Wall Clock Metrics (`wall_clock_*`)**: Measures end-to-end execution time in
    the Python runtime. Because wall-clock measurements include host dispatch
    overhead, Python runtime latency, and device synchronization barriers, they
    are less accurate for assessing true kernel hardware performance.
- **Hardware XProf Metrics (`xprof_*`)**: Extracted directly from accelerator
    hardware traces via XLA trace events when XProf timing is enabled. These
    metrics isolate pure on-device kernel execution duration, free from host
    dispatch and synchronization overhead.

> [!TIP]
> **Measurement Recommendation:** Because wall-clock metrics include host
> dispatch and synchronization overhead, always enable `--xprof_timing` (or
> `xprof_timing: true` in YAML) and evaluate **`xprof_*`** metrics
> (`xprof_p50_ms`, `xprof_tflops_per_chip`, `xprof_bandwidth_per_chip_gb_s`) to
> obtain the most accurate hardware performance figures.

<a id="primary-metrics"></a>
### Primary Metrics Reference

TPUMS records primary performance metrics across both timing domains:

| Category | Wall Clock Metrics (Always Recorded) | Device XProf Metrics (Requires `xprof_timing`) | Description |
| :--- | :--- | :--- | :--- |
| **Latency (`ms`)** | `wall_clock_p50_ms`<br>*(+ `p90`, `avg`, `std`)* | `xprof_p50_ms`<br>*(+ `p90`, `avg`, `std`)* | Execution duration across timed iterations (`p50` median, `p90`, mean, and standard deviation). |
| **Compute Throughput (`TFLOPS`)** | `wall_clock_tflops_per_chip`<br>`wall_clock_tflops_per_device` | `xprof_tflops_per_chip`<br>`xprof_tflops_per_device` | Achieved compute throughput per physical TPU chip or per logical device ($$10^{12}$$ FLOPS). |
| **Bandwidth (`GB/s`)** | `wall_clock_bandwidth_per_chip_gb_s`<br>`wall_clock_bandwidth_per_device_gb_s`<br>`wall_clock_bandwidth_per_host_gb_s`<br>`wall_clock_hbm_bandwidth_per_device_gb_s` | `xprof_bandwidth_per_chip_gb_s`<br>`xprof_bandwidth_per_device_gb_s`<br>`xprof_bandwidth_per_host_gb_s`<br>`xprof_hbm_bandwidth_per_device_gb_s` | Achieved HBM, PCIe, ICI link, or collective bus bandwidth per chip, per device, or per host ($$10^9$$ bytes/sec); `*_hbm_bandwidth_per_device_gb_s` is modeled per-device HBM bandwidth emitted in `summary.csv` and `detailed.json` for compute-roofline benchmarks. |
| **DCN Bandwidth (`Gbit/s`)** | `wall_clock_bandwidth_per_host_gbps` | `xprof_bandwidth_per_host_gbps` | Cross-slice DCN collective bus bandwidth per host in decimal gigabits/sec ($$10^9$$ bits/sec; canonical `dcn_all_reduce` and `dcn_all_gather` configs set `xprof_timing: true`, while `dcn_all_to_all` keeps `xprof_timing: false`). |
| **Compute & HBM Utilization (`%`)** | `wall_clock_compute_utilization_pct`<br>`wall_clock_hbm_utilization_pct` | `xprof_compute_utilization_pct`<br>`xprof_hbm_utilization_pct` | Achieved compute throughput (`%` of `peak_tflops_per_device`) and effective HBM bandwidth (`%` of `peak_hbm_bandwidth_per_device_gb_s`, using modeled bytes) utilization; emitted in `summary.csv` and `detailed.json` for compute-roofline benchmarks, and never clamped above `100%`. |
| **Roofline Efficiency (`%`)** | `wall_clock_roofline_efficiency_pct` | `xprof_roofline_efficiency_pct` | Achieved throughput as a percentage of the benchmark's modeled bound: compute or HBM roofline (`roofline_tflops_per_device`; `roofline_bound_by` is `compute` or `hbm`), HBM peak, ICI peak (`all_to_all` only), or host link peak (`host_to_device` / `device_to_host`: PCIe). Equals `max(compute_utilization_pct, hbm_utilization_pct)` for compute-roofline benchmarks. See [Reading Roofline Columns](docs/BENCHMARKS.md#reading-roofline-columns). |

See **[Throughput & Bandwidth Metric Conventions in `docs/BENCHMARKS.md`](docs/BENCHMARKS.md#per-device-vs-per-chip-scaling)**
for how `_per_chip` vs. `_per_device` scales across dual-device (`tpu7x`) and
single-device (`v6e`) TPU chips and which metrics each benchmark reports.

<a id="output-files"></a>
### Output Files

After every run, TPUMS automatically saves two files in the specified
`--output_dir`, both exporting the **exact same complete set of metrics,
benchmark parameters, and platform metadata**:

1. **`summary.csv`**: A flat, tabular CSV containing all reported metrics,
    benchmark parameters, and platform metadata for every configuration tested.
    Ideal for loading into Pandas, Google Sheets, or dashboarding pipelines.
2. **`detailed.json`**: A structured JSON record containing the complete
    benchmark metrics, configuration parameters, platform metadata, and raw
    timing series for programmatic analysis and automation pipelines. Each
    record contains `metadata` (including `params`), `metrics` (all
    `wall_clock_*`, `xprof_*`, workload, and roofline metrics), and `timings`:
    - **`timings.wall_clock`**: `durations_ms` (raw per-step wall-clock
        latencies in ms).
    - **`timings.xprof`**: `null` when XProf timing is disabled; otherwise:
        - **`durations_ms`**: The per-step XProf series (ms) behind the headline
            `xprof_*` metrics.
        - **`measured_device`**: The device behind that series, as
            `process_{process_index}/TPU:{local_hardware_id}`. It is `null` when
            no XProf data was parsed, for `local_slowest_per_step` and
            `global_slowest_per_step` (which take a per-step maximum across
            devices), and for host-side timing (`host_to_device` and
            `device_to_host`).
        - **`metrics_per_local_device`**: XProf latency summary (`p50_ms`,
            `avg_ms`, `p90_ms`, `std_ms`) of each local device in
            `get_devices_to_measure()` (all local devices by default, or the
            local devices in the active `scope` returned by
            `get_devices_for_scope()` for `hbm`: 1 device for `scope=device`,
            `devices_per_chip` devices for `scope=chip`, or all local devices
            for `scope=host`), keyed by
            `process_{process_index}/TPU:{local_hardware_id}`. It is `null` when
            any of those devices has no XProf data, for host-side timing
            (`host_to_device` and `device_to_host`), and for `device_to_device`
            (its owner-host series is broadcast to all hosts).

<a id="profiling-traces-tensorboard--xprof"></a>
### Profiling Traces (TensorBoard / XProf)

When XProf timing is enabled (see
[Common Execution Flags](#4-common-execution-flags)), TPUMS records `.xplane.pb`
hardware trace files to `--xprof_dir` (default: `/tmp/tensorboard`) that can be
inspected directly in TensorBoard or the Google Cloud Vertex AI / XProf viewer:

```bash
tpums benchmark run-config configs/sample_configs/parameter_sweep.yaml \
    --xprof_dir /tmp/traces \
    --output_dir results/
```

---

<a id="platform-automation"></a>
## ☁️ Running on GKE & Platform Automation

Beyond interactive runs on a single Cloud TPU VM, TPUMS supports running both
single-host and multi-host TPU workloads on **Google Kubernetes Engine (GKE)**:

- **[Single-Benchmark GKE Deployment (`docs/GKE.md`)](docs/GKE.md)**: Run any
    individual benchmark configuration across single-host or multi-host TPU
    topologies on GKE, with optional result and XProf trace export to Google
    Cloud Storage (GCS).
- **[Multi-Topology Platform Automation (`docs/AUTOMATION.md`)](docs/AUTOMATION.md)**:
    Automatically orchestrate multiple benchmarks across multiple TPU topologies
    on GKE and aggregate results from GCS into consolidated cross-topology
    performance reports.

---

<a id="repository-structure"></a>
## 📁 Repository Structure

```text
accelerator_microbenchmarks/
├── automation/                 # Automated multi-topology GKE orchestration and report generation
├── configs/                    # Ready-to-use YAML configs and parameter sweeps
│   ├── sample_configs/         # Introductory sweeps and validation configs
│   ├── shapes/                 # Predefined matrix shape sweeps (CSV)
│   └── tpu7x/, v6e/            # Hardware-specific single-host & multi-host topology configs
├── docs/                       # Reference, deployment, and automation guides
│   ├── AUTOMATION.md           # Automated multi-topology benchmark pipeline and reporting runbook
│   ├── BENCHMARKS.md           # Per-benchmark parameters, metrics, and collective sharding concepts
│   └── GKE.md                  # Single-benchmark GKE deployment and topology sizing guide
├── mkdocs.yml                  # MkDocs Material documentation site configuration
├── mkdocs_hooks.py             # MkDocs build hooks (virtual index, link rewriting, math)
├── pyproject.toml              # Build system, dependencies, and CLI entry point
├── results/                    # Created at runtime: default output dir for CSV and JSON reports
├── templates/                  # Standalone deployment templates (e.g., GKE Job manifest)
│   └── gke_job_template.yaml   # Single-host and multi-host GKE Job template
├── tests/                      # Comprehensive unit and integration test suites
└── src/
    └── accelerator_microbenchmarks/
        ├── benchmarks/         # Concrete benchmark implementations (gemm, hbm, collectives, etc.)
        ├── core/               # Core framework (base class, dtypes, config, runner, reporting)
        ├── kernels/            # Reusable JAX/Pallas kernels (e.g., quantize_transpose)
        ├── specs/              # Per-generation hardware specifications (tpu7x, v6e)
        ├── cli.py              # Canonical CLI entry point (tpums)
        └── op_flags.yaml       # Hardware-specific compiler & XLA flag mappings
```
