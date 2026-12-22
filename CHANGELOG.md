# Changelog

All notable user-facing changes to TPUMS, newest first. Versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.0.0] - 2026-12-22

First release of the redesigned TPUMS. It replaces the v1 scripts, kept at tag
`v1.1-legacy` and branch `main_legacy`. Configs, CLI, and output columns are not
compatible with v1.

- `tpums` CLI: `platform describe`, `benchmark list`, `benchmark run`,
  `benchmark run-config`, parameter sweeps, and custom XLA flags.
- Benchmarks for TPU v6e and TPU7x: GEMM, HBM, host transfers,
  device-to-device, ICI collectives, and multi-slice DCN collectives.
- Latency, bandwidth (GB/s), and TFLOPs metrics from XProf device timing,
  multi-host aware.
- Canonical saturating configs, a GKE automation pipeline, and a docs site.
- Requires Python 3.12+, JAX 0.12.0, and `tpu-sync-jax` 0.1.1.
