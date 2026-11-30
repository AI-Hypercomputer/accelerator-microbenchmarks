"""Matrix multiplication and GEMM benchmarks including FP8 support."""

import abc
import dataclasses
from typing import Any, Callable, Optional, Sequence, TypeVar
from accelerator_microbenchmarks.core import base
from accelerator_microbenchmarks.core import checksum
from accelerator_microbenchmarks.core import config
from accelerator_microbenchmarks.core import constants
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.core import registry
from accelerator_microbenchmarks.core import report
from accelerator_microbenchmarks.kernels import quantized_matmul
import jax
import jax.numpy as jnp
import numpy as np

# Unquantized floating-point dtypes supported for inputs and outputs.
_UNQUANTIZED_FLOAT_DTYPES = (
    jnp.bfloat16,
    jnp.float32,
)
# Largest magnitude of sampled integer operands, keeping int8 and wider
# integer GEMMs well inside int32 accumulation.
_MAX_INT_OPERAND_MAGNITUDE = 127
# Element dtype for row/column rescaling factors (SF0, SF1) and rescaling math.
_SCALE_DTYPE = jnp.dtype(jnp.float32)
# Numeric dtypes supported by GEMM: TPU MXUs have no 64-bit path, and
# `get_total_bytes()` counts dtype bits (excluding bool and complex64).
_GEMM_DTYPES = tuple(
    d.jnp_dtype.type
    for d in dtypes.dtypes_matching(jnp.integer, jnp.floating)
    if dtypes.get_dtype_bits(d.jnp_dtype) <= 32
)


def _compute_dtype(lhs_dtype: str, rhs_dtype: str) -> str:
  """The wider operand sets the MXU path (e.g. FP8 for FP8 x INT4)."""
  return str(max(lhs_dtype, rhs_dtype, key=dtypes.get_dtype_bits))


@dataclasses.dataclass
class MatmulShapeParams(base.BaseBenchmarkParams):
  """Shared matrix shape, dtype, and seed parameters for GEMM benchmarks."""

  m: int = dataclasses.field(
      default=1024,
      metadata={
          "min": 1,
          "help": "Matrix dimension M (rows of operand A / output C).",
      },
  )
  k: int = dataclasses.field(
      default=1024,
      metadata={
          "min": 1,
          "help": "Contracting dimension K (columns of A / rows of B).",
      },
  )
  n: int = dataclasses.field(
      default=1024,
      metadata={
          "min": 1,
          "help": "Matrix dimension N (columns of operand B / output C).",
      },
  )
  in_dtype: dtypes.DType = base.dtype_field(
      default=dtypes.DType.BFLOAT16,
      metadata={
          "help": "Input operand data type (e.g. float8_e4m3fn, bfloat16)."
      },
  )
  out_dtype: dtypes.DType = base.dtype_field(
      default=dtypes.DType.BFLOAT16,
      metadata={
          "help": "Output accumulation/result data type (e.g. bfloat16)."
      },
  )
  seed: int = dataclasses.field(
      default=0,
      metadata={"min": 0, "help": "Random seed for tensor initialization."},
  )


@dataclasses.dataclass
class GemmParams(MatmulShapeParams):
  """Configuration parameters for GEMM benchmark."""

  # <= 32-bit numeric dtypes (see `_GEMM_DTYPES`).
  DTYPE_CONSTRAINTS = {
      "in_dtype": _GEMM_DTYPES,
      "rhs_dtype": _GEMM_DTYPES,
      "out_dtype": _GEMM_DTYPES,
  }

  rhs_dtype: dtypes.DType | str = base.dtype_field(
      default="",
      metadata={
          "help": (
              "Data type of B (weights); empty = in_dtype. E.g. in_dtype"
              " float8_e4m3fn with rhs_dtype int4 for an FP8 x INT4 GEMM."
          )
      },
  )
  use_scaling_factors: bool = dataclasses.field(
      default=False,
      metadata={"help": "Apply row-wise/column-wise FP8 scaling factors."},
  )
  transpose_a: bool = dataclasses.field(
      default=False,
      metadata={"help": "Whether to transpose operand matrix A."},
  )
  transpose_b: bool = dataclasses.field(
      default=False,
      metadata={"help": "Whether to transpose operand matrix B."},
  )
  alpha: float = dataclasses.field(
      default=1.0,
      metadata={"help": "Scalar multiplier for GEMM product (alpha * A @ B)."},
  )
  beta: float = dataclasses.field(
      default=0.0,
      metadata={"help": "Scalar multiplier"
                        " for accumulator matrix C (beta * C)."},
  )

  def __post_init__(self):
    if not self.rhs_dtype:
      self.rhs_dtype = self.in_dtype
    super().__post_init__()


TGemmConfig = TypeVar("TGemmConfig", bound=base.BaseBenchmarkParams)
TGemmParams = TypeVar("TGemmParams", bound=GemmParams)


def _sample_normal(key: jax.Array, shape: tuple[int, ...], dtype: Any):
  """Module-level so `jax.jit` reuses its compile cache across calls."""
  return jax.random.normal(key, shape).astype(dtype)


def _sample_operand(
    key: jax.Array, shape: tuple[int, ...], dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Samples N(0, 1) floats, or non-zero integers for integer dtypes."""
  if not jnp.issubdtype(dtype, jnp.integer):
    return _sample_normal(key, shape, dtype)
  # Truncating N(0, 1) to integers zeroes most elements (e.g. `int4` weights),
  # so draw magnitudes in [1, min(dtype max, 127)], signed for signed dtypes.
  max_value = min(
      int(dtypes.get_dtype_max(jnp.dtype(dtype))), _MAX_INT_OPERAND_MAGNITUDE
  )
  if not jnp.issubdtype(dtype, jnp.signedinteger):
    return jax.random.randint(key, shape, 1, max_value + 1).astype(dtype)
  key_magnitude, key_sign = jax.random.split(key)
  values = jax.random.randint(key_magnitude, shape, 1, max_value + 1)
  values = values * jax.random.rademacher(key_sign, shape, dtype=values.dtype)
  return values.astype(dtype)


class BaseGemmBenchmark(base.BaseBenchmark[TGemmConfig]):
  """Base class for GEMM benchmarks.

  Holds the logic that does not depend on the params class: the compute
  roofline, the XProf op fallback, and the intensity and TFLOPS metrics derived
  from `get_total_flops()` and `get_total_bytes()`. Subclasses implement those
  two, and `get_compute_dtype()`, from their own params.
  """

  roofline_mode: constants.RooflineMode = constants.RooflineMode.COMPUTE

  @abc.abstractmethod
  def get_total_flops(self) -> float:
    """Returns the FLOPs of one `run_op` call."""

  def match_xprof_op_fallback(self, event):
    args = event.get("args", {})
    hlo_category = args.get("hlo_category", "")
    return hlo_category.strip('"') == "convolution fusion"

  def get_arithmetic_intensity(self) -> float:
    flops = self.get_total_flops()
    bytes_moved = self.get_total_bytes()
    return flops / bytes_moved if bytes_moved > 0 else 0.0

  def get_workload_metadata(self) -> dict[str, Any]:
    return {
        "total_flops": self.get_total_flops(),
    }

  def calculate_throughput_metrics(
      self, latency_ms: float, prefix: constants.TimingDomain
  ) -> dict[str, Any]:
    total_flops = self.get_total_flops()

    latency_s = latency_ms / 1000.0
    if latency_s == 0:
      tflops_per_sec = float("inf")
    else:
      tflops_per_sec = (total_flops / latency_s) / 1e12

    return {
        f"{prefix}_tflops_per_device": tflops_per_sec,
    }

  def _replicated_sharding(self) -> jax.sharding.NamedSharding:
    """Returns a 2D replicated NamedSharding over `self.mesh`."""
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    return jax.sharding.NamedSharding(
        self.mesh, jax.sharding.PartitionSpec(None, None)
    )

  def _replicated_normal(
      self, key: jax.Array, shape: tuple[int, ...], dtype: Any
  ) -> jax.Array:
    """Samples a normal array replicated on every mesh device.

    Generating under `jit` with a replicated `out_shardings` (as in `hbm.py`)
    produces each shard on its own device, and the key is passed as a host
    array, so no data moves between devices. The result equals eager sampling
    with the same key.
    """
    return self._replicated_sample(_sample_normal, key, shape, dtype)

  def _replicated_sample(
      self,
      sample_fn: Callable[
          [jax.Array, tuple[int, ...], jax.typing.DTypeLike], jax.Array
      ],
      key: jax.Array,
      shape: tuple[int, ...],
      dtype: jax.typing.DTypeLike,
  ) -> jax.Array:
    """Runs module-level `sample_fn` (e.g. `_sample_operand`) replicated."""
    # Replicated sharding for computation ops to avoid discrepancies
    generate = jax.jit(
        sample_fn,
        static_argnums=(1, 2),
        out_shardings=self._replicated_sharding(),
    )
    return generate(np.asarray(key), shape, dtype)


@registry.benchmark_registry.register("gemm", aliases=["gemm_generalized"])
class GeneralizedGemmBenchmark(BaseGemmBenchmark[TGemmParams]):
  """Generalized GEMM benchmark supporting FP8 and throughput projection.

  Pseudo-code: OUT = matmul(IN0, IN1) * rescaling_factor
  """

  Config = GemmParams
  # Per-device GEMM on replicated inputs; no inter-device (ICI) traffic.
  requires_ici: bool = False
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("in_dtype", report.format_str),
      ("rhs_dtype", report.format_str),
      ("out_dtype", report.format_str),
      ("m", report.format_str),
      ("k", report.format_str),
      ("n", report.format_str),
      ("transpose_a", report.format_str),
      ("transpose_b", report.format_str),
      ("alpha", report.format_str),
      ("beta", report.format_str),
      ("use_scaling_factors", report.format_str),
      ("total_flops", report.format_2f),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_tflops_per_chip", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_tflops_per_chip", report.format_2f),
  )

  def setup(self):
    out_dtype = dtypes.parse_dtype(self.config.out_dtype)
    # Rescaled GEMMs accumulate in int32 (int x int) or float32 before the cast
    # to out_dtype; other GEMMs accumulate in out_dtype.
    if self.config.use_scaling_factors:
      both_int = jnp.issubdtype(
          dtypes.parse_dtype(self.config.in_dtype), jnp.integer
      ) and jnp.issubdtype(
          dtypes.parse_dtype(self.config.rhs_dtype), jnp.integer
      )
      dot_acc_dtype = jnp.dtype(jnp.int32 if both_int else jnp.float32)
    else:
      dot_acc_dtype = out_dtype
    alpha = self.config.alpha
    beta = self.config.beta

    @jax.jit
    def gemm_fn(a, b, sf0=None, sf1=None, c=None):
      with jax.named_scope(constants.MARKER):
        # Standard matmul
        lhs_contracting_dim = (0,) if self.config.transpose_a else (1,)
        rhs_contracting_dim = (1,) if self.config.transpose_b else (0,)
        out = jax.lax.dot_general(
            a,
            b,
            dimension_numbers=(
                (lhs_contracting_dim, rhs_contracting_dim),
                ((), ()),
            ),
            preferred_element_type=dot_acc_dtype,
        )
        if alpha != 1.0:
          out = out * alpha
        # Row-wise SF0 (M, 1) and column-wise SF1 (1, N) rescaling of the
        # quantized product as elementwise broadcast multiplies, which fuse
        # into the matmul output epilogue instead of running a K=1
        # (M, 1) @ (1, N) matmul. It runs before `+ beta * C`, so the
        # unquantized C is not rescaled. Multiplying by SF0 and then SF1
        # avoids materializing a 2D SF0 * SF1 tile in vector registers.
        if sf0 is not None and sf1 is not None:
          out = (out.astype(_SCALE_DTYPE) * sf0) * sf1
        if c is not None:
          # Explicit cast avoids TypePromotionError for fp8/fp4/int4 C + f32 out
          # and keeps beta * C in out.dtype when beta != 1.0.
          c = c.astype(out.dtype)
          out = out + (c * beta if beta != 1.0 else c)
        return out.astype(out_dtype)

    self._jit_fn = gemm_fn

  def get_run_identifier(self) -> str:
    run_identifier = (
        f"m_{self.config.m}_k_{self.config.k}_n_{self.config.n}_"
        f"{self.config.in_dtype}_to_{self.config.out_dtype}_"
        f"ta_{self.config.transpose_a}_tb_{self.config.transpose_b}_"
        f"alpha_{self.config.alpha}"
    )
    if self.config.rhs_dtype != self.config.in_dtype:
      run_identifier += f"_rhs_{self.config.rhs_dtype}"
    if self.config.beta != 0.0:
      run_identifier += f"_beta_{self.config.beta}"
    if self.config.use_scaling_factors:
      run_identifier += "_sf"
    return run_identifier

  def generate_inputs(self) -> tuple[Any, ...]:
    (
        m,
        k,
        n,
        transpose_a,
        transpose_b,
    ) = (
        self.config.m,
        self.config.k,
        self.config.n,
        self.config.transpose_a,
        self.config.transpose_b,
    )

    # Resolve dtypes
    in_dtype = dtypes.parse_dtype(self.config.in_dtype)
    out_dtype = dtypes.parse_dtype(self.config.out_dtype)

    key = jax.random.PRNGKey(self.config.seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)

    # Data generation in HBM: N(0, 1) floats, and non-zero integers (see
    # `_sample_operand`) for integer operands such as `int4` weights.
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)
    a = self._replicated_sample(_sample_operand, k1, a_shape, in_dtype)
    b = self._replicated_sample(
        _sample_operand, k2, b_shape, dtypes.parse_dtype(self.config.rhs_dtype)
    )

    # Optional scaling factors: SF0 is (M, 1) and SF1 is (1, N) in float32
    # regardless of transpose_a / transpose_b.
    use_sf = self.config.use_scaling_factors
    sf0 = self._replicated_normal(k3, (m, 1), _SCALE_DTYPE) if use_sf else None
    sf1 = self._replicated_normal(k4, (1, n), _SCALE_DTYPE) if use_sf else None

    use_accumulator_matrix = True if self.config.beta != 0.0 else False
    c = (
        self._replicated_sample(_sample_operand, k5, (m, n), out_dtype)
        if use_accumulator_matrix
        else None
    )

    # Row and column scaling factor vectors (sf0: m x 1, sf1: 1 x n)
    # Unpacked as sf0, sf1 args into gemm_fn(a, b, sf0, sf1, c) if enabled,
    # else (None, None).
    if use_sf:
      sf_args = [sf0, sf1]
    else:
      sf_args = [None, None]

    # Accumulator matrix C (M x N) for fused GEMM addition when beta != 0.0.
    # Unpacked as c arg into gemm_fn(a, b, sf0, sf1, c) if enabled, else [].
    if use_accumulator_matrix:
      acc_args = [c]
    else:
      acc_args = []

    return (a, b, *sf_args, *acc_args)

  def run_op(self, *args) -> jnp.ndarray:
    if self._jit_fn is None:
      raise ValueError("JIT function not initialized.")
    return self._jit_fn(*args)

  def get_compute_dtype(self) -> str:
    """Return the primary data type used for compute math, to determine peak TFLOPS."""
    return _compute_dtype(self.config.in_dtype, self.config.rhs_dtype)

  def get_total_bytes(self) -> float:
    m, k, n = self.config.m, self.config.k, self.config.n
    # Sub-byte dtypes (int4, float4_e2m1fn) are counted at their packed size.
    in_itemsize = dtypes.get_dtype_bytes(self.config.in_dtype)
    rhs_itemsize = dtypes.get_dtype_bytes(self.config.rhs_dtype)
    out_itemsize = dtypes.get_dtype_bytes(self.config.out_dtype)

    # Base memory traffic: Load A (M x K) and B (K x N), Store Out (M x N)
    bytes_a = m * k * in_itemsize
    bytes_b = k * n * rhs_itemsize
    bytes_out = m * n * out_itemsize

    # Optional memory traffic: Load C (M x N) when accumulator matrix is used (beta != 0.0).
    bytes_c = m * n * out_itemsize if self.config.beta != 0.0 else 0
    # Optional memory traffic: Load float32 SF0 (M x 1) and SF1 (1 x N).
    bytes_sf = (
        (m + n) * dtypes.get_dtype_bytes(_SCALE_DTYPE)
        if self.config.use_scaling_factors
        else 0
    )

    return float(bytes_a + bytes_b + bytes_out + bytes_c + bytes_sf)

  def get_total_flops(self) -> float:
    m, k, n = self.config.m, self.config.k, self.config.n
    flops = 2 * m * n * k
    if self.config.use_scaling_factors:
      flops += 2 * m * n
    if self.config.alpha != 1.0:
      flops += m * n
    if self.config.beta != 0.0:
      flops += 2 * m * n if self.config.beta != 1.0 else m * n
    return float(flops)


@dataclasses.dataclass
class GemmThrottlingParams(config.SoakingExecutionParamsMixin, GemmParams):
  """Parameters for GEMM throttling benchmark.

  Inherits soaking window batching (`samples_per_run`) and Phase 2 soak duration
  validation (`min_duration_s > 0.0`; `num_runs` is not used in soaking mode)
  from `SoakingExecutionParamsMixin`, `warmup_tries` and `min_duration_s` from
  `BaseBenchmarkParams`, and matrix shape/dtype parameters from `GemmParams`.
  """


_SOAKING_THERMAL_REPORT_COLUMNS: tuple[
    tuple[str, Callable[[Any], str]], ...
] = (
    (
        (constants.WALL_CLOCK_PRE_SOAKING_P50_MS, report.format_4f),
        (constants.WALL_CLOCK_POST_SOAKING_P50_MS, report.format_4f),
        (constants.WALL_CLOCK_SLOWDOWN_RATIO, report.format_2f),
        (
            constants.WALL_CLOCK_PRE_SOAKING_TFLOPS_PER_DEVICE,
            report.format_2f,
        ),
        (
            constants.WALL_CLOCK_POST_SOAKING_TFLOPS_PER_DEVICE,
            report.format_2f,
        ),
        (constants.XPROF_PRE_SOAKING_P50_MS, report.format_4f),
        (constants.XPROF_POST_SOAKING_P50_MS, report.format_4f),
        (constants.XPROF_SLOWDOWN_RATIO, report.format_2f),
        (constants.XPROF_PRE_SOAKING_TFLOPS_PER_DEVICE, report.format_2f),
        (constants.XPROF_POST_SOAKING_TFLOPS_PER_DEVICE, report.format_2f),
    )
    + tuple(
        (k, report.format_2f) for k in constants.THERMAL_PRE_SOAKING_METRIC_KEYS
    )
    + tuple(
        (k, report.format_2f)
        for k in constants.THERMAL_METRIC_KEYS
        if k != constants.PEAK_TEMP_SOURCE
    )
    + (
        (constants.PEAK_TEMP_SOURCE, report.format_str),
        (constants.PSTATE_REQUESTED, report.format_str),
    )
)


@registry.benchmark_registry.register("gemm_throttling", is_experimental=True)
class GemmThrottlingBenchmark(GeneralizedGemmBenchmark[GemmThrottlingParams]):
  """[EXPERIMENTAL] GEMM throttling benchmark with 3-phase soaking execution and XProf thermal metrics."""

  Config = GemmThrottlingParams
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      tuple(GeneralizedGemmBenchmark.REPORT_SCHEMA)
      + _SOAKING_THERMAL_REPORT_COLUMNS
  )


# Dtypes of the chained GEMM's X and B: the floats whose bit width the checksum
# supports (checksum.SUPPORTED_BITS), so float64 and float4_e2m1fn are excluded.
_CHAIN_DTYPES = tuple(
    d.jnp_dtype.type
    for d in dtypes.dtypes_matching(jnp.floating)
    if checksum.is_checksummable_dtype(d.jnp_dtype)
)


@dataclasses.dataclass
class GemmChainedParams(base.BaseBenchmarkParams):
  """Configuration parameters for chained GEMM determinism benchmark.

  Only the parameters of the chain `X <- X @ B` are exposed: X is M x K and B is
  a square K x K matrix, so there is no separate N.
  """

  # Floats only (see _CHAIN_DTYPES): integer B ~ N(0, 1) / sqrt(k) truncates to
  # all zeros, so the chain collapses to 0 and every device trivially matches.
  DTYPE_CONSTRAINTS = {
      "in_dtype": _CHAIN_DTYPES,
      "out_dtype": _CHAIN_DTYPES,
  }

  # Overrides the inherited field, which keeps its place in the field order.
  # The checksums of every timed run are gathered across hosts, which needs
  # the same number of runs on every host (a mismatch can hang the gather). A
  # min_duration_s loop stops on each host's own clock and cannot guarantee
  # that, while num_runs alone does.
  min_duration_s: float = dataclasses.field(
      default=0.0,
      metadata={
          "min": 0.0,
          "max": 0.0,
          "help": (
              "Not supported; must be 0. Every host must run exactly num_runs"
              " timed runs so that the checksums of every run can be compared"
              " across hosts. Increase num_runs for more coverage."
          ),
      },
  )

  m: int = dataclasses.field(
      default=1024,
      metadata={"min": 1, "help": "Matrix dimension M (rows of X)."},
  )
  k: int = dataclasses.field(
      default=1024,
      metadata={
          "min": 1,
          "help": "Matrix dimension K (columns of X; B is K x K).",
      },
  )
  in_dtype: dtypes.DType = base.dtype_field(
      default=dtypes.DType.BFLOAT16,
      metadata={
          "help": (
              "Input operand data type of each matmul (e.g. float8_e4m3fn,"
              " bfloat16)."
          )
      },
  )
  out_dtype: dtypes.DType = base.dtype_field(
      default=dtypes.DType.BFLOAT16,
      metadata={"help": "Data type of X after each matmul (e.g. bfloat16)."},
  )
  seed: int = dataclasses.field(
      default=0,
      metadata={"min": 0, "help": "Random seed for X and B initialization."},
  )
  chain_length: int = dataclasses.field(
      default=1,
      metadata={
          "min": 1,
          "help": "Number of sequential matrix multiplications in the chain.",
      },
  )


def make_inputs_fn(
    mesh: jax.sharding.Mesh,
    m: int,
    k: int,
    in_dtype: Any,
    seed: int,
):
  """Returns the jitted `() -> (x0, b)` that generates the chain's inputs.

  X0 (M x K) and B (K x K, scaled by 1/sqrt(K)) are seeded Gaussians cast to
  `in_dtype` and replicated over `mesh`. Every device generates its own replica,
  from a PRNG key built inside the jitted function: nothing is computed on one
  device and copied to the others, so a fault during input generation only
  affects the faulty device's checksum.
  """
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

  def inputs_fn():
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
    x0 = jax.random.normal(k1, (m, k)).astype(in_dtype)
    b = (jax.random.normal(k2, (k, k)) / jnp.sqrt(jnp.float32(k))).astype(
        in_dtype
    )
    return x0, b

  return jax.jit(inputs_fn, out_shardings=(replicated, replicated))


def make_chain_fn(
    mesh: jax.sharding.Mesh,
    chain_length: int,
    in_dtype: Any,
    out_dtype: Any,
):
  """Returns the jitted chain `(x0, b) -> X`, i.e. the timed `run_op`.

  Every device of `mesh` runs, on its own replicas and without collectives,
  `chain_length` steps of `X <- dot(X.astype(in_dtype), b).astype(out_dtype)`
  under the MARKER scope. Block `d` of X along axis 0 is the final X of mesh
  device `d`, i.e. the layout `checksum.make_checksum_fn` takes.

  Raises:
    ValueError: If `chain_length` < 1.
  """
  if chain_length < 1:
    raise ValueError(f"chain_length must be >= 1, got {chain_length}.")
  pspec = jax.sharding.PartitionSpec

  def per_device(x0, b):

    def step(_, x):
      return jax.lax.dot_general(
          x.astype(in_dtype), b, dimension_numbers=(((1,), (0,)), ((), ()))
      ).astype(out_dtype)

    with jax.named_scope(constants.MARKER):
      return jax.lax.fori_loop(0, chain_length, step, x0.astype(out_dtype))

  @jax.jit
  def chain_fn(x0, b):
    return jax.shard_map(
        per_device,
        mesh=mesh,
        in_specs=(pspec(), pspec()),
        out_specs=pspec(tuple(mesh.axis_names)),
        check_vma=False,
    )(x0, b)

  return chain_fn


TGemmChainedConfig = TypeVar("TGemmChainedConfig", bound=GemmChainedParams)


@registry.benchmark_registry.register("gemm_chained", is_experimental=True)
class GemmChainedBenchmark(BaseGemmBenchmark[TGemmChainedConfig]):
  """[EXPERIMENTAL] Chained GEMM determinism benchmark with cross-host per-device checksum comparison."""

  # Runtime: the params dataclass the CLI / YAML loader instantiates.
  Config = GemmChainedParams
  # Per-device chained GEMM with host-side checksum comparison; no ICI.
  requires_ici: bool = False
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("in_dtype", report.format_str),
      ("out_dtype", report.format_str),
      ("m", report.format_str),
      ("k", report.format_str),
      ("chain_length", report.format_str),
      (checksum.ALL_DEVICES_VALID_CHECKSUM, report.format_str),
      (checksum.INTRA_HOST_CHECKSUM_MATCH, report.format_str),
      (checksum.GLOBAL_CHECKSUM_MATCH, report.format_str),
      ("total_flops", report.format_2f),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_tflops_per_chip", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_tflops_per_chip", report.format_2f),
  )

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._checksum_fn: Optional[Callable[[jax.Array], jax.Array]] = None
    # This host's `checksum.checksum_local_rows` result of each timed run, in
    # run order.
    self._local_runs: list[Any] = []

  def setup(self):
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    in_dtype = dtypes.parse_dtype(self.config.in_dtype)
    out_dtype = dtypes.parse_dtype(self.config.out_dtype)
    self._jit_fn = make_chain_fn(
        mesh=self.mesh,
        chain_length=self.config.chain_length,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
    )
    self._checksum_fn = checksum.make_checksum_fn(self.mesh)
    self._local_runs = []

  def get_run_identifier(self) -> str:
    return (
        f"m_{self.config.m}_k_{self.config.k}_"
        f"{self.config.in_dtype}_to_{self.config.out_dtype}_"
        f"chain_{self.config.chain_length}"
    )

  def generate_inputs(self) -> tuple[Any, ...]:
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    inputs_fn = make_inputs_fn(
        mesh=self.mesh,
        m=self.config.m,
        k=self.config.k,
        in_dtype=dtypes.parse_dtype(self.config.in_dtype),
        seed=self.config.seed,
    )
    return inputs_fn()

  def run_op(self, *args) -> jax.Array:
    if self._jit_fn is None:
      raise ValueError("JIT function not initialized.")
    # Timed: runs only the chain. Each run's final X is checksummed in
    # `post_run_processing`, after the run's timer stops.
    return self._jit_fn(*args)

  def post_run_processing(self, outputs: jax.Array, run_index: int) -> None:
    del run_index  # The rows are kept in run order.
    if self._checksum_fn is None:
      raise ValueError("Checksum function not initialized.")
    # Blocks on the readback, so the checksum does not run in the next run's
    # timed window. Never raises once initialized.
    self._local_runs.append(
        checksum.checksum_local_rows(outputs, self._checksum_fn)
    )

  def get_total_bytes(self) -> float:
    m, k = self.config.m, self.config.k
    in_itemsize = jnp.dtype(dtypes.parse_dtype(self.config.in_dtype)).itemsize
    out_itemsize = jnp.dtype(dtypes.parse_dtype(self.config.out_dtype)).itemsize
    # Per step: load X (M x K) and B (K x K), store X (M x K).
    step_bytes = (m * k + k * k) * in_itemsize + m * k * out_itemsize
    return float(self.config.chain_length * step_bytes)

  def get_total_flops(self) -> float:
    m, k = self.config.m, self.config.k
    return float(self.config.chain_length * 2 * m * k * k)

  def get_compute_dtype(self) -> str:
    """Return the primary data type used for compute math, to determine peak TFLOPS."""
    return self.config.in_dtype

  def calculate_metrics(self, times_ms: list[float]) -> dict[str, Any]:
    metrics = super().calculate_metrics(times_ms)
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    metrics.update(
        checksum.gather_and_compare_checksums(self._local_runs, self.mesh)
    )
    return metrics


@dataclasses.dataclass
class GemmPulseParams(config.PulseExecutionParamsMixin, GemmChainedParams):
  """Configuration parameters for multi-cycle chained GEMM pulse benchmark."""

  min_duration_s: float = dataclasses.field(
      default=0.0,
      metadata={
          "min": 0.0,
          "help": (
              "Minimum total duration in seconds of the untraced middle"
              " soaking phase between pre_soaking_window and"
              " post_soaking_window (>= 0.0)."
          ),
      },
  )
  enable_checksum: bool = dataclasses.field(
      default=True,
      metadata={
          "help": "Compute and verify per-device 64-bit checksums per window.",
      },
  )


@registry.benchmark_registry.register("gemm_pulse", is_experimental=True)
class GemmPulseBenchmark(GemmChainedBenchmark[GemmPulseParams]):
  """[EXPERIMENTAL] Chained GEMM multi-cycle determinism and pulse benchmark."""

  Config = GemmPulseParams
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      tuple(GemmChainedBenchmark.REPORT_SCHEMA)
      + (
          ("num_cycles", report.format_str),
          ("idle_s", report.format_str),
          ("enable_checksum", report.format_str),
      )
      + _SOAKING_THERMAL_REPORT_COLUMNS
  )

  def get_run_identifier(self) -> str:
    return (
        f"{super().get_run_identifier()}_cycles_{self.config.num_cycles}_"
        f"idle_{self.config.idle_s}_dur_{self.config.min_duration_s}_"
        f"checksum_{self.config.enable_checksum}"
    )

  def post_run_processing(self, outputs: jax.Array, run_index: int) -> None:
    if self.config.enable_checksum:
      super().post_run_processing(outputs, run_index)

  def calculate_metrics(self, times_ms: list[float]) -> dict[str, Any]:
    if self.config.enable_checksum:
      return super().calculate_metrics(times_ms)
    return super(GemmChainedBenchmark, self).calculate_metrics(times_ms)


class QuantScaling(constants.ParamEnum):
  """Calibration method used to derive the quantization scaling factors.

  Attributes:
    DYNAMIC: Scales are computed on the fly from the absolute maximum of each
      row, column, or sub-channel block (`scale = amax / Q_MAX`).
    STATIC: Uses a fixed, compile-time clip bound `0.5 * Q_MAX` (`scale = 0.5`)
      with no `amax` reduction. A non-unit (`!= 1.0`) power-of-2 scale prevents
      XLA from folding away the scale/dequantize multiplications as identity
      no-ops while scaling inputs without mantissa rounding loss.
  """

  DYNAMIC = "dynamic"
  STATIC = "static"


def _quantize_per_channel(
    x: jax.Array,
    *,
    reduce_axis: int,
    quant_dtype: jax.typing.DTypeLike,
    scaling: QuantScaling,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `x` per channel along `reduce_axis`."""
  if scaling not in (QuantScaling.DYNAMIC, QuantScaling.STATIC):
    raise ValueError(
        f"Unsupported scaling mode '{scaling}'; expected 'dynamic' or 'static'."
    )
  return quantized_matmul.quantize_tile(
      x,
      q_dtype=quant_dtype,
      reduce_axis=reduce_axis,
      dynamic=(scaling == QuantScaling.DYNAMIC),
  )


@dataclasses.dataclass
class QuantizedGemmParams(MatmulShapeParams):
  """Configuration parameters for the `gemm_quantized` microbenchmark."""

  DTYPE_CONSTRAINTS = {
      "in_dtype": _UNQUANTIZED_FLOAT_DTYPES,
      "quant_dtype": (jnp.float8_e4m3fn, jnp.float8_e5m2, jnp.int8),
      "rhs_quant_dtype": (
          jnp.float8_e4m3fn,
          jnp.float8_e5m2,
          jnp.int8,
          jnp.int4,
      ),
      "out_dtype": _UNQUANTIZED_FLOAT_DTYPES,
  }

  quant_dtype: dtypes.DType = base.dtype_field(
      default=dtypes.DType.FLOAT8_E4M3FN,
      metadata={
          "help": (
              "Quantized LHS (and default RHS) operand data type fed to the"
              " MXU (e.g. 'float8_e4m3fn', 'int8')."
          )
      },
  )
  rhs_quant_dtype: dtypes.DType = base.dtype_field(
      default=dtypes.DType.FLOAT8_E4M3FN,
      metadata={
          "help": (
              "Quantized RHS (B) operand data type. Defaults to `quant_dtype`;"
              " also supports 'int4' when `quant_dtype` is FP8"
              " ('float8_e4m3fn' or 'float8_e5m2')."
          )
      },
  )
  prequantize_rhs: bool = dataclasses.field(
      default=False,
      metadata={
          "help": (
              "If True (weight-offline), quantize B to rhs_quant_dtype (and"
              " precompute float32 RHS scales) once before the timed loop; if"
              " False, quantize both A and B inside the timed step."
          )
      },
  )
  scaling: QuantScaling = dataclasses.field(
      default=QuantScaling.DYNAMIC,
      metadata={
          "help": (
              "Scale calibration: 'dynamic' (amax computed on the fly) or"
              " 'static' (fixed clip bound 0.5 * Q_MAX, i.e. scale = 0.5)."
          )
      },
  )
  dequantize: bool = dataclasses.field(
      default=False,
      metadata={
          "help": (
              "If True, apply LHS and RHS dequantization scales: rescaling the"
              " final accumulator per channel when subchannel_size == 0, or"
              " rescaling each sub-channel partial dot inside the K loop when"
              " subchannel_size > 0. With subchannel_size > 0 and dynamic"
              " scaling, dequantize=False sums differently scaled partial dots"
              " and serves as a diagnostic ablation for isolating rescaling"
              " cost rather than a recoverable GEMM output."
          )
      },
  )
  subchannel_size: int = dataclasses.field(
      default=0,
      metadata={
          "min": 0,
          "help": (
              "Sub-channel quantization group size along K (multiple of 128,"
              " e.g. 128 or 512). 0 uses per-channel (1 x K) quantization;"
              " subchannel_size > 0 dispatches to the fused Pallas"
              " quantized_matmul kernel."
          ),
      },
  )
  block_m: int = dataclasses.field(
      default=0,
      metadata={
          "min": 0,
          "help": (
              "Explicit Pallas M tile size override (0 = automatic hardware"
              " VMEM sizing; requires subchannel_size > 0 and must be set"
              " together with block_k and block_n)."
          ),
      },
  )
  block_k: int = dataclasses.field(
      default=0,
      metadata={
          "min": 0,
          "help": (
              "Explicit Pallas K tile size override (0 = automatic hardware"
              " VMEM sizing; requires subchannel_size > 0 and must be set"
              " together with block_m and block_n)."
          ),
      },
  )
  block_n: int = dataclasses.field(
      default=0,
      metadata={
          "min": 0,
          "help": (
              "Explicit Pallas N tile size override (0 = automatic hardware"
              " VMEM sizing; requires subchannel_size > 0 and must be set"
              " together with block_m and block_k)."
          ),
      },
  )

  def __post_init__(self):
    if "rhs_quant_dtype" not in self._explicit_fields:
      self.rhs_quant_dtype = self.quant_dtype
    super().__post_init__()
    quantized_matmul.validate_quant_dtype_pair(
        dtypes.parse_dtype(self.quant_dtype),
        dtypes.parse_dtype(self.rhs_quant_dtype),
    )
    explicit_blocks = (self.block_m, self.block_k, self.block_n)
    if self.subchannel_size > 0:
      if any(explicit_blocks) and not all(explicit_blocks):
        raise ValueError(
            "block_m, block_k, and block_n must all be specified together or"
            " all left at 0."
        )
      quantized_matmul.check_tile_shapes(
          self.m,
          self.k,
          self.n,
          sc_size=self.subchannel_size,
          block_m=self.block_m if all(explicit_blocks) else None,
          block_k=self.block_k if all(explicit_blocks) else None,
          block_n=self.block_n if all(explicit_blocks) else None,
          sc_name="subchannel_size",
      )
    elif any(explicit_blocks):
      raise ValueError(
          "block_m, block_k, and block_n require subchannel_size > 0."
      )

  def with_generation_defaults(
      self, param_defaults: dict[str, Any]
  ) -> base.BaseBenchmarkParams:
    if (
        param_defaults
        and "quant_dtype" in param_defaults
        and "quant_dtype" not in self._explicit_fields
        and "rhs_quant_dtype" not in param_defaults
        and "rhs_quant_dtype" not in self._explicit_fields
    ):
      param_defaults = {
          **param_defaults,
          "rhs_quant_dtype": param_defaults["quant_dtype"],
      }
    return super().with_generation_defaults(param_defaults)


@registry.benchmark_registry.register("gemm_quantized", is_experimental=True)
class QuantizedGemmBenchmark(BaseGemmBenchmark[QuantizedGemmParams]):
  """[EXPERIMENTAL] GEMM with per-channel or sub-channel quantization."""

  Config = QuantizedGemmParams  # pylint: disable=invalid-name
  requires_ici: bool = False
  REPORT_SCHEMA: Sequence[tuple[str, Callable[[Any], str]]] = (
      ("in_dtype", report.format_str),
      ("quant_dtype", report.format_str),
      ("rhs_quant_dtype", report.format_str),
      ("out_dtype", report.format_str),
      ("m", report.format_str),
      ("k", report.format_str),
      ("n", report.format_str),
      ("subchannel_size", report.format_str),
      ("prequantize_rhs", report.format_str),
      ("scaling", report.format_str),
      ("dequantize", report.format_str),
      ("total_flops", report.format_2f),
      ("wall_clock_p50_ms", report.format_4f),
      ("wall_clock_tflops_per_chip", report.format_2f),
      ("xprof_p50_ms", report.format_4f),
      ("xprof_tflops_per_chip", report.format_2f),
  )

  _resolved_blocks: tuple[int, int, int] | None = None
  _selected_cache_lhs: bool | None = None

  def get_compute_dtype(self) -> str:
    """Returns the LHS quantized dtype, which determines the MXU peak TFLOPS."""
    return str(self.config.quant_dtype)

  def _resolve_pallas_blocks(self) -> tuple[int, int, int]:
    """Resolves `(block_m, block_k, block_n)` for Pallas sub-channel mode."""
    cfg = self.config
    if cfg.subchannel_size <= 0:
      raise ValueError("Pallas blocks require subchannel_size > 0.")
    if cfg.block_m > 0:
      return cfg.block_m, cfg.block_k, cfg.block_n
    return quantized_matmul.default_quantized_matmul_blocks(
        cfg.m,
        cfg.k,
        cfg.n,
        sc_size=cfg.subchannel_size,
        in_dtype=dtypes.parse_dtype(cfg.in_dtype),
        out_dtype=dtypes.parse_dtype(cfg.out_dtype),
        quant_dtype=dtypes.parse_dtype(cfg.quant_dtype),
        prequantize_rhs=cfg.prequantize_rhs,
        rhs_quant_dtype=dtypes.parse_dtype(cfg.rhs_quant_dtype),
        dequantize=cfg.dequantize,
        dynamic=cfg.scaling == QuantScaling.DYNAMIC,
    )

  def _resolve_selected_cache_lhs(self, bm: int, bk: int, bn: int) -> bool:
    """Returns whether cross-N-tile LHS caching is active for the blocks."""
    cfg = self.config
    return quantized_matmul.should_cache_quantized_lhs(
        cfg.m,
        cfg.k,
        cfg.n,
        sc_size=cfg.subchannel_size,
        block_m=bm,
        block_k=bk,
        block_n=bn,
        in_dtype=dtypes.parse_dtype(cfg.in_dtype),
        out_dtype=dtypes.parse_dtype(cfg.out_dtype),
        quant_dtype=dtypes.parse_dtype(cfg.quant_dtype),
        prequantize_rhs=cfg.prequantize_rhs,
        rhs_quant_dtype=dtypes.parse_dtype(cfg.rhs_quant_dtype),
        dequantize=cfg.dequantize,
        dynamic=cfg.scaling == QuantScaling.DYNAMIC,
    )

  def setup(self):
    if self.mesh is None:
      raise ValueError("Mesh not initialized.")
    cfg = self.config
    quant_dtype = dtypes.parse_dtype(cfg.quant_dtype)
    rhs_quant_dtype = dtypes.parse_dtype(cfg.rhs_quant_dtype)
    out_dtype = dtypes.parse_dtype(cfg.out_dtype)

    if cfg.subchannel_size > 0:
      bm, bk, bn = self._resolve_pallas_blocks()
      self._resolved_blocks = (bm, bk, bn)
      self._selected_cache_lhs = self._resolve_selected_cache_lhs(bm, bk, bn)
      sc_size = cfg.subchannel_size
      is_dynamic = cfg.scaling == QuantScaling.DYNAMIC
      replicated = jax.sharding.PartitionSpec(None, None)

      def per_device_pallas_fn(a, b_or_qb, sf_b=None):
        with jax.named_scope(constants.MARKER):
          return quantized_matmul.quantized_matmul(
              a,
              b_or_qb,
              sc_size=sc_size,
              block_m=bm,
              block_k=bk,
              block_n=bn,
              quant_dtype=quant_dtype,
              rhs_quant_dtype=rhs_quant_dtype,
              out_dtype=out_dtype,
              prequantize_rhs=cfg.prequantize_rhs,
              w_scales=(
                  sf_b if (cfg.prequantize_rhs and cfg.dequantize) else None
              ),
              dynamic=is_dynamic,
              dequantize=cfg.dequantize,
          )

      in_specs = (
          (replicated, replicated, jax.sharding.PartitionSpec(None, None, None))
          if cfg.prequantize_rhs
          else (replicated, replicated)
      )
      self._jit_fn = jax.jit(
          jax.shard_map(
              per_device_pallas_fn,
              mesh=self.mesh,
              in_specs=in_specs,
              out_specs=replicated,
              check_vma=False,
          )
      )
      return

    self._resolved_blocks = None
    self._selected_cache_lhs = None
    both_int = jnp.issubdtype(quant_dtype, jnp.integer) and jnp.issubdtype(
        rhs_quant_dtype, jnp.integer
    )
    dot_acc_dtype = jnp.int32 if both_int else jnp.float32

    def _quantize_lhs_and_dot(a, qb, sf_b):
      qa, sf_a = _quantize_per_channel(
          a,
          reduce_axis=1,
          quant_dtype=quant_dtype,
          scaling=cfg.scaling,
      )
      acc = jax.lax.dot_general(
          qa,
          qb,
          dimension_numbers=(((1,), (0,)), ((), ())),
          preferred_element_type=dot_acc_dtype,
      )
      if cfg.dequantize:
        acc = acc.astype(jnp.float32) * (sf_a * sf_b)
      return acc.astype(out_dtype)

    if cfg.prequantize_rhs:

      @jax.jit
      def quant_gemm_offline_fn(a, qb, sf_b):
        with jax.named_scope(constants.MARKER):
          return _quantize_lhs_and_dot(a, qb, sf_b)

      self._jit_fn = quant_gemm_offline_fn
    else:

      @jax.jit
      def quant_gemm_fn(a, b):
        with jax.named_scope(constants.MARKER):
          qb, sf_b = _quantize_per_channel(
              b,
              reduce_axis=0,
              quant_dtype=rhs_quant_dtype,
              scaling=cfg.scaling,
          )
          return _quantize_lhs_and_dot(a, qb, sf_b)

      self._jit_fn = quant_gemm_fn

  def get_run_identifier(self) -> str:
    cfg = self.config
    quant_str = (
        f"{cfg.quant_dtype}"
        if cfg.rhs_quant_dtype == cfg.quant_dtype
        else f"{cfg.quant_dtype}_rhs_{cfg.rhs_quant_dtype}"
    )
    run_id = (
        f"m_{cfg.m}_k_{cfg.k}_n_{cfg.n}_"
        f"{cfg.in_dtype}_to_{quant_str}_{cfg.scaling}_out_{cfg.out_dtype}"
    )
    if cfg.subchannel_size > 0:
      run_id += f"_sc{cfg.subchannel_size}"
      if cfg.block_m > 0:
        run_id += f"_bm{cfg.block_m}_bk{cfg.block_k}_bn{cfg.block_n}"
    if cfg.dequantize:
      run_id += "_dequant"
    if cfg.prequantize_rhs:
      run_id += "_weight_offline"
    return run_id

  def get_workload_metadata(self) -> dict[str, Any]:
    metadata = super().get_workload_metadata()
    if self.config.subchannel_size > 0:
      bm, bk, bn = (
          self._resolved_blocks
          if self._resolved_blocks is not None
          else self._resolve_pallas_blocks()
      )
      metadata["selected_block_m"] = bm
      metadata["selected_block_k"] = bk
      metadata["selected_block_n"] = bn
      metadata["selected_cache_lhs"] = (
          self._selected_cache_lhs
          if self._selected_cache_lhs is not None
          else self._resolve_selected_cache_lhs(bm, bk, bn)
      )
    return metadata

  def generate_inputs(self) -> tuple[Any, ...]:
    cfg = self.config
    in_dtype = dtypes.parse_dtype(cfg.in_dtype)
    key_a, key_b = jax.random.split(jax.random.PRNGKey(cfg.seed))
    a = self._replicated_normal(key_a, (cfg.m, cfg.k), in_dtype)
    b = self._replicated_normal(key_b, (cfg.k, cfg.n), in_dtype)
    if not cfg.prequantize_rhs:
      return (a, b)

    replicated = self._replicated_sharding()
    rhs_quant_dtype = dtypes.parse_dtype(cfg.rhs_quant_dtype)
    if cfg.subchannel_size > 0:
      replicated_3d = jax.sharding.NamedSharding(
          replicated.mesh, jax.sharding.PartitionSpec(None, None, None)
      )
      quantize_sc_fn = jax.jit(
          quantized_matmul.quantize_subchannel,
          static_argnames=("sc_size", "quant_dtype", "dynamic"),
          out_shardings=(replicated, replicated_3d),
      )
      qb, sf_b = quantize_sc_fn(
          b,
          sc_size=cfg.subchannel_size,
          quant_dtype=rhs_quant_dtype,
          dynamic=cfg.scaling == QuantScaling.DYNAMIC,
      )
    else:
      quantize_rhs_fn = jax.jit(
          _quantize_per_channel,
          static_argnames=("reduce_axis", "quant_dtype", "scaling"),
          out_shardings=(replicated, replicated),
      )
      qb, sf_b = quantize_rhs_fn(
          b,
          reduce_axis=0,
          quant_dtype=rhs_quant_dtype,
          scaling=cfg.scaling,
      )
    return (a, qb, sf_b)

  def run_op(self, *args) -> jax.Array:
    if self._jit_fn is None:
      raise ValueError("JIT function not initialized.")
    return self._jit_fn(*args)

  def get_total_bytes(self) -> float:
    """Returns algorithmic HBM bytes (A, B or B_q + w_scales, and OUT)."""
    cfg = self.config
    m, k, n = cfg.m, cfg.k, cfg.n
    in_bytes = dtypes.get_dtype_bytes(cfg.in_dtype)
    rhs_bytes = (
        dtypes.get_dtype_bytes(cfg.rhs_quant_dtype)
        if cfg.prequantize_rhs
        else in_bytes
    )
    scale_bytes = (
        (k // cfg.subchannel_size) * n * 4
        if (cfg.prequantize_rhs and cfg.dequantize and cfg.subchannel_size > 0)
        else 0
    )
    out_bytes = dtypes.get_dtype_bytes(cfg.out_dtype)
    return float(
        m * k * in_bytes + k * n * rhs_bytes + scale_bytes + m * n * out_bytes
    )

  def get_total_flops(self) -> float:
    m, k, n = self.config.m, self.config.k, self.config.n
    return float(2 * m * n * k)
