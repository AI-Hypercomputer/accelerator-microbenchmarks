"""Fused Pallas TPU kernel for sub-channel blockwise quantized GEMM."""

from typing import NamedTuple

from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.kernels import tiling
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

# Hardware-independent default TPU compact tiling `(sublanes, lanes)` used for
# pre-init CLI/config shape validation (before XLA flags and JAX distributed
# init run). Post-init kernel helpers pass `pltpu.Tiling.COMPACT.shape`
# dynamically so chip-specific sublane counts are respected at trace time.
_DEFAULT_SUBLANES = 8
_DEFAULT_LANES = 128

# Usable fraction (60%) of per-core VMEM for explicit DMA tile buffers plus
# `acc_scratch` (e.g., <= 76.8 MiB on 128 MiB VMEM, admitting the 64 MiB
# `(2048, 2048, 2048)` tile; <= 38.4 MiB on 64 MiB VMEM), leaving ~40% headroom
# for in-kernel float32 quantization/dot strips (~10-25 MiB) and XLA
# overlay/SparseCore reserved VMEM.
_USABLE_VMEM_NUMERATOR = 3
_USABLE_VMEM_DENOMINATOR = 5

# Maximum number of float32 elements per inner N-strip (`16 * mxu_col^2`, e.g.
# `4 MiB` on 256-wide MXUs) to bound live in-kernel `float32` quantization and
# dot temporaries within the VMEM scratch headroom across TPU generations.
_MAX_ACC_STRIP_MXU_BLOCKS = 16

# Upper bound on statically unrolled inner `(steps_k * steps_n)` bodies in
# weight-offline mode to prevent excessive MLIR/IMEM code size on compressed
# RHS tiles with small `sc_size`.
_MAX_UNROLLED_BODIES = 128

# Shared quantization constants used by both Pallas kernels and per-channel
# benchmark helpers.
_DYNAMIC_AMAX_EPS = 1e-7
_STATIC_SCALE_FACTOR = 0.5

# Supported unquantized float and quantized dtypes.
_SUPPORTED_FLOAT_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))
_SUPPORTED_LHS_QUANT_DTYPES = (
    jnp.dtype(jnp.float8_e4m3fn),
    jnp.dtype(jnp.float8_e5m2),
    jnp.dtype(jnp.int8),
)
_SUPPORTED_RHS_QUANT_DTYPES = (
    jnp.dtype(jnp.float8_e4m3fn),
    jnp.dtype(jnp.float8_e5m2),
    jnp.dtype(jnp.int8),
    jnp.dtype(jnp.int4),
)


def default_vmem_budget_bytes() -> int:
  """Returns per-TensorCore VMEM capacity in bytes from TPU hardware specs."""
  return pltpu.get_tpu_info().vmem_capacity_bytes


def _mxu_column_size() -> int:
  """Returns the hardware MXU systolic column width (`128` or `256`)."""
  return pltpu.get_tpu_info().mxu_column_size


def _w_scales_tile_bytes(
    block_k: int,
    block_n: int,
    sc_size: int,
    *,
    tiling_shape: tuple[int, int],
) -> int:
  """Returns the padded VMEM footprint of one `[steps_k, 1, block_n]` f32 tile."""
  # XLA/Mosaic assigns match-dimension tiling `T(1, lanes)` (512 B per 128
  # lanes) to 32-bit `[steps_k, 1, block_n]` buffers and rounds the span buffer
  # up to one `(sublanes, lanes)` chunk (4 KiB).
  sublanes, lanes = tiling_shape
  span_bytes = max(1, block_k // sc_size) * pl.align_to(block_n, lanes) * 4
  return pl.align_to(span_bytes, sublanes * lanes * 4)


def _resolve_rhs_bits(
    in_dtype: jax.typing.DTypeLike,
    *,
    prequantize_rhs: bool,
    rhs_quant_dtype: jax.typing.DTypeLike | None,
) -> int:
  """Returns the HBM/VMEM element bitwidth of the RHS operand."""
  if not prequantize_rhs:
    return dtypes.get_dtype_bits(jnp.dtype(in_dtype))
  if rhs_quant_dtype is None:
    raise ValueError("rhs_quant_dtype is required when prequantize_rhs=True.")
  rhs_dt = jnp.dtype(rhs_quant_dtype)
  if rhs_dt not in _SUPPORTED_RHS_QUANT_DTYPES:
    raise ValueError(
        "rhs_quant_dtype must be float8_e4m3fn, float8_e5m2, int8, or int4,"
        f" got {rhs_dt}."
    )
  return dtypes.get_dtype_bits(rhs_dt)


def _estimate_vmem_bytes(
    m: int,
    k: int,
    n: int,
    block_m: int,
    block_k: int,
    block_n: int,
    *,
    sc_size: int,
    in_bits: int,
    rhs_bits: int,
    out_bits: int,
    acc_bits: int,
    has_w_scales: bool,
    tiling_shape: tuple[int, int],
) -> int:
  """Estimates explicit DMA buffer and accumulator VMEM bytes."""
  lhs_bufs = 1 if (block_m == m and block_k == k) else 2
  rhs_bufs = 1 if (block_k == k and block_n == n) else 2
  out_bufs = 1 if (block_m == m and block_n == n) else 2
  lhs_bytes = lhs_bufs * tiling.padded_tile_bytes(
      block_m, block_k, in_bits, tiling_shape=tiling_shape
  )
  rhs_bytes = rhs_bufs * tiling.padded_tile_bytes(
      block_k, block_n, rhs_bits, tiling_shape=tiling_shape
  )
  out_bytes = out_bufs * tiling.padded_tile_bytes(
      block_m, block_n, out_bits, tiling_shape=tiling_shape
  )
  acc_bytes = tiling.padded_tile_bytes(
      block_m, block_n, acc_bits, tiling_shape=tiling_shape
  )
  scale_bytes = 0
  if has_w_scales:
    scale_bytes = rhs_bufs * _w_scales_tile_bytes(
        block_k, block_n, sc_size, tiling_shape=tiling_shape
    )
  return lhs_bytes + rhs_bytes + out_bytes + acc_bytes + scale_bytes


def check_tile_shapes(
    m: int,
    k: int,
    n: int,
    *,
    sc_size: int,
    block_m: int | None = None,
    block_k: int | None = None,
    block_n: int | None = None,
    tiling_shape: tuple[int, int] = (_DEFAULT_SUBLANES, _DEFAULT_LANES),
    sc_name: str = "sc_size",
) -> None:
  """Validates hardware-independent matrix, sub-channel, and tile shapes.

  Uses `(8, 128)` defaults by default so CLI/config validation never triggers
  `pltpu.get_tpu_info()` or initializes the JAX backend before XLA flags and
  distributed init run. Post-init callers pass `pltpu.Tiling.COMPACT.shape`.

  Args:
    m: Rows of `lhs` and output.
    k: Contracting dimension shared by `lhs` and `rhs`.
    n: Columns of `rhs` and output.
    sc_size: Sub-channel quantization group size along `K`.
    block_m: Optional explicit tile size along `M`.
    block_k: Optional explicit tile size along `K`.
    block_n: Optional explicit tile size along `N`.
    tiling_shape: `(sublanes, lanes)` alignment tuple.
    sc_name: Parameter name used in error messages (e.g. `sc_size` or
      `subchannel_size`).

  Raises:
    ValueError: If matrix shapes, `sc_size`, divisibility, or tile alignment
      constraints are violated.
  """
  if m <= 0 or k <= 0 or n <= 0:
    raise ValueError(f"Matrix dimensions ({m}, {k}, {n}) must be positive.")
  sublanes, lanes = tiling_shape
  if sc_size <= 0 or sc_size >= k or k % sc_size != 0:
    raise ValueError(
        f"{sc_name} must satisfy 0 < {sc_name} < k and divide k={k}, got"
        f" {sc_name}={sc_size}."
    )
  if sc_size % lanes != 0:
    raise ValueError(
        f"{sc_name}={sc_size} must be a multiple of lanes={lanes}."
    )
  blocks = (block_m, block_k, block_n)
  if all(b is None for b in blocks):
    return
  if any(b is None for b in blocks):
    raise ValueError(
        "block_m, block_k, and block_n must all be specified together or all"
        " be None."
    )
  assert block_m is not None and block_k is not None and block_n is not None
  if block_m <= 0 or block_k <= 0 or block_n <= 0:
    raise ValueError(
        "Tile sizes (block_m, block_k, block_n) must be positive, got"
        f" ({block_m}, {block_k}, {block_n})."
    )
  if m % block_m != 0 or k % block_k != 0 or n % block_n != 0:
    raise ValueError(
        f"Tile sizes ({block_m}, {block_k}, {block_n}) must divide matrix"
        f" dimensions ({m}, {k}, {n})."
    )
  if block_k % sc_size != 0:
    raise ValueError(
        f"block_k={block_k} must be divisible by {sc_name}={sc_size}."
    )
  if block_m < m and block_m % sublanes != 0:
    raise ValueError(
        f"block_m={block_m} (< m={m}) must be a multiple of"
        f" sublanes={sublanes}."
    )
  if block_n < n and block_n % lanes != 0:
    raise ValueError(
        f"block_n={block_n} (< n={n}) must be a multiple of lanes={lanes}."
    )


def validate_quantized_matmul_blocks(
    m: int,
    k: int,
    n: int,
    *,
    sc_size: int,
    block_m: int,
    block_k: int,
    block_n: int,
    in_dtype: jax.typing.DTypeLike,
    out_dtype: jax.typing.DTypeLike,
    acc_dtype: jax.typing.DTypeLike = jnp.float32,
    prequantize_rhs: bool = False,
    rhs_quant_dtype: jax.typing.DTypeLike | None = None,
    dequantize: bool = True,
    vmem_budget_bytes: int | None = None,
) -> None:
  """Validates explicit `(block_m, block_k, block_n)` tile sizes.

  Args:
    m: Rows of `lhs` and output.
    k: Contracting dimension shared by `lhs` and `rhs`.
    n: Columns of `rhs` and output.
    sc_size: Sub-channel quantization block size along `K` (`0 < sc_size < k`,
      multiple of TPU lane width `128`).
    block_m: Tile size along `M`.
    block_k: Tile size along `K`.
    block_n: Tile size along `N`.
    in_dtype: Input activation element dtype.
    out_dtype: Output element dtype.
    acc_dtype: Accumulator scratch dtype.
    prequantize_rhs: Whether `rhs` is pre-quantized in HBM (`True`) or quantized
      on the fly (`False`).
    rhs_quant_dtype: Required pre-quantized RHS dtype when
      `prequantize_rhs=True`; ignored when `prequantize_rhs=False`.
    dequantize: Whether pre-computed `w_scales` DMA buffers are streamed into
      VMEM when `prequantize_rhs=True`.
    vmem_budget_bytes: Per-core VMEM capacity in bytes; defaults to hardware
      `vmem_capacity_bytes` when `None`.

  Raises:
    ValueError: If shapes, `sc_size`, divisibility, TPU alignment, or VMEM
      capacity constraints are violated.
  """
  sublanes, lanes = pltpu.Tiling.COMPACT.shape
  tiling_shape = (sublanes, lanes)
  check_tile_shapes(
      m,
      k,
      n,
      sc_size=sc_size,
      block_m=block_m,
      block_k=block_k,
      block_n=block_n,
      tiling_shape=tiling_shape,
  )

  budget = (
      default_vmem_budget_bytes()
      if vmem_budget_bytes is None
      else vmem_budget_bytes
  )
  if budget <= 0:
    raise ValueError(
        f"vmem_budget_bytes must be positive, got {vmem_budget_bytes}."
    )
  usable_vmem = (budget * _USABLE_VMEM_NUMERATOR) // _USABLE_VMEM_DENOMINATOR
  in_bits = dtypes.get_dtype_bits(jnp.dtype(in_dtype))
  rhs_bits = _resolve_rhs_bits(
      in_dtype,
      prequantize_rhs=prequantize_rhs,
      rhs_quant_dtype=rhs_quant_dtype,
  )
  out_bits = dtypes.get_dtype_bits(jnp.dtype(out_dtype))
  acc_bits = dtypes.get_dtype_bits(jnp.dtype(acc_dtype))
  required_bytes = _estimate_vmem_bytes(
      m,
      k,
      n,
      block_m,
      block_k,
      block_n,
      sc_size=sc_size,
      in_bits=in_bits,
      rhs_bits=rhs_bits,
      out_bits=out_bits,
      acc_bits=acc_bits,
      has_w_scales=prequantize_rhs and dequantize,
      tiling_shape=tiling_shape,
  )
  if required_bytes > usable_vmem:
    raise ValueError(
        f"Tile sizes ({block_m}, {block_k}, {block_n}) require"
        f" {required_bytes / (1 << 20):.2f} MiB of tile VMEM, exceeding usable"
        f" budget {usable_vmem / (1 << 20):.2f} MiB (60% of"
        f" {budget / (1 << 20):.2f} MiB VMEM capacity)."
    )


def default_quantized_matmul_blocks(
    m: int,
    k: int,
    n: int,
    *,
    sc_size: int,
    in_dtype: jax.typing.DTypeLike,
    out_dtype: jax.typing.DTypeLike,
    acc_dtype: jax.typing.DTypeLike = jnp.float32,
    prequantize_rhs: bool = False,
    rhs_quant_dtype: jax.typing.DTypeLike | None = None,
    dequantize: bool = True,
    vmem_budget_bytes: int | None = None,
) -> tuple[int, int, int]:
  """Selects `(block_m, block_k, block_n)` from TPU hardware VMEM specs.

  Queries per-core `vmem_capacity_bytes` (e.g. `64 MiB` on TPU v7x, `128 MiB`
  on TPU v6e) and `mxu_column_size`, accounting for single-buffered stationary
  full-matrix tiles and compressed pre-quantized RHS bitwidths, then ranks
  aligned dividing tiles by:
    1. Sufficient MXU tile widths (`block_m >= 2 * mxu_col`, `block_k >= 4 *
       mxu_col`, `block_n >= 4 * mxu_col` when matrix dimensions permit),
       `block_m <= 8 * mxu_col` to bound live in-kernel `float32` quantization
       and dot temporaries within the VMEM scratch headroom across TPU
       generations, and (when `prequantize_rhs=True`) `block_k <= max(16 *
       mxu_col, sc_size)` plus at most `_MAX_UNROLLED_BODIES` inner unrolled
       bodies to avoid single-window cold-start stalls and excessive IMEM
       unrolling.
    2. Sufficient grid pipeline steps (`>= 4..16` on large tensors and decode)
       so DMA cold-fill and drain latencies overlap with compute.
    3. Lowest combined HBM traffic and VPU re-quantization work across the grid.
    4. Largest `block_k`, largest output tile `block_m * block_n`, and balanced
       output aspect ratio.

  Args:
    m: Rows of `lhs` and output.
    k: Contracting dimension shared by `lhs` and `rhs`.
    n: Columns of `rhs` and output.
    sc_size: Sub-channel quantization block size along `K` (`0 < sc_size < k`,
      multiple of TPU lane width `128`).
    in_dtype: Input activation element dtype.
    out_dtype: Output element dtype.
    acc_dtype: Accumulator scratch dtype.
    prequantize_rhs: Whether `rhs` is streamed pre-quantized from HBM (`True`)
      or quantized on the fly (`False`).
    rhs_quant_dtype: Required pre-quantized RHS dtype when
      `prequantize_rhs=True`; ignored when `prequantize_rhs=False`.
    dequantize: Whether pre-computed `w_scales` DMA buffers are streamed into
      VMEM when `prequantize_rhs=True`.
    vmem_budget_bytes: Optional VMEM capacity override in bytes; defaults to
      `default_vmem_budget_bytes()` when `None`.

  Returns:
    A validated `(block_m, block_k, block_n)` tuple.

  Raises:
    ValueError: If inputs are invalid or no aligned dividing tile fits in VMEM.
  """
  sublanes, lanes = pltpu.Tiling.COMPACT.shape
  tiling_shape = (sublanes, lanes)
  check_tile_shapes(m, k, n, sc_size=sc_size, tiling_shape=tiling_shape)
  budget = (
      default_vmem_budget_bytes()
      if vmem_budget_bytes is None
      else vmem_budget_bytes
  )
  if budget <= 0:
    raise ValueError(
        f"vmem_budget_bytes must be positive, got {vmem_budget_bytes}."
    )

  mxu_col = _mxu_column_size()
  in_bits = dtypes.get_dtype_bits(jnp.dtype(in_dtype))
  rhs_bits = _resolve_rhs_bits(
      in_dtype,
      prequantize_rhs=prequantize_rhs,
      rhs_quant_dtype=rhs_quant_dtype,
  )
  out_bits = dtypes.get_dtype_bits(jnp.dtype(out_dtype))
  acc_bits = dtypes.get_dtype_bits(jnp.dtype(acc_dtype))
  has_w_scales = prequantize_rhs and dequantize
  usable_vmem = (budget * _USABLE_VMEM_NUMERATOR) // _USABLE_VMEM_DENOMINATOR
  max_m_tile = 8 * mxu_col
  # Cap block_k for pre-quantized RHS so narrow weights do not pick bk == k
  # and stall step 0 on a full-K slab load.
  max_k_tile = max(16 * mxu_col, sc_size)

  alg_io_bytes = (m * k * in_bits + k * n * rhs_bits + m * n * out_bits) // 8
  full_vmem = _estimate_vmem_bytes(
      m,
      k,
      n,
      m,
      k,
      n,
      sc_size=sc_size,
      in_bits=in_bits,
      rhs_bits=rhs_bits,
      out_bits=out_bits,
      acc_bits=acc_bits,
      has_w_scales=has_w_scales,
      tiling_shape=tiling_shape,
  )
  min_wide_m = min(m, 2 * mxu_col)
  min_wide_k = min(k, max(4 * mxu_col, sc_size))
  min_wide_n = min(n, 4 * mxu_col)
  # Cap offline decode IO bounds so 8-32 MiB weights stay pipelined (>= 4
  # steps) on large VMEM instead of dropping under usable_vmem // 6. Above
  # decode_deep_io, INT4 uses 8 steps vs. 16 to match 8-bit RHS tile bytes at
  # large K. Offline only: 2-4x larger bfloat16 weights already clear // 6.
  decode_min_io = min(usable_vmem // 6, 4 << 20)
  decode_deep_io = min(usable_vmem // 2, 32 << 20)
  if prequantize_rhs and m <= mxu_col and alg_io_bytes >= decode_min_io:
    target_steps = (
        (8 if rhs_bits <= 4 else 16) if alg_io_bytes >= decode_deep_io else 4
    )
    min_steps = max(4, min(target_steps, k // min_wide_k))
  elif (
      m <= max_m_tile
      and alg_io_bytes <= usable_vmem // 12
      and full_vmem <= usable_vmem
  ):
    return (m, k, n)
  elif alg_io_bytes >= usable_vmem:
    min_steps = 8
  elif alg_io_bytes >= usable_vmem // 6:
    min_steps = 4
  else:
    min_steps = 1

  best_tile: tuple[int, int, int] | None = None
  best_key: tuple[int, int, int, int, int, int, int, int] | None = None
  n_align = mxu_col if n % mxu_col == 0 else lanes
  for bm in tiling.aligned_divisors(m, sublanes):
    for bk in tiling.aligned_divisors(k, sc_size):
      for bn in tiling.aligned_divisors(n, n_align):
        if bm == m and bk == k and bn == n and min_steps > 1:
          continue
        if bk < k:
          in_buffer_bytes = 2 * tiling.padded_tile_bytes(
              bm, bk, in_bits, tiling_shape=tiling_shape
          ) + 2 * tiling.padded_tile_bytes(
              bk, bn, rhs_bits, tiling_shape=tiling_shape
          )
          if has_w_scales:
            in_buffer_bytes += 2 * _w_scales_tile_bytes(
                bk, bn, sc_size, tiling_shape=tiling_shape
            )
          if in_buffer_bytes > usable_vmem // 2:
            continue
        vmem_bytes = _estimate_vmem_bytes(
            m,
            k,
            n,
            bm,
            bk,
            bn,
            sc_size=sc_size,
            in_bits=in_bits,
            rhs_bits=rhs_bits,
            out_bits=out_bits,
            acc_bits=acc_bits,
            has_w_scales=has_w_scales,
            tiling_shape=tiling_shape,
        )
        if vmem_bytes > usable_vmem:
          continue

        gm, gn, gk = m // bm, n // bn, k // bk
        total_steps = gm * gn * gk
        has_wide = (
            1
            if (bm >= min_wide_m and bk >= min_wide_k and bn >= min_wide_n)
            else 0
        )
        within_max_tiles = 1 if bm <= max_m_tile else 0
        if within_max_tiles and prequantize_rhs:
          compute_tile_n = _select_compute_tile_n(bm, bn, mxu_col=mxu_col)
          unrolled_bodies = (bk // sc_size) * (bn // compute_tile_n)
          if bk > max_k_tile or unrolled_bodies > _MAX_UNROLLED_BODIES:
            within_max_tiles = 0
        has_enough_steps = 1 if total_steps >= min_steps else 0

        lhs_hbm_reads = 1 if gk == 1 else gn
        rhs_hbm_reads = 1 if (gk == 1 and gn == 1) else gm
        hbm_bits = (
            lhs_hbm_reads * m * k * in_bits
            + rhs_hbm_reads * k * n * rhs_bits
            + m * n * out_bits
        )
        rhs_vpu_w = 0 if prequantize_rhs else 32
        vpu_bits = gn * m * k * 32 + gm * k * n * rhs_vpu_w
        total_cost = hbm_bits + vpu_bits
        key = (
            has_wide,
            within_max_tiles,
            has_enough_steps,
            -total_cost,
            bk,
            bm * bn,
            -max(bm, bn),
            bn,
        )
        if best_key is None or key > best_key:
          best_key = key
          best_tile = (bm, bk, bn)

  if best_tile is not None:
    return best_tile
  if full_vmem <= usable_vmem:
    return (m, k, n)

  raise ValueError(
      f"No VMEM-fitting tile divides ({m}, {k}, {n}) with sc_size={sc_size}"
      f" within vmem_budget_bytes={budget}."
  )


def _select_compute_tile_n(
    block_m: int, block_n: int, *, mxu_col: int | None = None
) -> int:
  """Selects an inner N strip width dividing `block_n` within strip capacity."""
  if mxu_col is None:
    mxu_col = _mxu_column_size()
  _, lanes = pltpu.Tiling.COMPACT.shape
  max_strip_elems = _MAX_ACC_STRIP_MXU_BLOCKS * mxu_col * mxu_col
  max_cols = max(mxu_col, max_strip_elems // max(1, block_m))
  limit = min(block_n, 16 * mxu_col, max_cols)
  for align in (mxu_col, lanes):
    if block_n % align != 0:
      continue
    for cand in tiling.aligned_divisors(block_n, align):
      if cand <= limit:
        return cand
  return block_n


def _scale_and_cast(
    tile: jax.Array,
    inv_scale_f32: jax.Array | float,
    *,
    q_dtype: jnp.dtype,
    q_max: float,
) -> jax.Array:
  """Scales a tile by `inv_scale_f32` and casts to `q_dtype`."""
  q = tile.astype(jnp.float32) * inv_scale_f32
  if jnp.issubdtype(q_dtype, jnp.integer):
    q = jnp.clip(jnp.round(q), -q_max, q_max)
  else:
    q = jnp.clip(q, -q_max, q_max)
  return q.astype(q_dtype)


def quantize_tile(
    tile: jax.Array,
    *,
    q_dtype: jax.typing.DTypeLike,
    reduce_axis: int,
    dynamic: bool,
    q_max: float | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `tile` along `reduce_axis` and returns `(q_tile, scale_f32)`.

  Shared by both the fused Pallas kernel and per-channel quantization helpers so
  scaling constants, rounding, and clipping cannot drift.

  Args:
    tile: Input array tile to quantize.
    q_dtype: Target quantized element dtype (e.g. `float8_e4m3fn`, `int8`).
    reduce_axis: Axis along which per-block or per-channel scales are computed.
    dynamic: If `True`, computes per-slice `amax` dynamically; if `False`, uses
      a fixed non-unit power-of-2 static scale.
    q_max: Optional override for the quantization representable maximum;
      defaults to `dtypes.get_dtype_max(q_dtype)` when `None`.

  Returns:
    Tuple `(q_tile, scale_f32)` of the quantized tile in `q_dtype` and its
    `float32` scale tensor with `scale_f32.shape[reduce_axis] == 1`.
  """
  q_dt = jnp.dtype(q_dtype)
  resolved_q_max = dtypes.get_dtype_max(q_dt) if q_max is None else q_max
  if dynamic:
    # Reduce `abs` and `max` in native input precision (e.g. bfloat16, bit-exact
    # with float32) before casting amax to float32.
    amax = jnp.max(jnp.abs(tile), axis=reduce_axis, keepdims=True).astype(
        jnp.float32
    )
    clamped_amax = jnp.maximum(amax, _DYNAMIC_AMAX_EPS)
    scale_f32 = clamped_amax / resolved_q_max
    inv_scale_f32 = resolved_q_max / clamped_amax
  else:
    scale_shape = list(tile.shape)
    scale_shape[reduce_axis] = 1
    # Use a non-unit power-of-2 bound (`0.5 * q_max` -> `scale = 0.5`) so XLA
    # cannot fold away `x * inv_scale` or `dot * sf` as multiply-by-1 no-ops.
    scale_f32 = jnp.full(
        scale_shape,
        _STATIC_SCALE_FACTOR,
        dtype=jnp.float32,
    )
    inv_scale_f32 = 1.0 / _STATIC_SCALE_FACTOR
  q_tile = _scale_and_cast(
      tile, inv_scale_f32, q_dtype=q_dt, q_max=resolved_q_max
  )
  return q_tile, scale_f32


def quantize_subchannel(
    rhs: jax.Array,
    *,
    sc_size: int,
    quant_dtype: jax.typing.DTypeLike,
    dynamic: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Pre-quantizes a 2D RHS weight matrix `[K, N]` in sub-channels along `K`.

  Args:
    rhs: Unquantized 2D weight matrix `[K, N]` (`bfloat16` or `float32`).
    sc_size: Sub-channel block size along `K` (`0 < sc_size < K`, multiple of
      TPU lane width `128` dividing `K`).
    quant_dtype: Target quantized RHS dtype (`float8_e4m3fn`, `float8_e5m2`,
      `int8`, or `int4`).
    dynamic: If `True`, computes per-subchannel `amax`; if `False`, uses fixed
      clip bound `0.5 * Q_MAX` (`scale = 0.5`).

  Returns:
    Tuple `(q_rhs, w_scales)` where `q_rhs` has shape `[K, N]` in `quant_dtype`
    and `w_scales` has shape `[K // sc_size, 1, N]` in `float32`.

  Raises:
    ValueError: If `rhs` shape/dtype, `sc_size`, or `quant_dtype` is invalid.
  """
  if rhs.ndim != 2:
    raise ValueError(f"rhs must be 2D, got shape {rhs.shape}.")
  if jnp.dtype(rhs.dtype) not in _SUPPORTED_FLOAT_DTYPES:
    raise ValueError(f"rhs.dtype must be bfloat16 or float32, got {rhs.dtype}.")
  k, n = rhs.shape
  if k <= 0 or n <= 0:
    raise ValueError(f"rhs dimensions ({k}, {n}) must be positive.")
  sublanes, lanes = pltpu.Tiling.COMPACT.shape
  check_tile_shapes(1, k, n, sc_size=sc_size, tiling_shape=(sublanes, lanes))
  q_dt = jnp.dtype(quant_dtype)
  if q_dt not in _SUPPORTED_RHS_QUANT_DTYPES:
    raise ValueError(
        "quant_dtype must be float8_e4m3fn, float8_e5m2, int8, or int4, got"
        f" {q_dt}."
    )
  q_3d, w_scales = quantize_tile(
      rhs.reshape(k // sc_size, sc_size, n),
      q_dtype=q_dt,
      reduce_axis=1,
      dynamic=dynamic,
  )
  return q_3d.reshape(k, n), w_scales


class _ValidatedOperands(NamedTuple):
  m: int
  k: int
  n: int
  in_dtype: jnp.dtype
  lhs_quant_dtype: jnp.dtype
  rhs_quant_dtype: jnp.dtype
  out_dtype: jnp.dtype


def validate_quant_dtype_pair(
    quant_dtype: jax.typing.DTypeLike,
    rhs_quant_dtype: jax.typing.DTypeLike,
) -> None:
  """Validates that `(quant_dtype, rhs_quant_dtype)` is a supported pair.

  Args:
    quant_dtype: Quantized LHS operand dtype.
    rhs_quant_dtype: Quantized RHS operand dtype.

  Raises:
    ValueError: If `quant_dtype` is unsupported or `(quant_dtype,
      rhs_quant_dtype)` is not an allowed pairing.
  """
  lhs_q_dt = jnp.dtype(quant_dtype)
  rhs_q_dt = jnp.dtype(rhs_quant_dtype)
  if lhs_q_dt not in _SUPPORTED_LHS_QUANT_DTYPES:
    raise ValueError(
        "quant_dtype must be float8_e4m3fn, float8_e5m2, or int8, got"
        f" {lhs_q_dt}."
    )
  if rhs_q_dt != lhs_q_dt and not (
      rhs_q_dt == jnp.int4 and lhs_q_dt in (jnp.float8_e4m3fn, jnp.float8_e5m2)
  ):
    raise ValueError(
        "rhs_quant_dtype must match quant_dtype or be 'int4' paired with an"
        " FP8 quant_dtype ('float8_e4m3fn' or 'float8_e5m2'), got"
        f" quant_dtype='{lhs_q_dt}', rhs_quant_dtype='{rhs_q_dt}'."
    )


def _validate_operands_and_dtypes(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    quant_dtype: jax.typing.DTypeLike,
    rhs_quant_dtype: jax.typing.DTypeLike | None,
    out_dtype: jax.typing.DTypeLike | None,
    prequantize_rhs: bool,
) -> _ValidatedOperands:
  """Validates operand shapes and resolves input/quant/output dtypes."""
  if lhs.ndim != 2 or rhs.ndim != 2:
    raise ValueError(
        f"lhs and rhs must be 2D, got shapes {lhs.shape} and {rhs.shape}."
    )
  m, k = lhs.shape
  k_rhs, n = rhs.shape
  if k != k_rhs:
    raise ValueError(
        f"Contracting dimension mismatch: lhs {lhs.shape} vs rhs {rhs.shape}."
    )

  in_dt = jnp.dtype(lhs.dtype)
  if in_dt not in _SUPPORTED_FLOAT_DTYPES:
    raise ValueError(f"lhs.dtype must be bfloat16 or float32, got {in_dt}.")

  lhs_q_dt = jnp.dtype(quant_dtype)
  rhs_q_dt = lhs_q_dt if rhs_quant_dtype is None else jnp.dtype(rhs_quant_dtype)
  validate_quant_dtype_pair(lhs_q_dt, rhs_q_dt)

  out_dt = in_dt if out_dtype is None else jnp.dtype(out_dtype)
  if out_dt not in _SUPPORTED_FLOAT_DTYPES:
    raise ValueError(f"out_dtype must be bfloat16 or float32, got {out_dt}.")

  if not prequantize_rhs:
    if jnp.dtype(rhs.dtype) != in_dt:
      raise ValueError(
          f"rhs.dtype ({rhs.dtype}) must match lhs.dtype ({in_dt})."
      )
  elif jnp.dtype(rhs.dtype) != rhs_q_dt:
    raise ValueError(
        f"When prequantize_rhs=True, rhs.dtype ({rhs.dtype}) must match"
        f" rhs_quant_dtype ({rhs_q_dt})."
    )

  return _ValidatedOperands(
      m=m,
      k=k,
      n=n,
      in_dtype=in_dt,
      lhs_quant_dtype=lhs_q_dt,
      rhs_quant_dtype=rhs_q_dt,
      out_dtype=out_dt,
  )


def _validate_w_scales(
    w_scales: jax.Array | None,
    *,
    k: int,
    n: int,
    sc_size: int,
    prequantize_rhs: bool,
    dequantize: bool,
) -> None:
  """Validates optional pre-computed RHS dequantization scales `w_scales`."""
  if not prequantize_rhs:
    if w_scales is not None:
      raise ValueError("w_scales must be None when prequantize_rhs=False.")
    return
  if not dequantize:
    if w_scales is not None:
      raise ValueError("w_scales must be None when dequantize=False.")
    return
  expected_sf_shape = (k // sc_size, 1, n)
  if w_scales is None or w_scales.shape != expected_sf_shape:
    raise ValueError(
        f"w_scales must have shape {expected_sf_shape} when"
        " prequantize_rhs=True and dequantize=True, got"
        f" {None if w_scales is None else w_scales.shape}."
    )
  if jnp.dtype(w_scales.dtype) != jnp.float32:
    raise ValueError(f"w_scales.dtype must be float32, got {w_scales.dtype}.")


def quantized_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    sc_size: int,
    block_m: int,
    block_k: int,
    block_n: int,
    quant_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    rhs_quant_dtype: jax.typing.DTypeLike | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    prequantize_rhs: bool = False,
    w_scales: jax.Array | None = None,
    dynamic: bool = True,
    dequantize: bool = True,
    vmem_budget_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Fused Pallas kernel for online and weight-offline sub-channel GEMM.

  Streams `[block_m, block_k]` LHS tiles and `[block_k, block_n]` RHS tiles
  from HBM into VMEM, quantizes one `[block_m, sc_size]` LHS sub-channel block
  at a time on the VPU (and RHS when `prequantize_rhs=False`) without
  materializing quantized tensors or 3D reshapes in HBM, rescales with 1D
  left-associated broadcasts `(dot * sf_a) * sf_b`, and accumulates into VMEM
  `float32` scratch.

  Args:
    lhs: 2D unquantized activation matrix `[M, K]` (`bfloat16` or `float32`).
    rhs: 2D weight matrix `[K, N]` (matching `lhs.dtype` when
      `prequantize_rhs=False`, or pre-quantized in `rhs_quant_dtype` when
      `prequantize_rhs=True`).
    sc_size: Sub-channel block size along `K` (`0 < sc_size < K`, multiple of
      `128` dividing `block_k`).
    block_m: Explicit tile size along `M` (must divide `M`).
    block_k: Explicit tile size along `K` (must divide `K` and be divisible by
      `sc_size`).
    block_n: Explicit tile size along `N` (must divide `N`).
    quant_dtype: Quantized LHS (and default RHS) dtype (`float8_e4m3fn`,
      `float8_e5m2`, or `int8`).
    rhs_quant_dtype: Optional quantized RHS dtype; defaults to `quant_dtype`
      when `None`; may also be `int4` when `quant_dtype` is FP8 (`W4A8`).
    out_dtype: Output tensor dtype (`bfloat16` or `float32`); defaults to
      `lhs.dtype` when `None`.
    prequantize_rhs: If `True` (weight-offline), streams pre-quantized `rhs`
      directly from HBM; if `False`, quantizes `rhs` on the fly inside the
      kernel.
    w_scales: Pre-computed RHS dequantization scales of shape `[K // sc_size, 1,
      N]` in `float32` when `prequantize_rhs=True` and `dequantize=True`; `None`
      otherwise.
    dynamic: If `True`, computes per-subchannel `amax` on the fly; if `False`,
      applies static clip bound `0.5 * Q_MAX` (`scale = 0.5`).
    dequantize: If `True`, multiplies each sub-channel MXU dot product by its
      LHS and RHS dequantization scales before accumulating.
    vmem_budget_bytes: Optional per-core VMEM limit in bytes; defaults to
      `default_vmem_budget_bytes()` when `None`.
    interpret: Runs `pallas_call` in CPU interpret mode for unit tests.

  Returns:
    Output matrix `[M, N]` of dtype `out_dtype`.

  Raises:
    ValueError: If operand shapes, dtypes, `w_scales`, `sc_size`, or explicit
      block sizes are invalid or exceed usable hardware VMEM.
  """
  # 1. Validate operand shapes and resolve input/quant/output dtypes.
  operands = _validate_operands_and_dtypes(
      lhs,
      rhs,
      quant_dtype=quant_dtype,
      rhs_quant_dtype=rhs_quant_dtype,
      out_dtype=out_dtype,
      prequantize_rhs=prequantize_rhs,
  )

  # 2. Validate explicit tile sizes against shape alignment, VMEM, and scales.
  budget = (
      default_vmem_budget_bytes()
      if vmem_budget_bytes is None
      else vmem_budget_bytes
  )
  validate_quantized_matmul_blocks(
      operands.m,
      operands.k,
      operands.n,
      sc_size=sc_size,
      block_m=block_m,
      block_k=block_k,
      block_n=block_n,
      in_dtype=operands.in_dtype,
      out_dtype=operands.out_dtype,
      acc_dtype=jnp.float32,
      prequantize_rhs=prequantize_rhs,
      rhs_quant_dtype=operands.rhs_quant_dtype,
      dequantize=dequantize,
      vmem_budget_bytes=budget,
  )
  _validate_w_scales(
      w_scales,
      k=operands.k,
      n=operands.n,
      sc_size=sc_size,
      prequantize_rhs=prequantize_rhs,
      dequantize=dequantize,
  )

  # 3. Derive quantization bounds, MXU accumulator dtype, and grid/strip counts.
  use_w_scales = prequantize_rhs and dequantize
  lhs_q_dt = operands.lhs_quant_dtype
  rhs_q_dt = operands.rhs_quant_dtype
  out_dt = operands.out_dtype
  lhs_q_max = dtypes.get_dtype_max(lhs_q_dt)
  rhs_q_max = 0.0 if prequantize_rhs else dtypes.get_dtype_max(rhs_q_dt)
  both_int = jnp.issubdtype(lhs_q_dt, jnp.integer) and jnp.issubdtype(
      rhs_q_dt, jnp.integer
  )
  dot_acc_dt = jnp.int32 if both_int else jnp.float32

  num_m = operands.m // block_m
  num_k = operands.k // block_k
  num_n = operands.n // block_n
  steps_k = block_k // sc_size
  compute_tile_n = _select_compute_tile_n(block_m, block_n)
  steps_n = block_n // compute_tile_n

  # 4. Define the fused sub-channel Pallas TensorCore kernel.
  def _body(lhs_ref, rhs_ref, w_scales_ref, out_ref, acc_scratch):
    i_k = pl.program_id(2)

    @pl.when(i_k == 0)
    def _init_acc():
      zero_strip = jnp.zeros((block_m, compute_tile_n), dtype=jnp.float32)
      for j in range(steps_n):
        acc_scratch[:, pl.ds(j * compute_tile_n, compute_tile_n)] = zero_strip

    # Quantize one `[block_m, sc_size]` LHS sub-channel at a time and reuse it
    # across N-strips so neither full-block quantized LHS lists nor 2D scale
    # broadcast matrices spill to VMEM.
    # Static Python unrolling produces constant VMEM slice offsets and lets the
    # VLIW scheduler overlap MXU and VPU execution across strips.
    for s in range(steps_k):
      k_slice = pl.ds(s * sc_size, sc_size)
      q_a, sf_a = quantize_tile(
          lhs_ref[:, k_slice],
          q_dtype=lhs_q_dt,
          q_max=lhs_q_max,
          reduce_axis=1,
          dynamic=dynamic,
      )
      for j in range(steps_n):
        n_slice = pl.ds(j * compute_tile_n, compute_tile_n)
        if prequantize_rhs:
          q_b = rhs_ref[k_slice, n_slice]
          sf_b = (
              w_scales_ref[s, :, n_slice] if w_scales_ref is not None else None
          )
        else:
          q_b, sf_b = quantize_tile(
              rhs_ref[k_slice, n_slice],
              q_dtype=rhs_q_dt,
              q_max=rhs_q_max,
              reduce_axis=0,
              dynamic=dynamic,
          )
        dot = jax.lax.dot_general(
            q_a,
            q_b,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=dot_acc_dt,
        ).astype(jnp.float32)
        if dequantize:
          assert sf_b is not None
          dot = (dot * sf_a) * sf_b
        acc_scratch[:, n_slice] = acc_scratch[:, n_slice] + dot

    @pl.when(i_k == num_k - 1)
    def _write_out():
      for j in range(steps_n):
        n_slice = pl.ds(j * compute_tile_n, compute_tile_n)
        out_ref[:, n_slice] = acc_scratch[:, n_slice].astype(out_dt)

  # 5. Launch pallas_call with HBM-pinned operands for MARKER XProf timing.
  in_specs = [
      pl.BlockSpec((block_m, block_k), lambda i, j, p: (i, p)),
      pl.BlockSpec((block_k, block_n), lambda i, j, p: (p, j)),
  ]
  call_args = [
      pltpu.with_memory_space_constraint(lhs, pltpu.HBM),
      pltpu.with_memory_space_constraint(rhs, pltpu.HBM),
  ]
  if use_w_scales:
    assert w_scales is not None
    in_specs.append(
        pl.BlockSpec((steps_k, 1, block_n), lambda i, j, p: (p, 0, j))
    )
    call_args.append(pltpu.with_memory_space_constraint(w_scales, pltpu.HBM))
    kernel_fn = _body
  else:

    def _body_no_scales(lhs_ref, rhs_ref, out_ref, acc_scratch):
      _body(lhs_ref, rhs_ref, None, out_ref, acc_scratch)

    kernel_fn = _body_no_scales

  return pl.pallas_call(
      kernel_fn,
      # Pin output and inputs to HBM so all pipelined DMAs execute inside the
      # MARKER-scoped Pallas call for accurate XProf step timing.
      out_shape=pltpu.HBM((operands.m, operands.n), out_dt),
      grid=(num_m, num_n, num_k),
      in_specs=in_specs,
      out_specs=pl.BlockSpec((block_m, block_n), lambda i, j, p: (i, j)),
      scratch_shapes=[pltpu.VMEM((block_m, block_n), jnp.float32)],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=budget,
      ),
      name="quantized_matmul",
      interpret=interpret,
  )(*call_args)
