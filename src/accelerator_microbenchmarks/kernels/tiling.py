"""Shared TPU Pallas tile-sizing helpers."""

import math

from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def aligned_divisors(dim: int, min_align: int) -> tuple[int, ...]:
  """Returns descending divisors of `dim` aligned to `min_align`, or `(dim,)`."""
  align = max(1, min_align)
  if dim % align != 0:
    return (dim,)
  num_groups = dim // align
  divisors: list[int] = []
  for k in range(1, math.isqrt(num_groups) + 1):
    if num_groups % k == 0:
      divisors.append(k * align)
      if k * k != num_groups:
        divisors.append((num_groups // k) * align)
  divisors.sort(reverse=True)
  return tuple(divisors)


def padded_tile_bytes(
    rows: int,
    cols: int,
    bits: int,
    *,
    tiling_shape: tuple[int, int] | None = None,
) -> int:
  """Returns the hardware-padded VMEM footprint in bytes of a 2D TPU tile."""
  sublanes, lanes = (
      pltpu.Tiling.COMPACT.shape if tiling_shape is None else tiling_shape
  )
  # 2D tiles pack `32 // bits` sublane groups along rows (`16` rows for 16-bit,
  # `32` for 8-bit, `64` for 4-bit), whereas 1-row vectors use compact sublanes.
  row_align = sublanes if rows == 1 else sublanes * max(1, 32 // bits)
  padded_elems = pl.align_to(rows, row_align) * pl.align_to(cols, lanes)
  return pl.cdiv(padded_elems * bits, 8)
