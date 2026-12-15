"""Unit tests for kernels/quantized_matmul.py (Pallas interpret mode on CPU)."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from accelerator_microbenchmarks.core import dtypes
from accelerator_microbenchmarks.kernels import quantized_matmul
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


def setUpModule():  # pylint: disable=invalid-name
  jax.config.update("jax_platform_name", "cpu")


def _reference_subchannel_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    sc_size: int,
    quant_dtype: jax.typing.DTypeLike,
    rhs_quant_dtype: jax.typing.DTypeLike | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    dynamic: bool = True,
    dequantize: bool = True,
) -> jax.Array:
  """Pure-JAX sub-channel quantized GEMM reference for numerical parity."""
  m, k = lhs.shape
  _, n = rhs.shape
  num_sc = k // sc_size
  lhs_q_dt = jnp.dtype(quant_dtype)
  rhs_q_dt = lhs_q_dt if rhs_quant_dtype is None else jnp.dtype(rhs_quant_dtype)
  out_dt = lhs.dtype if out_dtype is None else jnp.dtype(out_dtype)

  def _quant_blocks(x_3d, q_dt, reduce_axis):
    x_f32 = x_3d.astype(jnp.float32)
    q_max = dtypes.get_dtype_max(q_dt)
    if dynamic:
      amax = jnp.max(jnp.abs(x_f32), axis=reduce_axis, keepdims=True)
      clamped_amax = jnp.maximum(amax, 1e-7)
      scale = clamped_amax / q_max
      inv_scale = q_max / clamped_amax
    else:
      scale_shape = list(x_3d.shape)
      scale_shape[reduce_axis] = 1
      scale = jnp.full(scale_shape, 0.5, dtype=jnp.float32)
      inv_scale = 2.0
    q = x_f32 * inv_scale
    if jnp.issubdtype(q_dt, jnp.integer):
      q = jnp.clip(jnp.round(q), -q_max, q_max)
    else:
      q = jnp.clip(q, -q_max, q_max)
    return q.astype(q_dt), scale

  qa, sf_a = _quant_blocks(
      lhs.reshape(m, num_sc, sc_size), lhs_q_dt, reduce_axis=2
  )
  qb, sf_b = _quant_blocks(
      rhs.reshape(num_sc, sc_size, n), rhs_q_dt, reduce_axis=1
  )
  both_int = jnp.issubdtype(lhs_q_dt, jnp.integer) and jnp.issubdtype(
      rhs_q_dt, jnp.integer
  )
  dot_acc_dt = jnp.int32 if both_int else jnp.float32

  acc = jnp.zeros((m, n), dtype=jnp.float32)
  for g in range(num_sc):
    dot = jax.lax.dot_general(
        qa[:, g, :],
        qb[g, :, :],
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=dot_acc_dt,
    ).astype(jnp.float32)
    if dequantize:
      dot = dot * (sf_a[:, g, :] * sf_b[g, :, :])
    acc = acc + dot
  return acc.astype(out_dt)


class QuantizedMatmulBlocksTest(parameterized.TestCase):
  """Tests hardware-spec VMEM tile selection and explicit block validation."""

  def setUp(self):
    super().setUp()
    self._mock_get_tpu_info = self.enter_context(
        mock.patch.object(
            pltpu,
            "get_tpu_info",
            autospec=True,
            return_value=pltpu.get_tpu_info_for_chip(
                pltpu.ChipVersion.TPU_7X, 1
            ),
        )
    )

  def test_default_vmem_budget_and_mxu_width_read_tpu_info(self):
    """Verifies hardware VMEM capacity and MXU width are queried on TPU."""
    self.assertEqual(quantized_matmul.default_vmem_budget_bytes(), 64 << 20)
    self._mock_get_tpu_info.return_value = pltpu.get_tpu_info_for_chip(
        pltpu.ChipVersion.TPU_V5E, 1
    )
    self.assertEqual(quantized_matmul.default_vmem_budget_bytes(), 128 << 20)
    tile_128_mxu = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        1024,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
    )
    self.assertEqual(tile_128_mxu[0], 1024)

  def test_default_blocks_scale_up_across_tpu_vmem_generations(self):
    """Verifies larger hardware VMEM selects larger reuse tiles."""
    tile_64m = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        16384,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    tile_128m = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        16384,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=128 << 20,
    )
    tile_192m = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        16384,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=192 << 20,
    )
    tile_256m = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        16384,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=256 << 20,
    )
    area_64m = tile_64m[0] * tile_64m[2]
    area_128m = tile_128m[0] * tile_128m[2]
    area_192m = tile_192m[0] * tile_192m[2]
    area_256m = tile_256m[0] * tile_256m[2]
    self.assertLess(area_64m, area_128m)
    self.assertLess(area_128m, area_192m)
    self.assertLess(area_192m, area_256m)
    self.assertEqual(tile_64m, (1024, 1024, 1024))
    self.assertEqual(tile_128m, (2048, 2048, 1024))
    self.assertEqual(tile_192m, (2048, 2048, 2048))
    self.assertEqual(tile_256m, (2048, 2048, 4096))
    dims = (4096, 16384, 16384)
    kw = dict(sc_size=512, in_dtype=jnp.bfloat16, out_dtype=jnp.bfloat16)
    sc = quantized_matmul.validate_quantized_matmul_blocks
    db = quantized_matmul.default_quantized_matmul_blocks
    for mb, (bm, bk, bn) in (
        (64, tile_64m),
        (128, tile_128m),
        (192, tile_192m),
        (256, tile_256m),
    ):
      b = dict(block_m=bm, block_k=bk, block_n=bn, vmem_budget_bytes=mb << 20)
      self.assertTrue(sc(*dims, **b, **kw))
    # Static scaling disables auto `qa_cache` and keeps wider uncached `bn`.
    for mb, expected in ((64, (1024, 1024, 2048)), (192, (2048, 2048, 4096))):
      self.assertEqual(
          db(*dims, dynamic=False, vmem_budget_bytes=mb << 20, **kw), expected
      )

  def test_default_blocks_bounds_m_tile_for_vmem_headroom(self):
    """Verifies `block_m` stays within `8 * mxu_col` including small IO."""
    tile = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        1024,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(tile, (2048, 1024, 4096))
    tall_skinny_tile = quantized_matmul.default_quantized_matmul_blocks(
        8192,
        256,
        128,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=256 << 20,
    )
    self.assertLessEqual(tall_skinny_tile[0], 2048)

  def test_default_blocks_non_power_of_two_sc_size(self):
    """Verifies selector splits K on non-power-of-2 sc_size multiples of 128."""
    bm, bk, bn = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        12288,
        12288,
        sc_size=384,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertLess(bk, 12288)
    self.assertEqual(bk % 384, 0)
    self.assertGreaterEqual(bn, 1024)
    quantized_matmul.validate_quantized_matmul_blocks(
        4096,
        12288,
        12288,
        sc_size=384,
        block_m=bm,
        block_k=bk,
        block_n=bn,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )

  def test_default_blocks_non_power_of_two_llm_n_preserves_mxu_col_width(self):
    """Verifies non-power-of-2 N keeps mxu_col-aligned block_n and strips."""
    bm, bk, bn = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        4096,
        11008,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
    )
    self.assertEqual(11008 % bn, 0)
    self.assertEqual(bn % 256, 0)
    compute_tile_n = quantized_matmul._select_compute_tile_n(  # pylint: disable=protected-access
        bm, bn
    )
    self.assertEqual(bn % compute_tile_n, 0)
    self.assertEqual(compute_tile_n % 256, 0)
    quantized_matmul.validate_quantized_matmul_blocks(
        4096,
        4096,
        11008,
        sc_size=512,
        block_m=bm,
        block_k=bk,
        block_n=bn,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
    )

    bm2, bk2, bn2 = quantized_matmul.default_quantized_matmul_blocks(
        8192,
        7168,
        18432,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual(bn2, 2304)
    self.assertEqual(bn2 % 256, 0)
    self.assertEqual(
        quantized_matmul._select_compute_tile_n(bm2, bn2),  # pylint: disable=protected-access
        768,
    )
    quantized_matmul.validate_quantized_matmul_blocks(
        8192,
        7168,
        18432,
        sc_size=512,
        block_m=bm2,
        block_k=bk2,
        block_n=bn2,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )

  def test_default_blocks_compressed_rhs_allows_larger_tiles(self):
    """Verifies compressed offline RHS unlocks larger tiles under fixed VMEM."""
    tile_64m_online = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        16384,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    tile_64m_offline_int4 = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        16384,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual(tile_64m_online, (1024, 1024, 1024))
    self.assertEqual(tile_64m_offline_int4, (512, 2048, 4096))

  def test_default_blocks_decode_pipeline_depth(self):
    """Verifies decode K-step targets, full-N preservation, and wide-N split."""
    fp8_decode = quantized_matmul.default_quantized_matmul_blocks(
        16,
        16384,
        16384,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.float8_e4m3fn,
        vmem_budget_bytes=256 << 20,
    )
    int4_decode = quantized_matmul.default_quantized_matmul_blocks(
        16,
        16384,
        16384,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(fp8_decode, (16, 1024, 16384))
    self.assertEqual(int4_decode, (16, 2048, 16384))

    # Decode min_steps stays capped by k // min_wide_k so N is not split on
    # K=4096/8192, while short-K/ultra-wide-N and 8-16 MiB decode weights still
    # pipeline across >= 4 grid steps.
    decode_8k = quantized_matmul.default_quantized_matmul_blocks(
        16,
        8192,
        8192,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.float8_e4m3fn,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(decode_8k[2], 8192)
    decode_m256 = quantized_matmul.default_quantized_matmul_blocks(
        256,
        4096,
        4096,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.float8_e4m3fn,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(decode_m256[2], 4096)
    decode_4k = quantized_matmul.default_quantized_matmul_blocks(
        16,
        4096,
        4096,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.float8_e4m3fn,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(decode_4k, (16, 1024, 4096))
    decode_wide_n = quantized_matmul.default_quantized_matmul_blocks(
        16,
        1024,
        65536,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.float8_e4m3fn,
        vmem_budget_bytes=256 << 20,
    )
    self.assertGreaterEqual(65536 // decode_wide_n[2], 4)
    bf16, fp8 = jnp.bfloat16, jnp.float8_e4m3fn
    off = dict(in_dtype=bf16, out_dtype=bf16, prequantize_rhs=True)
    sc_fn = quantized_matmul.validate_quantized_matmul_blocks
    db_fn = quantized_matmul.default_quantized_matmul_blocks
    for dims, (bm, bk, bn), rhs_dt in (
        ((16, 16384, 16384), fp8_decode, fp8),
        ((16, 16384, 16384), int4_decode, jnp.int4),
        ((16, 8192, 8192), decode_8k, fp8),
        ((256, 4096, 4096), decode_m256, fp8),
        ((16, 4096, 4096), decode_4k, fp8),
    ):
      bkw = dict(block_m=bm, block_k=bk, block_n=bn, sc_size=128)
      kw = dict(rhs_quant_dtype=rhs_dt, vmem_budget_bytes=256 << 20)
      self.assertFalse(sc_fn(*dims, **bkw, **kw, **off))
    # Decode shapes (m <= mxu_col) never auto-cache on 64 MiB or 192 MiB VMEM.
    for mb in (64, 192):
      for m, sc, dt in (
          (1, 128, fp8),
          (16, 512, fp8),
          (256, 128, fp8),
          (256, 128, jnp.int4),
      ):
        kw = dict(sc_size=sc, rhs_quant_dtype=dt, vmem_budget_bytes=mb << 20)
        bm, bk, bn = db_fn(m, 16384, 16384, **kw, **off)
        bkw = dict(block_m=bm, block_k=bk, block_n=bn)
        self.assertFalse(sc_fn(m, 16384, 16384, **bkw, **kw, **off))
        if mb == 64 and m == 256 and dt == jnp.int4:
          self.assertEqual((bm, bk, bn), (256, 2048, 8192))

  def test_default_blocks_w_scales_vmem_term(self):
    """Verifies exact T(1, 128) w_scales input-buffer sizing in tile choice."""
    # On 64 MiB VMEM, exact T(1, 128) w_scales sizing keeps full N=16384 for
    # both dequantize=True and dequantize=False; a tighter 56 MiB budget
    # discriminates the w_scales input-buffer term (8192 vs 16384).
    for budget_bytes, expected_deq in (
        (64 << 20, (16, 1024, 16384)),
        (56 << 20, (16, 1024, 8192)),
    ):
      int4_deq = quantized_matmul.default_quantized_matmul_blocks(
          16,
          16384,
          16384,
          sc_size=128,
          in_dtype=jnp.bfloat16,
          out_dtype=jnp.bfloat16,
          prequantize_rhs=True,
          rhs_quant_dtype=jnp.int4,
          dequantize=True,
          vmem_budget_bytes=budget_bytes,
      )
      int4_nodeq = quantized_matmul.default_quantized_matmul_blocks(
          16,
          16384,
          16384,
          sc_size=128,
          in_dtype=jnp.bfloat16,
          out_dtype=jnp.bfloat16,
          prequantize_rhs=True,
          rhs_quant_dtype=jnp.int4,
          dequantize=False,
          vmem_budget_bytes=budget_bytes,
      )
      self.assertEqual(int4_deq, expected_deq)
      self.assertEqual(int4_nodeq, (16, 1024, 16384))

  def test_default_blocks_weight_offline_caps_k_and_unrolled_bodies(self):
    """Verifies offline prefill bounds block_k and inner unrolled bodies."""
    # Weight-offline prefill bounds inner unrolled bodies (<= 128) and block_k
    # (<= 16 * mxu_col) to avoid IMEM bloat and single-window DMA stalls.
    prefill_int4_b128 = quantized_matmul.default_quantized_matmul_blocks(
        16384,
        16384,
        4096,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(prefill_int4_b128, (2048, 2048, 4096))
    prefill_int4_b512 = quantized_matmul.default_quantized_matmul_blocks(
        16384,
        16384,
        4096,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(prefill_int4_b512, (2048, 4096, 4096))
    prefill_wide_n = quantized_matmul.default_quantized_matmul_blocks(
        4096,
        16384,
        16384,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(prefill_wide_n, (1024, 1024, 16384))
    bf16 = jnp.bfloat16
    off = dict(in_dtype=bf16, out_dtype=bf16, prequantize_rhs=True)
    kw = dict(rhs_quant_dtype=jnp.int4, vmem_budget_bytes=256 << 20, **off)
    sc_fn = quantized_matmul.validate_quantized_matmul_blocks
    for dims, sc, (bm, bk, bn) in (
        ((16384, 16384, 4096), 128, prefill_int4_b128),
        ((16384, 16384, 4096), 512, prefill_int4_b512),
        ((4096, 16384, 16384), 128, prefill_wide_n),
    ):
      bkw = dict(block_m=bm, block_k=bk, block_n=bn, sc_size=sc)
      self.assertFalse(sc_fn(*dims, **bkw, **kw))

  def test_default_blocks_weight_offline_128_mxu(self):
    """Verifies weight-offline decode boundary and max_k_tile on 128-wide MXU."""
    self._mock_get_tpu_info.return_value = pltpu.get_tpu_info_for_chip(
        pltpu.ChipVersion.TPU_V5E, 1
    )
    # On 128-wide MXUs, m=128 enters the m <= mxu_col decode branch (>= 4 K
    # steps) while m=256 leaves it and is bounded by max_k_tile=2048.
    decode_m128 = quantized_matmul.default_quantized_matmul_blocks(
        128,
        4096,
        4096,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.float8_e4m3fn,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(decode_m128, (128, 1024, 4096))

    non_decode_m256 = quantized_matmul.default_quantized_matmul_blocks(
        256,
        4096,
        4096,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.float8_e4m3fn,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(non_decode_m256, (256, 2048, 4096))

    # Prefill max_m_tile (8 * mxu_col) and max_k_tile (16 * mxu_col) halve
    # relative to 256-wide MXUs ((1024, 2048, 4096) vs (2048, 4096, 4096)).
    prefill_int4_b512 = quantized_matmul.default_quantized_matmul_blocks(
        16384,
        16384,
        4096,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        vmem_budget_bytes=256 << 20,
    )
    self.assertEqual(prefill_int4_b512, (1024, 2048, 4096))

  def test_validate_blocks_accounts_for_weight_offline_scales(self):
    """Verifies compressed RHS, w_scales VMEM accounting, and dtype checks."""
    # At 4 MiB VMEM (2.4 MiB usable), (128, 2048, 512) overflows in bf16 online
    # (2.88 MiB single-buffered) while fitting in INT4 offline (1.41 MiB incl.
    # T(1, 128) w_scales).
    with self.assertRaisesRegex(ValueError, "exceeding usable budget"):
      quantized_matmul.validate_quantized_matmul_blocks(
          128,
          2048,
          512,
          sc_size=128,
          block_m=128,
          block_k=2048,
          block_n=512,
          in_dtype=jnp.bfloat16,
          out_dtype=jnp.bfloat16,
          prequantize_rhs=False,
          vmem_budget_bytes=4 << 20,
      )
    quantized_matmul.validate_quantized_matmul_blocks(
        128,
        2048,
        512,
        sc_size=128,
        block_m=128,
        block_k=2048,
        block_n=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        vmem_budget_bytes=4 << 20,
    )
    # A 1 KiB T(1, 128) w_scales span rounds up to one 4 KiB (8, 128) chunk.
    self.assertEqual(
        quantized_matmul._w_scales_tile_bytes(  # pylint: disable=protected-access
            256, 128, 128, tiling_shape=(8, 128)
        ),
        4096,
    )
    # At 2,455,000 B VMEM (1,473,000 B usable), (128, 2048, 512) INT4 offline
    # fits without w_scales (1,441,792 B, dequantize=False) and overflows with
    # T(1, 128) w_scales (1,474,560 B, dequantize=True).
    tight_budget = 2_455_000
    quantized_matmul.validate_quantized_matmul_blocks(
        128,
        2048,
        512,
        sc_size=128,
        block_m=128,
        block_k=2048,
        block_n=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
        dequantize=False,
        vmem_budget_bytes=tight_budget,
    )
    with self.assertRaisesRegex(ValueError, "exceeding usable budget"):
      quantized_matmul.validate_quantized_matmul_blocks(
          128,
          2048,
          512,
          sc_size=128,
          block_m=128,
          block_k=2048,
          block_n=512,
          in_dtype=jnp.bfloat16,
          out_dtype=jnp.bfloat16,
          prequantize_rhs=True,
          rhs_quant_dtype=jnp.int4,
          dequantize=True,
          vmem_budget_bytes=tight_budget,
      )
    with self.assertRaisesRegex(ValueError, "rhs_quant_dtype is required"):
      quantized_matmul.validate_quantized_matmul_blocks(
          128,
          512,
          256,
          sc_size=128,
          block_m=128,
          block_k=256,
          block_n=256,
          in_dtype=jnp.bfloat16,
          out_dtype=jnp.bfloat16,
          prequantize_rhs=True,
      )
    with self.assertRaisesRegex(ValueError, "rhs_quant_dtype must be"):
      quantized_matmul.default_quantized_matmul_blocks(
          128,
          512,
          256,
          sc_size=128,
          in_dtype=jnp.bfloat16,
          out_dtype=jnp.bfloat16,
          prequantize_rhs=True,
          rhs_quant_dtype=jnp.bfloat16,
      )

  @parameterized.named_parameters(
      (
          "non_positive_block",
          dict(block_m=0, block_k=128, block_n=128),
          "must be positive",
      ),
      (
          "non_dividing_block",
          dict(block_m=128, block_k=384, block_n=128),
          "must divide matrix dimensions",
      ),
      (
          "block_k_not_multiple_of_sc_size",
          dict(block_m=128, block_k=128, block_n=128, sc_size=256),
          "divisible by sc_size",
      ),
      (
          "sc_size_not_lane_aligned",
          dict(sc_size=64, block_m=128, block_k=256, block_n=128),
          "sc_size=64 must be a multiple of lanes=128",
      ),
      (
          "unaligned_block_n",
          dict(block_m=128, block_k=128, block_n=64),
          "multiple of lanes",
      ),
      (
          "vmem_overflow",
          dict(
              m=4096,
              k=4096,
              n=4096,
              block_m=4096,
              block_k=4096,
              block_n=4096,
              vmem_budget_bytes=64 << 20,
          ),
          "exceeding usable budget",
      ),
      (
          "sc_size_ge_k",
          dict(sc_size=512, block_m=128, block_k=512, block_n=128),
          "0 < sc_size < k",
      ),
  )
  def test_validate_blocks_rejects_unusable_inputs(self, overrides, err_regex):
    """Verifies explicit unusable block sizes raise descriptive ValueError."""
    kwargs = dict(
        m=256,
        k=512,
        n=256,
        sc_size=128,
        block_m=128,
        block_k=256,
        block_n=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    kwargs.update(overrides)
    with self.assertRaisesRegex(ValueError, err_regex):
      quantized_matmul.validate_quantized_matmul_blocks(**kwargs)

  def test_default_blocks_unaligned_small_m_preserves_full_m(self):
    """Verifies decode-sized m < sublanes keeps block_m == m."""
    bm, bk, bn = quantized_matmul.default_quantized_matmul_blocks(
        4,
        16384,
        16384,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual(bm, 4)
    self.assertEqual((bm, bk, bn), (4, 1024, 4096))
    quantized_matmul.validate_quantized_matmul_blocks(
        4,
        16384,
        16384,
        sc_size=512,
        block_m=bm,
        block_k=bk,
        block_n=bn,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )

  def test_default_blocks_medium_io_pipelines_with_min_four_steps(self):
    """Verifies medium-IO canonical shapes pipeline instead of 1-step loads."""
    small_tile = quantized_matmul.default_quantized_matmul_blocks(
        128,
        512,
        256,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual(small_tile, (128, 512, 256))

    bm, bk, bn = quantized_matmul.default_quantized_matmul_blocks(
        1024,
        1024,
        4096,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual((bm, bk, bn), (1024, 1024, 1024))
    self.assertGreaterEqual((1024 // bm) * (1024 // bk) * (4096 // bn), 4)
    quantized_matmul.validate_quantized_matmul_blocks(
        1024,
        1024,
        4096,
        sc_size=512,
        block_m=bm,
        block_k=bk,
        block_n=bn,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )

  def test_default_blocks_falls_back_to_full_tile_when_subtiles_exceed_budget(
      self,
  ):
    """Verifies fallback to single-buffered full tile when no sub-tile fits."""
    bm, bk, bn = quantized_matmul.default_quantized_matmul_blocks(
        4,
        1024,
        12000,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual((bm, bk, bn), (4, 1024, 12000))
    quantized_matmul.validate_quantized_matmul_blocks(
        4,
        1024,
        12000,
        sc_size=512,
        block_m=bm,
        block_k=bk,
        block_n=bn,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )

  def test_default_blocks_accounts_for_stationary_single_buffered_lhs(self):
    """Verifies stationary full-LHS tile uses single-buffered VMEM estimate."""
    tile = quantized_matmul.default_quantized_matmul_blocks(
        2048,
        2048,
        8192,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual(tile, (2048, 2048, 1024))
    quantized_matmul.validate_quantized_matmul_blocks(
        2048,
        2048,
        8192,
        sc_size=512,
        block_m=tile[0],
        block_k=tile[1],
        block_n=tile[2],
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )

  def test_check_tile_shapes_is_hardware_free(self):
    """Verifies check_tile_shapes works without querying TPU hardware info."""
    self._mock_get_tpu_info.side_effect = AssertionError(
        "check_tile_shapes must not call get_tpu_info"
    )
    quantized_matmul.check_tile_shapes(
        128, 512, 256, sc_size=128, block_m=64, block_k=256, block_n=128
    )
    quantized_matmul.check_tile_shapes(128, 512, 256, sc_size=128)
    with self.assertRaisesRegex(ValueError, "all be specified together"):
      quantized_matmul.check_tile_shapes(
          128, 512, 256, sc_size=128, block_m=64
      )

  def test_streaming_k_double_buffers_full_m_and_full_n_tiles(self):
    """Verifies K-streaming tiles double-buffer LHS/RHS even if M or N fits."""
    # For (2048, 8192, 2048) bf16 at 64 MiB VMEM (38.4 MiB usable),
    # (2048, 1024, 2048) streams both LHS and RHS along K (40 MiB > 38.4 MiB)
    # and must not be chosen over (1024, 1024, 2048) (28 MiB).
    tile = quantized_matmul.default_quantized_matmul_blocks(
        2048,
        8192,
        2048,
        sc_size=512,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        vmem_budget_bytes=64 << 20,
    )
    self.assertEqual(tile, (1024, 1024, 2048))
    # Explicit K-streaming tiles that only fit if LHS or RHS were wrongly
    # single-buffered (32 MiB mutated vs 40 MiB actual > 38.4 MiB usable).
    for block_m, block_k, block_n in (
        (2048, 2048, 1024),
        (1024, 2048, 2048),
    ):
      with self.assertRaisesRegex(ValueError, "exceeding usable budget"):
        quantized_matmul.validate_quantized_matmul_blocks(
            2048,
            4096,
            2048,
            sc_size=512,
            block_m=block_m,
            block_k=block_k,
            block_n=block_n,
            in_dtype=jnp.bfloat16,
            out_dtype=jnp.bfloat16,
            vmem_budget_bytes=64 << 20,
        )

  def test_qa_cache_vmem_budgeting_and_selector_agreement(self):
    """Verifies qa_cache budgeting, bk preservation, static gating, and edges."""
    bf16 = dict(in_dtype=jnp.bfloat16, out_dtype=jnp.bfloat16)
    dims, sm = (4096, 16384, 16384), (128, 512, 256)

    def _val(d, b, **kw):
      return quantized_matmul.validate_quantized_matmul_blocks(
          *d, block_m=b[0], block_k=b[1], block_n=b[2], **bf16, **kw
      )

    def _db(d, **kw):
      return quantized_matmul.default_quantized_matmul_blocks(*d, **bf16, **kw)

    # At 192 MiB (115.2 MiB usable), explicit (2048, 2048, 4096) fits only
    # uncached (112 MiB vs 144.25 MiB cached), so auto disables qa_cache.
    t192_kw = dict(sc_size=512, vmem_budget_bytes=192 << 20)
    self.assertFalse(_val(dims, (2048, 2048, 4096), **t192_kw))
    with self.assertRaisesRegex(ValueError, "cache_lhs=True.*exceeding usable"):
      _val(dims, (2048, 2048, 4096), cache_lhs=True, **t192_kw)

    # Offline tiles preserve wide-N (u_gn <= 2) shapes and never shrink
    # block_k or shrink block_n by more than 2x with more grid steps.
    fp8 = jnp.float8_e4m3fn
    for d, mb, sc, rhs_dt, expected, exp_cache in (
        (dims, 192, 512, fp8, (1024, 2048, 8192), False),
        (dims, 192, 128, fp8, (1024, 2048, 8192), False),
        (dims, 192, 512, jnp.int4, (1024, 4096, 8192), False),
        ((4096, 16384, 8192), 192, 512, fp8, (1024, 2048, 8192), False),
        (dims, 64, 512, fp8, (1024, 2048, 1024), True),
        (dims, 64, 128, jnp.int4, (512, 2048, 4096), True),
        (dims, 64, 512, jnp.int4, (512, 2048, 4096), True),
    ):
      kw = dict(sc_size=sc, prequantize_rhs=True, rhs_quant_dtype=rhs_dt)
      kw["vmem_budget_bytes"] = mb << 20
      tile = _db(d, **kw)
      self.assertEqual(tile, expected)
      self.assertGreaterEqual(tile[1], _db(d, dynamic=False, **kw)[1])
      self.assertEqual(_val(d, tile, **kw), exp_cache)

    # Rolled K-loop (steps_k * steps_n = 64 > 32) skips auto-cache without
    # dodging to bn=1024.
    b128_192 = dict(sc_size=128, vmem_budget_bytes=192 << 20)
    self.assertFalse(_val(dims, (2048, 2048, 2048), **b128_192))
    self.assertTrue(_val(dims, (2048, 2048, 2048), cache_lhs=True, **b128_192))
    self.assertEqual(_db(dims, **b128_192), (2048, 2048, 4096))
    # Stationary num_k == 1 auto-caches only with >= 8 sub-channel steps.
    k1, skw = (4096, 1024, 16384), dict(sc_size=128, vmem_budget_bytes=64 << 20)
    self.assertEqual(_db(k1, **t192_kw), (2048, 1024, 4096))
    self.assertFalse(_val(k1, (2048, 1024, 4096), **t192_kw))
    self.assertTrue(_val(k1, (2048, 1024, 4096), cache_lhs=True, **t192_kw))
    self.assertEqual(_db(k1, **skw), (2048, 1024, 1024))
    self.assertTrue(_val(k1, (2048, 1024, 1024), **skw))
    # Static (dynamic=False) never auto-caches and omits sfa_tile when forced.
    self.assertEqual(_db(dims, dynamic=False, **t192_kw), (2048, 2048, 4096))
    self.assertFalse(_val(dims, (2048, 2048, 2048), dynamic=False, **t192_kw))
    # Exact boundary: 32.00 MiB (no sfa_tile) vs 32.50 MiB (with sfa_tile).
    bkw = dict(sc_size=128, vmem_budget_bytes=56_797_866)
    t1k = (1024, 1024, 1024)
    self.assertTrue(_val(dims, t1k, dequantize=False, **bkw))
    self.assertFalse(_val(dims, t1k, dequantize=True, **bkw))
    self.assertTrue(
        _val(
            dims,
            t1k,
            dequantize=True,
            sc_size=128,
            vmem_budget_bytes=56_797_867,
        )
    )
    self.assertTrue(_val(dims, t1k, dynamic=False, cache_lhs=True, **bkw))
    with self.assertRaisesRegex(ValueError, "exceeding usable budget"):
      _val(dims, t1k, dequantize=True, cache_lhs=True, **bkw)
    # num_n == 1 / sub-packed block_m=16 never auto-cache; forced overrides.
    self.assertFalse(_val(sm, (64, 256, 256), **skw))
    self.assertFalse(_val((16, 512, 256), (16, 256, 128), **skw))
    self.assertTrue(_val((16, 512, 256), (16, 256, 128), cache_lhs=True, **skw))
    with self.assertRaisesRegex(ValueError, "cache_lhs=True requires"):
      _val(sm, (64, 256, 256), cache_lhs=True, **skw)
    with self.assertRaisesRegex(ValueError, "quant_dtype must be"):
      _val(sm, (64, 256, 128), quant_dtype=jnp.int4, **skw)


class QuantizedMatmulKernelTest(parameterized.TestCase):
  """Tests Pallas `quantized_matmul` execution in CPU interpret mode."""

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(
            pltpu,
            "get_tpu_info",
            autospec=True,
            return_value=pltpu.get_tpu_info_for_chip(
                pltpu.ChipVersion.TPU_7X, 1
            ),
        )
    )

  def _assert_matches_reference(
      self,
      lhs: jax.Array,
      rhs: jax.Array,
      *,
      rhs_input: jax.Array | None = None,
      sc_size: int = 128,
      block_m: int = 64,
      block_k: int = 256,
      block_n: int = 128,
      quant_dtype: jax.typing.DTypeLike = "float8_e4m3fn",
      rhs_quant_dtype: jax.typing.DTypeLike | None = None,
      out_dtype: jax.typing.DTypeLike = jnp.float32,
      prequantize_rhs: bool = False,
      w_scales: jax.Array | None = None,
      dynamic: bool = True,
      dequantize: bool = True,
      cache_lhs: bool | None = None,
      exact: bool = False,
  ) -> None:
    """Asserts Pallas interpret output matches `_reference_subchannel_matmul`."""
    actual = quantized_matmul.quantized_matmul(
        lhs,
        rhs if rhs_input is None else rhs_input,
        sc_size=sc_size,
        block_m=block_m,
        block_k=block_k,
        block_n=block_n,
        quant_dtype=quant_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        out_dtype=out_dtype,
        prequantize_rhs=prequantize_rhs,
        w_scales=w_scales,
        dynamic=dynamic,
        dequantize=dequantize,
        cache_lhs=cache_lhs,
        interpret=True,
    )
    expected = _reference_subchannel_matmul(
        lhs,
        rhs,
        sc_size=sc_size,
        quant_dtype=quant_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        out_dtype=out_dtype,
        dynamic=dynamic,
        dequantize=dequantize,
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(actual))))
    if exact:
      np.testing.assert_array_equal(
          np.asarray(actual, dtype=np.float32),
          np.asarray(expected, dtype=np.float32),
      )
      return
    tol = 1e-2 if out_dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        rtol=tol,
        atol=tol,
    )

  @parameterized.named_parameters(
      ("fp8_dynamic_dequant", "float8_e4m3fn", None, jnp.float32, True, True),
      (
          "fp8_dynamic_dequant_bf16_out",
          "float8_e4m3fn",
          None,
          jnp.bfloat16,
          True,
          True,
      ),
      ("fp8_static_dequant", "float8_e4m3fn", None, jnp.float32, False, True),
      (
          "fp8_dynamic_no_dequant",
          "float8_e4m3fn",
          None,
          jnp.float32,
          True,
          False,
      ),
      (
          "e5m2_int4_dynamic_dequant",
          "float8_e5m2",
          "int4",
          jnp.float32,
          True,
          True,
      ),
      (
          "fp8_int4_static_dequant",
          "float8_e4m3fn",
          "int4",
          jnp.float32,
          False,
          True,
      ),
      ("int8_dynamic_dequant", "int8", None, jnp.float32, True, True),
  )
  def test_subchannel_kernel_matches_reference(
      self, quant_dtype, rhs_quant_dtype, out_dtype, dynamic, dequantize
  ):
    """Verifies multi-tile sub-channel Pallas kernel matches pure-JAX ref."""
    key_a, key_b = jax.random.split(jax.random.PRNGKey(42))
    lhs = jax.random.normal(key_a, (128, 512), dtype=jnp.bfloat16)
    rhs = jax.random.normal(key_b, (512, 256), dtype=jnp.bfloat16)
    self._assert_matches_reference(
        lhs,
        rhs,
        quant_dtype=quant_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        out_dtype=out_dtype,
        dynamic=dynamic,
        dequantize=dequantize,
    )

  @parameterized.named_parameters(("online", False), ("weight_offline", True))
  def test_subchannel_kernel_multi_n_strip_matches_reference(
      self, prequantize_rhs
  ):
    """Verifies steps_n == 2 multi-strip indexing matches pure-JAX reference."""
    key_a, key_b = jax.random.split(jax.random.PRNGKey(7))
    lhs = jax.random.normal(key_a, (128, 256), dtype=jnp.bfloat16)
    rhs = jax.random.normal(key_b, (256, 256), dtype=jnp.bfloat16)
    if prequantize_rhs:
      rhs_in, w_scales = quantized_matmul.quantize_subchannel(
          rhs, sc_size=128, quant_dtype=jnp.int4
      )
    else:
      rhs_in, w_scales = None, None
    with mock.patch.object(
        quantized_matmul,
        "_select_compute_tile_n",
        autospec=True,
        return_value=128,
    ):
      self._assert_matches_reference(
          lhs,
          rhs,
          rhs_input=rhs_in,
          block_n=256,
          rhs_quant_dtype="int4" if prequantize_rhs else None,
          prequantize_rhs=prequantize_rhs,
          w_scales=w_scales,
      )

  def test_subchannel_kernel_float32_inputs_match_reference(self):
    """Verifies float32 inputs match the pure-JAX sub-channel reference."""
    key_a, key_b = jax.random.split(jax.random.PRNGKey(13))
    lhs = jax.random.normal(key_a, (128, 512), dtype=jnp.float32)
    rhs = jax.random.normal(key_b, (512, 256), dtype=jnp.float32)
    self._assert_matches_reference(lhs, rhs)

  def test_subchannel_kernel_all_zeros_clamp_matches_reference(self):
    """Verifies all-zero inputs exercise the 1e-7 amax clamp without NaNs."""
    lhs = jnp.zeros((64, 256), dtype=jnp.bfloat16)
    rhs = jnp.zeros((256, 128), dtype=jnp.bfloat16)
    self._assert_matches_reference(lhs, rhs, exact=True)

  def test_subchannel_kernel_static_outlier_clipping_matches_reference(self):
    """Verifies static scaling clips outliers exceeding 0.5 * q_max."""
    # Values exceed 0.5 * q_max (224.0 for float8_e4m3fn, 3.5 for int4) and
    # must clip to [-q_max, q_max] without producing NaNs or wraparound.
    lhs_pattern = jnp.array([[500.0, -500.0, 112.0, 0.0]], dtype=jnp.bfloat16)
    rhs_pattern = jnp.array([[10.0, -10.0, 1.0, 0.0]], dtype=jnp.bfloat16)
    lhs = jnp.tile(lhs_pattern, (64, 64))
    rhs = jnp.tile(rhs_pattern, (256, 32))
    self._assert_matches_reference(
        lhs, rhs, rhs_quant_dtype="int4", dynamic=False
    )

  @parameterized.named_parameters(
      ("fp8_offline_dynamic_dequant", "float8_e4m3fn", None, True, True),
      ("fp8_offline_static_dequant", "float8_e4m3fn", None, False, True),
      ("fp8_offline_dynamic_no_dequant", "float8_e4m3fn", None, True, False),
      ("e5m2_int4_offline_dynamic_dequant", "float8_e5m2", "int4", True, True),
      ("fp8_int4_offline_static_dequant", "float8_e4m3fn", "int4", False, True),
      ("int8_offline_dynamic_dequant", "int8", None, True, True),
  )
  def test_subchannel_weight_offline_kernel_matches_reference(
      self, quant_dtype, rhs_quant_dtype, dynamic, dequantize
  ):
    """Verifies weight-offline sub-channel Pallas kernel matches reference."""
    key_a, key_b = jax.random.split(jax.random.PRNGKey(42))
    lhs = jax.random.normal(key_a, (128, 512), dtype=jnp.bfloat16)
    rhs = jax.random.normal(key_b, (512, 256), dtype=jnp.bfloat16)
    eff_rhs_q = quant_dtype if rhs_quant_dtype is None else rhs_quant_dtype
    rhs_in, w_scales = quantized_matmul.quantize_subchannel(
        rhs, sc_size=128, quant_dtype=eff_rhs_q, dynamic=dynamic
    )
    self._assert_matches_reference(
        lhs,
        rhs,
        rhs_input=rhs_in,
        quant_dtype=quant_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        prequantize_rhs=True,
        w_scales=w_scales if dequantize else None,
        dynamic=dynamic,
        dequantize=dequantize,
    )

  @parameterized.named_parameters(("m1", 1), ("m4", 4), ("m16", 16))
  def test_decode_small_m_weight_offline_parity(self, m):
    """Verifies small decode batch sizes (M=1, 4, 16) match pure-JAX ref."""
    key_a, key_b = jax.random.split(jax.random.PRNGKey(m))
    lhs = jax.random.normal(key_a, (m, 512), dtype=jnp.bfloat16)
    rhs = jax.random.normal(key_b, (512, 256), dtype=jnp.bfloat16)
    q_rhs, w_scales = quantized_matmul.quantize_subchannel(
        rhs, sc_size=128, quant_dtype=jnp.int4, dynamic=True
    )
    bm, _, bn = quantized_matmul.default_quantized_matmul_blocks(
        m,
        512,
        256,
        sc_size=128,
        in_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
        prequantize_rhs=True,
        rhs_quant_dtype=jnp.int4,
    )
    # Use block_k=256 (num_k=2) to exercise multi-K accumulation on small M.
    self._assert_matches_reference(
        lhs,
        rhs,
        rhs_input=q_rhs,
        block_m=bm,
        block_k=256,
        block_n=bn,
        quant_dtype=jnp.float8_e4m3fn,
        rhs_quant_dtype=jnp.int4,
        prequantize_rhs=True,
        w_scales=w_scales,
    )

  def test_quantize_subchannel_static_clipping_zeros_and_validation(self):
    """Tests quantize_subchannel static clipping, zero input, and errors."""
    zeros = jnp.zeros((256, 128), dtype=jnp.bfloat16)
    q_z, sf_z = quantized_matmul.quantize_subchannel(
        zeros, sc_size=128, quant_dtype=jnp.int4, dynamic=True
    )
    self.assertTrue(bool(jnp.all(q_z == 0)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(sf_z))))

    f32_rhs = jax.random.normal(jax.random.PRNGKey(5), (256, 128), jnp.float32)
    q_f32, sf_f32 = quantized_matmul.quantize_subchannel(
        f32_rhs, sc_size=128, quant_dtype=jnp.float8_e4m3fn, dynamic=True
    )
    self.assertEqual(q_f32.shape, (256, 128))
    self.assertEqual(q_f32.dtype, jnp.float8_e4m3fn)
    self.assertEqual(sf_f32.shape, (2, 1, 128))
    self.assertEqual(sf_f32.dtype, jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(sf_f32))))

    outliers = jnp.full((256, 128), 100.0, dtype=jnp.bfloat16)
    q_st, sf_st = quantized_matmul.quantize_subchannel(
        outliers, sc_size=128, quant_dtype=jnp.int4, dynamic=False
    )
    self.assertTrue(bool(jnp.all(q_st == 7)))
    self.assertEqual(sf_st.dtype, jnp.float32)
    self.assertEqual(sf_st.shape, (2, 1, 128))

    with self.assertRaisesRegex(ValueError, "rhs must be 2D"):
      quantized_matmul.quantize_subchannel(
          jnp.ones((4, 128, 128), dtype=jnp.bfloat16),
          sc_size=128,
          quant_dtype=jnp.int4,
      )
    with self.assertRaisesRegex(
        ValueError, "rhs dimensions .* must be positive"
    ):
      quantized_matmul.quantize_subchannel(
          jnp.ones((256, 0), dtype=jnp.bfloat16),
          sc_size=128,
          quant_dtype=jnp.int4,
      )
    with self.assertRaisesRegex(ValueError, "rhs.dtype must be bfloat16"):
      quantized_matmul.quantize_subchannel(
          jnp.ones((256, 128), dtype=jnp.int32),
          sc_size=128,
          quant_dtype=jnp.int4,
      )
    with self.assertRaisesRegex(ValueError, "0 < sc_size < k"):
      quantized_matmul.quantize_subchannel(
          zeros, sc_size=256, quant_dtype=jnp.int4
      )
    with self.assertRaisesRegex(ValueError, "multiple of lanes=128"):
      quantized_matmul.quantize_subchannel(
          zeros, sc_size=64, quant_dtype=jnp.int4
      )
    with self.assertRaisesRegex(ValueError, "quant_dtype must be"):
      quantized_matmul.quantize_subchannel(
          zeros, sc_size=128, quant_dtype=jnp.uint8
      )

  @parameterized.named_parameters(
      # Expected rel_l2 with non-uniform K-block scales: ~0.036, ~0.073,
      # ~0.009, ~0.12.
      ("fp8_e4m3_fp8_e4m3", jnp.float8_e4m3fn, jnp.float8_e4m3fn, 0.05),
      ("fp8_e5m2_fp8_e5m2", jnp.float8_e5m2, jnp.float8_e5m2, 0.10),
      ("int8_int8", jnp.int8, jnp.int8, 0.02),
      ("fp8_int4", jnp.float8_e4m3fn, jnp.int4, 0.20),
  )
  def test_dynamic_dequantize_approximates_unquantized_f32_gemm(
      self, quant_dtype, rhs_quant_dtype, max_rel_l2
  ):
    """Guards against shared-formula bugs by checking against f32 GEMM."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(7))
    # Vary magnitudes across M, K, and N tiles so stale qa_cache/sfa_tile
    # entries or misindexed block scales fail against the f32 GEMM oracle.
    row_scales = jnp.repeat(jnp.array([0.25, 4.0], dtype=jnp.float32), 64)
    block_scales = jnp.repeat(
        jnp.array([0.25, 1.0, 4.0, 16.0], dtype=jnp.float32), 128
    )
    col_scales = jnp.repeat(jnp.array([0.5, 2.0], dtype=jnp.float32), 128)
    lhs = (
        jax.random.normal(k1, (128, 512), dtype=jnp.float32)
        * row_scales[:, None]
        * block_scales[None, :]
    ).astype(jnp.bfloat16)
    rhs = (
        jax.random.normal(k2, (512, 256), dtype=jnp.float32)
        * block_scales[:, None]
        * col_scales[None, :]
    ).astype(jnp.bfloat16)
    ref = jnp.dot(lhs.astype(jnp.float32), rhs.astype(jnp.float32))
    rhs_q, w_scales = quantized_matmul.quantize_subchannel(
        rhs, sc_size=128, quant_dtype=rhs_quant_dtype, dynamic=True
    )
    for preq, rhs_in, ws in ((False, rhs, None), (True, rhs_q, w_scales)):
      actual = quantized_matmul.quantized_matmul(
          lhs,
          rhs_in,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=quant_dtype,
          rhs_quant_dtype=rhs_quant_dtype,
          prequantize_rhs=preq,
          w_scales=ws,
          dynamic=True,
          dequantize=True,
          interpret=True,
      )
      self.assertTrue(bool(jnp.all(jnp.isfinite(actual))))
      err = jnp.linalg.norm(actual.astype(jnp.float32) - ref) / jnp.linalg.norm(
          ref
      )
      self.assertLess(float(err), max_rel_l2)

  @parameterized.named_parameters(
      ("fp8_e4m3_same", jnp.float8_e4m3fn, jnp.float8_e4m3fn),
      ("fp8_e5m2_same", jnp.float8_e5m2, jnp.float8_e5m2),
      ("int8_same", jnp.int8, jnp.int8),
      ("fp8_e4m3_int4", jnp.float8_e4m3fn, jnp.int4),
      ("fp8_e5m2_int4", jnp.float8_e5m2, jnp.int4),
  )
  def test_validate_quant_dtype_pair_valid(self, quant_dt, rhs_quant_dt):
    """Verifies valid (quant_dtype, rhs_quant_dtype) pairs are accepted."""
    quantized_matmul.validate_quant_dtype_pair(quant_dt, rhs_quant_dt)

  @parameterized.named_parameters(
      ("invalid_lhs_int4", jnp.int4, jnp.int4, "quant_dtype must be"),
      ("int8_with_int4", jnp.int8, jnp.int4, "rhs_quant_dtype must match"),
      (
          "fp8_with_int8",
          jnp.float8_e4m3fn,
          jnp.int8,
          "rhs_quant_dtype must match",
      ),
  )
  def test_validate_quant_dtype_pair_invalid(
      self, quant_dt, rhs_quant_dt, err_regex
  ):
    """Verifies unsupported quant_dtype pairs raise ValueError."""
    with self.assertRaisesRegex(ValueError, err_regex):
      quantized_matmul.validate_quant_dtype_pair(quant_dt, rhs_quant_dt)

  @parameterized.named_parameters(
      (
          "int32_lhs",
          jnp.int32,
          jnp.int32,
          "float8_e4m3fn",
          None,
          None,
          "lhs.dtype must be bfloat16 or float32",
      ),
      (
          "mismatched_rhs_dtype",
          jnp.bfloat16,
          jnp.float32,
          "float8_e4m3fn",
          None,
          None,
          "rhs.dtype .* must match lhs.dtype",
      ),
      (
          "invalid_lhs_quant_dtype_int4",
          jnp.bfloat16,
          jnp.bfloat16,
          "int4",
          None,
          None,
          "quant_dtype must be float8_e4m3fn, float8_e5m2, or int8",
      ),
      (
          "invalid_lhs_quant_dtype_uint8",
          jnp.bfloat16,
          jnp.bfloat16,
          "uint8",
          None,
          None,
          "quant_dtype must be float8_e4m3fn, float8_e5m2, or int8",
      ),
      (
          "invalid_rhs_quant_pair_int8_int4",
          jnp.bfloat16,
          jnp.bfloat16,
          "int8",
          "int4",
          None,
          "rhs_quant_dtype must match quant_dtype or be 'int4'",
      ),
      (
          "invalid_rhs_quant_pair_fp8_int8",
          jnp.bfloat16,
          jnp.bfloat16,
          "float8_e4m3fn",
          "int8",
          None,
          "rhs_quant_dtype must match quant_dtype or be 'int4'",
      ),
      (
          "invalid_out_dtype",
          jnp.bfloat16,
          jnp.bfloat16,
          "float8_e4m3fn",
          None,
          jnp.int32,
          "out_dtype must be bfloat16 or float32",
      ),
  )
  def test_quantized_matmul_rejects_invalid_dtypes(
      self, lhs_dt, rhs_dt, quant_dt, rhs_quant_dt, out_dt, err_regex
  ):
    """Verifies invalid operand, quant, and output dtypes raise ValueError."""
    lhs = jnp.ones((64, 256), dtype=lhs_dt)
    rhs = jnp.ones((256, 128), dtype=rhs_dt)
    with self.assertRaisesRegex(ValueError, err_regex):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=quant_dt,
          rhs_quant_dtype=rhs_quant_dt,
          out_dtype=out_dt,
          interpret=True,
      )

  @parameterized.named_parameters(
      ("non_2d_lhs", (256,), (256, 128), "must be 2D"),
      ("non_2d_rhs", (64, 256), (1, 256, 128), "must be 2D"),
      (
          "k_mismatch",
          (64, 256),
          (128, 128),
          "Contracting dimension mismatch",
      ),
  )
  def test_quantized_matmul_rejects_invalid_shapes(
      self, lhs_shape, rhs_shape, err_regex
  ):
    """Verifies non-2D inputs and K mismatches raise ValueError."""
    lhs = jnp.ones(lhs_shape, dtype=jnp.bfloat16)
    rhs = jnp.ones(rhs_shape, dtype=jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, err_regex):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          interpret=True,
      )

  def test_weight_offline_w_scales_and_sc_size_validation(self):
    """Tests sc_size=0 ordering and w_scales contract validation."""
    lhs = jnp.ones((64, 256), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.ones((256, 128), dtype=jnp.bfloat16)
    rhs_q, w_scales = quantized_matmul.quantize_subchannel(
        rhs_bf16, sc_size=128, quant_dtype=jnp.int4
    )

    with self.assertRaisesRegex(ValueError, "0 < sc_size < k"):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs_q,
          sc_size=0,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=jnp.float8_e4m3fn,
          rhs_quant_dtype=jnp.int4,
          prequantize_rhs=True,
          w_scales=w_scales,
          dequantize=True,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "w_scales must be None"):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs_bf16,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          w_scales=w_scales,
          prequantize_rhs=False,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "rhs.dtype .* must match"):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs_bf16,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=jnp.float8_e4m3fn,
          rhs_quant_dtype=jnp.int4,
          prequantize_rhs=True,
          w_scales=w_scales,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "w_scales must have shape"):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs_q,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=jnp.float8_e4m3fn,
          rhs_quant_dtype=jnp.int4,
          prequantize_rhs=True,
          w_scales=None,
          dequantize=True,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "w_scales must have shape"):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs_q,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=jnp.float8_e4m3fn,
          rhs_quant_dtype=jnp.int4,
          prequantize_rhs=True,
          w_scales=w_scales.reshape(2, 128),
          dequantize=True,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "w_scales.dtype must be float32"):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs_q,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=jnp.float8_e4m3fn,
          rhs_quant_dtype=jnp.int4,
          prequantize_rhs=True,
          w_scales=w_scales.astype(jnp.bfloat16),
          dequantize=True,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "w_scales must be None"):
      quantized_matmul.quantized_matmul(
          lhs,
          rhs_q,
          sc_size=128,
          block_m=64,
          block_k=256,
          block_n=128,
          quant_dtype=jnp.float8_e4m3fn,
          rhs_quant_dtype=jnp.int4,
          prequantize_rhs=True,
          w_scales=w_scales,
          dequantize=False,
          interpret=True,
      )

  def test_qa_cache_pallas_call_wiring_and_decision_agreement(self):
    """Verifies scratch shapes, dimension_semantics, and LHS index map."""
    lhs = jnp.ones((128, 512), dtype=jnp.bfloat16)
    rhs = jnp.ones((512, 256), dtype=jnp.bfloat16)
    captured = []
    real_pc = quantized_matmul.pl.pallas_call
    qmm = quantized_matmul.quantized_matmul
    should_cache = quantized_matmul.validate_quantized_matmul_blocks
    base = dict(sc_size=128, block_m=64, block_k=256)
    sc_base = dict(in_dtype=jnp.bfloat16, out_dtype=jnp.bfloat16, **base)
    sm = (128, 512, 256)

    def _spy(*a, **kw):
      captured.append(kw)
      return real_pc(*a, **kw)

    def _run(a, b, **kw):
      qmm(a, b, interpret=True, **base, **kw)
      return captured.pop()

    def _shapes(kw):
      return [(s.shape, s.dtype) for s in kw["scratch_shapes"]]

    with mock.patch.object(
        quantized_matmul.pl, "pallas_call", side_effect=_spy
    ):
      # 1. Auto-cached (num_n=2, dequantize=True): qa_cache + lane-dense sfa.
      self.assertTrue(should_cache(*sm, block_n=128, **sc_base))
      kw = _run(lhs, rhs, block_n=128, dequantize=True)
      self.assertEqual(
          kw["compiler_params"].dimension_semantics,
          ("parallel", "arbitrary", "arbitrary"),
      )
      exp_qa = [((64, 128), jnp.float32), ((2, 2, 64, 128), jnp.float8_e4m3fn)]
      self.assertEqual(_shapes(kw), exp_qa + [((2, 2, 1, 64), jnp.float32)])
      lhs_map = kw["in_specs"][0].index_map
      self.assertEqual(tuple(int(v) for v in lhs_map(1, 0, 0)), (1, 0))
      self.assertEqual(tuple(int(v) for v in lhs_map(1, 1, 0)), (1, 1))

      # 2. Cached dequantize=False OR static (dynamic=False) omits sfa_tile.
      for dyn, deq in ((True, False), (False, True)):
        kw = _run(
            lhs, rhs, block_n=128, dynamic=dyn, dequantize=deq, cache_lhs=True
        )
        self.assertEqual(_shapes(kw), exp_qa)

      # 3. Cached num_k == 1 keeps _lhs_index_map affine (i, p).
      kw_k1 = _run(lhs[:, :256], rhs[:256, :], block_n=128, cache_lhs=True)
      self.assertEqual(
          tuple(int(v) for v in kw_k1["in_specs"][0].index_map(1, 1, 5)), (1, 5)
      )

      # 4. Uncached (cache_lhs=False, num_n=1, or static auto) keeps parallel N.
      for bn, dyn, ov in (
          (128, True, False),
          (256, True, None),
          (128, False, None),
      ):
        self.assertFalse(
            should_cache(*sm, block_n=bn, dynamic=dyn, cache_lhs=ov, **sc_base)
        )
        kw = _run(lhs, rhs, block_n=bn, dynamic=dyn, cache_lhs=ov)
        self.assertEqual(
            kw["compiler_params"].dimension_semantics,
            ("parallel", "parallel", "arbitrary"),
        )
        self.assertLen(kw["scratch_shapes"], 1)

  @parameterized.product(
      prequantize_rhs=(False, True),
      variant=(
          ("fp8_e4m3_dyn_deq", "float8_e4m3fn", None, True, True),
          ("fp8_e4m3_static_deq", "float8_e4m3fn", None, False, True),
          ("fp8_e4m3_dyn_nodeq", "float8_e4m3fn", None, True, False),
          ("fp8_e5m2_dyn_deq", "float8_e5m2", None, True, True),
          ("int8_dyn_deq", "int8", None, True, True),
          ("fp8_int4_dyn_deq", "float8_e4m3fn", "int4", True, True),
      ),
  )
  def test_qa_cache_bit_exact_with_uncached_and_matches_reference(
      self, prequantize_rhs, variant
  ):
    """Verifies qa_cache refills across M tiles and is bit-exact vs uncached."""
    _, q_dt, rhs_q_dt, dyn, deq = variant
    key_a, key_b = jax.random.split(jax.random.PRNGKey(101))
    # Distinct scales across M tiles and K sub-blocks expose stale cache reads.
    r_sc = jnp.repeat(jnp.array([0.25, 8.0], jnp.float32), 64)
    k_sc = jnp.repeat(jnp.array([0.5, 2.0, 0.125, 4.0], jnp.float32), 128)
    a_f32 = jax.random.normal(key_a, (128, 512), jnp.float32)
    b_f32 = jax.random.normal(key_b, (512, 256), jnp.float32)
    lhs = (a_f32 * r_sc[:, None] * k_sc[None, :]).astype(jnp.bfloat16)
    rhs = (b_f32 * k_sc[:, None]).astype(jnp.bfloat16)
    rhs_in, ws = rhs, None
    if prequantize_rhs:
      eff_rhs = q_dt if rhs_q_dt is None else rhs_q_dt
      rhs_in, full_ws = quantized_matmul.quantize_subchannel(
          rhs, sc_size=128, quant_dtype=eff_rhs, dynamic=dyn
      )
      ws = full_ws if deq else None
    rkw = dict(sc_size=128, quant_dtype=q_dt, rhs_quant_dtype=rhs_q_dt)
    rkw.update(out_dtype=jnp.float32, dynamic=dyn, dequantize=deq)
    ckw = dict(block_m=64, block_k=256, block_n=128, interpret=True, **rkw)
    ckw.update(prequantize_rhs=prequantize_rhs, w_scales=ws)
    qmm = quantized_matmul.quantized_matmul
    cached = np.asarray(qmm(lhs, rhs_in, cache_lhs=True, **ckw), jnp.float32)
    uncached = np.asarray(qmm(lhs, rhs_in, cache_lhs=False, **ckw), jnp.float32)
    np.testing.assert_array_equal(cached, uncached)
    exp = np.asarray(_reference_subchannel_matmul(lhs, rhs, **rkw), jnp.float32)
    np.testing.assert_allclose(cached, exp, rtol=1e-4, atol=1e-4)

  def test_qa_cache_edge_shapes_num_k_1_small_m_multi_strip_and_num_n_1(self):
    """Covers num_k==1, small block_m, multi-strip N, num_n==1, rolled K."""
    key_a, key_b = jax.random.split(jax.random.PRNGKey(202))
    qmm = quantized_matmul.quantized_matmul
    qsub = quantized_matmul.quantize_subchannel

    def _run(a, b, r_dt, preq, ws, flag):
      return np.asarray(
          qmm(
              a,
              b,
              sc_size=128,
              block_m=64,
              block_k=256,
              block_n=128,
              rhs_quant_dtype=r_dt,
              out_dtype=jnp.float32,
              prequantize_rhs=preq,
              w_scales=ws,
              cache_lhs=flag,
              interpret=True,
          ),
          jnp.float32,
      )

    # 1. num_k == 1 with num_m == 2, num_n == 2 (online + weight-offline).
    lhs_k1 = jax.random.normal(key_a, (128, 256), jnp.bfloat16)
    rhs_k1 = jax.random.normal(key_b, (256, 256), jnp.bfloat16)
    rhs_k1_q, ws_k1 = qsub(rhs_k1, sc_size=128, quant_dtype=jnp.int4)
    for preq, b, r_dt, ws in (
        (False, rhs_k1, None, None),
        (True, rhs_k1_q, jnp.int4, ws_k1),
    ):
      np.testing.assert_array_equal(
          _run(lhs_k1, b, r_dt, preq, ws, True),
          _run(lhs_k1, b, r_dt, preq, ws, False),
      )

    # 2. Small block_m (1, 4, 16) with num_n == 2 exercises lane-dense sfa_tile.
    rhs_sm = jax.random.normal(key_b, (512, 256), jnp.bfloat16)
    rhs_sm_q, ws_sm = qsub(rhs_sm, sc_size=128, quant_dtype=jnp.int4)
    for m in (1, 4, 16):
      lhs_sm = jax.random.normal(
          jax.random.PRNGKey(300 + m), (m, 512), jnp.bfloat16
      )
      self._assert_matches_reference(
          lhs_sm,
          rhs_sm,
          rhs_input=rhs_sm_q,
          block_m=m,
          rhs_quant_dtype=jnp.int4,
          prequantize_rhs=True,
          w_scales=ws_sm,
          cache_lhs=True,
      )

    # 3. Multi-strip steps_n == 2 with outer num_n == 2, and num_n == 1 auto.
    rhs_ms = jax.random.normal(key_b, (256, 512), jnp.bfloat16)
    with mock.patch.object(
        quantized_matmul,
        "_select_compute_tile_n",
        autospec=True,
        return_value=128,
    ):
      self._assert_matches_reference(
          lhs_k1, rhs_ms, block_n=256, cache_lhs=True
      )
    self._assert_matches_reference(lhs_k1, rhs_k1[:, :128], cache_lhs=None)

    # 4. Rolled K-loop (`jax.lax.fori_loop`, steps_k=2 > patched threshold 1)
    # with num_k=2 matches unrolled bit-exactly (online & weight-offline).
    lhs_rk = jax.random.normal(key_a, (128, 512), jnp.bfloat16)
    for preq, b, r_dt, ws in (
        (False, rhs_sm, None, None),
        (True, rhs_sm_q, jnp.int4, ws_sm),
    ):
      ref = _run(lhs_rk, b, r_dt, preq, ws, False)
      with mock.patch.object(
          quantized_matmul, "_MAX_UNROLLED_SUBCHANNEL_BODIES", 1
      ):
        for flag in (False, True):
          np.testing.assert_array_equal(
              _run(lhs_rk, b, r_dt, preq, ws, flag), ref
          )

  def test_qa_cache_pallas_tpu_lowering(self):
    """Verifies Pallas->Mosaic MLIR lowering on CPU (not libtpu compile)."""
    tpu_dev = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    sds, fp8 = jax.ShapeDtypeStruct, jnp.float8_e4m3fn

    def _lower_one(dims, blocks, **kw):
      m, k, n = dims
      bm, bk, bn = blocks
      sc = kw.setdefault("sc_size", 128)
      kw.setdefault("cache_lhs", True)
      preq, deq = kw.get("prequantize_rhs", False), kw.get("dequantize", True)
      rhs_dt = kw.get("rhs_quant_dtype") if preq else jnp.bfloat16
      specs = [sds((m, k), jnp.bfloat16), sds((k, n), rhs_dt)]
      if preq and deq:
        specs.append(sds((k // sc, 1, n), jnp.float32))

      def _fn(a, b, ws=None):
        blk = dict(
            block_m=bm, block_k=bk, block_n=bn, vmem_budget_bytes=64 << 20
        )
        return quantized_matmul.quantized_matmul(
            a, b, w_scales=ws, **blk, **kw
        )

      return jax.jit(_fn).trace(*specs).lower(lowering_platforms=("tpu",))

    off_i4 = dict(prequantize_rhs=True, rhs_quant_dtype=jnp.int4)
    off_fp8 = dict(prequantize_rhs=True, rhs_quant_dtype=fp8)
    b512_i4 = dict(sc_size=512, **off_i4)
    auto = dict(cache_lhs=None)
    cases = (
        ("m1_int4", (1, 512, 256), (1, 256, 128), off_i4),
        ("m4_fp8", (4, 512, 256), (4, 256, 128), {}),
        ("m16_k1", (16, 256, 256), (16, 256, 128), {}),
        ("m64_i8", (128, 512, 256), (64, 256, 128), dict(quant_dtype=jnp.int8)),
        ("m64_st", (128, 512, 256), (64, 256, 128), dict(dynamic=False)),
        ("m64_nd", (128, 512, 256), (64, 256, 128), dict(dequantize=False)),
        ("m192", (192, 512, 256), (192, 256, 128), off_fp8),
        ("rolled_k", (128, 16384, 256), (64, 8192, 128), off_i4),
        ("rolled_on", (1536, 5120, 2048), (1536, 2560, 1024), auto),
        ("7x_64m", (4096, 16384, 16384), (512, 2048, 4096), b512_i4),
    )
    with jax.sharding.use_abstract_mesh(
        jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    ):
      for name, dims, blocks, kw in cases:
        with self.subTest(name=name):
          self.assertIn(
              "tpu_custom_call", _lower_one(dims, blocks, **dict(kw)).as_text()
          )


if __name__ == "__main__":
  absltest.main()
