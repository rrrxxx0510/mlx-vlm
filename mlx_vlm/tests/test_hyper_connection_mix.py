"""`HyperConnection._mix` keeps the GEMM's result while using the faster matvec
geometry for batched single-token decode."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm.models.deepseek_v4.hyper_connection import HyperConnection
from mlx_vlm.models.linear import DECODE_BLOCK_SIZE


def _make_hc(training=False):
    cfg = SimpleNamespace(
        hc_mult=4,
        hidden_size=64,
        hc_sinkhorn_iters=8,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
    )
    hc = HyperConnection(cfg)
    if not training:
        hc.eval()
    mx.random.seed(0)
    hc.fn = mx.random.normal(hc.fn.shape).astype(mx.float32) * 0.01
    return hc


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 9, 16])
@pytest.mark.parametrize("length", [1, 3, 8, 16])
def test_mix_matches_gemm(batch, length):
    hc = _make_hc()
    z = mx.random.normal((batch, length, hc.fn.shape[1])).astype(mx.float32)
    got, ref = hc._mix(z), z @ hc.fn.T
    mx.eval(got, ref)
    assert got.shape == ref.shape
    np.testing.assert_allclose(np.array(got), np.array(ref), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("batch", [2, 3, DECODE_BLOCK_SIZE // 2])
def test_batched_single_token_decode_uses_matvec(batch):
    hc = _make_hc()
    z = mx.random.normal((batch, 1, hc.fn.shape[1])).astype(mx.float32)
    col = z.reshape(batch, hc.fn.shape[1], 1)
    matvec = (hc.fn @ col).squeeze(-1).reshape(batch, 1, -1)
    got = hc._mix(z)
    mx.eval(got, matvec)
    np.testing.assert_array_equal(np.array(got), np.array(matvec))


@pytest.mark.parametrize("batch", [DECODE_BLOCK_SIZE // 2 + 1, DECODE_BLOCK_SIZE, 16])
def test_larger_batches_keep_the_gemm_path(batch):
    # The matvec geometry loses its advantage (and drifts further from the GEMM
    # result) once the batch grows, so those shapes must stay bit-identical.
    hc = _make_hc()
    z = mx.random.normal((batch, 1, hc.fn.shape[1])).astype(mx.float32)
    got, ref = hc._mix(z), z @ hc.fn.T
    mx.eval(got, ref)
    np.testing.assert_array_equal(np.array(got), np.array(ref))


def test_training_path_is_unchanged():
    hc = _make_hc(training=True)
    z = mx.random.normal((2, 1, hc.fn.shape[1])).astype(mx.float32)
    got, ref = hc._mix(z), z @ hc.fn.T
    mx.eval(got, ref)
    np.testing.assert_array_equal(np.array(got), np.array(ref))

    def loss(params):
        out = params @ hc.fn.T
        return mx.sum(out.square())

    value, grad = mx.value_and_grad(loss)(z)
    mx.eval(value, grad)
    assert np.isfinite(grad).all()
