"""Verification of the TensorFlow toolbox (functional) API (float64): agreement with the (independently verified)
PyTorch functional API, learning, gradients under XLA, input validation. PyTorch is used only for reference encodes
(no torch optimiser runs in this process).
"""
import numpy as np
import pytest
import tensorflow as tf
import keras
import torch

from deepconvlearn import tensorflow as dtf
from deepconvlearn import torch as dtorch

torch.set_default_dtype(torch.float64)
keras.config.set_floatx("float64")
SHAPES = {1: (11,), 2: (7, 6), 3: (5, 4, 5)}
KS = {1: 4, 2: (3, 2), 3: (3, 2, 2)}
DKS = {1: [3, 2], 2: [(3, 2), (2, 3)], 3: [(3, 2, 3), (2, 3, 3)]}


def dctl_pair(dim, **kw):
    torch.manual_seed(0)
    m = dtorch.DCTL(2, KS[dim], n_layers=3, dim=dim, lam=1e-2, mu=1e-3, beta=2e-2, **kw)
    x = torch.rand(3, 2, *SHAPES[dim])
    return m, x, [t.detach().clone() for t in m.T]


def dcdl_pair(dim, **kw):
    torch.manual_seed(0)
    m = dtorch.DCDL([2, 3, 4], DKS[dim], dim=dim, beta=2e-2, eps=1e-3, **kw)
    x = torch.rand(3, 2, *SHAPES[dim])
    return m, x, [v.detach().clone() for v in m.V]                # unnormalised V; functional normalises


def cl(a):
    return np.moveaxis(a.detach().cpu().numpy() if torch.is_tensor(a) else a, 1, -1)


def test_learn_tf():
    rng = np.random.default_rng(0)
    X = rng.random((64, 8, 8, 1))
    T, h = dtf.dctl_learn(X, 3, n_layers=2, epochs=4, batch_size=16, n_iter=50, seed=1)
    T2, h2 = dtf.dctl_learn(X, 3, n_layers=2, epochs=4, batch_size=16, n_iter=50, seed=1)
    assert len(T) == 2 and all(tuple(t.shape) == (9, 9) for t in T)
    assert h[-1] < h[0] and np.allclose(h, h2, rtol=1e-6) and all(np.allclose(a.numpy(), b.numpy()) for a, b in zip(T, T2))
    D, h = dtf.dcdl_learn(X, [1, 4, 8], 3, epochs=4, batch_size=16, n_iter=50, seed=1)
    assert [tuple(d.shape) for d in D] == [(1, 4, 3, 3), (4, 8, 3, 3)] and h[-1] < h[0]
    for d in D:
        np.testing.assert_allclose(np.sum(d.numpy() ** 2, axis=(0, 2, 3)), 1.0, rtol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cross_framework_functional(dim):
    _, x, T = dctl_pair(dim)
    xf = tf.constant(cl(x))
    Zt = dtorch.dctl_encode(x, T, KS[dim], beta=2e-2, n_iter=3000, return_all=True)
    Zf = dtf.dctl_encode(xf, [t.numpy() for t in T], KS[dim], beta=2e-2, n_iter=3000, return_all=True)
    for a, b in zip(Zt, Zf):
        np.testing.assert_allclose(cl(a), b.numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(cl(dtorch.dctl_analyze(x, T[0], KS[dim])),
                               dtf.dctl_analyze(xf, T[0].numpy(), KS[dim]).numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(dtorch.dctl_step_bound(T)), float(dtf.dctl_step_bound([t.numpy() for t in T])),
                               rtol=1e-10)
    np.testing.assert_allclose(
        dtorch.dctl_objective(x, Zt, T, KS[dim], beta=2e-2).item(),
        float(dtf.dctl_objective(xf, Zf, [t.numpy() for t in T], KS[dim], beta=2e-2)), rtol=1e-10)
    _, x, V = dcdl_pair(dim)
    xf = tf.constant(cl(x))
    Vn = [v.numpy() for v in V]
    Gt = dtorch.dcdl_encode(x, V, beta=2e-2, n_iter=3000, return_all=True)
    Gf = dtf.dcdl_encode(xf, Vn, beta=2e-2, n_iter=3000, return_all=True)
    for a, b in zip(Gt, Gf):
        np.testing.assert_allclose(cl(a), b.numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(cl(dtorch.dcdl_synthesize(Gt[-1], V)), dtf.dcdl_synthesize(Gf[-1], Vn).numpy(),
                               rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(float(dtorch.dcdl_step_bound(V, SHAPES[dim])),
                               float(dtf.dcdl_step_bound(Vn, SHAPES[dim])), rtol=1e-10)


def test_tf_encode_gradient_and_xla():
    _, x, V = dcdl_pair(2)
    xf = tf.constant(cl(x))
    Dv = [tf.Variable(v.numpy()) for v in V]

    def run(x):
        with tf.GradientTape() as tape:
            tape.watch(x)
            z = dtf.dcdl_encode(x, Dv, beta=2e-2, n_iter=2000, cg_iter=1000, cg_tol=None)
            l = tf.reduce_sum(z ** 2)
        return z, tape.gradient(l, Dv + [x])

    ze, ge = run(xf)
    zx, gx = tf.function(run, jit_compile=True)(xf)
    np.testing.assert_allclose(ze.numpy(), zx.numpy(), rtol=1e-9, atol=1e-11)
    for a, b in zip(ge, gx):
        assert np.all(np.isfinite(a.numpy())) and np.abs(a.numpy()).max() > 0
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-8, atol=1e-10)



def test_invalid_shapes_tf():
    _, x, T = dctl_pair(2)
    with pytest.raises(ValueError):
        dtf.dctl_encode(tf.constant(cl(x)), [t.numpy() for t in T], 5)
    _, x, V = dcdl_pair(2)
    with pytest.raises(ValueError):
        dtf.dcdl_encode(tf.constant(cl(x)), [V[1].numpy(), V[0].numpy()])
    with pytest.raises(ValueError):
        dtf.dcdl_learn(np.zeros((4, 8, 8, 1)), [3, 4], 3, epochs=1)
