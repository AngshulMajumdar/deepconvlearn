"""Verification of the TensorFlow backend (float64).

1. adjoints and Lipschitz bound (as for PyTorch)
2. cross-framework: identical canonical weights + input  ->  identical codes, objectives, implicit gradients and
   Danskin gradients as the (independently verified) PyTorch backend, for 1D/2D/3D, DCTL and DCDL
3. implicit gradient vs finite differences directly in TF
4. graph mode (tf.function) and XLA (jit_compile=True, what Keras uses on GPU) give the same codes and gradients
   as eager, for 1D/2D/3D
5. Keras integration: layer inside a keras.Model trains with model.fit, with and without XLA
"""
import numpy as np
import pytest
import tensorflow as tf
import keras
import torch

from deepconvlearn import tensorflow as dtf
from deepconvlearn import torch as dtorch
from deepconvlearn.tensorflow import _core as tcore

keras.config.set_floatx("float64")
torch.set_default_dtype(torch.float64)

SHAPES = {1: (11,), 2: (7, 6), 3: (5, 4, 5)}


def pair(model, dim, nonneg=True, **kw):
    """Matching (torch, tf) layers with identical canonical weights, and matching inputs."""
    torch.manual_seed(0)
    if model == "dctl":
        args = dict(in_channels=2, kernel_size=(3, 2, 2)[:dim] if dim > 1 else 4, n_layers=3, dim=dim,
                    nonneg=nonneg, lam=1e-2, mu=1e-3, beta=2e-2, **kw)
        mt, mf = dtorch.DCTL(**args), dtf.DCTL(**args)
    else:
        args = dict(channels=[2, 3, 4], kernel_size=[(3, 2, 3)[:dim], (2, 3, 3)[:dim]], dim=dim, nonneg=nonneg,
                    beta=2e-2, eps=1e-3, **kw)
        mt, mf = dtorch.DCDL(**args), dtf.DCDL(**args)
    mf.set_canonical_weights(mt.get_canonical_weights())
    if model == "dcdl":
        mt.set_canonical_weights(mt.get_canonical_weights())   # V := normalised D in both
    xt = torch.rand(3, 2, *SHAPES[dim])
    xf = tf.constant(np.moveaxis(xt.numpy(), 1, -1))
    return mt, mf, xt, xf


def to_tf(a):
    return np.moveaxis(a.detach().numpy(), 1, -1)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_adjoint_and_lipschitz(model, dim):
    _, mf, _, xf = pair(model, dim)
    P = mf.params()
    z = [tf.random.normal(t.shape, dtype=tf.float64) for t in mf.encode(xf, n_iter=1, return_all=True)]
    r = [tf.random.normal(t.shape, dtype=tf.float64) for t in mf.ops.J(z, P)]
    lhs = float(tf.reduce_sum(tcore.bdot(mf.ops.J(z, P), r)))
    rhs = float(tf.reduce_sum(tcore.bdot(z, mf.ops.JT(r, P))))
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)
    v = z
    for _ in range(300):
        h = tcore.hessian_vec(mf.ops, v, P)
        nrm = tf.sqrt(tf.reduce_sum(tcore.bdot(h, h)))
        v = [hi / nrm for hi in h]
    est = float(tf.reduce_sum(tcore.bdot(v, tcore.hessian_vec(mf.ops, v, P))))
    assert est <= float(mf.ops.lipschitz(P, tf.shape(xf)[1:-1])) * (1 + 1e-9)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("nonneg", [True, False])
def test_cross_framework(model, dim, nonneg):
    mt, mf, xt, xf = pair(model, dim, nonneg=nonneg, n_iter=4000, cg_iter=2000, cg_tol=1e-14)
    # codes
    Zt = mt.encode(xt, return_all=True)
    Zf = mf.encode(xf, return_all=True)
    for a, b in zip(Zt, Zf):
        np.testing.assert_allclose(to_tf(a), b.numpy(), rtol=1e-8, atol=1e-10)
    # objective
    np.testing.assert_allclose(mt.objective(xt, Zt).item(), float(mf.objective(xf, Zf)), rtol=1e-10)
    # implicit gradients (w.r.t. weights and input)
    torch.manual_seed(3)
    Wt = [torch.randn_like(z) for z in Zt]
    xg = xt.clone().requires_grad_(True)
    mt.zero_grad()
    sum((w * z).sum() + 0.5 * (z ** 2).sum() for w, z in zip(Wt, mt(xg, return_all=True))).backward()
    with tf.GradientTape() as tape:
        tape.watch(xf)
        Z = mf(xf, return_all=True)
        lf = tf.add_n([tf.reduce_sum(tf.constant(to_tf(w)) * z) + 0.5 * tf.reduce_sum(z ** 2) for w, z in zip(Wt, Z)])
    gf = tape.gradient(lf, mf.trainable_variables + [xf])
    for p, g in zip(mt.parameters(), gf[:-1]):
        np.testing.assert_allclose(p.grad.numpy(), g.numpy(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(to_tf(xg.grad), gf[-1].numpy(), rtol=1e-6, atol=1e-8)
    # Danskin gradients
    mt.zero_grad()
    mt.unsupervised_loss(xt).backward()
    with tf.GradientTape() as tape:
        lu = mf.unsupervised_loss(xf)
    gu = tape.gradient(lu, mf.trainable_variables)
    for p, g in zip(mt.parameters(), gu):
        np.testing.assert_allclose(p.grad.numpy(), g.numpy(), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
def test_implicit_fd_tf(model):
    _, mf, _, xf = pair(model, 2, n_iter=6000, cg_iter=2000, cg_tol=1e-14)
    rng = np.random.default_rng(1)
    Wts = [tf.constant(rng.standard_normal(z.shape)) for z in mf.encode(xf, n_iter=1, return_all=True)]

    def loss_of(x):
        return tf.add_n([tf.reduce_sum(w * z) + 0.5 * tf.reduce_sum(z ** 2) for w, z in zip(Wts, mf(x, return_all=True))])

    with tf.GradientTape() as tape:
        tape.watch(xf)
        l = loss_of(xf)
    g = tape.gradient(l, mf.trainable_variables + [xf])
    dirs = [rng.standard_normal(v.shape) for v in mf.trainable_variables] + [rng.standard_normal(xf.shape)]
    analytic = sum(float(tf.reduce_sum(gi * di)) for gi, di in zip(g, dirs))
    h = 1e-6
    base = [v.numpy().copy() for v in mf.trainable_variables]
    for v, b0, d in zip(mf.trainable_variables, base, dirs): v.assign(b0 + h * d)
    fp = float(loss_of(xf + h * dirs[-1]))
    for v, b0, d in zip(mf.trainable_variables, base, dirs): v.assign(b0 - h * d)
    fm = float(loss_of(xf - h * dirs[-1]))
    for v, b0 in zip(mf.trainable_variables, base): v.assign(b0)
    fd = (fp - fm) / (2 * h)
    assert abs(analytic - fd) < 1e-5 * max(1.0, abs(fd)), (analytic, fd)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
def test_graph_mode(model):
    _, mf, _, xf = pair(model, 2, n_iter=3000, tol=1e-13, cg_iter=2000, cg_tol=1e-14)

    def run(x):
        with tf.GradientTape() as tape:
            z = mf(x)
            l = tf.reduce_sum(z ** 2)
        return z, tape.gradient(l, mf.trainable_variables)

    ze, ge = run(xf)
    zg, gg = tf.function(run)(xf)
    np.testing.assert_allclose(ze.numpy(), zg.numpy(), rtol=1e-10, atol=1e-12)
    for a, b in zip(ge, gg):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_xla(model, dim):
    _, mf, _, xf = pair(model, dim, n_iter=4000, cg_iter=2000, cg_tol=None)

    def run(x):
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x)
            z = mf(x)
            l = tf.reduce_sum(z ** 2)
            u = mf.unsupervised_loss(x)
        return z, tape.gradient(l, mf.trainable_variables + [x]), tape.gradient(u, mf.trainable_variables)

    ze, ge, ue = run(xf)
    zx, gx, ux = tf.function(run, jit_compile=True)(xf)
    np.testing.assert_allclose(ze.numpy(), zx.numpy(), rtol=1e-9, atol=1e-11)
    for a, b in zip(ge + ue, gx + ux):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("jit", [False, True])
def test_keras_model_fit(jit):
    rng = np.random.default_rng(0)
    x = rng.random((32, 8, 8, 1))
    y = (x.mean(axis=(1, 2, 3)) > 0.5).astype("int64")
    inp = keras.Input((8, 8, 1))
    z = dtf.DCDL([1, 4], 3, dim=2, n_iter=50, seed=0)(inp)
    out = keras.layers.Dense(2)(keras.layers.Flatten()(z))
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-2),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=jit)
    w0 = [v.numpy().copy() for v in model.layers[1].trainable_variables]
    hist = model.fit(x, y, epochs=3, batch_size=16, verbose=0)
    assert np.all(np.isfinite(hist.history["loss"]))
    assert any(not np.allclose(a, v.numpy()) for a, v in zip(w0, model.layers[1].trainable_variables))
