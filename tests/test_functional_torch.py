"""Verification of the PyTorch toolbox (functional) API (float64). PyTorch only: no TensorFlow import (TensorFlow
<= 2.21 and PyTorch's Triton both bundle LLVM; loading both in one process aborts when a torch optimiser steps).

1. encoders / objectives give exactly the layers' results (same solver), for 1D/2D/3D
2. gradients through the encoders equal the layers' implicit gradients
3. dctl_analyze and dcdl_synthesize equal operators written from scratch with explicit patch matrices
4. step bounds equal the solver's bound and upper-bound the true Lipschitz constant (power iteration)
5. dctl_learn / dcdl_learn decrease the objective, are reproducible with a seed, and return valid weights
6. invalid shapes raise ValueError
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_torch import _patches                                   # noqa: E402  (explicit patch extraction)

from deepconvlearn import torch as dtorch                         # noqa: E402
from deepconvlearn.torch import _core as tcore                    # noqa: E402

torch.set_default_dtype(torch.float64)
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


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_encode_and_objective_equal_layers(dim):
    m, x, T = dctl_pair(dim, n_iter=300)
    Zl = m.encode(x, return_all=True)
    Zf = dtorch.dctl_encode(x, T, KS[dim], beta=2e-2, n_iter=300, return_all=True)
    for a, b in zip(Zl, Zf):
        assert torch.equal(a, b)
    assert torch.equal(m.objective(x, Zl), dtorch.dctl_objective(x, Zf, T, KS[dim], lam=1e-2, mu=1e-3, beta=2e-2))
    m, x, V = dcdl_pair(dim, n_iter=300)
    Gl = m.encode(x, return_all=True)
    Gf = dtorch.dcdl_encode(x, V, beta=2e-2, eps=1e-3, n_iter=300, return_all=True)
    for a, b in zip(Gl, Gf):
        assert torch.allclose(a, b, rtol=0, atol=1e-13)
    assert torch.allclose(m.objective(x, Gl), dtorch.dcdl_objective(x, Gf, V, beta=2e-2, eps=1e-3), rtol=1e-13)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
def test_encode_gradients_equal_layers(model):
    dim = 2
    m, x, W = (dctl_pair if model == "dctl" else dcdl_pair)(dim, n_iter=2000, cg_iter=1000, cg_tol=1e-14)
    torch.manual_seed(3)
    U = [torch.randn_like(z) for z in m.encode(x, n_iter=1, return_all=True)]
    xg = x.clone().requires_grad_(True)
    m.zero_grad()
    sum((u * z).sum() for u, z in zip(U, m(xg, return_all=True))).backward()
    gl = [p.grad.clone() for p in m.parameters()] + [xg.grad.clone()]
    Wg = [w.clone().requires_grad_(True) for w in W]
    xf = x.clone().requires_grad_(True)
    if model == "dctl":
        Z = dtorch.dctl_encode(xf, Wg, KS[dim], beta=2e-2, n_iter=2000, cg_iter=1000, cg_tol=1e-14, return_all=True)
    else:
        Z = dtorch.dcdl_encode(xf, Wg, beta=2e-2, eps=1e-3, n_iter=2000, cg_iter=1000, cg_tol=1e-14, return_all=True)
    sum((u * z).sum() for u, z in zip(U, Z)).backward()
    for a, b in zip(gl, [w.grad for w in Wg] + [xf.grad]):
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_analyze_and_synthesize_explicit(dim):
    _, x, T = dctl_pair(dim)
    k = (KS[dim],) * dim if isinstance(KS[dim], int) else KS[dim]
    Xm = _patches(x, k).reshape(x.shape[0], *x.shape[2:], -1)
    ref = torch.movedim(Xm @ T[0], -1, 1)                                         # X^(m) T_1
    assert torch.allclose(dtorch.dctl_analyze(x, T[0], KS[dim]), ref, rtol=1e-12, atol=1e-12)
    _, x, V = dcdl_pair(dim)
    D = [v / v.pow(2).sum(dim=(0,) + tuple(range(2, v.dim())), keepdim=True).sqrt() for v in V]
    torch.manual_seed(4)
    G = torch.randn(3, 4, *SHAPES[dim])
    ref = G
    for l in (1, 0):                                                              # D_1 * (D_2 * G), explicit patches
        P = _patches(ref, tuple(D[l].shape[2:])).reshape(ref.shape[0], *ref.shape[2:], -1)
        ref = torch.movedim(P @ D[l].reshape(D[l].shape[0], -1).t(), -1, 1)
    assert torch.allclose(dtorch.dcdl_synthesize(G, V), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_step_bounds(model, dim):
    if model == "dctl":
        m, x, W = dctl_pair(dim)
        Lf = dtorch.dctl_step_bound(W)
    else:
        m, x, W = dcdl_pair(dim)
        Lf = dtorch.dcdl_step_bound(W, SHAPES[dim], eps=1e-3)
    P = m.params()
    assert torch.allclose(Lf, m.ops.lipschitz(P, SHAPES[dim]), rtol=1e-14)
    v = [torch.randn_like(z) for z in m.encode(x, n_iter=1, return_all=True)]
    for _ in range(300):
        h = tcore.hessian_vec(m.ops, v, P)
        n = tcore.bdot(h, h).sum().sqrt()
        v = [hi / n for hi in h]
    est = tcore.bdot(v, tcore.hessian_vec(m.ops, v, P)).sum()
    assert est <= Lf * (1 + 1e-9)


_LEARN_SCRIPT = r"""
import numpy as np, torch
from deepconvlearn import torch as dtorch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(64, 1, 8, 8)
T, h = dtorch.dctl_learn(X, 3, n_layers=2, epochs=4, batch_size=16, n_iter=50, seed=1)
T2, h2 = dtorch.dctl_learn(X, 3, n_layers=2, epochs=4, batch_size=16, n_iter=50, seed=1)
assert len(T) == 2 and all(t.shape == (9, 9) for t in T)
assert h[-1] < h[0], h
assert np.allclose(h, h2) and all(torch.equal(a, b) for a, b in zip(T, T2))
D, h = dtorch.dcdl_learn(X, [1, 4, 8], 3, epochs=4, batch_size=16, n_iter=50, seed=1)
assert [tuple(d.shape) for d in D] == [(1, 4, 3, 3), (4, 8, 3, 3)] and h[-1] < h[0], h
for d in D:
    assert torch.allclose(d.pow(2).sum(dim=(0, 2, 3)), torch.ones(d.shape[1]), rtol=1e-12)
print("LEARN OK")
"""


def test_learn_torch():
    """dctl_learn / dcdl_learn: objective decreases, seeded runs are identical, dictionaries have unit-norm atoms.
    Runs in a fresh process: a torch optimiser step loads Triton, whose LLVM clashes with TensorFlow <= 2.21's if
    TensorFlow is already loaded in this pytest process (e.g. `pytest tests/`)."""
    import subprocess
    p = subprocess.run([sys.executable, "-c", _LEARN_SCRIPT], capture_output=True, text=True)
    assert p.returncode == 0 and "LEARN OK" in p.stdout, p.stdout[-2000:] + p.stderr[-4000:]


def test_invalid_shapes():
    _, x, T = dctl_pair(2)
    with pytest.raises(ValueError):
        dtorch.dctl_encode(x, T, 5)                                   # K mismatch
    with pytest.raises(ValueError):
        dtorch.dctl_encode(x[0], T, KS[2])                            # missing batch dim
    _, x, V = dcdl_pair(2)
    with pytest.raises(ValueError):
        dtorch.dcdl_encode(x, [V[1], V[0]])                           # channel chain broken
    with pytest.raises(ValueError):
        dtorch.dcdl_learn(x, [3, 4], 3, epochs=1)                     # channels[0] != C
