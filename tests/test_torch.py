"""Verification of the PyTorch backend (float64).

1. adjoints   <J z, r> = <z, J^T r>, and corr / corr_adjoint, for 1D/2D/3D, odd and even kernels
2. Lipschitz  power-iteration estimate of ||J^T J + eps I|| <= the bound used by the solver
3. objective  library objective == objective written directly from the model definitions (explicit patches)
4. codes      KKT certificate of global optimality of the FISTA codes, gradients from the reference objective
5. Danskin    grad of unsupervised_loss == finite differences of Phi(params) = min_Z F(params, Z)
6. implicit   grad through forward() (w.r.t. input and parameters) == finite differences of loss(Z*(x, params))
"""
import os

import numpy as np
import pytest
import torch

from deepconvlearn.torch import DCDL, DCTL
from deepconvlearn.torch import _core

torch.set_default_dtype(torch.float64)
DEVICE = os.environ.get("DCL_TEST_DEVICE", "cpu")      # e.g. DCL_TEST_DEVICE=cuda pytest tests/test_torch.py
torch.set_default_device(DEVICE)

SHAPES = {1: (11,), 2: (7, 6), 3: (5, 4, 5)}


def make(model, dim, seed=0, nonneg=True, **kw):
    torch.manual_seed(seed)
    if model == "dctl":
        m = DCTL(2, (3, 2, 2)[:dim] if dim > 1 else 4, n_layers=3, dim=dim, nonneg=nonneg,
                 lam=1e-2, mu=1e-3, beta=2e-2, **kw)
    else:
        m = DCDL([2, 3, 4], [(3, 2, 3)[:dim], (2, 3, 3)[:dim]], dim=dim, nonneg=nonneg, beta=2e-2, eps=1e-3, **kw)
    x = torch.rand(3, 2, *SHAPES[dim])
    return m, x


def rand_like_codes(m, x):
    return [torch.randn_like(z) for z in m.encode(x, n_iter=1, return_all=True)]


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("k", [3, 4])
def test_corr_adjoint(dim, k):
    torch.manual_seed(1)
    W = torch.randn(3, 2, *(k,) * dim)
    pads = _core.same_pads((k,) * dim)
    u = torch.randn(2, 2, *SHAPES[dim])
    r = torch.randn(2, 3, *SHAPES[dim])
    lhs = (_core.corr(u, W, pads) * r).sum()
    rhs = (u * _core.corr_adjoint(r, W, pads)).sum()
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_J_adjoint(model, dim):
    m, x = make(model, dim)
    P = m.params()
    z = rand_like_codes(m, x)
    r = [torch.randn_like(t) for t in m.ops.J(z, P)]          # residual space
    lhs = _core.bdot(m.ops.J(z, P), r).sum()
    rhs = _core.bdot(z, m.ops.JT(r, P)).sum()
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_lipschitz_bound(model, dim):
    m, x = make(model, dim)
    P = m.params()
    v = rand_like_codes(m, x)
    for _ in range(300):
        h = _core.hessian_vec(m.ops, v, P)
        nrm = _core.bdot(h, h).sum().sqrt()
        v = [hi / nrm for hi in h]
    est = _core.bdot(v, _core.hessian_vec(m.ops, v, P)).sum()
    Lc = m.ops.lipschitz(P, SHAPES[dim])
    assert est <= Lc * (1 + 1e-9), (float(est), float(Lc))


def _patches(u, k):
    """Explicit 'same'-padded patch tensor: (B, C, *sp) -> (B, *sp, C, *k) (row-major (c, kappa) order)."""
    import itertools
    d = len(k)
    pads = _core.same_pads(k)
    flat = []
    for lo, hi in reversed(pads):
        flat += [lo, hi]
    up = torch.nn.functional.pad(u, flat)
    sp = u.shape[2:]
    out = torch.zeros(u.shape[0], *sp, u.shape[1], *k, dtype=u.dtype)
    for off in itertools.product(*[range(v) for v in k]):
        sl = tuple(slice(o, o + n) for o, n in zip(off, sp))
        out[(slice(None),) * (1 + d) + (slice(None),) + off] = torch.movedim(up[(slice(None), slice(None)) + sl], 1, -1)
    return out


def ref_objective(m, x, Z):
    """Per-sample objective written directly from the model definitions (independent of _core operators)."""
    B, d = x.shape[0], x.dim() - 2
    if isinstance(m, DCTL):
        T = list(m.T)
        Xm = _patches(x, m.kernel_size).reshape(B, *x.shape[2:], -1)              # X^(m): rows = patches
        prev_pred = torch.movedim(Xm @ T[0], -1, 1)                               # X^(m) T_1
        f = torch.zeros(B)
        for l in range(m.n_layers):
            if l > 0:
                prev_pred = torch.einsum("bi...,ij->bj...", Z[l - 1], T[l])
            f = f + 0.5 * ((prev_pred - Z[l]) ** 2).flatten(1).sum(1)
    else:
        D = [v / v.pow(2).sum(dim=(0,) + tuple(range(2, v.dim())), keepdim=True).sqrt() for v in m.V]
        f = torch.zeros(B)
        prev = x
        for l in range(m.n_layers):
            Pt = _patches(Z[l], m.kernel_sizes[l])                                 # (B, *sp, C_l, *k)
            Pf = Pt.reshape(B, *x.shape[2:], -1)                                   # (B, *sp, C_l prod k)
            S = torch.movedim(Pf @ D[l].reshape(D[l].shape[0], -1).t(), -1, 1)     # (B, C_{l-1}, *sp)
            f = f + 0.5 * ((prev - S) ** 2).flatten(1).sum(1)
            prev = Z[l]
    for b, z in zip(m.ops.beta, Z):
        f = f + b * z.abs().flatten(1).sum(1)
    if m.ops.eps:
        f = f + 0.5 * m.ops.eps * sum((z ** 2).flatten(1).sum(1) for z in Z)
    return f


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_objective_definition(model, dim):
    m, x = make(model, dim)
    Z = [z.abs() for z in rand_like_codes(m, x)]
    a = _core.per_sample_objective(m.ops, x, Z, m.params())
    b = ref_objective(m, x, Z)
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-12), (a, b)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("nonneg", [True, False])
def test_codes_kkt_certificate(model, dim, nonneg):
    """Global optimality certificate for the convex coding problem, gradients from the reference objective."""
    m, x = make(model, dim, nonneg=nonneg)
    Z = [z.detach().requires_grad_(True) for z in m.encode(x, n_iter=5000, return_all=True)]
    smooth = ref_objective(m, x, Z).sum() - sum(b * z.abs().sum() for b, z in zip(m.ops.beta, Z))
    G = torch.autograd.grad(smooth, Z)
    worst, scale = 0.0, 1.0 + max(float(g.abs().max()) for g in G)
    for z, g, b in zip(Z, G, m.ops.beta):
        z = z.detach()
        on = z != 0
        if nonneg:
            v_on = (g + b)[on].abs()                     # stationarity on the support
            v_off = torch.relu(-(g + b)[~on])            # g + beta >= 0 off the support
        else:
            v_on = (g + b * torch.sign(z))[on].abs()
            v_off = torch.relu(g[~on].abs() - b)         # |g| <= beta off the support
        worst = max(worst, float(v_on.max()) if v_on.numel() else 0.0, float(v_off.max()) if v_off.numel() else 0.0)
    assert worst < 1e-10 * scale, worst
    nnz = sum(int((z != 0).sum()) for z in Z)
    assert 0 < nnz < sum(z.numel() for z in Z)            # non-trivial support


def phi(m, x):
    with torch.no_grad():
        return m.objective(x, m.encode(x, n_iter=6000, return_all=True)).item()


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2])
def test_danskin_gradient(model, dim):
    m, x = make(model, dim, n_iter=6000)
    m.zero_grad()
    m.unsupervised_loss(x).backward()
    params = list(m.parameters())
    torch.manual_seed(5)
    dirs = [torch.randn_like(p) for p in params]
    analytic = sum((p.grad * d).sum() for p, d in zip(params, dirs)).item()
    h = 1e-5
    with torch.no_grad():
        for p, d in zip(params, dirs): p.add_(h * d)
        fp = phi(m, x)
        for p, d in zip(params, dirs): p.add_(-2 * h * d)
        fm = phi(m, x)
        for p, d in zip(params, dirs): p.add_(h * d)
    fd = (fp - fm) / (2 * h)
    assert abs(analytic - fd) < 1e-5 * max(1.0, abs(fd)), (analytic, fd)


def cpu_randn_like(t, g):
    """Random data drawn on CPU (device-independent instances), moved to t's device."""
    return torch.randn(t.shape, generator=g, device="cpu", dtype=t.dtype).to(t.device)


@pytest.mark.parametrize("model", ["dctl", "dcdl"])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("nonneg", [True, False])
def test_implicit_gradient(model, dim, nonneg):
    """Implicit gradient vs central finite differences. Z*(x, params) is piecewise smooth: the FD step is chosen so
    that it stays inside the region where the support of Z* is constant (10% of the distance to the nearest kink,
    estimated from a probe step), otherwise FD differentiates across a kink and the comparison is meaningless."""
    m, x = make(model, dim, nonneg=nonneg, n_iter=6000, cg_iter=2000, cg_tol=1e-14)
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.rand(x.shape, generator=g, device="cpu", dtype=x.dtype).to(x.device)
    Wts = [cpu_randn_like(z, g) for z in m.encode(x, n_iter=1, return_all=True)]
    params = list(m.parameters())
    dx = cpu_randn_like(x, g)
    dps = [cpu_randn_like(p, g) for p in params]

    def loss_of(xx):
        Z = m(xx, return_all=True)
        return sum((w * z).sum() + 0.5 * (z ** 2).sum() for w, z in zip(Wts, Z))

    def shifted(t, fn):
        with torch.no_grad():
            for p, d in zip(params, dps): p.add_(t * d)
            out = fn(x + t * dx)
            for p, d in zip(params, dps): p.add_(-t * d)
        return out

    def codes_and_slack(xx):
        Z = m.encode(xx, return_all=True)
        P = m.params()
        G = _core.smooth_grad(m.ops, Z, P, m.ops.const(xx, P))
        return Z, [b - gr.abs() for gr, b in zip(G, m.ops.beta)] if not nonneg else [gr + b for gr, b in zip(G, m.ops.beta)]

    # largest step that keeps the support of Z* fixed
    Z0, S0 = shifted(0.0, codes_and_slack)
    h0 = 1e-8
    Z1, S1 = shifted(h0, codes_and_slack)
    limits = []
    for z0, z1, s0, s1 in zip(Z0, Z1, S0, S1):
        on = z0 != 0
        rate_z = (z1 - z0).abs() / h0
        rate_s = (s1 - s0).abs() / h0
        if on.any():
            limits.append((z0[on].abs() / rate_z[on].clamp_min(1e-300)).min())
        if (~on).any():
            limits.append((s0[~on] / rate_s[~on].clamp_min(1e-300)).min())
    h = min(1e-6, 0.1 * float(min(limits)))

    xg = x.clone().requires_grad_(True)
    m.zero_grad()
    loss_of(xg).backward()
    analytic = (xg.grad * dx).sum().item() + sum((p.grad * d).sum() for p, d in zip(params, dps)).item()
    fp = shifted(h, lambda xx: loss_of(xx).item())
    fm = shifted(-h, lambda xx: loss_of(xx).item())
    fd = (fp - fm) / (2 * h)
    assert abs(analytic - fd) < 1e-5 * max(1.0, abs(fd)), (analytic, fd, h)
