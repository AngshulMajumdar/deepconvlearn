"""PyTorch core: operators, coding solver (FISTA), implicit-differentiation autograd Function.

Notation (see README): codes Z = (Z_1, ..., Z_L); the coding problem for fixed parameters is
    min_Z  g(Z) + sum_l beta_l ||Z_l||_1 (+ indicator Z >= 0),   g(Z) = 1/2 ||J(Z) + c||^2 + eps/2 ||Z||^2
with J linear (depends on the parameters) and c constant (depends on the input x and the parameters).
All tensors are channels-first: (B, C, *spatial).  Everything stays on the input's device; the solver
performs no host synchronisation unless a tolerance is requested.
"""
import torch
import torch.nn.functional as F

from .._common import prod, same_pads

_CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}


# ----------------------------------------------------------------------------------------------- primitives
def corr(u, W, pads):
    """Pad each spatial dim by (lo, hi) and apply a VALID stride-1 correlation. W: (C_out, C_in, *k)."""
    flat = []
    for lo, hi in reversed(pads):
        flat += [lo, hi]
    return _CONV[W.dim() - 2](F.pad(u, flat), W)


def corr_adjoint(R, W, pads):
    """Exact adjoint of corr(., W, pads): correlation with the spatially flipped, channel-swapped kernel."""
    d = W.dim() - 2
    Wt = W.flip(dims=tuple(range(2, 2 + d))).transpose(0, 1)
    return corr(R, Wt, tuple((hi, lo) for lo, hi in pads))


def mix(Z, T):
    """Channel mixing Z T: (B, K, *sp) x (K, K') -> (B, K', *sp)."""
    return torch.movedim(torch.movedim(Z, 1, -1) @ T, -1, 1)


def bdot(a, b):
    """Per-sample inner product of two lists of (B, ...) tensors -> (B,)."""
    return sum((x * y).flatten(1).sum(1) for x, y in zip(a, b))


def bview(s, ref):
    """Reshape a (B,) tensor to broadcast against ref (B, ...)."""
    return s.view(-1, *([1] * (ref.dim() - 1)))


def prox(v, thr, nonneg):
    if nonneg:
        return torch.relu(v - thr)
    return torch.sign(v) * torch.relu(v.abs() - thr)


def spectral_bound(W, spatial):
    """Upper bound on the operator norm of corr(., W, same pads) for inputs of spatial size `spatial`:
    exact norm of its circulant embedding on the grid n_i + k_i - 1 (max over DFT frequencies of ||W_hat||_2)."""
    d = W.dim() - 2
    k = W.shape[2:]
    grid = [n + kk - 1 for n, kk in zip(spatial, k)]
    What = torch.fft.rfftn(W, s=grid, dim=tuple(range(2, 2 + d)))           # (Co, Ci, *freq)
    What = torch.movedim(torch.movedim(What, 0, -1), 0, -1)                # (*freq, Co, Ci)
    What = What.reshape(-1, W.shape[0], W.shape[1])
    return torch.linalg.matrix_norm(What, ord=2).max()


# ----------------------------------------------------------------------------------------------- problems
class DCTLOps:
    """Deep convolutional transform learning, channel mixing at layers >= 2 (paper eq. 11).

    A_1(x) = corr(x, W(T_1)),  W(T_1)[j, c, kappa] = T_1[(c, kappa), j]   (T_1: P x K, P = K = C prod(k))
    A_l(Z) = Z T_l  (l >= 2, T_l: K x K)
    residuals r_1 = Z_1 - A_1(x),  r_l = Z_l - A_l(Z_{l-1})  ->  J(Z)_1 = Z_1, J(Z)_l = Z_l - Z_{l-1} T_l,
    c = (-A_1(x), 0, ..., 0).  J is unit lower block-triangular, hence invertible: strongly convex codes.
    """

    def __init__(self, in_channels, kernel_size, n_layers, beta, eps, nonneg, lam, mu):
        self.C, self.k, self.L = in_channels, tuple(kernel_size), n_layers
        self.K = in_channels * prod(self.k)
        self.pads = same_pads(self.k)
        self.beta, self.eps, self.nonneg, self.lam, self.mu = beta, eps, nonneg, lam, mu

    def kernel(self, T1):
        return T1.t().reshape(self.K, self.C, *self.k)

    def const(self, x, P):
        return [-corr(x, self.kernel(P[0]), self.pads)] + [None] * (self.L - 1)

    def J(self, Z, P):
        return [Z[0]] + [Z[l] - mix(Z[l - 1], P[l]) for l in range(1, self.L)]

    def JT(self, R, P):
        return [R[l] - mix(R[l + 1], P[l + 1].t()) for l in range(self.L - 1)] + [R[-1]]

    def lipschitz(self, P, spatial):
        s = torch.zeros((), dtype=P[0].dtype, device=P[0].device)
        for l in range(1, self.L):
            s = torch.maximum(s, torch.linalg.matrix_norm(P[l], ord=2))
        return (1.0 + s) ** 2 + self.eps

    def init(self, x, P):
        Z, prev = [], x
        for l in range(self.L):
            a = corr(prev, self.kernel(P[0]), self.pads) if l == 0 else mix(prev, P[l])
            prev = prox(a, self.beta[l], self.nonneg)
            Z.append(prev)
        return Z

    def regulariser(self, P):
        return sum(self.mu * (T ** 2).sum() - self.lam * torch.linalg.slogdet(T)[1] for T in P)


class DCDLOps:
    """Deep convolutional dictionary learning (multi-layer convolutional sparse coding).

    S_l(G) = corr(G, D_l): C_l -> C_{l-1} channels, D_l: (C_{l-1}, C_l, *k_l) with unit-norm atoms D_l[:, m].
    residuals r_l = G_{l-1} - S_l(G_l), G_0 = x  ->  J(G)_l = [l>=2] G_{l-1} - S_l(G_l),  c = (x, 0, ..., 0).
    """

    def __init__(self, channels, kernel_sizes, beta, eps, nonneg):
        self.channels, self.ks = list(channels), [tuple(k) for k in kernel_sizes]
        self.L = len(self.channels) - 1
        self.pads = [same_pads(k) for k in self.ks]
        self.beta, self.eps, self.nonneg = beta, eps, nonneg

    def const(self, x, P):
        return [x] + [None] * (self.L - 1)

    def J(self, G, P):
        out = []
        for l in range(self.L):
            s = corr(G[l], P[l], self.pads[l])
            out.append(-s if l == 0 else G[l - 1] - s)
        return out

    def JT(self, R, P):
        out = []
        for l in range(self.L):
            a = -corr_adjoint(R[l], P[l], self.pads[l])
            out.append(a + R[l + 1] if l < self.L - 1 else a)
        return out

    def lipschitz(self, P, spatial):
        s = torch.zeros((), dtype=P[0].dtype, device=P[0].device)
        for W in P:
            s = torch.maximum(s, spectral_bound(W, spatial))
        return (1.0 + s) ** 2 + self.eps

    def init(self, x, P):
        G, prev = [], x
        for l in range(self.L):
            prev = prox(corr_adjoint(prev, P[l], self.pads[l]), self.beta[l], self.nonneg)
            G.append(prev)
        return G

    def regulariser(self, P):
        return torch.zeros((), dtype=P[0].dtype, device=P[0].device)


# ----------------------------------------------------------------------------------------------- shared maths
def residual(ops, Z, P, c):
    r = ops.J(Z, P)
    return [ri if ci is None else ri + ci for ri, ci in zip(r, c)]


def smooth_grad(ops, Z, P, c):
    g = ops.JT(residual(ops, Z, P, c), P)
    if ops.eps:
        g = [gi + ops.eps * zi for gi, zi in zip(g, Z)]
    return g


def hessian_vec(ops, V, P):
    h = ops.JT(ops.J(V, P), P)
    if ops.eps:
        h = [hi + ops.eps * vi for hi, vi in zip(h, V)]
    return h


def per_sample_objective(ops, x, Z, P):
    """(B,) vector: 1/2||J Z + c||^2 + eps/2||Z||^2 + sum_l beta_l ||Z_l||_1."""
    c = ops.const(x, P)
    r = residual(ops, Z, P, c)
    f = 0.5 * bdot(r, r)
    if ops.eps:
        f = f + 0.5 * ops.eps * bdot(Z, Z)
    for b, z in zip(ops.beta, Z):
        f = f + b * z.abs().flatten(1).sum(1)
    return f


def objective(ops, x, Z, P):
    """Batch objective: mean over samples of the coding objective plus the parameter regulariser."""
    return per_sample_objective(ops, x, Z, P).mean() + ops.regulariser(P)


# ----------------------------------------------------------------------------------------------- solver
@torch.no_grad()
def fista(ops, x, P, n_iter, tol=None, check_every=20, init=None):
    """Accelerated proximal gradient with per-sample adaptive (gradient) restart. Returns the code list."""
    c = ops.const(x, P)
    Lc = ops.lipschitz(P, tuple(x.shape[2:]))
    Z = [z.clone() for z in (init if init is not None else ops.init(x, P))]
    Y = [z.clone() for z in Z]
    t = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
    for it in range(n_iter):
        g = smooth_grad(ops, Y, P, c)
        Zn = [prox(y - gi / Lc, b / Lc, ops.nonneg) for y, gi, b in zip(Y, g, ops.beta)]
        restart = bdot([y - zn for y, zn in zip(Y, Zn)], [zn - z for zn, z in zip(Zn, Z)]) > 0
        tn = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
        mom = torch.where(restart, torch.zeros_like(t), (t - 1.0) / tn)
        tn = torch.where(restart, torch.ones_like(t), tn)
        Y = [zn + bview(mom, zn) * (zn - z) for zn, z in zip(Zn, Z)]
        if tol is not None and (it + 1) % check_every == 0:
            num = bdot([zn - z for zn, z in zip(Zn, Z)], [zn - z for zn, z in zip(Zn, Z)])
            den = bdot(Zn, Zn).clamp_min(torch.finfo(x.dtype).tiny)
            if bool((num / den).sqrt().max() < tol):
                Z = Zn
                break
        Z, t = Zn, tn
    return Z


@torch.no_grad()
def masked_cg(ops, P, B, masks, n_iter, tol):
    """Solve (M H M) w = M b per sample by conjugate gradients, M = support mask, H = J^T J + eps I."""
    b = [bi * m for bi, m in zip(B, masks)]
    w = [torch.zeros_like(bi) for bi in b]
    r = [bi.clone() for bi in b]
    p = [ri.clone() for ri in r]
    rs = bdot(r, r)
    rs0 = rs.clone()
    tiny = torch.finfo(rs.dtype).tiny
    for it in range(n_iter):
        Ap = [h * m for h, m in zip(hessian_vec(ops, p, P), masks)]
        den = bdot(p, Ap)
        alpha = torch.where(den > tiny, rs / den.clamp_min(tiny), torch.zeros_like(rs))
        w = [wi + bview(alpha, wi) * pi for wi, pi in zip(w, p)]
        r = [ri - bview(alpha, ri) * api for ri, api in zip(r, Ap)]
        rs_new = bdot(r, r)
        if tol is not None and (it + 1) % 10 == 0:
            if bool(((rs_new / rs0.clamp_min(tiny)).sqrt()).max() < tol):
                break
        beta = torch.where(rs > tiny, rs_new / rs.clamp_min(tiny), torch.zeros_like(rs))
        p = [ri + bview(beta, ri) * pi for ri, pi in zip(r, p)]
        rs = rs_new
    return w


class SparseCode(torch.autograd.Function):
    """Z*(x, params) = argmin_Z coding objective. Backward: implicit differentiation on the support of Z*.

    KKT on the support S:  grad_Z g(Z*; x, P)_S + beta sign(Z*)_S = 0, Z*_{S^c} = 0 (locally constant).
    For an upstream gradient U:  w = H_SS^{-1} U_S (w = 0 off S),
        dloss/d(x, P) = - d/d(x, P) < grad_Z g(Z*; x, P), w >      (Z*, w held fixed).
    """

    @staticmethod
    def forward(ctx, ops, cfg, x, *P):
        Z = fista(ops, x, P, cfg["n_iter"], cfg["tol"], cfg["check_every"])
        ctx.ops, ctx.cfg, ctx.nP = ops, cfg, len(P)
        ctx.save_for_backward(x, *P, *Z)
        return tuple(Z)

    @staticmethod
    def backward(ctx, *U):
        ops, cfg = ctx.ops, ctx.cfg
        saved = ctx.saved_tensors
        x, P, Z = saved[0], saved[1:1 + ctx.nP], saved[1 + ctx.nP:]
        U = [torch.zeros_like(z) if u is None else u for u, z in zip(U, Z)]
        masks = [(z != 0).to(z.dtype) for z in Z]
        w = masked_cg(ops, P, U, masks, cfg["cg_iter"], cfg["cg_tol"])
        need = ctx.needs_input_grad[2:]
        with torch.enable_grad():
            xg = x.detach().requires_grad_(need[0])
            Pg = [p.detach().requires_grad_(n) for p, n in zip(P, need[1:])]
            g = smooth_grad(ops, [z.detach() for z in Z], Pg, ops.const(xg, Pg))
            q = bdot(g, w).sum()
            targets = [t for t, n in zip([xg] + Pg, need) if n]
            grads = iter(torch.autograd.grad(q, targets, allow_unused=True)) if targets else iter(())
        out = []
        for t, n in zip([xg] + Pg, need):
            if n:
                gr = next(grads)
                out.append(None if gr is None else -gr)
            else:
                out.append(None)
        return (None, None, *out)
