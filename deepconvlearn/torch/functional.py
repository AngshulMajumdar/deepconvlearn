"""Functional (toolbox) API, PyTorch backend. Tensors are channels-first: (B, C, *spatial), 1, 2 or 3 spatial dims.

Every function works on plain tensors and weight lists; no layer object is needed. The functions share the solver
and gradients of the layers (deepconvlearn.torch.DCTL / DCDL), so results are identical.

Weights (canonical layouts, shared with the TensorFlow backend):
    DCTL  T = [T_1, ..., T_L],  each (K, K),  K = C * prod(kernel_size)
    DCDL  D = [D_1, ..., D_L],  D_l: (C_{l-1}, C_l, *k_l),  atoms D_l[:, m] (unit norm; normalised if normalize=True)

Codes returned by the encoders are differentiable w.r.t. the input and the weights (implicit differentiation).
"""
import torch

from .._common import as_tuple, per_layer, prod
from . import _core
from .layers import DCDL, DCTL
from .train import fit_unsupervised

__all__ = ["dctl_encode", "dctl_objective", "dctl_analyze", "dctl_step_bound", "dctl_learn",
           "dcdl_encode", "dcdl_objective", "dcdl_synthesize", "dcdl_step_bound", "dcdl_learn"]


# --------------------------------------------------------------------------------------------------- helpers
def _cfg(n_iter, tol, check_every, cg_iter, cg_tol):
    return dict(n_iter=int(n_iter), tol=tol, check_every=int(check_every), cg_iter=int(cg_iter), cg_tol=cg_tol)


def _spatial_dim(x):
    d = x.dim() - 2
    if d not in (1, 2, 3):
        raise ValueError(f"x must be (B, C, *spatial) with 1, 2 or 3 spatial dims, got shape {tuple(x.shape)}")
    return d


def _dctl_ops(x, T, kernel_size, beta, eps, nonneg, lam=0.0, mu=0.0):
    d = _spatial_dim(x)
    C, k = x.shape[1], as_tuple(kernel_size, d)
    K = C * prod(k)
    T = list(T)
    if len(T) < 1:
        raise ValueError("T must be a non-empty list of (K, K) matrices")
    for l, t in enumerate(T):
        if tuple(t.shape) != (K, K):
            raise ValueError(f"T[{l}] must be ({K}, {K}) for in_channels={C}, kernel_size={k}; got {tuple(t.shape)}")
    return _core.DCTLOps(C, k, len(T), per_layer(beta, len(T), "beta"), float(eps), bool(nonneg), float(lam),
                         float(mu)), T


def _normalise(D):
    return [d / d.pow(2).sum(dim=(0,) + tuple(range(2, d.dim())), keepdim=True).sqrt() for d in D]


def _dcdl_ops(x_channels, d, D, beta, eps, nonneg, normalize):
    D = list(D)
    if len(D) < 1:
        raise ValueError("D must be a non-empty list of (C_{l-1}, C_l, *k_l) dictionaries")
    channels = [x_channels]
    for l, w in enumerate(D):
        if w.dim() != d + 2:
            raise ValueError(f"D[{l}] must have {d + 2} dims (C_prev, C_next, *k); got shape {tuple(w.shape)}")
        if w.shape[0] != channels[-1]:
            raise ValueError(f"D[{l}].shape[0] = {w.shape[0]} must equal the channels of the previous layer "
                             f"({channels[-1]})")
        channels.append(w.shape[1])
    ks = [tuple(int(v) for v in w.shape[2:]) for w in D]
    if normalize:
        D = _normalise(D)
    return _core.DCDLOps(channels, ks, per_layer(beta, len(D), "beta"), float(eps), bool(nonneg)), D


# --------------------------------------------------------------------------------------------------- DCTL
def dctl_encode(x, T, kernel_size, beta=1e-3, eps=0.0, nonneg=True, n_iter=200, tol=None, check_every=20,
                cg_iter=100, cg_tol=1e-6, return_all=False):
    """Sparse codes of a deep convolutional transform (DCTL, channel mixing at layers >= 2).

    Solves  min_Z  sum_l 1/2||A_l(Z_{l-1}) - Z_l||^2 + beta_l||Z_l||_1 + eps/2||Z_l||^2  (Z >= 0 if nonneg),
    Z_0 = x, A_1(x) = X T_1 (patch matrix of x times T_1), A_l(Z) = Z T_l.

    Parameters
    ----------
    x : tensor (B, C, *spatial)
    T : list of L tensors (K, K), K = C * prod(kernel_size)
    kernel_size : int or tuple of length dim
    beta : float or list of L floats.   eps : float.   nonneg : bool
    n_iter, tol, check_every : FISTA iterations / optional relative-change tolerance / how often it is checked
    cg_iter, cg_tol : conjugate-gradient settings of the implicit backward pass
    return_all : return the codes of every layer (list) instead of the last layer only

    Returns
    -------
    tensor (B, K, *spatial), or a list of L such tensors. Differentiable w.r.t. x and T.
    """
    ops, T = _dctl_ops(x, T, kernel_size, beta, eps, nonneg)
    Z = _core.SparseCode.apply(ops, _cfg(n_iter, tol, check_every, cg_iter, cg_tol), x, *T)
    return list(Z) if return_all else Z[-1]


def dctl_objective(x, codes, T, kernel_size, lam=1e-2, mu=1e-3, beta=1e-3, eps=0.0):
    """DCTL objective  mean_b[coding objective] + sum_l (mu||T_l||_F^2 - lam log|det T_l|).

    codes : list of L code tensors (all layers). With codes detached, the gradient w.r.t. T is the Danskin gradient
    of min_Z F (the quantity minimised by dctl_learn).
    """
    ops, T = _dctl_ops(x, T, kernel_size, beta, eps, True, lam, mu)
    return _core.objective(ops, x, list(codes), T)


def dctl_analyze(x, T1, kernel_size):
    """First-layer transform A_1(x) = X T_1 (correlation of x with the K filters in T_1), before thresholding.

    x : (B, C, *spatial);  T1 : (K, K).  Returns (B, K, *spatial).
    """
    ops, T = _dctl_ops(x, [T1], kernel_size, 0.0, 0.0, True)
    return _core.corr(x, ops.kernel(T[0]), ops.pads)


def dctl_step_bound(T, eps=0.0):
    """Lipschitz bound L = (1 + max_{l>=2} ||T_l||_2)^2 + eps used as the inverse FISTA step (a scalar tensor)."""
    T = list(T)
    s = torch.zeros((), dtype=T[0].dtype, device=T[0].device)
    for t in T[1:]:
        s = torch.maximum(s, torch.linalg.matrix_norm(t, ord=2))
    return (1.0 + s) ** 2 + eps


def dctl_learn(X, kernel_size, n_layers=1, lam=1e-2, mu=1e-3, beta=1e-3, eps=0.0, nonneg=True, n_iter=100,
               epochs=30, batch_size=128, lr=1e-2, init=None, device=None, seed=None, verbose=False):
    """Learn DCTL transforms from data (unsupervised): minimise mean_batches min_Z F(T, Z) with Adam.

    X : tensor or array (N, C, *spatial).  init : optional list of L initial (K, K) matrices.
    Returns (T, history): T is a list of L tensors (K, K) on X's device (or `device`); history holds the mean
    objective per epoch.
    """
    X = X if torch.is_tensor(X) else torch.as_tensor(X, dtype=torch.get_default_dtype())
    d = _spatial_dim(X)
    if seed is not None:
        torch.manual_seed(seed)
    layer = DCTL(X.shape[1], kernel_size, n_layers=n_layers, dim=d, lam=lam, mu=mu, beta=beta, eps=eps,
                 nonneg=nonneg, n_iter=n_iter).to(device or X.device, X.dtype)
    if init is not None:
        layer.set_canonical_weights([torch.as_tensor(t).detach().cpu() for t in init])
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    loader = torch.utils.data.DataLoader(X, batch_size=batch_size, shuffle=True, generator=g)
    hist = fit_unsupervised(layer, loader, epochs=epochs, lr=lr, verbose=verbose)
    return [t.detach() for t in layer.T], hist


# --------------------------------------------------------------------------------------------------- DCDL
def dcdl_encode(x, D, beta=1e-2, eps=1e-3, nonneg=True, normalize=True, n_iter=200, tol=None, check_every=20,
                cg_iter=100, cg_tol=1e-6, return_all=False):
    """Sparse codes of a deep convolutional dictionary (multi-layer convolutional sparse coding, solved jointly).

    Solves  min_G  sum_l 1/2||G_{l-1} - D_l * G_l||^2 + beta_l||G_l||_1 + eps/2||G_l||^2  (G >= 0 if nonneg), G_0 = x.

    Parameters
    ----------
    x : tensor (B, C_0, *spatial)
    D : list of L tensors (C_{l-1}, C_l, *k_l)
    normalize : scale every atom D_l[:, m] to unit norm first (as the DCDL model assumes)
    other parameters : as in dctl_encode

    Returns
    -------
    tensor (B, C_L, *spatial), or a list of L tensors (B, C_l, *spatial). Differentiable w.r.t. x and D.
    """
    ops, D = _dcdl_ops(x.shape[1], _spatial_dim(x), D, beta, eps, nonneg, normalize)
    Z = _core.SparseCode.apply(ops, _cfg(n_iter, tol, check_every, cg_iter, cg_tol), x, *D)
    return list(Z) if return_all else Z[-1]


def dcdl_objective(x, codes, D, beta=1e-2, eps=1e-3, normalize=True):
    """DCDL objective  mean_b sum_l [1/2||G_{l-1} - D_l * G_l||^2 + beta_l||G_l||_1 + eps/2||G_l||^2]  (codes: all layers)."""
    ops, D = _dcdl_ops(x.shape[1], _spatial_dim(x), D, beta, eps, True, normalize)
    return _core.objective(ops, x, list(codes), D)


def dcdl_synthesize(G, D, normalize=True):
    """Synthesis D_1 * (D_2 * ( ... D_L * G)): maps codes G of layer L (B, C_L, *spatial) back to the input space
    (B, C_0, *spatial). Pass D[:l] with the codes of layer l to synthesise from an intermediate layer."""
    D = list(D)
    if normalize:
        D = _normalise(D)
    if G.shape[1] != D[-1].shape[1]:
        raise ValueError(f"G has {G.shape[1]} channels but D[-1] expects {D[-1].shape[1]}")
    out = G
    for w in reversed(D):
        out = _core.corr(out, w, _core.same_pads(tuple(w.shape[2:])))
    return out


def dcdl_step_bound(D, spatial_shape, eps=1e-3, normalize=True):
    """Lipschitz bound L = (1 + max_l ||D_l *||)^2 + eps for inputs of the given spatial shape (a scalar tensor).
    ||D_l *|| is bounded by the exact norm of its circulant embedding on the grid n_i + k_i - 1."""
    D = list(D)
    if normalize:
        D = _normalise(D)
    s = torch.zeros((), dtype=D[0].dtype, device=D[0].device)
    for w in D:
        s = torch.maximum(s, _core.spectral_bound(w, tuple(spatial_shape)))
    return (1.0 + s) ** 2 + eps


def dcdl_learn(X, channels, kernel_size, beta=1e-2, eps=1e-3, nonneg=True, n_iter=100, epochs=30, batch_size=128,
               lr=1e-2, init=None, device=None, seed=None, verbose=False):
    """Learn DCDL dictionaries from data (unsupervised): minimise mean_batches min_G F(D, G) with Adam, atoms kept
    at unit norm.

    X : tensor or array (N, C_0, *spatial).  channels : [C_0, C_1, ..., C_L] (C_0 must equal X's channels).
    kernel_size : int or tuple (all layers), or a list with one entry per layer.
    Returns (D, history): D is a list of L unit-norm dictionaries (C_{l-1}, C_l, *k_l).
    """
    X = X if torch.is_tensor(X) else torch.as_tensor(X, dtype=torch.get_default_dtype())
    d = _spatial_dim(X)
    if channels[0] != X.shape[1]:
        raise ValueError(f"channels[0] = {channels[0]} must equal the channels of X ({X.shape[1]})")
    if seed is not None:
        torch.manual_seed(seed)
    layer = DCDL(channels, kernel_size, dim=d, beta=beta, eps=eps, nonneg=nonneg, n_iter=n_iter) \
        .to(device or X.device, X.dtype)
    if init is not None:
        layer.set_canonical_weights([torch.as_tensor(w).detach().cpu() for w in init])
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    loader = torch.utils.data.DataLoader(X, batch_size=batch_size, shuffle=True, generator=g)
    hist = fit_unsupervised(layer, loader, epochs=epochs, lr=lr, verbose=verbose)
    return layer.dictionaries(), hist
