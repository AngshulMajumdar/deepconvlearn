"""Functional (toolbox) API, TensorFlow backend. Tensors are channels-last: (B, *spatial, C), 1, 2 or 3 spatial dims.

Same functions, arguments and canonical weight layouts as deepconvlearn.torch.functional:
    DCTL  T = [T_1, ..., T_L],  each (K, K),  K = C * prod(kernel_size)
    DCDL  D = [D_1, ..., D_L],  D_l: (C_{l-1}, C_l, *k_l)
Codes returned by the encoders are differentiable w.r.t. the input and the weights (implicit differentiation, via
tf.GradientTape). All functions work eagerly, inside tf.function and under XLA.
"""
import numpy as np
import tensorflow as tf

from .._common import as_tuple, per_layer, prod
from . import _core
from .layers import DCDL, DCTL
from .train import fit_unsupervised

__all__ = ["dctl_encode", "dctl_objective", "dctl_analyze", "dctl_step_bound", "dctl_learn",
           "dcdl_encode", "dcdl_objective", "dcdl_synthesize", "dcdl_step_bound", "dcdl_learn"]


# --------------------------------------------------------------------------------------------------- helpers
def _cfg(n_iter, tol, check_every, cg_iter, cg_tol):
    return dict(n_iter=int(n_iter), tol=tol, check_every=int(check_every), cg_iter=int(cg_iter), cg_tol=cg_tol)


def _as_input(x):
    x = tf.convert_to_tensor(x)
    if not x.dtype.is_floating:
        x = tf.cast(x, tf.float32)
    d = len(x.shape) - 2
    if d not in (1, 2, 3):
        raise ValueError(f"x must be (B, *spatial, C) with 1, 2 or 3 spatial dims, got shape {tuple(x.shape)}")
    return x, d


def _as_weights(W, dtype):
    return [tf.cast(tf.convert_to_tensor(w), dtype) for w in W]


def _dctl_ops(x, d, T, kernel_size, beta, eps, nonneg, lam=0.0, mu=0.0):
    C, k = int(x.shape[-1]), as_tuple(kernel_size, d)
    K = C * prod(k)
    T = _as_weights(list(T), x.dtype)
    if len(T) < 1:
        raise ValueError("T must be a non-empty list of (K, K) matrices")
    for l, t in enumerate(T):
        if tuple(t.shape) != (K, K):
            raise ValueError(f"T[{l}] must be ({K}, {K}) for in_channels={C}, kernel_size={k}; got {tuple(t.shape)}")
    return _core.DCTLOps(C, k, len(T), per_layer(beta, len(T), "beta"), float(eps), bool(nonneg), float(lam),
                         float(mu)), T


def _normalise(D):
    out = []
    for w in D:
        axes = [0] + list(range(2, len(w.shape)))
        out.append(w / tf.sqrt(tf.reduce_sum(w ** 2, axis=axes, keepdims=True)))
    return out


def _dcdl_ops(x_channels, d, D, dtype, beta, eps, nonneg, normalize):
    D = _as_weights(list(D), dtype)
    if len(D) < 1:
        raise ValueError("D must be a non-empty list of (C_{l-1}, C_l, *k_l) dictionaries")
    channels = [int(x_channels)]
    for l, w in enumerate(D):
        if len(w.shape) != d + 2:
            raise ValueError(f"D[{l}] must have {d + 2} dims (C_prev, C_next, *k); got shape {tuple(w.shape)}")
        if int(w.shape[0]) != channels[-1]:
            raise ValueError(f"D[{l}].shape[0] = {int(w.shape[0])} must equal the channels of the previous layer "
                             f"({channels[-1]})")
        channels.append(int(w.shape[1]))
    ks = [tuple(int(v) for v in w.shape[2:]) for w in D]
    if normalize:
        D = _normalise(D)
    return _core.DCDLOps(channels, ks, per_layer(beta, len(D), "beta"), float(eps), bool(nonneg)), D


def _dataset(X, batch_size, seed):
    n = int(X.shape[0])
    return tf.data.Dataset.from_tensor_slices(X).shuffle(n, seed=seed, reshuffle_each_iteration=True).batch(batch_size)


# --------------------------------------------------------------------------------------------------- DCTL
def dctl_encode(x, T, kernel_size, beta=1e-3, eps=0.0, nonneg=True, n_iter=200, tol=None, check_every=20,
                cg_iter=100, cg_tol=1e-6, return_all=False):
    """Sparse codes of a deep convolutional transform (DCTL, channel mixing at layers >= 2).

    Solves  min_Z  sum_l 1/2||A_l(Z_{l-1}) - Z_l||^2 + beta_l||Z_l||_1 + eps/2||Z_l||^2  (Z >= 0 if nonneg),
    Z_0 = x, A_1(x) = X T_1 (patch matrix of x times T_1), A_l(Z) = Z T_l.

    Parameters
    ----------
    x : tensor (B, *spatial, C)
    T : list of L tensors (K, K), K = C * prod(kernel_size)
    kernel_size : int or tuple of length dim
    beta : float or list of L floats.   eps : float.   nonneg : bool
    n_iter, tol, check_every : FISTA iterations / optional relative-change tolerance / how often it is checked
    cg_iter, cg_tol : conjugate-gradient settings of the implicit backward pass
    return_all : return the codes of every layer (list) instead of the last layer only

    Returns
    -------
    tensor (B, *spatial, K), or a list of L such tensors. Differentiable w.r.t. x and T.
    """
    x, d = _as_input(x)
    ops, T = _dctl_ops(x, d, T, kernel_size, beta, eps, nonneg)
    Z = _core.sparse_code(ops, _cfg(n_iter, tol, check_every, cg_iter, cg_tol), x, T)
    return Z if return_all else Z[-1]


def dctl_objective(x, codes, T, kernel_size, lam=1e-2, mu=1e-3, beta=1e-3, eps=0.0):
    """DCTL objective  mean_b[coding objective] + sum_l (mu||T_l||_F^2 - lam log|det T_l|).

    codes : list of L code tensors (all layers). With codes held constant, the gradient w.r.t. T is the Danskin
    gradient of min_Z F (the quantity minimised by dctl_learn).
    """
    x, d = _as_input(x)
    ops, T = _dctl_ops(x, d, T, kernel_size, beta, eps, True, lam, mu)
    return _core.objective(ops, x, list(codes), T)


def dctl_analyze(x, T1, kernel_size):
    """First-layer transform A_1(x) = X T_1 (correlation of x with the K filters in T_1), before thresholding.

    x : (B, *spatial, C);  T1 : (K, K).  Returns (B, *spatial, K).
    """
    x, d = _as_input(x)
    ops, T = _dctl_ops(x, d, [T1], kernel_size, 0.0, 0.0, True)
    return _core.corr(x, ops.kernel(T[0]), ops.pads)


def dctl_step_bound(T, eps=0.0):
    """Lipschitz bound L = (1 + max_{l>=2} ||T_l||_2)^2 + eps used as the inverse FISTA step (a scalar tensor)."""
    T = [tf.convert_to_tensor(t) for t in T]
    s = tf.zeros((), T[0].dtype)
    for t in T[1:]:
        s = tf.maximum(s, tf.sqrt(tf.maximum(_core._spectral_norm_sq(t), 0.0)))
    return (1.0 + s) ** 2 + eps


def dctl_learn(X, kernel_size, n_layers=1, lam=1e-2, mu=1e-3, beta=1e-3, eps=0.0, nonneg=True, n_iter=100,
               epochs=30, batch_size=128, lr=1e-2, init=None, seed=None, verbose=False):
    """Learn DCTL transforms from data (unsupervised): minimise mean_batches min_Z F(T, Z) with Adam.

    X : tensor or array (N, *spatial, C).  init : optional list of L initial (K, K) matrices.
    Returns (T, history): T is a list of L tensors (K, K); history holds the mean objective per epoch.
    """
    X, d = _as_input(X)
    layer = DCTL(int(X.shape[-1]), kernel_size, n_layers=n_layers, dim=d, lam=lam, mu=mu, beta=beta, eps=eps,
                 nonneg=nonneg, n_iter=n_iter, seed=seed, dtype=X.dtype.name)
    if init is not None:
        layer.set_canonical_weights([np.asarray(t) for t in init])
    hist = fit_unsupervised(layer, _dataset(X, batch_size, seed), epochs=epochs, lr=lr, verbose=verbose)
    return [tf.identity(t) for t in layer.T], hist


# --------------------------------------------------------------------------------------------------- DCDL
def dcdl_encode(x, D, beta=1e-2, eps=1e-3, nonneg=True, normalize=True, n_iter=200, tol=None, check_every=20,
                cg_iter=100, cg_tol=1e-6, return_all=False):
    """Sparse codes of a deep convolutional dictionary (multi-layer convolutional sparse coding, solved jointly).

    Solves  min_G  sum_l 1/2||G_{l-1} - D_l * G_l||^2 + beta_l||G_l||_1 + eps/2||G_l||^2  (G >= 0 if nonneg), G_0 = x.

    Parameters
    ----------
    x : tensor (B, *spatial, C_0)
    D : list of L tensors (C_{l-1}, C_l, *k_l)  (canonical layout, as in the PyTorch backend)
    normalize : scale every atom D_l[:, m] to unit norm first (as the DCDL model assumes)
    other parameters : as in dctl_encode

    Returns
    -------
    tensor (B, *spatial, C_L), or a list of L tensors (B, *spatial, C_l). Differentiable w.r.t. x and D.
    """
    x, d = _as_input(x)
    ops, D = _dcdl_ops(x.shape[-1], d, D, x.dtype, beta, eps, nonneg, normalize)
    Z = _core.sparse_code(ops, _cfg(n_iter, tol, check_every, cg_iter, cg_tol), x, D)
    return Z if return_all else Z[-1]


def dcdl_objective(x, codes, D, beta=1e-2, eps=1e-3, normalize=True):
    """DCDL objective  mean_b sum_l [1/2||G_{l-1} - D_l * G_l||^2 + beta_l||G_l||_1 + eps/2||G_l||^2]  (codes: all layers)."""
    x, d = _as_input(x)
    ops, D = _dcdl_ops(x.shape[-1], d, D, x.dtype, beta, eps, True, normalize)
    return _core.objective(ops, x, list(codes), D)


def dcdl_synthesize(G, D, normalize=True):
    """Synthesis D_1 * (D_2 * ( ... D_L * G)): maps codes G of layer L (B, *spatial, C_L) back to the input space
    (B, *spatial, C_0). Pass D[:l] with the codes of layer l to synthesise from an intermediate layer."""
    G = tf.convert_to_tensor(G)
    D = _as_weights(list(D), G.dtype)
    if normalize:
        D = _normalise(D)
    if int(G.shape[-1]) != int(D[-1].shape[1]):
        raise ValueError(f"G has {int(G.shape[-1])} channels but D[-1] expects {int(D[-1].shape[1])}")
    out = G
    for w in reversed(D):
        out = _core.corr(out, w, _core.same_pads(tuple(int(v) for v in w.shape[2:])))
    return out


def dcdl_step_bound(D, spatial_shape, eps=1e-3, normalize=True):
    """Lipschitz bound L = (1 + max_l ||D_l *||)^2 + eps for inputs of the given spatial shape (a scalar tensor).
    ||D_l *|| is bounded by the exact norm of its circulant embedding on the grid n_i + k_i - 1."""
    D = [tf.convert_to_tensor(w) for w in D]
    if normalize:
        D = _normalise(D)
    s = tf.zeros((), D[0].dtype)
    for w in D:
        s = tf.maximum(s, _core.spectral_bound(w, tuple(int(v) for v in spatial_shape)))
    return (1.0 + s) ** 2 + eps


def dcdl_learn(X, channels, kernel_size, beta=1e-2, eps=1e-3, nonneg=True, n_iter=100, epochs=30, batch_size=128,
               lr=1e-2, init=None, seed=None, verbose=False):
    """Learn DCDL dictionaries from data (unsupervised): minimise mean_batches min_G F(D, G) with Adam, atoms kept
    at unit norm.

    X : tensor or array (N, *spatial, C_0).  channels : [C_0, C_1, ..., C_L] (C_0 must equal X's channels).
    kernel_size : int or tuple (all layers), or a list with one entry per layer.
    Returns (D, history): D is a list of L unit-norm dictionaries (C_{l-1}, C_l, *k_l).
    """
    X, d = _as_input(X)
    if channels[0] != int(X.shape[-1]):
        raise ValueError(f"channels[0] = {channels[0]} must equal the channels of X ({int(X.shape[-1])})")
    layer = DCDL(channels, kernel_size, dim=d, beta=beta, eps=eps, nonneg=nonneg, n_iter=n_iter, seed=seed,
                 dtype=X.dtype.name)
    if init is not None:
        layer.set_canonical_weights([np.asarray(w) for w in init])
    hist = fit_unsupervised(layer, _dataset(X, batch_size, seed), epochs=epochs, lr=lr, verbose=verbose)
    return layer.dictionaries(), hist
