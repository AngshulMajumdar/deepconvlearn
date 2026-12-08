"""TensorFlow core: operators, coding solver (FISTA in tf.while_loop), implicit-differentiation custom gradient.

Same mathematics as the PyTorch backend (see README). Tensors are channels-last: (B, *spatial, C).
Weights are stored in the canonical layouts shared with the PyTorch backend:
    DCTL  T_l: (K, K);   DCDL  D_l: (C_{l-1}, C_l, *k_l).
"""
import tensorflow as tf

from .._common import prod, same_pads


# ----------------------------------------------------------------------------------------------- primitives
def _tf_filter(W):
    """Canonical (C_out, C_in, *k) -> TF filter (*k, C_in, C_out)."""
    d = len(W.shape) - 2
    return tf.transpose(W, list(range(2, 2 + d)) + [1, 0])


def corr(u, W, pads):
    """Pad each spatial dim by (lo, hi) and apply a VALID stride-1 correlation. W canonical (C_out, C_in, *k)."""
    up = tf.pad(u, [[0, 0]] + [list(p) for p in pads] + [[0, 0]])
    d = len(W.shape) - 2
    f = _tf_filter(W)
    if d == 1:
        return tf.nn.conv1d(up, f, stride=1, padding="VALID", data_format="NWC")
    if d == 2:
        return tf.nn.conv2d(up, f, strides=1, padding="VALID", data_format="NHWC")
    return tf.nn.conv3d(up, f, strides=[1, 1, 1, 1, 1], padding="VALID", data_format="NDHWC")


def corr_adjoint(R, W, pads):
    """Exact adjoint of corr(., W, pads)."""
    d = len(W.shape) - 2
    Wt = tf.transpose(tf.reverse(W, axis=list(range(2, 2 + d))), [1, 0] + list(range(2, 2 + d)))
    return corr(R, Wt, tuple((hi, lo) for lo, hi in pads))


def mix(Z, T):
    """Channel mixing Z T: (B, *sp, K) x (K, K') -> (B, *sp, K')."""
    return tf.tensordot(Z, T, axes=1)


def bdot(a, b):
    """Per-sample inner product of two lists of (B, ...) tensors -> (B,)."""
    out = None
    for x, y in zip(a, b):
        s = tf.reduce_sum(tf.reshape(x * y, [tf.shape(x)[0], -1]), axis=1)
        out = s if out is None else out + s
    return out


def bview(s, ref):
    return tf.reshape(s, [-1] + [1] * (len(ref.shape) - 1))


def prox(v, thr, nonneg):
    if nonneg:
        return tf.nn.relu(v - thr)
    return tf.sign(v) * tf.nn.relu(tf.abs(v) - thr)


_RFFT = {1: tf.signal.rfft, 2: tf.signal.rfft2d, 3: tf.signal.rfft3d}


def _spectral_norm_sq(M):
    """Largest squared singular value of a batch of real matrices (..., m, n) via eigvalsh of the smaller Gram
    matrix (XLA-compatible on CPU and GPU, unlike complex SVD)."""
    m, n = M.shape[-2], M.shape[-1]
    G = tf.linalg.matmul(M, M, transpose_a=True) if n <= m else tf.linalg.matmul(M, M, transpose_b=True)
    return tf.reduce_max(tf.linalg.eigvalsh(G))


def static_spatial(x):
    """Spatial shape as python ints when statically known (XLA needs constant FFT lengths), else a tensor."""
    sp = x.shape[1:-1]
    return tuple(int(v) for v in sp) if sp.is_fully_defined() else tf.shape(x)[1:-1]


def spectral_bound(W, spatial):
    """Exact norm of the circulant embedding (grid n_i + k_i - 1) of corr(., W): upper bound on ||corr(., W)||.
    Per DFT frequency the complex C_out x C_in matrix A = B + iC is replaced by its real embedding
    [[B, -C], [C, B]], which has the same singular values."""
    d = len(W.shape) - 2
    k = [int(v) for v in W.shape[2:]]
    if isinstance(spatial, tuple):
        grid = [n + kk - 1 for n, kk in zip(spatial, k)]
    else:
        grid = tf.cast(spatial, tf.int32) + tf.constant(k, tf.int32) - 1
    What = _RFFT[d](W, fft_length=grid)                                  # (Co, Ci, *freq) complex
    What = tf.transpose(What, list(range(2, 2 + d)) + [0, 1])
    What = tf.reshape(What, [-1, W.shape[0], W.shape[1]])
    re, im = tf.math.real(What), tf.math.imag(What)
    R = tf.concat([tf.concat([re, -im], axis=-1), tf.concat([im, re], axis=-1)], axis=-2)
    return tf.sqrt(tf.maximum(_spectral_norm_sq(tf.cast(R, W.dtype)), 0.0))


@tf.custom_gradient
def logabsdet(T):
    """log|det T| = sum_i log|R_ii| (T = QR), with the exact gradient T^{-T}.
    Avoids tf.linalg.slogdet: XLA has no kernel for it in TF <= 2.21, and its gradient is ~1e-7 inaccurate under XLA
    in later versions. QR and inv are supported and accurate (~1e-15) under XLA."""
    def grad(up):
        return up * tf.transpose(tf.linalg.inv(T))
    R = tf.linalg.qr(T)[1]
    return tf.reduce_sum(tf.math.log(tf.abs(tf.linalg.diag_part(R)))), grad


# ----------------------------------------------------------------------------------------------- problems
class DCTLOps:
    """DCTL with channel mixing at layers >= 2 (paper eq. 11). See the PyTorch backend for the derivation."""

    def __init__(self, in_channels, kernel_size, n_layers, beta, eps, nonneg, lam, mu):
        self.C, self.k, self.L = in_channels, tuple(kernel_size), n_layers
        self.K = in_channels * prod(self.k)
        self.pads = same_pads(self.k)
        self.beta, self.eps, self.nonneg, self.lam, self.mu = beta, eps, nonneg, lam, mu

    def kernel(self, T1):
        return tf.reshape(tf.transpose(T1), [self.K, self.C, *self.k])

    def const(self, x, P):
        return [-corr(x, self.kernel(P[0]), self.pads)] + [None] * (self.L - 1)

    def J(self, Z, P):
        return [Z[0]] + [Z[l] - mix(Z[l - 1], P[l]) for l in range(1, self.L)]

    def JT(self, R, P):
        return [R[l] - mix(R[l + 1], tf.transpose(P[l + 1])) for l in range(self.L - 1)] + [R[-1]]

    def lipschitz(self, P, spatial):
        s = tf.zeros((), P[0].dtype)
        for l in range(1, self.L):
            s = tf.maximum(s, tf.sqrt(tf.maximum(_spectral_norm_sq(P[l]), 0.0)))
        return (1.0 + s) ** 2 + self.eps

    def init(self, x, P):
        Z, prev = [], x
        for l in range(self.L):
            a = corr(prev, self.kernel(P[0]), self.pads) if l == 0 else mix(prev, P[l])
            prev = prox(a, self.beta[l], self.nonneg)
            Z.append(prev)
        return Z

    def regulariser(self, P):
        return tf.add_n([self.mu * tf.reduce_sum(T ** 2) - self.lam * logabsdet(T) for T in P])


class DCDLOps:
    """DCDL (multi-layer convolutional sparse coding). See the PyTorch backend for the derivation."""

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
        s = tf.zeros((), P[0].dtype)
        for W in P:
            s = tf.maximum(s, spectral_bound(W, spatial))
        return (1.0 + s) ** 2 + self.eps

    def init(self, x, P):
        G, prev = [], x
        for l in range(self.L):
            prev = prox(corr_adjoint(prev, P[l], self.pads[l]), self.beta[l], self.nonneg)
            G.append(prev)
        return G

    def regulariser(self, P):
        return tf.zeros((), P[0].dtype)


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
    c = ops.const(x, P)
    r = residual(ops, Z, P, c)
    f = 0.5 * bdot(r, r)
    if ops.eps:
        f = f + 0.5 * ops.eps * bdot(Z, Z)
    for b, z in zip(ops.beta, Z):
        f = f + b * tf.reduce_sum(tf.reshape(tf.abs(z), [tf.shape(z)[0], -1]), axis=1)
    return f


def objective(ops, x, Z, P):
    return tf.reduce_mean(per_sample_objective(ops, x, Z, P)) + ops.regulariser(P)


# ----------------------------------------------------------------------------------------------- solver
def fista(ops, x, P, n_iter, tol=None, check_every=20, init=None):
    """Accelerated proximal gradient with per-sample adaptive restart, inside tf.while_loop. Returns code list."""
    x = tf.stop_gradient(x)
    P = [tf.stop_gradient(p) for p in P]
    c = ops.const(x, P)
    Lc = ops.lipschitz(P, static_spatial(x))
    Z0 = [tf.stop_gradient(z) for z in (init if init is not None else ops.init(x, P))]
    t0 = tf.ones(tf.shape(x)[:1], x.dtype)
    tiny = tf.constant(1e-30, x.dtype)
    tol_t = tf.constant(-1.0 if tol is None else float(tol), x.dtype)

    def cond(it, Z, Y, t, done):
        return tf.logical_and(it < n_iter, tf.logical_not(done))

    def body(it, Z, Y, t, done):
        g = smooth_grad(ops, Y, P, c)
        Zn = [prox(y - gi / Lc, b / Lc, ops.nonneg) for y, gi, b in zip(Y, g, ops.beta)]
        restart = bdot([y - zn for y, zn in zip(Y, Zn)], [zn - z for zn, z in zip(Zn, Z)]) > 0
        tn = 0.5 * (1.0 + tf.sqrt(1.0 + 4.0 * t * t))
        mom = tf.where(restart, tf.zeros_like(t), (t - 1.0) / tn)
        tn = tf.where(restart, tf.ones_like(t), tn)
        Yn = [zn + bview(mom, zn) * (zn - z) for zn, z in zip(Zn, Z)]
        if tol is not None:
            dz = [zn - z for zn, z in zip(Zn, Z)]
            rel = tf.reduce_max(tf.sqrt(bdot(dz, dz) / tf.maximum(bdot(Zn, Zn), tiny)))
            done = tf.logical_and(tf.equal((it + 1) % check_every, 0), rel < tol_t)
        return it + 1, Zn, Yn, tn, done

    _, Z, _, _, _ = tf.while_loop(cond, body, [tf.constant(0), Z0, list(Z0), t0, tf.constant(False)])
    return [tf.stop_gradient(z) for z in Z]


def masked_cg(ops, P, B, masks, n_iter, tol):
    """Solve (M H M) w = M b per sample by conjugate gradients, H = J^T J + eps I."""
    b = [bi * m for bi, m in zip(B, masks)]
    w0 = [tf.zeros_like(bi) for bi in b]
    rs0 = bdot(b, b)
    tiny = tf.constant(1e-30, rs0.dtype)
    tol_t = tf.constant(-1.0 if tol is None else float(tol), rs0.dtype)

    def cond(it, w, r, p, rs, done):
        return tf.logical_and(it < n_iter, tf.logical_not(done))

    def body(it, w, r, p, rs, done):
        Ap = [h * m for h, m in zip(hessian_vec(ops, p, P), masks)]
        den = bdot(p, Ap)
        alpha = tf.where(den > tiny, rs / tf.maximum(den, tiny), tf.zeros_like(rs))
        w = [wi + bview(alpha, wi) * pi for wi, pi in zip(w, p)]
        r = [ri - bview(alpha, ri) * api for ri, api in zip(r, Ap)]
        rs_new = bdot(r, r)
        if tol is not None:
            done = tf.logical_and(tf.equal((it + 1) % 10, 0),
                                  tf.reduce_max(tf.sqrt(rs_new / tf.maximum(rs0, tiny))) < tol_t)
        beta = tf.where(rs > tiny, rs_new / tf.maximum(rs, tiny), tf.zeros_like(rs))
        p = [ri + bview(beta, ri) * pi for ri, pi in zip(r, p)]
        return it + 1, w, r, p, rs_new, done

    _, w, _, _, _, _ = tf.while_loop(cond, body, [tf.constant(0), w0, list(b), list(b), rs0, tf.constant(False)])
    return w


# Compiled versions (graph-mode loops, also when called eagerly). Python arguments (ops, n_iter, tol, ...) are part
# of the trace key; tensors of new shapes retrace once.
fista_compiled = tf.function(fista, reduce_retracing=True)
masked_cg_compiled = tf.function(masked_cg, reduce_retracing=True)


def sparse_code(ops, cfg, x, P):
    """Z*(x, P) with implicit-differentiation gradients (see the PyTorch SparseCode docstring)."""

    @tf.custom_gradient
    def _code(x, *P):
        Z = fista_compiled(ops, x, list(P), cfg["n_iter"], cfg["tol"], cfg["check_every"])

        def grad(*U):
            U = [tf.zeros_like(z) if u is None else u for u, z in zip(U, Z)]
            masks = [tf.cast(tf.not_equal(z, 0), z.dtype) for z in Z]
            Ps = [tf.stop_gradient(p) for p in P]
            w = [tf.stop_gradient(wi) for wi in masked_cg_compiled(ops, Ps, U, masks, cfg["cg_iter"], cfg["cg_tol"])]
            with tf.GradientTape() as tape:
                tape.watch([x] + list(P))
                g = smooth_grad(ops, Z, list(P), ops.const(x, list(P)))
                q = tf.reduce_sum(bdot(g, w))
            grads = tape.gradient(q, [x] + list(P))
            return [tf.zeros_like(v) if gr is None else -gr for gr, v in zip(grads, [x] + list(P))]

        return tuple(Z), grad

    return list(_code(x, *P))
