"""Keras layers (TensorFlow backend): DCTL and DCDL. Inputs/codes are channels-last (B, *spatial, C)."""
import numpy as np
import tensorflow as tf
import keras

from .._common import as_tuple, check_dim, per_layer, prod
from . import _core


class _CodingLayer(keras.layers.Layer):

    def _cfg(self):
        return dict(n_iter=self.n_iter, tol=self.tol, check_every=self.check_every,
                    cg_iter=self.cg_iter, cg_tol=self.cg_tol)

    def params(self):
        raise NotImplementedError

    def _check_input(self, x):
        if len(x.shape) != self.dim + 2 or x.shape[-1] != self.in_channels:
            raise ValueError(f"expected input (B, {'*, ' * self.dim}{self.in_channels}) with {self.dim} spatial dims, "
                             f"got {tuple(x.shape)}")

    def call(self, x, return_all=False):
        """Sparse codes Z*(x). Differentiable w.r.t. x and the weights by implicit differentiation."""
        x = tf.convert_to_tensor(x, dtype=self.compute_dtype)
        self._check_input(x)
        Z = _core.sparse_code(self.ops, self._cfg(), x, self.params())
        return Z if return_all else Z[-1]

    def encode(self, x, n_iter=None, tol=None, return_all=False, init=None):
        """Codes without gradients (feature extraction / inner step of unsupervised training)."""
        x = tf.convert_to_tensor(x, dtype=self.compute_dtype)
        self._check_input(x)
        if not self.built:
            self.build(x.shape)
        Z = _core.fista_compiled(self.ops, x, self.params(), n_iter or self.n_iter,
                        self.tol if tol is None else tol, self.check_every, init)
        return Z if return_all else Z[-1]

    def objective(self, x, codes):
        """Batch objective F(weights, codes) = mean_b[coding objective] + regulariser (codes: list, all layers)."""
        x = tf.convert_to_tensor(x, dtype=self.compute_dtype)
        return _core.objective(self.ops, x, list(codes), self.params())

    def unsupervised_loss(self, x, n_iter=None):
        """F(weights, Z*(x)) with Z* held constant: its gradient is grad Phi(weights) (Danskin)."""
        return self.objective(x, self.encode(x, n_iter=n_iter, return_all=True))


class DCTL(_CodingLayer):
    """Deep Convolutional Transform Learning, channel mixing at layers >= 2 (paper eq. 11).

    Same model, objective, defaults and canonical weights as deepconvlearn.torch.DCTL (channels-last here).
    """

    def __init__(self, in_channels, kernel_size, n_layers=1, dim=1, lam=1e-2, mu=1e-3, beta=1e-3, eps=0.0,
                 nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-6, init_noise=0.1,
                 seed=None, **kwargs):
        super().__init__(**kwargs)
        self.dim = check_dim(dim)
        self.in_channels, self.kernel_size, self.n_layers = in_channels, as_tuple(kernel_size, dim), n_layers
        self.n_filters = in_channels * prod(self.kernel_size)
        self.n_iter, self.tol, self.check_every, self.cg_iter, self.cg_tol = n_iter, tol, check_every, cg_iter, cg_tol
        self.init_noise, self.seed = init_noise, seed
        self.ops = _core.DCTLOps(in_channels, self.kernel_size, n_layers, per_layer(beta, n_layers, "beta"),
                                 float(eps), bool(nonneg), float(lam), float(mu))
        K = self.n_filters
        rng = np.random.default_rng(seed)
        self.T = [self.add_weight(name=f"T_{l + 1}", shape=(K, K),
                                  initializer=keras.initializers.Constant(np.eye(K) + init_noise * rng.standard_normal((K, K))))
                  for l in range(n_layers)]

    def build(self, input_shape):
        self.built = True

    def params(self):
        return [tf.convert_to_tensor(t) for t in self.T]

    def get_canonical_weights(self):
        """Weights as numpy arrays in the canonical layout shared by both backends: [T_1, ..., T_L], each (K, K)."""
        return [np.asarray(t.numpy()) for t in self.T]

    def set_canonical_weights(self, weights):
        """Load weights given in the canonical layout (e.g. from get_canonical_weights of either backend)."""
        for t, w in zip(self.T, weights):
            t.assign(np.asarray(w, dtype=t.dtype))


class DCDL(_CodingLayer):
    """Deep Convolutional Dictionary Learning (multi-layer convolutional sparse coding).

    Same model, objective, defaults and canonical weights as deepconvlearn.torch.DCDL (channels-last here).
    """

    def __init__(self, channels, kernel_size, dim=1, beta=1e-2, eps=1e-3, nonneg=True, n_iter=200, tol=None,
                 check_every=20, cg_iter=100, cg_tol=1e-6, seed=None, **kwargs):
        super().__init__(**kwargs)
        self.dim = check_dim(dim)
        self.channels = list(channels)
        L = len(self.channels) - 1
        if L < 1:
            raise ValueError("channels must list at least [C_in, C_1]")
        ks = kernel_size if isinstance(kernel_size, list) else [kernel_size] * L
        if len(ks) != L:
            raise ValueError(f"kernel_size list must have {L} entries")
        self.kernel_sizes = [as_tuple(k, dim) for k in ks]
        self.in_channels, self.n_layers = self.channels[0], L
        self.n_iter, self.tol, self.check_every, self.cg_iter, self.cg_tol = n_iter, tol, check_every, cg_iter, cg_tol
        self.ops = _core.DCDLOps(self.channels, self.kernel_sizes, per_layer(beta, L, "beta"), float(eps), bool(nonneg))
        rng = np.random.default_rng(seed)
        self.V = [self.add_weight(name=f"V_{l + 1}", shape=(self.channels[l], self.channels[l + 1], *self.kernel_sizes[l]),
                                  initializer=keras.initializers.Constant(
                                      rng.standard_normal((self.channels[l], self.channels[l + 1], *self.kernel_sizes[l]))))
                  for l in range(L)]

    def build(self, input_shape):
        self.built = True

    @staticmethod
    def _normalise(V):
        axes = [0] + list(range(2, len(V.shape)))
        return V / tf.sqrt(tf.reduce_sum(V ** 2, axis=axes, keepdims=True))

    def params(self):
        return [self._normalise(tf.convert_to_tensor(v)) for v in self.V]

    def dictionaries(self):
        """The unit-norm dictionaries D_l (canonical layout (C_{l-1}, C_l, *k_l)), without gradients."""
        return [tf.stop_gradient(d) for d in self.params()]

    def get_canonical_weights(self):
        """Unit-norm dictionaries as numpy arrays in the canonical layout: [D_1, ..., D_L], D_l (C_{l-1}, C_l, *k_l)."""
        return [np.asarray(d.numpy()) for d in self.dictionaries()]

    def set_canonical_weights(self, weights):
        """Load weights given in the canonical layout (e.g. from get_canonical_weights of either backend)."""
        for v, w in zip(self.V, weights):
            v.assign(np.asarray(w, dtype=v.dtype))
