"""PyTorch modules: DCTL and DCDL. Inputs/codes are channels-first (B, C, *spatial), spatial dims 1, 2 or 3."""
import torch
import torch.nn as nn

from .._common import as_tuple, check_dim, per_layer, prod
from . import _core


class _CodingLayer(nn.Module):
    """Shared machinery. Subclasses define self.ops and params()."""

    def _cfg(self):
        return dict(n_iter=self.n_iter, tol=self.tol, check_every=self.check_every,
                    cg_iter=self.cg_iter, cg_tol=self.cg_tol)

    def params(self):
        raise NotImplementedError

    def forward(self, x, return_all=False):
        """Sparse codes Z*(x). Differentiable w.r.t. x and the parameters by implicit differentiation."""
        self._check_input(x)
        P = self.params()
        Z = _core.SparseCode.apply(self.ops, self._cfg(), x, *P)
        return list(Z) if return_all else Z[-1]

    @torch.no_grad()
    def encode(self, x, n_iter=None, tol=None, return_all=False, init=None):
        """Codes without building a graph (feature extraction / the inner step of unsupervised training)."""
        self._check_input(x)
        Z = _core.fista(self.ops, x, self.params(), n_iter or self.n_iter,
                        self.tol if tol is None else tol, self.check_every, init)
        return Z if return_all else Z[-1]

    def objective(self, x, codes):
        """Batch objective F(params, codes) = mean_b[coding objective] + regulariser (codes: list, all layers)."""
        return _core.objective(self.ops, x, list(codes), self.params())

    def unsupervised_loss(self, x, n_iter=None):
        """F(params, Z*(x)) with Z* detached: its gradient is grad Phi(params), Phi = min_Z F (Danskin)."""
        return self.objective(x, self.encode(x, n_iter=n_iter, return_all=True))

    def _check_input(self, x):
        if x.dim() != self.dim + 2 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected input (B, {self.in_channels}, {'*' * self.dim}) with {self.dim} spatial "
                             f"dims, got {tuple(x.shape)}")


class DCTL(_CodingLayer):
    """Deep Convolutional Transform Learning (Maggu, Majumdar, Chouzenoux, Chierchia, ICONIP 2020), eq. (11).

    Layer 1: K = in_channels * prod(kernel_size) filters, T_1 in R^{K x K} (square, as log det requires).
    Layers 2..L: channel mixing Z_l = Z_{l-1} T_l, T_l in R^{K x K}.
    Objective: mean_b sum_l [1/2||A_l(Z_{l-1}) - Z_l||^2 + beta_l||Z_l||_1 + eps/2||Z_l||^2]
               + sum_l [mu ||T_l||_F^2 - lam log|det T_l|],   Z >= 0 if nonneg.
    """

    def __init__(self, in_channels, kernel_size, n_layers=1, dim=1, lam=1e-2, mu=1e-3, beta=1e-3, eps=0.0,
                 nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-6, init_noise=0.1):
        super().__init__()
        self.dim = check_dim(dim)
        self.in_channels, self.kernel_size, self.n_layers = in_channels, as_tuple(kernel_size, dim), n_layers
        self.n_filters = in_channels * prod(self.kernel_size)
        self.n_iter, self.tol, self.check_every, self.cg_iter, self.cg_tol = n_iter, tol, check_every, cg_iter, cg_tol
        K = self.n_filters
        self.T = nn.ParameterList([nn.Parameter(torch.eye(K) + init_noise * torch.randn(K, K)) for _ in range(n_layers)])
        self.ops = _core.DCTLOps(in_channels, self.kernel_size, n_layers, per_layer(beta, n_layers, "beta"),
                                 float(eps), bool(nonneg), float(lam), float(mu))

    def params(self):
        return tuple(self.T)

    def get_canonical_weights(self):
        """Weights as numpy arrays in the canonical layout shared by both backends: [T_1, ..., T_L], each (K, K)."""
        return [t.detach().cpu().numpy() for t in self.T]

    @torch.no_grad()
    def set_canonical_weights(self, weights):
        """Load weights given in the canonical layout (e.g. from get_canonical_weights of either backend)."""
        for t, w in zip(self.T, weights):
            t.copy_(torch.as_tensor(w, dtype=t.dtype, device=t.device))


class DCDL(_CodingLayer):
    """Deep Convolutional Dictionary Learning (multi-layer convolutional sparse coding, joint over layers).

    channels = [C_0, C_1, ..., C_L] (C_0 = input channels). D_l: (C_{l-1}, C_l, *k_l), atoms D_l[:, m] unit norm
    (parametrised as V/||V||). Objective: mean_b sum_l [1/2||G_{l-1} - D_l * G_l||^2 + beta_l||G_l||_1
    + eps/2||G_l||^2], G_0 = x, G >= 0 if nonneg.  eps > 0 makes the codes unique (elastic net).
    """

    def __init__(self, channels, kernel_size, dim=1, beta=1e-2, eps=1e-3, nonneg=True, n_iter=200, tol=None,
                 check_every=20, cg_iter=100, cg_tol=1e-6):
        super().__init__()
        self.dim = check_dim(dim)
        self.channels = list(channels)
        L = len(self.channels) - 1
        if L < 1:
            raise ValueError("channels must list at least [C_in, C_1]")
        ks = kernel_size if isinstance(kernel_size, (list,)) else [kernel_size] * L
        if len(ks) != L:
            raise ValueError(f"kernel_size list must have {L} entries")
        self.kernel_sizes = [as_tuple(k, dim) for k in ks]
        self.in_channels, self.n_layers = self.channels[0], L
        self.n_iter, self.tol, self.check_every, self.cg_iter, self.cg_tol = n_iter, tol, check_every, cg_iter, cg_tol
        self.V = nn.ParameterList([nn.Parameter(torch.randn(self.channels[l], self.channels[l + 1], *self.kernel_sizes[l]))
                                   for l in range(L)])
        self.ops = _core.DCDLOps(self.channels, self.kernel_sizes, per_layer(beta, L, "beta"), float(eps), bool(nonneg))

    @staticmethod
    def _normalise(V):
        dims = (0,) + tuple(range(2, V.dim()))
        return V / V.pow(2).sum(dim=dims, keepdim=True).sqrt()

    def params(self):
        return tuple(self._normalise(v) for v in self.V)

    def dictionaries(self):
        """The unit-norm dictionaries D_l (canonical layout (C_{l-1}, C_l, *k_l)), without gradients."""
        return [d.detach() for d in self.params()]

    def get_canonical_weights(self):
        """Unit-norm dictionaries as numpy arrays in the canonical layout: [D_1, ..., D_L], D_l (C_{l-1}, C_l, *k_l)."""
        return [d.cpu().numpy() for d in self.dictionaries()]

    @torch.no_grad()
    def set_canonical_weights(self, weights):
        """Load weights given in the canonical layout (e.g. from get_canonical_weights of either backend)."""
        for v, w in zip(self.V, weights):
            v.copy_(torch.as_tensor(w, dtype=v.dtype, device=v.device))
