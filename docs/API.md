# deepconvlearn 0.1.0: API reference

Generated from the docstrings. Both backends expose the same names with the same arguments; they differ only in tensor layout: PyTorch is channels-first `(B, C, *spatial)`, TensorFlow is channels-last `(B, *spatial, C)`. Weights use the same canonical layouts in both (DCTL `T_l`: `(K, K)`; DCDL `D_l`: `(C_{l-1}, C_l, *k_l)`).

```python
from deepconvlearn.torch import ...        # PyTorch
from deepconvlearn.tensorflow import ...   # TensorFlow / Keras
```

## Contents

* [Toolbox functions: DCTL](#toolbox-functions-dctl)
* [Toolbox functions: DCDL](#toolbox-functions-dcdl)
* [Layers](#layers)
* [Training helper](#training-helper)

## Toolbox functions: DCTL

### `dctl_encode`

```python
dctl_encode(x, T, kernel_size, beta=0.001, eps=0.0, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06, return_all=False)          # PyTorch
dctl_encode(x, T, kernel_size, beta=0.001, eps=0.0, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06, return_all=False)          # TensorFlow
```

```text
Sparse codes of a deep convolutional transform (DCTL, channel mixing at layers >= 2).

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
```

### `dctl_learn`

```python
dctl_learn(X, kernel_size, n_layers=1, lam=0.01, mu=0.001, beta=0.001, eps=0.0, nonneg=True, n_iter=100, epochs=30, batch_size=128, lr=0.01, init=None, device=None, seed=None, verbose=False)          # PyTorch
dctl_learn(X, kernel_size, n_layers=1, lam=0.01, mu=0.001, beta=0.001, eps=0.0, nonneg=True, n_iter=100, epochs=30, batch_size=128, lr=0.01, init=None, seed=None, verbose=False)          # TensorFlow
```

```text
Learn DCTL transforms from data (unsupervised): minimise mean_batches min_Z F(T, Z) with Adam.

X : tensor or array (N, C, *spatial).  init : optional list of L initial (K, K) matrices.
Returns (T, history): T is a list of L tensors (K, K) on X's device (or `device`); history holds the mean
objective per epoch.
```

### `dctl_objective`

```python
dctl_objective(x, codes, T, kernel_size, lam=0.01, mu=0.001, beta=0.001, eps=0.0)          # PyTorch
dctl_objective(x, codes, T, kernel_size, lam=0.01, mu=0.001, beta=0.001, eps=0.0)          # TensorFlow
```

```text
DCTL objective  mean_b[coding objective] + sum_l (mu||T_l||_F^2 - lam log|det T_l|).

codes : list of L code tensors (all layers). With codes detached, the gradient w.r.t. T is the Danskin gradient
of min_Z F (the quantity minimised by dctl_learn).
```

### `dctl_analyze`

```python
dctl_analyze(x, T1, kernel_size)          # PyTorch
dctl_analyze(x, T1, kernel_size)          # TensorFlow
```

```text
First-layer transform A_1(x) = X T_1 (correlation of x with the K filters in T_1), before thresholding.

x : (B, C, *spatial);  T1 : (K, K).  Returns (B, K, *spatial).
```

### `dctl_step_bound`

```python
dctl_step_bound(T, eps=0.0)          # PyTorch
dctl_step_bound(T, eps=0.0)          # TensorFlow
```

```text
Lipschitz bound L = (1 + max_{l>=2} ||T_l||_2)^2 + eps used as the inverse FISTA step (a scalar tensor).
```

## Toolbox functions: DCDL

### `dcdl_encode`

```python
dcdl_encode(x, D, beta=0.01, eps=0.001, nonneg=True, normalize=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06, return_all=False)          # PyTorch
dcdl_encode(x, D, beta=0.01, eps=0.001, nonneg=True, normalize=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06, return_all=False)          # TensorFlow
```

```text
Sparse codes of a deep convolutional dictionary (multi-layer convolutional sparse coding, solved jointly).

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
```

### `dcdl_learn`

```python
dcdl_learn(X, channels, kernel_size, beta=0.01, eps=0.001, nonneg=True, n_iter=100, epochs=30, batch_size=128, lr=0.01, init=None, device=None, seed=None, verbose=False)          # PyTorch
dcdl_learn(X, channels, kernel_size, beta=0.01, eps=0.001, nonneg=True, n_iter=100, epochs=30, batch_size=128, lr=0.01, init=None, seed=None, verbose=False)          # TensorFlow
```

```text
Learn DCDL dictionaries from data (unsupervised): minimise mean_batches min_G F(D, G) with Adam, atoms kept
at unit norm.

X : tensor or array (N, C_0, *spatial).  channels : [C_0, C_1, ..., C_L] (C_0 must equal X's channels).
kernel_size : int or tuple (all layers), or a list with one entry per layer.
Returns (D, history): D is a list of L unit-norm dictionaries (C_{l-1}, C_l, *k_l).
```

### `dcdl_objective`

```python
dcdl_objective(x, codes, D, beta=0.01, eps=0.001, normalize=True)          # PyTorch
dcdl_objective(x, codes, D, beta=0.01, eps=0.001, normalize=True)          # TensorFlow
```

```text
DCDL objective  mean_b sum_l [1/2||G_{l-1} - D_l * G_l||^2 + beta_l||G_l||_1 + eps/2||G_l||^2]  (codes: all layers).
```

### `dcdl_synthesize`

```python
dcdl_synthesize(G, D, normalize=True)          # PyTorch
dcdl_synthesize(G, D, normalize=True)          # TensorFlow
```

```text
Synthesis D_1 * (D_2 * ( ... D_L * G)): maps codes G of layer L (B, C_L, *spatial) back to the input space
(B, C_0, *spatial). Pass D[:l] with the codes of layer l to synthesise from an intermediate layer.
```

### `dcdl_step_bound`

```python
dcdl_step_bound(D, spatial_shape, eps=0.001, normalize=True)          # PyTorch
dcdl_step_bound(D, spatial_shape, eps=0.001, normalize=True)          # TensorFlow
```

```text
Lipschitz bound L = (1 + max_l ||D_l *||)^2 + eps for inputs of the given spatial shape (a scalar tensor).
||D_l *|| is bounded by the exact norm of its circulant embedding on the grid n_i + k_i - 1.
```

## Layers

### `DCTL`

```python
DCTL(in_channels, kernel_size, n_layers=1, dim=1, lam=0.01, mu=0.001, beta=0.001, eps=0.0, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06, init_noise=0.1)          # torch.nn.Module
DCTL(in_channels, kernel_size, n_layers=1, dim=1, lam=0.01, mu=0.001, beta=0.001, eps=0.0, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06, init_noise=0.1, seed=None)          # keras.layers.Layer
```

```text
Deep Convolutional Transform Learning (Maggu, Majumdar, Chouzenoux, Chierchia, ICONIP 2020), eq. (11).

Layer 1: K = in_channels * prod(kernel_size) filters, T_1 in R^{K x K} (square, as log det requires).
Layers 2..L: channel mixing Z_l = Z_{l-1} T_l, T_l in R^{K x K}.
Objective: mean_b sum_l [1/2||A_l(Z_{l-1}) - Z_l||^2 + beta_l||Z_l||_1 + eps/2||Z_l||^2]
           + sum_l [mu ||T_l||_F^2 - lam log|det T_l|],   Z >= 0 if nonneg.
```

| method | description |
|---|---|
| `layer(x, return_all=False)` | Sparse codes Z*(x). Differentiable w.r.t. x and the parameters by implicit differentiation. |
| `encode(x, n_iter=None, tol=None, return_all=False, init=None)` | Codes without building a graph (feature extraction / the inner step of unsupervised training). |
| `objective(x, codes)` | Batch objective F(params, codes) = mean_b[coding objective] + regulariser (codes: list, all layers). |
| `unsupervised_loss(x, n_iter=None)` | F(params, Z*(x)) with Z* detached: its gradient is grad Phi(params), Phi = min_Z F (Danskin). |
| `get_canonical_weights()` | Weights as numpy arrays in the canonical layout shared by both backends: [T_1, ..., T_L], each (K, K). |
| `set_canonical_weights(weights)` | Load weights given in the canonical layout (e.g. from get_canonical_weights of either backend). |

### `DCDL`

```python
DCDL(channels, kernel_size, dim=1, beta=0.01, eps=0.001, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06)          # torch.nn.Module
DCDL(channels, kernel_size, dim=1, beta=0.01, eps=0.001, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-06, seed=None)          # keras.layers.Layer
```

```text
Deep Convolutional Dictionary Learning (multi-layer convolutional sparse coding, joint over layers).

channels = [C_0, C_1, ..., C_L] (C_0 = input channels). D_l: (C_{l-1}, C_l, *k_l), atoms D_l[:, m] unit norm
(parametrised as V/||V||). Objective: mean_b sum_l [1/2||G_{l-1} - D_l * G_l||^2 + beta_l||G_l||_1
+ eps/2||G_l||^2], G_0 = x, G >= 0 if nonneg.  eps > 0 makes the codes unique (elastic net).
```

| method | description |
|---|---|
| `layer(x, return_all=False)` | Sparse codes Z*(x). Differentiable w.r.t. x and the parameters by implicit differentiation. |
| `encode(x, n_iter=None, tol=None, return_all=False, init=None)` | Codes without building a graph (feature extraction / the inner step of unsupervised training). |
| `objective(x, codes)` | Batch objective F(params, codes) = mean_b[coding objective] + regulariser (codes: list, all layers). |
| `unsupervised_loss(x, n_iter=None)` | F(params, Z*(x)) with Z* detached: its gradient is grad Phi(params), Phi = min_Z F (Danskin). |
| `get_canonical_weights()` | Unit-norm dictionaries as numpy arrays in the canonical layout: [D_1, ..., D_L], D_l (C_{l-1}, C_l, *k_l). |
| `set_canonical_weights(weights)` | Load weights given in the canonical layout (e.g. from get_canonical_weights of either backend). |
| `dictionaries()` | the unit-norm dictionaries D_l (canonical layout) |

## Training helper

```python
fit_unsupervised(layer, data, epochs=10, lr=0.01, optimizer=None, cosine=True, min_lr_ratio=0.001, device=None, n_iter=None, verbose=False)          # PyTorch
fit_unsupervised(layer, data, epochs=10, lr=0.01, optimizer=None, cosine=True, min_lr_ratio=0.001, n_iter=None, verbose=False, jit=True)          # TensorFlow
```

```text
Minimise Phi(params) = mean_batches min_Z F(params, Z) with Adam (Danskin gradients).

data: an iterable of tensors or (x, ...) tuples, re-iterable once per epoch (e.g. a DataLoader).
Returns the list of per-epoch mean objectives.
```
