# deepconvlearn

A toolbox for Deep Convolutional Transform Learning (**DCTL**) and Deep Convolutional Dictionary Learning
(**DCDL**) in **PyTorch** and **TensorFlow/Keras**, for 1D, 2D and 3D signals. Use it two ways:

* **as a toolbox**: plain functions on tensors (`dctl_learn`, `dctl_encode`, `dcdl_learn`, `dcdl_encode`,
  `dcdl_synthesize`, ...), no model objects needed;
* **as layers**: `DCTL` and `DCDL` modules that plug into any PyTorch or Keras network.

Both use the same solver and gradients:

* Encoding returns the sparse codes **Z\*(x)** = argmin over Z of the model's objective. That minimisation is
  convex, and it is solved on the input's device by batched FISTA with per-sample restart.
* **Unsupervised training** (`*_learn`, or `layer.unsupervised_loss(x)` with any optimiser) uses Danskin's
  theorem: its gradient is the exact gradient of min over Z of F.
* **End-to-end training** backpropagates any downstream loss through the codes by implicit
  differentiation (a conjugate-gradient solve on the support of the codes).
* Both backends implement the same mathematics with the same canonical weight layout. Weights trained in
  one framework load into the other, and give identical codes and gradients (this is tested).

```
pip install deepconvlearn-0.1.0-py3-none-any.whl     # the built wheel; or, from the source folder:
pip install .[torch]                                 # or .[tensorflow], or .[torch,tensorflow]
```

PyTorch and TensorFlow are optional: install the one you use. Full reference: [`docs/API.md`](docs/API.md).

---

## Quick start

### PyTorch (channels-first `(B, C, *spatial)`)

```python
import torch
from deepconvlearn.torch import DCTL, DCDL, fit_unsupervised

# DCTL, 2D, grey images, 3x3 kernels -> K = 1*3*3 = 9 filters, 3 layers
dctl = DCTL(in_channels=1, kernel_size=3, n_layers=3, dim=2, lam=1e-2, mu=1e-3, beta=1e-3).cuda()
# DCDL, 3D volumes, channels 1 -> 16 -> 32, 3x3x3 atoms
dcdl = DCDL(channels=[1, 16, 32], kernel_size=3, dim=3, beta=1e-2, eps=1e-3).cuda()

# unsupervised (Danskin)
hist = fit_unsupervised(dctl, loader, epochs=30, lr=1e-2)    # or your own loop:
loss = dctl.unsupervised_loss(x); loss.backward(); opt.step()

# features / plug into a network (gradients flow to the layer and to x)
z_last = dctl(x)                       # (B, 9, H, W)
z_all  = dctl(x, return_all=True)      # list, one tensor per layer
feats  = dctl.encode(x)                # no graph, for frozen-feature use

# end-to-end with the unsupervised objective as a regulariser
Z = dcdl(x, return_all=True)
loss = task_loss(head(Z[-1])) + alpha * dcdl.objective(x, [z.detach() for z in Z])
```

### TensorFlow / Keras (channels-last `(B, *spatial, C)`)

```python
import keras
from deepconvlearn.tensorflow import DCTL, DCDL, fit_unsupervised

inp = keras.Input((64, 64, 1))
z = DCDL(channels=[1, 8, 16], kernel_size=3, dim=2)(inp)          # a normal Keras layer
model = keras.Model(inp, keras.layers.Dense(10)(keras.layers.Flatten()(z)))
model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True))
model.fit(x, y)                                                    # end-to-end (implicit gradients)

layer = DCTL(in_channels=1, kernel_size=8, n_layers=3, dim=1)
fit_unsupervised(layer, tf_dataset, epochs=30)                     # unsupervised (Danskin)
```

### Moving weights between frameworks

```python
w = torch_layer.get_canonical_weights()      # list of numpy arrays
tf_layer.set_canonical_weights(w)            # identical model in Keras (channels-last inputs)
```

---

## Toolbox usage

The same functions exist in `deepconvlearn.torch` (channels-first) and `deepconvlearn.tensorflow`
(channels-last), with the same arguments.

```python
from deepconvlearn.torch import (dctl_learn, dctl_encode, dctl_analyze,
                                 dcdl_learn, dcdl_encode, dcdl_synthesize)

# X: (N, 1, 64, 64) images
T, hist = dctl_learn(X, kernel_size=3, n_layers=3, epochs=30, seed=0)    # T: 3 matrices 9x9
Z = dctl_encode(x, T, kernel_size=3)                                    # (B, 9, 64, 64) sparse codes
A1 = dctl_analyze(x, T[0], kernel_size=3)                               # first-layer transform, before thresholding

D, hist = dcdl_learn(X, channels=[1, 16, 32], kernel_size=5, epochs=30, seed=0)
G = dcdl_encode(x, D, return_all=True)                                  # codes of every layer
x_hat = dcdl_synthesize(G[-1], D)                                       # D_1 * (D_2 * G_2)
```

| function | what it does |
|---|---|
| `dctl_learn(X, kernel_size, n_layers, ...)` / `dcdl_learn(X, channels, kernel_size, ...)` | learn transforms / dictionaries from data (unsupervised, Adam on min over Z of F); returns `(weights, history)` |
| `dctl_encode(x, T, kernel_size, ...)` / `dcdl_encode(x, D, ...)` | sparse codes; differentiable w.r.t. `x` and the weights |
| `dctl_objective(x, codes, T, kernel_size, ...)` / `dcdl_objective(x, codes, D, ...)` | the learning objective F |
| `dctl_analyze(x, T1, kernel_size)` | first-layer transform A₁(x) = X T₁ |
| `dcdl_synthesize(G, D)` | maps codes back to the input space |
| `dctl_step_bound(T)` / `dcdl_step_bound(D, spatial_shape)` | the Lipschitz bound used as the inverse FISTA step |

Weights are plain tensors in the canonical layouts (DCTL `T_l`: `(K, K)`; DCDL `D_l`: `(C_{ℓ−1}, C_ℓ, *k_ℓ)`), so
weights learned with the functions load into the layers (`set_canonical_weights`) and vice versa, in either
framework.

---

## Mathematics

The notation is the same for both models. x is an input with C channels on a d-dimensional grid Ω
(d = 1, 2 or 3), and B is the batch size. corr(u, W) is a stride-1 correlation with "same" zero padding.
For a kernel of size k the padding is (⌊k/2⌋, k − 1 − ⌊k/2⌋) per dimension, so even kernel sizes are
allowed.

### DCTL (Maggu, Majumdar, Chouzenoux, Chierchia, ICONIP 2020; operator of eq. 11)

**Model.** Let k = (k₁, …, k_d) be the kernel size and K = C·∏kᵢ.
* **Layer 1:** A₁(x) = X T₁. Here X is the matrix whose rows are the K-dimensional patches of x (the
  Toeplitz X^{(m)} of the paper), and T₁ ∈ ℝ^{K×K}. Equivalently, it is the correlation of x with K
  kernels W[j, c, κ] = T₁[(c, κ), j].
* **Layers ℓ ≥ 2:** A_ℓ(Z) = Z T_ℓ (channel mixing), with T_ℓ ∈ ℝ^{K×K}.

Every T_ℓ is square, as log det requires.

**Objective.** Averaged over the batch:

  F(T, Z) = (1/B) Σ_b Σ_ℓ [ ½‖A_ℓ(Z_{b,ℓ−1}) − Z_{b,ℓ}‖² + β_ℓ‖Z_{b,ℓ}‖₁ + (ε/2)‖Z_{b,ℓ}‖² ]
            + Σ_ℓ [ μ‖T_ℓ‖²_F − λ log|det T_ℓ| ],   with Z_{b,0} = x_b and Z ≥ 0 (if `nonneg`).

**Relation to the paper.** With d = 1, C = 1 and kernel size K, this is the paper's eq. (10) divided by the
number of samples. That division makes λ and μ independent of the dataset size; in the unnormalised form
they must be scaled with M, or T₁ collapses. By default ε = 0, as in the paper.

### DCDL (multi-layer convolutional sparse coding, learned jointly over all layers)

**Model.**
* Channels are C₀ = C, C₁, …, C_L. Layer ℓ has a dictionary D_ℓ ∈ ℝ^{C_{ℓ−1}×C_ℓ×k_ℓ} and synthesis
  operator S_ℓ(Γ) = corr(Γ, D_ℓ), which maps C_ℓ channels to C_{ℓ−1}.
* Each atom D_ℓ[:, m] has unit norm. This is enforced by the parametrisation D = V/‖V‖, so any optimiser
  can update V freely.

**Objective.**

  F(D, Γ) = (1/B) Σ_b Σ_ℓ [ ½‖Γ_{b,ℓ−1} − S_ℓ(Γ_{b,ℓ})‖² + β_ℓ‖Γ_{b,ℓ}‖₁ + (ε/2)‖Γ_{b,ℓ}‖² ],
  with Γ_{b,0} = x_b and Γ ≥ 0 (if `nonneg`).

**Why ε > 0 (default 10⁻³).** The dictionaries are overcomplete, so without the elastic-net term the codes
need not be unique.

### Coding problem (forward pass)

For fixed weights, both models have the form

  min over Z of  g(Z) + Σ_ℓ β_ℓ‖Z_ℓ‖₁  (+ indicator of Z ≥ 0),   g(Z) = ½‖J(Z) + c‖² + (ε/2)‖Z‖².

J is linear and c is constant:

| | J(Z)_ℓ | c | Jᵀ(R)_ℓ |
|---|---|---|---|
| DCTL | Z₁; Z_ℓ − Z_{ℓ−1}T_ℓ (ℓ ≥ 2) | (−A₁(x), 0, …) | R_ℓ − R_{ℓ+1}T_{ℓ+1}ᵀ (with R_{L+1} = 0) |
| DCDL | −S₁(Γ₁); Γ_{ℓ−1} − S_ℓ(Γ_ℓ) (ℓ ≥ 2) | (x, 0, …) | −S_ℓᵀ(R_ℓ) + R_{ℓ+1} |

* **Adjoint of S_ℓ.** S_ℓᵀ is a correlation with the kernel flipped in space and with its channel axes
  swapped, using the padding (hi, lo) instead of (lo, hi). It is exact for any kernel size.
* **DCTL is strongly convex.** J is unit lower block-triangular, so it is invertible.
* **Step size.** FISTA uses the step 1/L with L ≥ ‖JᵀJ + εI‖, computed fresh on every forward pass:
  * DCTL: L = (1 + max_{ℓ ≥ 2} ‖T_ℓ‖₂)² + ε.
  * DCDL: L = (1 + max_ℓ ‖S_ℓ‖)² + ε. Here ‖S_ℓ‖ is bounded by the exact norm of S_ℓ's circulant embedding
    on the grid nᵢ + kᵢ − 1, which is max over DFT frequencies ξ of ‖D̂_ℓ(ξ)‖₂.
* **Solver.** FISTA uses the proximal operator relu(v − β/L) (or soft-thresholding when `nonneg=False`).
  Momentum restarts per sample whenever ⟨y − z⁺, z⁺ − z⟩ > 0.
* **Initial codes.** Feed-forward thresholding: for DCTL, Z_ℓ = prox(A_ℓ(Z_{ℓ−1})); for DCDL,
  Γ_ℓ = prox(S_ℓᵀΓ_{ℓ−1}). For DCDL this is the CNN forward pass of ML-CSC.

### Gradients

**Unsupervised (Danskin).** Let Φ(θ) = min over Z of F(θ, Z). With a unique minimiser Z\*,
∇Φ(θ) = ∂_θ F(θ, Z\*). `unsupervised_loss(x)` therefore evaluates F(θ, stop_grad(Z\*(x))), and no solver
iterations are backpropagated.

**End-to-end (implicit differentiation).** Let S be the support of Z\*.
* *Optimality conditions on S:* ∇_Z g(Z\*; x, θ)_S + β·sign(Z\*)_S = 0. Off S, Z\* = 0 and stays 0 under
  small perturbations (strict complementarity holds generically).
* *Linear solve:* given an upstream gradient U, solve H_SS w = U_S by masked, batched conjugate gradients,
  with w = 0 off S and H = JᵀJ + εI.
* *Result:* ∂ℓ/∂(x, θ) = −∂/∂(x, θ) ⟨∇_Z g(Z\*; x, θ), w⟩, a single vector–Jacobian product with Z\* and w
  held fixed.
* *Parameters:* `cg_iter` and `cg_tol` set the accuracy of the linear solve.

---

## Layer API (identical in both backends)

The toolbox functions are listed under [Toolbox usage](#toolbox-usage); every signature and docstring is in
[`docs/API.md`](docs/API.md).

| | |
|---|---|
| `DCTL(in_channels, kernel_size, n_layers=1, dim=1, lam=1e-2, mu=1e-3, beta=1e-3, eps=0.0, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-6, init_noise=0.1)` | K = in_channels·∏kernel_size filters; weights `T` (L matrices K×K, initialised I + init_noise·N(0,1)) |
| `DCDL(channels, kernel_size, dim=1, beta=1e-2, eps=1e-3, nonneg=True, n_iter=200, tol=None, check_every=20, cg_iter=100, cg_tol=1e-6)` | `kernel_size`: an int or tuple (all layers), or a **list** with one entry per layer; weights `V` (normalised to `D`) |
| `layer(x, return_all=False)` | codes of the last layer (or all layers), with implicit gradients |
| `layer.encode(x, n_iter=None, tol=None, return_all=False, init=None)` | codes without gradients; `init` warm-starts the solver |
| `layer.objective(x, codes)` | F(θ, codes) for a list of codes, one per layer |
| `layer.unsupervised_loss(x, n_iter=None)` | F(θ, Z\*(x)) with Z\* held constant (Danskin gradient) |
| `get_canonical_weights()` / `set_canonical_weights(ws)` | DCTL: `[T_1..T_L]`; DCDL: `[D_1..D_L]`, each (C_{ℓ−1}, C_ℓ, *k) |
| `fit_unsupervised(layer, data, epochs=10, lr=1e-2, optimizer=None, cosine=True, min_lr_ratio=1e-3, ...)` | Adam with a cosine schedule on `unsupervised_loss`; returns the mean objective per epoch |

`beta` may be a scalar or a list with one value per layer. TensorFlow layers also accept `seed=` for the
weight initialisation.

**GPU.** All solver and gradient computations are tensor operations on the input's device. With
`tol=None` (the default) the solver runs `n_iter` iterations and never synchronises with the host; a
tolerance check synchronises once every `check_every` iterations. In TensorFlow, the solver and the CG
loops are `tf.while_loop`s compiled with `tf.function`, both eagerly and inside `model.fit`.

---

## Verification (float64)

```
pytest tests/                                         # everything, CPU
DCL_TEST_DEVICE=cuda pytest tests/test_torch.py tests/test_functional_torch.py   # PyTorch suites on the GPU
```

Released after a GPU check on an NVIDIA T4 (Colab, PyTorch 2.14, TensorFlow 2.21): all suites pass on the GPU, GPU
and CPU agree to ~10⁻¹³ in float64, and the GPU is 8–36× faster than the CPU on the benchmarks in
`notebooks/deepconvlearn_gpu_check.ipynb`.

| Test | PyTorch | TensorFlow |
|---|---|---|
| ⟨J z, r⟩ = ⟨z, Jᵀr⟩, and corr/corr_adjoint, 1D/2D/3D, odd and even kernels | ✓ (10⁻¹⁰) | ✓ |
| Power-iteration ‖JᵀJ + εI‖ ≤ the step-size bound L | ✓ | ✓ |
| Library objective = objective written from scratch with explicit patch matrices X^{(m)} | ✓ (10⁻¹²) | via cross-framework test |
| KKT certificate of global optimality of the codes (gradients from the independent objective), non-negative and signed codes | ✓ (10⁻¹⁰) | via cross-framework test |
| Danskin gradient = finite differences of Φ(θ) = min over Z of F | ✓ | via cross-framework test |
| Implicit gradient (w.r.t. weights and input) = finite differences of loss(Z\*(x, θ)), with the FD step kept inside the region of constant support | ✓ | ✓ |
| Same canonical weights ⇒ same codes, objective, implicit and Danskin gradients as PyTorch (1D/2D/3D, both models, both sign modes) | — | ✓ (rtol 10⁻⁶ to 10⁻⁸) |
| `tf.function` graph mode = eager mode | — | ✓ |
| XLA (`jit_compile=True`, Keras' default on GPU) = eager mode: codes, implicit and Danskin gradients, 1D/2D/3D | — | ✓ |
| Inside `keras.Model`, `model.fit` trains, with and without XLA | — | ✓ |
| Toolbox functions = layers (codes, objectives, gradients); `dctl_analyze` / `dcdl_synthesize` = explicit patch-matrix operators; step bounds ≥ power iteration; `*_learn` decreases the objective and is reproducible with a seed; invalid shapes raise `ValueError` | ✓ | ✓ (via agreement with PyTorch, plus XLA) |

## Examples (`examples/`): sklearn digits, 70/30 split, CPU

Unsupervised features with an RBF-SVM on top. Signals are 1D of length 64. Training: 30 epochs, batch 128,
`n_iter=100`. Raw pixels give 98.52%.

| | layer 1 | layer 2 | layer 3 |
|---|---|---|---|
| DCTL, K = 8, 3 layers (PyTorch) | 97.96% | 97.96% | 97.22% |
| DCDL, channels 1-8-8-8, k = 7 (PyTorch) | 97.78% | 98.15% | 94.44% |
| DCDL, same configuration (TensorFlow) | 98.33% | 98.89% | 96.48% |

End-to-end on 2D 8×8 images, with a coding layer followed by a linear classifier:
* PyTorch, DCDL 1-8-16: 97.59% test accuracy.
* PyTorch, DCTL with two layers of 3×3 kernels: 96.67%.
* Keras (`model.fit`), DCDL 1-8-16: 97.96%.

## Notes

* **Kernel size and filter count are tied in DCTL.** The number of filters is K = C·∏k, because each T_ℓ
  must be square for log det. For example, 3×3 grey images give 9 filters, 3×3 RGB gives 27, and 3×3×3
  volumes give 27.
* **The paper's closed-form T-update needs two corrections** if you implement it yourself: the constant
  is 4λ, not 2λ, and T^{[i]} in eq. (17) must be transposed. This package does not use that update.
* **XLA.** The TensorFlow backend avoids three XLA limitations: the step-size bound uses real `eigvalsh` instead of
  complex SVD (unsupported by XLA); log|det T| is computed from a QR factorisation (XLA has no `slogdet` kernel in
  TensorFlow ≤ 2.21); and its gradient is the exact T⁻ᵀ (TensorFlow's `slogdet` gradient is accurate only to ~10⁻⁷
  under XLA, even in float64). Tested on TensorFlow 2.21 and 2.22.
* **GPU tests.** `DCL_TEST_DEVICE=cuda` runs the PyTorch suites on the GPU (random test data is drawn on CPU,
  so the instances are identical on every device). `notebooks/deepconvlearn_gpu_check.ipynb` runs the full GPU
  release check on Colab.
* **Using PyTorch and TensorFlow in one process.** TensorFlow ≤ 2.21 and PyTorch's Triton both bundle LLVM; if
  TensorFlow is loaded first, the first PyTorch optimiser step aborts the process ("Option ... registered more than
  once"). This is independent of this package (neither backend imports the other framework); keep the two
  frameworks in separate processes when training with PyTorch optimisers.
* **Solver accuracy.** `n_iter` and `tol` control how accurate the codes are. Danskin and implicit
  gradients are exact at the exact minimiser; for training, 50–200 iterations are typical.

## Citation

If you use this toolbox, please cite the DCTL paper (also in [`CITATION.cff`](CITATION.cff)):

```bibtex
@inproceedings{maggu2020dctl,
  title     = {Deep Convolutional Transform Learning},
  author    = {Maggu, Jyoti and Majumdar, Angshul and Chouzenoux, Emilie and Chierchia, Giovanni},
  booktitle = {Neural Information Processing (ICONIP 2020)},
  series    = {Communications in Computer and Information Science},
  volume    = {1333},
  pages     = {300--307},
  publisher = {Springer},
  year      = {2020},
  doi       = {10.1007/978-3-030-63823-8_35}
}
```
