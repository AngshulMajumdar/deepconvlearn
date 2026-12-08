"""Unsupervised training helper (PyTorch)."""
import math

import torch


def _batches(data):
    for b in data:
        yield b[0] if isinstance(b, (list, tuple)) else b


def fit_unsupervised(layer, data, epochs=10, lr=1e-2, optimizer=None, cosine=True, min_lr_ratio=1e-3,
                     device=None, n_iter=None, verbose=False):
    """Minimise Phi(params) = mean_batches min_Z F(params, Z) with Adam (Danskin gradients).

    data: an iterable of tensors or (x, ...) tuples, re-iterable once per epoch (e.g. a DataLoader).
    Returns the list of per-epoch mean objectives.
    """
    if device is not None:
        layer.to(device)
    dev = next(layer.parameters()).device
    opt = optimizer or torch.optim.Adam(layer.parameters(), lr=lr)
    steps_per_epoch = sum(1 for _ in _batches(data))
    total = max(1, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))) \
        if cosine else None
    history = []
    for ep in range(epochs):
        tot = torch.zeros((), device=dev)
        n = 0
        for x in _batches(data):
            x = x.to(dev)
            loss = layer.unsupervised_loss(x, n_iter=n_iter)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot += loss.detach()
            n += 1
        history.append(float(tot / max(n, 1)))
        if verbose:
            print(f"epoch {ep + 1}/{epochs}  objective {history[-1]:.6f}")
    return history
