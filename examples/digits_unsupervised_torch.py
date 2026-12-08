"""Unsupervised DCTL and DCDL features on sklearn digits (PyTorch), evaluated with an SVM per layer.

Signals: flattened 8x8 digits as 1D signals of length 64 (as in the DCTL paper's 1D setting); 70/30 split.
Training uses minibatch Adam on Phi(params) = min_Z F(params, Z) (Danskin); test codes are computed with the
learned parameters only (inductive).
"""
import argparse
import time

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from deepconvlearn.torch import DCDL, DCTL, fit_unsupervised

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--n_iter", type=int, default=100)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

torch.manual_seed(0)
d = load_digits()
x = (d.data / 16.0).astype(np.float32)
xtr, xte, ytr, yte = train_test_split(x, d.target, test_size=0.3, random_state=0, stratify=d.target)
Xtr = torch.tensor(xtr).unsqueeze(1).to(args.device)
Xte = torch.tensor(xte).unsqueeze(1).to(args.device)
loader = torch.utils.data.DataLoader(Xtr, batch_size=args.batch, shuffle=True)


def svm_acc(ftr, fte):
    return make_pipeline(StandardScaler(), SVC(C=10)).fit(ftr, ytr).score(fte, yte)


print(f"raw pixels: SVM {100 * svm_acc(xtr, xte):.2f}%")
models = {
    "DCTL": DCTL(in_channels=1, kernel_size=8, n_layers=3, dim=1, lam=1e-2, mu=1e-3, beta=1e-3, n_iter=args.n_iter),
    "DCDL": DCDL(channels=[1, 8, 8, 8], kernel_size=7, dim=1, beta=1e-2, eps=1e-3, n_iter=args.n_iter),
}
for name, layer in models.items():
    layer.to(args.device)
    t0 = time.time()
    hist = fit_unsupervised(layer, loader, epochs=args.epochs, lr=args.lr)
    print(f"{name}: trained {time.time() - t0:.0f}s, objective {hist[0]:.4f} -> {hist[-1]:.4f}")
    Ztr = layer.encode(Xtr, n_iter=500, return_all=True)
    Zte = layer.encode(Xte, n_iter=500, return_all=True)
    for l, (a, b) in enumerate(zip(Ztr, Zte)):
        acc = svm_acc(a.flatten(1).cpu().numpy(), b.flatten(1).cpu().numpy())
        print(f"  layer {l + 1}: SVM {100 * acc:.2f}%   nonzero {float((b > 0).float().mean()):.2f}")
