"""End-to-end: a 2D DCDL (or DCTL) layer inside a classifier, trained by cross-entropy through the sparse codes
(implicit differentiation), optionally plus the unsupervised objective as a regulariser. PyTorch.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from deepconvlearn.torch import DCDL, DCTL

p = argparse.ArgumentParser()
p.add_argument("--model", default="dcdl", choices=["dcdl", "dctl"])
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--alpha", type=float, default=0.1, help="weight of the unsupervised objective")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

torch.manual_seed(0)
d = load_digits()
x = (d.images / 16.0).astype(np.float32)[:, None]                       # (N, 1, 8, 8)
xtr, xte, ytr, yte = train_test_split(x, d.target, test_size=0.3, random_state=0, stratify=d.target)
Xtr, Xte = torch.tensor(xtr).to(args.device), torch.tensor(xte).to(args.device)
Ytr, Yte = torch.tensor(ytr).to(args.device), torch.tensor(yte).to(args.device)

if args.model == "dcdl":
    coder = DCDL(channels=[1, 8, 16], kernel_size=3, dim=2, beta=1e-2, eps=1e-3, n_iter=60)
    feat = 16 * 64
else:
    coder = DCTL(in_channels=1, kernel_size=3, n_layers=2, dim=2, lam=1e-2, mu=1e-3, beta=1e-3, n_iter=60)
    feat = 9 * 64


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.coder = coder
        self.head = nn.Linear(feat, 10)

    def forward(self, x):
        return self.head(self.coder(x).flatten(1))


net = Net().to(args.device)
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for ep in range(args.epochs):
    perm = torch.randperm(len(Xtr), device=args.device)
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i + 128]
        xb, yb = Xtr[idx], Ytr[idx]
        Z = net.coder(xb, return_all=True)                              # codes with implicit gradients
        logits = net.head(Z[-1].flatten(1))
        loss = nn.functional.cross_entropy(logits, yb)
        if args.alpha:
            loss = loss + args.alpha * net.coder.objective(xb, [z.detach() for z in Z])   # Danskin term
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (net(Xte).argmax(1) == Yte).float().mean().item()
    print(f"epoch {ep + 1:2d}  loss {loss.item():.4f}  test acc {100 * acc:.2f}%")
