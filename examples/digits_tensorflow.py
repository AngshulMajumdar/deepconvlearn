"""TensorFlow / Keras: (1) unsupervised DCDL features + SVM, (2) end-to-end keras.Model with a DCDL layer."""
import numpy as np
import tensorflow as tf
import keras
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from deepconvlearn.tensorflow import DCDL, fit_unsupervised

d = load_digits()
x = (d.data / 16.0).astype(np.float32)
xtr, xte, ytr, yte = train_test_split(x, d.target, test_size=0.3, random_state=0, stratify=d.target)

# (1) unsupervised, 1D signals, channels-last (B, 64, 1)
Xtr, Xte = xtr[..., None], xte[..., None]
layer = DCDL(channels=[1, 8, 8, 8], kernel_size=7, dim=1, beta=1e-2, eps=1e-3, n_iter=100, seed=0)
data = tf.data.Dataset.from_tensor_slices(Xtr).shuffle(2000, seed=0).batch(128)
hist = fit_unsupervised(layer, data, epochs=30, lr=1e-2)
print(f"DCDL objective {hist[0]:.4f} -> {hist[-1]:.4f}")
Ztr = layer.encode(Xtr, n_iter=500, return_all=True)
Zte = layer.encode(Xte, n_iter=500, return_all=True)
for l, (a, b) in enumerate(zip(Ztr, Zte)):
    acc = make_pipeline(StandardScaler(), SVC(C=10)).fit(a.numpy().reshape(len(a), -1), ytr) \
        .score(b.numpy().reshape(len(b), -1), yte)
    print(f"  layer {l + 1}: SVM {100 * acc:.2f}%")

# (2) end-to-end, 2D images (B, 8, 8, 1)
inp = keras.Input((8, 8, 1))
z = DCDL(channels=[1, 8, 16], kernel_size=3, dim=2, beta=1e-2, eps=1e-3, n_iter=60, seed=0)(inp)
out = keras.layers.Dense(10)(keras.layers.Flatten()(z))
model = keras.Model(inp, out)
model.compile(optimizer=keras.optimizers.Adam(1e-2),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.fit(xtr.reshape(-1, 8, 8, 1), ytr, epochs=15, batch_size=128, verbose=0)
print("end-to-end test accuracy: %.2f%%" % (100 * model.evaluate(xte.reshape(-1, 8, 8, 1), yte, verbose=0)[1]))
