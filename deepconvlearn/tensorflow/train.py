"""Unsupervised training helper (TensorFlow)."""
import tensorflow as tf
import keras


def _batches(data):
    for b in data:
        yield b[0] if isinstance(b, (list, tuple)) else b


def fit_unsupervised(layer, data, epochs=10, lr=1e-2, optimizer=None, cosine=True, min_lr_ratio=1e-3,
                     n_iter=None, verbose=False, jit=True):
    """Minimise Phi(weights) = mean_batches min_Z F(weights, Z) with Adam (Danskin gradients).

    data: a tf.data.Dataset or any re-iterable of arrays / (x, ...) tuples, channels-last.
    Returns the list of per-epoch mean objectives.
    """
    steps_per_epoch = sum(1 for _ in _batches(data))
    total = max(1, epochs * steps_per_epoch)
    if optimizer is None:
        sched = keras.optimizers.schedules.CosineDecay(lr, decay_steps=total, alpha=min_lr_ratio) if cosine else lr
        optimizer = keras.optimizers.Adam(learning_rate=sched)

    def step(x):
        with tf.GradientTape() as tape:
            loss = layer.unsupervised_loss(x, n_iter=n_iter)
        grads = tape.gradient(loss, layer.trainable_variables)
        optimizer.apply_gradients(zip(grads, layer.trainable_variables))
        return loss

    step_fn = tf.function(step, reduce_retracing=True) if jit else step
    history = []
    for ep in range(epochs):
        tot, n = 0.0, 0
        for x in _batches(data):
            x = tf.convert_to_tensor(x, dtype=layer.compute_dtype)
            tot += float(step_fn(x))
            n += 1
        history.append(tot / max(n, 1))
        if verbose:
            print(f"epoch {ep + 1}/{epochs}  objective {history[-1]:.6f}")
    return history
