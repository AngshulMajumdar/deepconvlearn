"""Framework-independent helpers (no numpy / torch / tensorflow imports)."""


def as_tuple(k, dim, name="kernel_size"):
    """Normalise an int or a length-`dim` sequence to a tuple of `dim` positive ints."""
    if isinstance(k, int):
        k = (k,) * dim
    k = tuple(int(v) for v in k)
    if len(k) != dim or any(v < 1 for v in k):
        raise ValueError(f"{name} must be a positive int or a sequence of {dim} positive ints, got {k}")
    return k


def same_pads(k):
    """'same' padding (lo, hi) per spatial dim for a stride-1 correlation with kernel size k (even sizes allowed)."""
    return tuple((v // 2, v - 1 - v // 2) for v in k)


def per_layer(value, n_layers, name):
    """Broadcast a scalar to a list of `n_layers` floats, or validate a list."""
    if isinstance(value, (int, float)):
        return [float(value)] * n_layers
    value = [float(v) for v in value]
    if len(value) != n_layers:
        raise ValueError(f"{name} must be a scalar or a list of {n_layers} values, got {len(value)}")
    return value


def check_dim(dim):
    if dim not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2 or 3, got {dim}")
    return dim


def prod(xs):
    out = 1
    for v in xs:
        out *= v
    return out
