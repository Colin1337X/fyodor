"""Optional CPU checks of an installed training provider, one per process.

    python -B backend/tests/training_provider.py pytorch
    python -B backend/tests/training_provider.py tensorflow

No corpus, checkpoints, GPU or model files are needed. Missing frameworks
fail this explicit test and remain optional for the native C build.
"""

import argparse
import importlib
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2", TF_ENABLE_ONEDNN_OPTS="0")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import runner


def reference(c, w, x, y):
    """Double-precision forward pass using complex rotations and prefix slices."""
    n = len(x)
    heads = c["heads"]
    width = c["dimension"] // heads
    copies = heads // c["kv_heads"]
    angles = np.outer(np.arange(n), c["rope"] ** (-np.arange(0, width, 2) / width))
    phase = np.exp(1j * angles)[:, None, :]

    def rotate(rows):
        pairs = rows.reshape(n, -1, width // 2, 2)
        rotated = (pairs[..., 0] + 1j * pairs[..., 1]) * phase
        return np.stack([rotated.real, rotated.imag], axis=-1).reshape(rows.shape)

    def rms(t, scale):
        return t * scale / np.sqrt(np.mean(t * t, axis=-1, keepdims=True) + c["eps"])

    hidden = w["token_embd.weight"][x]
    for i in range(c["layers"]):
        prefix = f"blk.{i}."
        norm = rms(hidden, w[prefix + "attn_norm.weight"])

        def head_rows(name):
            return (norm @ w[prefix + name + ".weight"].T).reshape(n, -1, width)

        q, k, v = rotate(head_rows("attn_q")), rotate(head_rows("attn_k")), head_rows("attn_v")
        attention = np.empty_like(q)
        for t in range(n):
            for h in range(heads):
                group = h // copies
                logits = k[:t + 1, group] @ q[t, h] / np.sqrt(width)
                probs = np.exp(logits - logits.max())
                attention[t, h] = (probs / probs.sum()) @ v[:t + 1, group]
        hidden += attention.reshape(n, -1) @ w[prefix + "attn_output.weight"].T
        norm = rms(hidden, w[prefix + "ffn_norm.weight"])
        gate = norm @ w[prefix + "ffn_gate.weight"].T
        up = norm @ w[prefix + "ffn_up.weight"].T
        hidden += ((gate / (1.0 + np.exp(-gate))) * up) @ w[prefix + "ffn_down.weight"].T
    logits = rms(hidden, w["output_norm.weight"]) @ w["output.weight"].T
    return np.mean(np.logaddexp.reduce(logits, axis=1) - logits[np.arange(n), y])


def verify(Trainer, kv_heads):
    rng = np.random.default_rng(504)
    c = dict(dimension=16, ff=24, heads=4, kv_heads=kv_heads, layers=2, context=6,
             eps=1e-5, rope=10000.0)
    params = {key: rng.normal(1 if len(shape)==1 else 0, 0.08, shape).astype(np.float32)
              for key, shape in runner.shapes(c).items()}
    doubles = {key: value.astype(np.float64) for key, value in params.items()}
    x = np.array([1, 8, 3, 258, 8, 42], dtype=np.int64)
    y = np.array([8, 3, 258, 8, 42, 55], dtype=np.int64)
    trainer = Trainer(c, params, 1)
    expected = reference(c, doubles, x, y)
    loss, grads = trainer.step(x, y, True)
    np.testing.assert_allclose(loss, expected, rtol=2e-6)
    assert grads.keys() == params.keys()

    # Check the derivative in a fixed direction for every parameter,
    # including the gradient sum at repeated token 8 in the embedding.
    eps = 1e-5
    for key, tensor in doubles.items():
        grad = grads[key]
        assert grad.shape == tensor.shape and grad.dtype == np.float32
        assert np.isfinite(grad).all()
        direction = rng.choice([-1.0, 1.0], size=tensor.shape)
        plus = reference(c, {**doubles, key: tensor + eps * direction}, x, y)
        minus = reference(c, {**doubles, key: tensor - eps * direction}, x, y)
        np.testing.assert_allclose(np.sum(grad * direction), (plus-minus)/(2*eps),
                                   rtol=2e-3, atol=5e-5, err_msg=key)

    def evaluate(ids, labels):
        value, unused = trainer.step(ids, labels, False)
        assert unused is None
        return value

    # Changing only label zero isolates the first prediction. Future
    # tokens may not affect that prediction, even in a longer sequence.
    alternate = y.copy()
    alternate[0] = 215
    full = evaluate(x, y)
    np.testing.assert_allclose(full, expected, rtol=2e-6)
    delta = len(x) * (full - evaluate(x, alternate))
    prefix_delta = evaluate(x[:1], y[:1]) - evaluate(x[:1], alternate[:1])
    np.testing.assert_allclose(delta, prefix_delta, atol=1e-5)

    # A second step must not accumulate the first one's gradients.
    _, again = trainer.step(x, y, True)
    for key in params:
        np.testing.assert_allclose(again[key], grads[key], rtol=1e-5, atol=1e-7)
    updated = {key: array - np.float32(0.01) * grads[key] for key, array in params.items()}
    trainer.load(updated)
    after = evaluate(x, y)
    updated64 = {key: value.astype(np.float64) for key, value in updated.items()}
    np.testing.assert_allclose(after, reference(c, updated64, x, y), rtol=2e-6)
    assert after < full
    trainer.load(params)
    np.testing.assert_allclose(evaluate(x, y), full, rtol=2e-6)

    for ids, labels in [(x[:0], y[:0]), (x, y[1:]), (np.append(x, 1), np.append(y, 1)),
                        (x, y - 300), (x + runner.VOCAB, y)]:
        try:
            trainer.step(ids, labels, False)
        except ValueError:
            continue
        raise AssertionError("Invalid training inputs accepted")
    print(f"kv_heads={kv_heads}, loss={loss:.7f}, updated={after:.7f}, "
          f"{len(params)} tensor derivatives and causal prefixes checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=runner.PROVIDERS)
    provider = parser.parse_args().provider
    module = importlib.import_module(runner.PROVIDERS[provider] + "_backend")
    for count in (1, 2, 4):
        verify(module.Trainer, count)
