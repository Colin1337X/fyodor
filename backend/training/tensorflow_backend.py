"""TensorFlow 2 dense LLaMA and Gemma 4 training on CPU or CUDA."""

import math

import numpy as np
import tensorflow as tf


def _configure(compute, threads, memory_mib):
    # Pools and the logical GPU budget must be set before creating any tensors.
    if threads:
        pools = tf.config.threading
        if pools.get_intra_op_parallelism_threads() != threads:
            pools.set_intra_op_parallelism_threads(threads)
        if pools.get_inter_op_parallelism_threads() != 1:
            pools.set_inter_op_parallelism_threads(1)
    if compute == "cpu":
        return "/CPU:0"
    if compute != "cuda":
        raise ValueError("TensorFlow compute must be cpu or cuda.")
    if memory_mib <= 0:
        raise ValueError("A positive CUDA memory budget is required.")
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus or not tf.test.is_built_with_cuda():
        raise RuntimeError("TensorFlow CUDA requires a CUDA-enabled TensorFlow build and a visible NVIDIA GPU.")
    tf.config.experimental.enable_tensor_float_32_execution(False)
    budget = [tf.config.LogicalDeviceConfiguration(memory_limit=memory_mib)]
    if tf.config.get_logical_device_configuration(gpus[0]) != budget:
        tf.config.set_logical_device_configuration(gpus[0], budget)
    return "/GPU:0"


class Trainer:
    """Keep weights, accumulated gradients and AdamW state on the selected device."""

    def __init__(self, config, weights, threads, compute="cpu", device_memory_mib=1024):
        self.dim = config["dimension"]
        self.layers = config["layers"]
        self.context = config["context"]
        self.eps = float(config["eps"])
        gemma = config.get("gemma") or {}
        self.gemma = bool(gemma)
        self.ple = gemma.get("ple", 0)
        self.softcap = gemma.get("softcap", 0.0)
        self.lora_scale = float(config.get("lora_scale", 2.0))
        self.vocab = weights["token_embd.weight"].shape[0]

        self.device = _configure(compute, threads, device_memory_mib)
        self.device_name = "CPU"
        if compute == "cuda":
            gpu = tf.config.list_physical_devices("GPU")[0]
            self.device_name = tf.config.experimental.get_device_details(gpu).get("device_name", "GPU:0")
        trainable = set(config.get("trainable", weights))
        if not trainable or not trainable <= weights.keys():
            raise ValueError("Invalid trainable tensor list.")
        lora = config.get("lora", {})
        for name, (a, b) in lora.items():
            if name not in weights or name in trainable or not {a, b} <= trainable:
                raise ValueError(f"Expected a frozen base projection and trainable adapter for {name}.")
        with tf.device(self.device):
            self.blocks = self._blocks(config, gemma)
            self.weights = {
                name: tf.Variable(array, dtype=tf.float32, trainable=name in trainable, name=name)
                for name, array in weights.items()
            }
            if compute == "cuda" and any("GPU:0" not in w.device for w in self.weights.values()):
                raise RuntimeError("TensorFlow failed to place decoder weights on GPU:0.")
            self.trainable = {k: w for k, w in self.weights.items() if w.trainable}
            self.adapters = {k: (self.trainable[a], self.trainable[b]) for k, (a, b) in lora.items()}

        # The two signatures accept unequal completion lengths and short final
        # corpus windows without retracing a decoder for each sequence length.
        ids = tf.TensorSpec([None], tf.int64)
        seq = (ids, ids, tf.TensorSpec([None], tf.bool))
        scalar = tf.TensorSpec([], tf.float32)
        self._evaluate, self._train = {}, {}
        for dpo, args in ((False, (seq,)), (True, (seq, seq, tf.TensorSpec([], tf.float64), scalar))):
            self._evaluate[dpo] = tf.function(self._loss, input_signature=args, autograph=False)
            self._train[dpo] = tf.function(self._gradients, input_signature=(scalar, *args), autograph=False)
        self._base_nll = self._evaluate[False]
        if self.adapters:
            self._base_nll = tf.function(lambda s: self._nll(s, reference=True),
                                         input_signature=(seq,), autograph=False)
        self._add = tf.function(lambda a, b: {k: a[k] + b[k] for k in a}, autograph=False)
        self._apply = None

    def _blocks(self, config, gemma):
        if self.gemma or "blocks" in config:
            # Native import resolves global/local RoPE factors and KV sharing.
            return [(b["heads"], b["kv_heads"], b["head_dimension"], b["sliding_window"],
                     b["kv_source"], tf.constant(b["frequencies"], dtype=tf.float32))
                    for b in (gemma or config)["blocks"]]
        heads, kv_heads = config["heads"], config["kv_heads"]
        if (heads < 1 or kv_heads < 1 or heads % kv_heads
                or self.dim < 1 or self.dim % (2 * heads)):
            raise ValueError("Expected a dense LLaMA decoder with even head width and valid KV groups.")
        width = self.dim // heads
        exponent = tf.range(0, width, 2, dtype=tf.float32) / width
        freq = tf.pow(float(config["rope"]), -exponent)
        return [(heads, kv_heads, width, 0, i, freq) for i in range(self.layers)]

    def load(self, weights):
        if not weights or not weights.keys() <= self.trainable.keys():
            raise ValueError("TensorFlow parameter names do not match this decoder.")
        for name, array in weights.items():
            if tuple(self.trainable[name].shape) != array.shape:
                raise ValueError(f"TensorFlow parameter shape changed for {name}.")
        with tf.device(self.device):
            for name, array in weights.items():
                self.trainable[name].assign(array, read_value=False)

    def memory(self):
        if self.device == "/CPU:0":
            return 0, 0
        info = tf.config.experimental.get_memory_info("GPU:0")
        return info["current"], info["peak"]

    def optimizer(self, m, v, step, lr):
        for group in (m, v):
            if (group.keys() != self.trainable.keys()
                    or any(group[k].shape != tuple(w.shape) for k, w in self.trainable.items())):
                raise ValueError("TensorFlow AdamW state does not match the trainable tensors.")
        if not 0 < lr <= 1 or step < 0:
            raise ValueError("Invalid TensorFlow AdamW settings.")
        self._step, self._lr = step, lr
        with tf.device(self.device):
            self._m, self._v = ({k: tf.Variable(value, dtype=tf.float32, trainable=False)
                                 for k, value in group.items()} for group in (m, v))
        self._apply = tf.function(self._adamw, autograph=False)

    def state(self):
        if self._apply is None:
            raise RuntimeError("Initialize the TensorFlow optimizer before reading state.")
        return tuple({k: value.numpy() for k, value in group.items()}
                     for group in (self.trainable, self._m, self._v))

    def _adamw(self, gradients, correction1, correction2):
        # Clip once per complete batch, then apply decoupled decay. Stage and
        # check every candidate before committing any parameter or moment.
        clipped, norm = tf.clip_by_global_norm([gradients[k] for k in self.trainable], 1.0)
        updates = []
        for (name, w), g in zip(self.trainable.items(), clipped):
            m = 0.9 * self._m[name] + 0.1 * g
            v = 0.999 * self._v[name] + 0.001 * tf.square(g)
            delta = (m / correction1) / (tf.sqrt(v / correction2) + 1e-8)
            updates.extend(((w, w * (1 - self._lr * 0.01) - self._lr * delta),
                            (self._m[name], m), (self._v[name], v)))
        finite = tf.reduce_all([tf.reduce_all(tf.math.is_finite(value)) for _, value in updates])
        check = tf.debugging.assert_equal(finite, True, message="Non-finite TensorFlow AdamW update")
        with tf.control_dependencies([check]):
            changes = [variable.assign(value, read_value=False) for variable, value in updates]
        with tf.control_dependencies(changes):
            return tf.identity(norm)

    def _rms(self, x, scale=None):
        mean_square = tf.reduce_mean(tf.square(x), axis=-1, keepdims=True)
        normalized = x * tf.math.rsqrt(mean_square + self.eps)
        return normalized if scale is None else normalized * scale

    def _rotary(self, x, cos, sin):
        # Gemma pairs the two halves, LLaMA pairs adjacent channels.
        if self.gemma:
            a, b = tf.split(x, 2, axis=-1)
            return tf.concat([a * cos - b * sin, b * cos + a * sin], axis=-1)
        a, b = x[..., ::2], x[..., 1::2]
        rotated = tf.stack([a * cos - b * sin, b * cos + a * sin], axis=-1)
        return tf.reshape(rotated, tf.shape(x))

    def _forward(self, ids, reference=False):
        n = tf.shape(ids)[0]
        positions = tf.range(n)
        offsets = positions[:, None] - positions[None, :]
        causal = offsets >= 0
        weights = self.weights

        def linear(x, name):
            # GGUF matrices and both LoRA factors are [output, input].
            value = tf.matmul(x, weights[name], transpose_b=True)
            if not reference and name in self.adapters:
                a, b = self.adapters[name]
                low = tf.matmul(x, a, transpose_b=True)
                value += self.lora_scale * tf.matmul(low, b, transpose_b=True)
            return value

        hidden = tf.gather(weights["token_embd.weight"], ids)
        if self.gemma:
            hidden *= math.sqrt(self.dim)
        if self.ple:
            projection = linear(hidden, "per_layer_model_proj.weight") / math.sqrt(self.dim)
            projection = self._rms(tf.reshape(projection, [n, self.layers, self.ple]),
                                   weights["per_layer_proj_norm.weight"])
            identity = tf.gather(weights["per_layer_token_embd.weight"], ids)
            identity = tf.reshape(identity, [n, self.layers, self.ple]) * math.sqrt(self.ple)
            per_layer = (projection + identity) * math.sqrt(0.5)

        # Shared KV readers reuse differentiable tensors before head expansion.
        # Gradients from every reader flow back to the same source projection.
        cache = {}
        for layer, (heads, kv_heads, width, window, source, freq) in enumerate(self.blocks):
            key = f"blk.{layer}."

            def project(x, name):
                return linear(x, key + name + ".weight")

            angles = tf.cast(positions[:, None, None], tf.float32) * freq
            cos, sin = tf.cos(angles), tf.sin(angles)
            norm = self._rms(hidden, weights[key + "attn_norm.weight"])
            q = tf.reshape(project(norm, "attn_q"), [n, heads, width])
            if self.gemma:
                q = self._rms(q, weights[key + "attn_q_norm.weight"])
            q = self._rotary(q, cos, sin)
            if source == layer:
                k = tf.reshape(project(norm, "attn_k"), [n, kv_heads, width])
                if self.gemma and not window and key + "attn_v.weight" not in weights:
                    v = k
                else:
                    v = tf.reshape(project(norm, "attn_v"), [n, kv_heads, width])
                if self.gemma:
                    k = self._rms(k, weights[key + "attn_k_norm.weight"])
                    v = self._rms(v)
                cache[layer] = self._rotary(k, cos, sin), v
            k, v = cache[source]
            if heads != kv_heads:
                k = tf.repeat(k, heads // kv_heads, axis=1)
                v = tf.repeat(v, heads // kv_heads, axis=1)
            q, k, v = (tf.transpose(t, [1, 0, 2]) for t in (q, k, v))
            logits = tf.matmul(q, k, transpose_b=True)
            if not self.gemma:
                logits *= 1.0 / math.sqrt(width)
            allowed = causal & (offsets < window) if window else causal
            probabilities = tf.nn.softmax(tf.where(allowed, logits, -math.inf), axis=-1)
            attention = tf.matmul(probabilities, v)
            mixed = tf.reshape(tf.transpose(attention, [1, 0, 2]), [n, heads * width])
            branch = project(mixed, "attn_output")
            if self.gemma:
                branch = self._rms(branch, weights[key + "post_attention_norm.weight"])
            hidden += branch
            norm = self._rms(hidden, weights[key + "ffn_norm.weight"])
            gate = project(norm, "ffn_gate")
            gate = tf.nn.gelu(gate, approximate=True) if self.gemma else tf.nn.silu(gate)
            branch = project(gate * project(norm, "ffn_up"), "ffn_down")
            if self.gemma:
                branch = self._rms(branch, weights[key + "post_ffw_norm.weight"])
            hidden += branch
            if self.ple:
                gate = tf.nn.gelu(project(hidden, "inp_gate"), approximate=True)
                branch = project(gate * per_layer[:, layer, :], "proj")
                hidden += self._rms(branch, weights[key + "post_norm.weight"])
            if key + "layer_output_scale.weight" in weights:
                hidden *= weights[key + "layer_output_scale.weight"]

        norm = self._rms(hidden, weights["output_norm.weight"])
        output = "output.weight" if "output.weight" in weights else "token_embd.weight"
        logits = linear(norm, output)
        return self.softcap * tf.tanh(logits / self.softcap) if self.softcap else logits

    def _sequence(self, sequence):
        x, y, mask = sequence
        x, y = np.asarray(x), np.asarray(y)
        mask = np.ones_like(y, dtype=bool) if mask is None else np.asarray(mask)
        if (x.ndim != 1 or y.shape != x.shape or mask.shape != x.shape
                or not 1 <= len(x) <= self.context or x.dtype.kind not in "iu"
                or y.dtype.kind not in "iu" or not np.all((mask == 0) | (mask == 1))):
            raise ValueError("Expected paired token vectors and a binary mask within the decoder context.")
        mask = mask.astype(bool, copy=False)
        if not mask.any():
            raise ValueError("Loss has no unmasked labels.")
        # An ignored label may contain e.g. -100. Keep invalid IDs out of the
        # sparse CE kernel, whose out-of-range behavior differs on CPU and GPU.
        labels = np.where(mask, y, 0)
        if min(x.min(), labels.min()) < 0 or max(x.max(), labels.max()) >= self.vocab:
            raise ValueError("Invalid token ID.")
        return x.astype(np.int64, copy=False), labels.astype(np.int64, copy=False), mask

    def _nll(self, sequence, reference=False):
        x, y, mask = sequence
        losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=self._forward(x, reference))
        return tf.reduce_sum(tf.where(mask, losses, 0.0))

    def _loss(self, chosen, rejected=None, reference=None, beta=None):
        chosen_nll = self._nll(chosen)
        if rejected is None:
            return chosen_nll
        # DPO compares summed completion log probabilities, including when
        # the two completions have different numbers of supervised tokens.
        diff = tf.cast(self._nll(rejected), tf.float64) - tf.cast(chosen_nll, tf.float64)
        margin = tf.cast(beta, tf.float64) * (diff - reference)
        return tf.cast(tf.nn.softplus(-margin), tf.float32)

    def _gradients(self, scale, chosen, rejected=None, reference=None, beta=None):
        with tf.GradientTape() as tape:
            loss = self._loss(chosen, rejected, reference, beta) * scale
        gradients = tape.gradient(loss, self.trainable)
        # Densifying IndexedSlices sums repeated embedding rows before clipping.
        return loss, {name: tf.convert_to_tensor(grad) for name, grad in gradients.items()}

    @staticmethod
    def _value(loss):
        value = float(loss.numpy())
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite TensorFlow loss.")
        return value

    def reference(self, chosen, rejected):
        with tf.device(self.device):
            a = self._base_nll(self._sequence(chosen))
            b = self._base_nll(self._sequence(rejected))
        return self._value(b) - self._value(a)

    def batch(self, records, beta, train):
        if not records:
            raise ValueError("Empty TensorFlow batch.")
        if train and self._apply is None:
            raise RuntimeError("Initialize the TensorFlow optimizer before training.")
        dpo = records[0][1] is not None
        if dpo and (not math.isfinite(beta) or beta <= 0):
            raise ValueError("Invalid DPO beta.")
        inputs, units = [], 0
        for chosen, rejected, reference in records:
            if dpo != (rejected is not None):
                raise ValueError("A batch must contain either sequences or preference pairs.")
            sequence = self._sequence(chosen)
            if dpo:
                if not math.isfinite(reference):
                    raise ValueError("Invalid DPO reference.")
                inputs.append((sequence, self._sequence(rejected), np.float64(reference), np.float32(beta)))
                units += 1
            else:
                inputs.append((sequence,))
                units += np.count_nonzero(sequence[2])
        scale = np.float32(1.0 / units)
        with tf.device(self.device):
            total, gradients = 0.0, None
            for args in inputs:
                if train:
                    loss, partial = self._train[dpo](scale, *args)
                    gradients = partial if gradients is None else self._add(gradients, partial)
                    total += loss
                else:
                    total += self._evaluate[dpo](*args) * scale
            value = self._value(total)
            if not train:
                return value, 0.0
            step = self._step + 1
            norm = self._apply(gradients, np.float32(1.0 - 0.9**step), np.float32(1.0 - 0.999**step))
            # Reading the norm waits for the parameter assignments on CUDA.
            norm = float(norm.numpy())
            self._step = step
            return value, norm

    def step(self, x, y, train):
        """Single-sequence diagnostic API returning host gradients without AdamW."""
        sequence = self._sequence((x, y, np.ones_like(y, dtype=bool)))
        scale = np.float32(1.0 / len(x))
        with tf.device(self.device):
            if train:
                loss, gradients = self._train[False](scale, sequence)
                return self._value(loss), {name: grad.numpy() for name, grad in gradients.items()}
            return self._value(self._evaluate[False](sequence) * scale), None
