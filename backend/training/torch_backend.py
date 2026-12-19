"""Fyodor's dense decoder and training objectives in PyTorch, on CPU or CUDA.

GGUF matrices use [out, in] orientation. Model, gradients and AdamW state stay
on the selected device between calls. Only diagnostics and checkpoints leave it.
"""

import math

import numpy as np
import torch
from torch.nn import functional as F


class Trainer:
    def __init__(self, config, weights, threads, compute="cpu", device_memory_mib=1024):
        if threads:
            torch.set_num_threads(threads)
        if compute not in ("cpu", "cuda"):
            raise ValueError("Expected cpu or cuda for PyTorch training.")
        self.device = torch.device("cuda:0" if compute == "cuda" else "cpu")
        self.device_name = "cpu"
        if compute == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch CUDA was requested but is unavailable in this environment.")
            if device_memory_mib <= 0:
                raise ValueError("A positive CUDA memory budget is required.")
            props = torch.cuda.get_device_properties(self.device)
            self.device_name = props.name
            fraction = min(1.0, device_memory_mib * 2**20 / props.total_memory)
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.set_float32_matmul_precision("highest")

        self.dim = config["dimension"]
        self.layers = config["layers"]
        self.context = config["context"]
        self.eps = config["eps"]
        qlora = config.get("qlora")
        self.base = None
        self.base_sha256 = None
        self.vocab = (qlora["info"]["token_embd.weight"]["shape"][0] if qlora else
                      weights["token_embd.weight"].shape[0])
        self.lora = config.get("lora", {})
        self.lora_scale = config.get("lora_scale", 2.0)
        trainable = set(config.get("trainable", weights))
        if not trainable or not trainable <= weights.keys():
            raise ValueError("Invalid PyTorch trainable parameter list.")
        if qlora and (not self.lora or trainable != set(weights)):
            raise ValueError("QLoRA requires adapter weights only.")
        for name, (a, b) in self.lora.items():
            if name not in (qlora["info"] if qlora else weights) or name in trainable or not {a, b} <= trainable:
                raise ValueError(f"Expected a frozen base projection and trainable adapter for {name}.")
        self.weights = {
            name: torch.tensor(array, device=self.device, dtype=torch.float32, requires_grad=name in trainable)
            for name, array in weights.items()
        }
        self.params = {name: p for name, p in self.weights.items() if p.requires_grad}
        if qlora:
            from qlora import PackedBase
            self.base = PackedBase(qlora, self.device)
            self.base_sha256 = self.base.base_sha256
            self.weights.update(self.base.vectors)
        self.opt = None
        self._configure_attention(config)
        self.checkpoint_blocks = bool(self.gemma and qlora and qlora.get("checkpoint_blocks", False))

    def offload_stats(self):
        if self.base is None:
            return {}
        return dict(self.base.stats, checkpoint_blocks=self.checkpoint_blocks,
                    adapter_parameters=sum(p.numel() for p in self.params.values()),
                    adapter_grad_tensors=sum(p.grad is not None for p in self.params.values()))

    def memory(self):
        if self.device.type == "cpu":
            return 0, 0
        return torch.cuda.memory_allocated(self.device), torch.cuda.max_memory_allocated(self.device)

    @torch.no_grad()
    def load(self, weights):
        if weights.keys() not in (self.params.keys(), self.weights.keys()):
            raise ValueError("PyTorch parameter names do not match this decoder.")
        for name, array in weights.items():
            if self.weights[name].shape != array.shape:
                raise ValueError(f"PyTorch parameter shape changed for {name}.")
        for name, array in weights.items():
            self.weights[name].copy_(torch.from_numpy(array))

    def optimizer(self, m, v, step, lr):
        if (m.keys() != self.params.keys() or v.keys() != self.params.keys()
                or step < 0 or not math.isfinite(lr) or lr <= 0):
            raise ValueError("Invalid AdamW parameters.")
        opt = torch.optim.AdamW(self.params.values(), lr=lr, betas=(0.9, 0.999),
                                eps=1e-8, weight_decay=0.01, fused=self.device.type == "cuda")
        for name, param in self.params.items():
            if m[name].shape != param.shape or v[name].shape != param.shape:
                raise ValueError(f"Invalid AdamW state shape for {name}.")
            opt.state[param] = {
                "step": torch.tensor(step, dtype=torch.float32, device=self.device),
                "exp_avg": torch.tensor(m[name], dtype=torch.float32, device=self.device),
                "exp_avg_sq": torch.tensor(v[name], dtype=torch.float32, device=self.device),
            }
        self.opt = opt

    def state(self):
        if self.opt is None:
            raise RuntimeError("Initialize the PyTorch optimizer before saving state.")

        def snapshot(field=None):
            return {name: (p if field is None else self.opt.state[p][field])
                    .detach().to("cpu", copy=True).numpy() for name, p in self.params.items()}

        return snapshot(), snapshot("exp_avg"), snapshot("exp_avg_sq")

    def _configure_attention(self, config):
        self.gemma = config.get("gemma")
        if self.gemma:
            # Retain only K/V pairs with later readers, through their last use.
            self.last_kv_reader = {b["kv_source"]: i for i, b in enumerate(self.gemma["blocks"])
                                   if b["kv_source"] != i}
            self.freq = [torch.tensor(block["frequencies"], dtype=torch.float32, device=self.device)
                         for block in self.gemma["blocks"]]
            return
        self.heads = config["heads"]
        self.kv_heads = config["kv_heads"]
        if (self.heads < 1 or self.kv_heads < 1 or self.heads % self.kv_heads
                or self.dim < 1 or self.dim % (2 * self.heads)):
            raise ValueError("Head width must be even and query heads must group evenly over KV heads.")
        self.width = self.dim // self.heads
        exponent = torch.arange(0, self.width, 2, device=self.device, dtype=torch.float32) / self.width
        self.freq = torch.pow(float(config["rope"]), -exponent)

    def _rms(self, x, name=None):
        result = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return result if name is None else result * self.weights[name]

    def _rotary(self, x, cos, sin):
        if self.gemma:
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)

    @staticmethod
    def _attention(q, k, v, scale, mask=None):
        # Each consecutive group of query heads shares one key and value.
        group = q.shape[1] // k.shape[1]
        if group != 1:
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
        attended = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask, is_causal=mask is None, scale=scale,
        )
        return attended.squeeze(0).transpose(0, 1).reshape(q.shape[0], -1)

    def _embedding(self, ids, name):
        if self.base is not None:
            return self.base.embedding(ids, name)
        return F.embedding(ids, self.weights[name])

    def _forward(self, ids, reference=False):
        n = ids.numel()
        weights = self.weights
        pos = torch.arange(n, device=self.device, dtype=torch.float32)

        def linear(x, name):
            base = self.base.linear(x, name) if self.base is not None else F.linear(x, weights[name])
            if reference or name not in self.lora:
                return base
            a, b = self.lora[name]
            return base + self.lora_scale * F.linear(F.linear(x, weights[a]), weights[b])

        if self.gemma:
            return self._forward_gemma(ids, pos, linear)

        angles = torch.outer(pos, self.freq).unsqueeze(1)
        cos, sin = angles.cos(), angles.sin()
        hidden = self._embedding(ids, "token_embd.weight")
        for layer in range(self.layers):
            key = f"blk.{layer}."
            norm = self._rms(hidden, key + "attn_norm.weight")
            q = linear(norm, key + "attn_q.weight").view(n, self.heads, self.width)
            k = linear(norm, key + "attn_k.weight").view(n, self.kv_heads, self.width)
            v = linear(norm, key + "attn_v.weight").view(n, self.kv_heads, self.width)
            mixed = self._attention(self._rotary(q, cos, sin), self._rotary(k, cos, sin),
                                    v, 1.0 / math.sqrt(self.width))
            hidden = hidden + linear(mixed, key + "attn_output.weight")
            norm = self._rms(hidden, key + "ffn_norm.weight")
            gate = F.silu(linear(norm, key + "ffn_gate.weight"))
            up = linear(norm, key + "ffn_up.weight")
            hidden = hidden + linear(gate * up, key + "ffn_down.weight")
        return linear(self._rms(hidden, "output_norm.weight"), "output.weight")

    def _forward_gemma(self, ids, pos, linear):
        """Dense Gemma 4 with native per-layer bindings and frequency factors."""
        model = self.gemma
        n = ids.numel()
        x = self._embedding(ids, model["token_embedding"]) * math.sqrt(self.dim)
        ple = model["ple"]
        if ple:
            projected = linear(x, model["ple_projection"]) / math.sqrt(self.dim)
            projected = self._rms(projected.view(n, self.layers, ple), model["ple_norm"])
            identity = self._embedding(ids, model["ple_embedding"])
            ple_input = (projected + identity.view(n, self.layers, ple) * math.sqrt(ple)) / math.sqrt(2)

        run = self._gemma_block
        if self.checkpoint_blocks and torch.is_grad_enabled():
            # Non-reentrant checkpoints work with frozen embedding inputs, and
            # preserve the adapter graph for autograd.grad as well as backward.
            from functools import partial
            from torch.utils.checkpoint import checkpoint
            run = partial(checkpoint, run, use_reentrant=False, preserve_rng_state=False)

        cache, masks = {}, {}
        for i, block in enumerate(model["blocks"]):
            window = block["sliding_window"]
            if 0 < window < n and window not in masks:
                masks[window] = torch.ones((n, n), device=self.device, dtype=torch.bool).tril_().triu_(1-window)
            source = block["kv_source"]
            shared = cache[source] if source != i else (None, None)
            # Keep mutable caches outside replay. Each block receives its
            # original tensors, including the source K/V and PLE input slice.
            x, produced = run(x, i, pos, linear, masks.get(window),
                              ple_input[:, i, :] if ple else None, *shared)
            if produced is not None:
                cache[i] = produced
            if self.last_kv_reader.get(source) == i:
                del cache[source]
        logits = linear(self._rms(x, model["output_norm"]), model["output"])
        cap = model["softcap"]
        return cap * torch.tanh(logits / cap) if cap > 0 else logits

    def _gemma_block(self, x, i, pos, linear, mask, ple_input, k, v):
        """One deterministic Gemma block, with no detached or mutated shared state."""
        block = self.gemma["blocks"][i]
        n = x.shape[0]
        width, heads, kv_heads = block["head_dimension"], block["heads"], block["kv_heads"]
        angles = torch.outer(pos, self.freq[i]).unsqueeze(1)
        cos, sin = angles.cos(), angles.sin()
        norm = self._rms(x, block["attention_norm"])
        q = linear(norm, block["query"]).view(n, heads, width)
        q = self._rotary(self._rms(q, block["query_norm"]), cos, sin)
        if k is None:
            raw_key = linear(norm, block["key"]).view(n, kv_heads, width)
            raw_value = (raw_key if block["value"] is None else
                         linear(norm, block["value"]).view(n, kv_heads, width))
            k = self._rotary(self._rms(raw_key, block["key_norm"]), cos, sin)
            v = self._rms(raw_value)
        mixed = self._attention(q, k, v, 1.0, mask)
        x = x + self._rms(linear(mixed, block["attention_output"]), block["attention_post_norm"])
        norm = self._rms(x, block["feed_forward_norm"])
        gate = F.gelu(linear(norm, block["feed_forward_gate"]), approximate="tanh")
        branch = linear(gate * linear(norm, block["feed_forward_up"]), block["feed_forward_down"])
        x = x + self._rms(branch, block["ffn_post_norm"])
        if ple_input is not None:
            gate = F.gelu(linear(x, block["ple_gate"]), approximate="tanh")
            branch = linear(gate * ple_input, block["ple_projection"])
            x = x + self._rms(branch, block["ple_norm"])
        if block["output_scale"] is not None:
            x = x * self.weights[block["output_scale"]]
        return x, (k, v) if i in self.last_kv_reader else None

    def _nll(self, seq, reference=False):
        x, y, mask = seq
        if x.ndim != 1 or y.shape != x.shape or not 1 <= len(x) <= self.context:
            raise ValueError("Expected paired nonempty token vectors within the decoder context.")
        if mask is not None:
            if (mask.shape != y.shape or not mask.any()
                    or not np.all((mask == 0) | (mask == 1))):
                raise ValueError("Expected a binary loss mask with at least one active label.")
        labels = y if mask is None else y[mask != 0]
        if min(x.min(), labels.min()) < 0 or max(x.max(), labels.max()) >= self.vocab:
            raise ValueError("Invalid token ID.")
        # Keep prompt positions visible to attention while masking their labels.
        if mask is not None:
            y = np.where(mask, y, -100)
        inputs = torch.tensor(x, device=self.device, dtype=torch.long)
        targets = torch.tensor(y, device=self.device, dtype=torch.long)
        logits = self._forward(inputs, reference)
        return F.cross_entropy(logits, targets, reduction="sum", ignore_index=-100)

    def _preference(self, chosen, rejected, reference=False):
        # Each NLL is the sum over the response. The DPO margin subtracts
        # log probabilities in double precision, matching the native trainer.
        chosen_nll = self._nll(chosen, reference)
        rejected_nll = self._nll(rejected, reference)
        return rejected_nll.double() - chosen_nll.double()

    @staticmethod
    def _scalar(value):
        result = value.item()
        if not math.isfinite(result):
            raise FloatingPointError("Non-finite PyTorch training value.")
        return result

    @torch.no_grad()
    def reference(self, chosen, rejected):
        """Evaluate the base model before loading a resumed policy."""
        return self._scalar(self._preference(chosen, rejected, reference=True))

    def batch(self, records, beta, train):
        """Accumulate one optimizer step, normalized by labels or preference pairs."""
        if not records:
            raise ValueError("Empty training batch.")
        dpo = records[0][1] is not None
        if any((r is not None) != dpo for _, r, _ in records):
            raise ValueError("Cannot mix token and preference objectives in a batch.")
        if dpo and (not math.isfinite(beta) or beta <= 0):
            raise ValueError("DPO beta must be finite and positive.")
        units = len(records) if dpo else sum(
            len(y) if mask is None else np.count_nonzero(mask) for (_, y, mask), _, _ in records)
        if train:
            if self.opt is None:
                raise RuntimeError("Initialize the PyTorch optimizer before training.")
            self.opt.zero_grad(set_to_none=True)

        total = torch.zeros((), dtype=torch.float64, device=self.device)
        with torch.set_grad_enabled(train):
            for chosen, rejected, baseline in records:
                if dpo:
                    if not math.isfinite(baseline):
                        raise ValueError("Invalid DPO reference log probability.")
                    margin = beta * (self._preference(chosen, rejected) - baseline)
                    loss = F.softplus(-margin)
                else:
                    loss = self._nll(chosen)
                total += loss.detach()
                # Backpropagate each microbatch immediately to bound activation memory.
                if train:
                    (loss / units).backward()

        value = self._scalar(total / units)
        if not train:
            return value, 0.0
        if any(p.grad is None for p in self.params.values()):
            raise RuntimeError("A PyTorch trainable parameter was unused by the decoder.")
        norm = torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        # Include optimizer execution in wall time, even with asynchronous CUDA kernels.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return value, self._scalar(norm)

    def step(self, x, y, train):
        """Single-sequence gradient probe used by the independent decoder checks."""
        with torch.set_grad_enabled(train):
            loss = self._nll((x, y, None)) / len(y)
            value = self._scalar(loss)
            if not train:
                return value, None
            gradients = torch.autograd.grad(loss, tuple(self.params.values()))
            return value, {name: grad.detach().cpu().numpy()
                           for name, grad in zip(self.params, gradients)}
