"""Build local candidate workloads from pinned public llama.cpp blobs. No inference.

python -B scripts/prepare_decode_suite.py --root BUILD --model MODEL.gguf
Use --suite BUILD/heldout in qualify_decode.py. Keep these inputs away from
tuning. Public source text does not establish absence from model training.
"""
import argparse
import ctypes as c
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from qualify_decode import CASES, EXE, ROOT, digest, encode, ids_hash, save, workload


# By-value ABI of llama_model_params at the pinned control. Never call this
# against a different revision. Load vocabulary only, without an inference context.
class Params(c.Structure):
    _fields_ = [(key, c.c_void_p) for key in ("devices", "overrides")] + [
        (key, c.c_int32) for key in ("gpu_layers", "split", "load", "lazy", "gpu")
    ] + [(key, c.c_void_p) for key in ("tensor_split", "callback", "userdata", "kv")] + [
        (key, c.c_bool) for key in ("vocab_only", "check", "extra", "no_host", "no_alloc", "mtp")
    ]


class Vocab:
    def __init__(self, root, model):
        suffix = ".dll" if EXE else ".dylib" if sys.platform == "darwin" else ".so"
        self.lib = lib = c.CDLL(str(root / "stock/bin" / ("libllama" + suffix)))
        ptr, num, flag = c.c_void_p, c.c_int32, c.c_bool
        lib.llama_model_default_params.restype = Params
        lib.llama_model_load_from_file.argtypes = [c.c_char_p, Params]
        lib.llama_model_load_from_file.restype = ptr
        lib.llama_model_get_vocab.argtypes = [ptr]
        lib.llama_model_get_vocab.restype = ptr
        lib.llama_model_free.argtypes = [ptr]
        lib.llama_model_free.restype = None
        lib.llama_tokenize.argtypes = lib.llama_detokenize.argtypes = [ptr, ptr, num, ptr, num, flag, flag]
        self.quiet = c.CFUNCTYPE(None, c.c_int, ptr, ptr)(lambda *_: None)
        lib.llama_log_set.argtypes = [ptr, ptr]
        lib.llama_log_set.restype = None
        lib.llama_log_set(self.quiet, None)
        params = lib.llama_model_default_params()
        params.vocab_only = True
        params.gpu_layers = 0
        self.model = lib.llama_model_load_from_file(str(model).encode(), params)
        if not self.model:
            lib.llama_log_set(None, None)
            raise ValueError("Stock vocabulary load failed")
        self.vocab = lib.llama_model_get_vocab(self.model)

    def close(self):
        self.lib.llama_model_free(self.model)
        self.lib.llama_log_set(None, None)

    def tokenize(self, text, bos=False):
        data = text.encode()
        out = (c.c_int32 * (len(data) + 8))()
        n = self.lib.llama_tokenize(self.vocab, data, len(data), out, len(out), bos, True)
        if n < 0:
            raise ValueError("Stock tokenization failed")
        return out[:n]

    def decode(self, tokens):
        ids = (c.c_int32 * len(tokens))(*tokens)
        out = c.create_string_buffer(4 * 1024 * 1024)
        n = self.lib.llama_detokenize(self.vocab, ids, len(ids), out, len(out), False, True)
        if n < 0:
            raise ValueError("Stock detokenization failed")
        return out.raw[:n].decode()


def sources(control, base, name):
    def git(*args, data=None):
        return subprocess.check_output(["git", "--no-replace-objects", "-C", control, *args], input=data)

    if git("rev-parse", "HEAD").decode().strip() != base or git("status", "--porcelain"):
        raise ValueError("Expected a clean pinned stock checkout")
    scope = {"prose": ["docs"], "code": ["src"], "retrieval": ["examples", "tools"]}[name]
    names = git("ls-tree", "-r", "--name-only", base, "--", *scope).decode().splitlines()
    if name == "code":
        names = [p for p in names if re.fullmatch(r"src/llama-(context|graph|kv-cache|sampler)\.cpp", p)]
    else:
        names = [p for p in names if p.endswith(".md")]
    query = "".join(f"{base}:{p}\n" for p in names)
    # Consume only the pinned blobs, never working-tree text or local examples.
    blobs = BytesIO(git("cat-file", "--batch", data=query.encode()))
    pieces = []
    for path in names:
        info = blobs.readline().split()
        if len(info) != 3 or info[1] != b"blob":
            raise ValueError(f"Expected a public text blob for {path}")
        text = blobs.read(int(info[2])).decode()
        if blobs.read(1) != b"\n":
            raise ValueError(f"Truncated Git blob for {path}")
        if name == "prose":
            text = re.sub(r"(?ms)^ *```.*?^ *```[ \t]*$", "", text)
        pieces.extend(line for line in text.splitlines()
                      if "<|" not in line and "|>" not in line and "\0" not in line)
        pieces.append("")
    return "\n".join(pieces)


def build(v, suite, name, base, source):
    # Each case consumes a fresh, contiguous interval from its category.
    raw = v.tokenize(source)
    for size, depth in ((512, 10), (32768, 50), (65536, 90)):
        extra = {}
        header = "Read the following excerpt.\n\n"
        if name == "prose":
            question = "Summarize the technical guidance and explain its main tradeoffs."
        elif name == "code":
            question = "Explain how this implementation works and identify its main invariants."
        else:
            key = f"Orchid-{size}"
            value = hashlib.sha256((base + key).encode()).hexdigest()[:12]
            question = f"What is the inventory code for {key}? Return only the code."
            offset = round(depth * size / 100)
            cut = offset - len(v.tokenize("<|turn>user\n" + header, True)) - 1
            header += v.decode(raw[:cut]) + f"\n\n{key} inventory code: {value}\n\n"
            raw = raw[cut:]
            extra.update(target_percent=depth, key_token=offset)
        tail = "\n\n" + question
        path = suite / f"{name}-{size}.txt"
        n = size - len(v.tokenize("<|turn>user\n" + header + tail + "<turn|>\n<|turn>model\n", True))
        # Token merges at the seams can change length. Adjust only the amount
        # of source text and recount through the real qualification wrapper.
        for _ in range(8):
            if n <= 0 or n > len(raw):
                raise ValueError(f"{path.name}: insufficient distinct source ({len(raw)} of {n})")
            path.write_bytes((header + v.decode(raw[:n]) + tail).encode())
            text = workload(suite, name, size)
            tokens = v.tokenize(text, True)
            if len(tokens) == size:
                break
            n += size - len(tokens)
        else:
            raise ValueError(f"{path.name}: cannot match exact length")
        if len(set(tokens)) < 80 or len({tuple(tokens[i:i+32]) for i in range(0, size, 32)}) < size//40:
            raise ValueError(f"{path.name}: insufficient diversity")
        if name == "retrieval":
            prefix = v.tokenize(text.partition(key)[0], True)
            if text.count(key) != 2 or text.count(value) != 1 or prefix != tokens[:offset]:
                raise ValueError(f"{path.name}: ambiguous or misplaced lookup key")
        raw = raw[n:]
        yield path, text, tokens, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Bootstrap build directory")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="New directory (default ROOT/heldout)")
    args = parser.parse_args()
    root, model = args.root.resolve(), args.model.resolve()
    out = args.out or root / "heldout"
    if out.exists():
        parser.error("Choose an unused output directory")
    pin = json.loads((ROOT / "integration/llama/manifest.json").read_text(encoding="utf-8"))
    record = json.loads((root / "integration.json").read_text(encoding="utf-8"))
    base = pin["base"]
    if base != "0c4e8c850d34eaa7e6db4760ed764a3ade667f28" or record["base"] != base:
        parser.error("Stock revision differs from the pinned tokenizer ABI")
    manifest = dict(base=base, upstream=pin["upstream"], cases={})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        suite = Path(temp) / "heldout"
        suite.mkdir()
        v = Vocab(root, model)
        try:
            for name in CASES:
                source = sources(record["control"], base, name)
                for path, text, tokens, extra in build(v, suite, name, base, source):
                    print(f"Checking {path.name}", flush=True)
                    for folder in ("stock/bin", "fork/bin", "c23"):
                        if encode(root / folder / ("fyodor-trial" + EXE), model, text) != tokens:
                            raise ValueError(f"{path.name}: {folder} tokenizer mismatch")
                    manifest["cases"][path.name] = dict(tokens=len(tokens), ids_sha256=ids_hash(tokens),
                                                         body_sha256=digest(path), **extra)
        finally:
            v.close()
        save(suite / "manifest.json", manifest)
        suite.rename(out)
    print(f"Verified nine candidate inputs in {out}")


if __name__ == "__main__":
    main()
