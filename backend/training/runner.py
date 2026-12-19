"""Train a native Fyodor decoder using PyTorch or TensorFlow, on CPU or CUDA."""
import argparse
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import time
import traceback
import zipfile

PROVIDERS = {"pytorch": "torch", "tensorflow": "tensorflow"}
VOCAB = 259
HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent / ("fyodor-train-bridge.exe" if os.name == "nt" else "fyodor-train-bridge")
WSL_CONFIG = HERE / "tensorflow-wsl.json"
METRICS = ("step,loss,tokens,forward_ms,backward_ms,optimizer_ms,step_ms,tokens_per_second,"
           "graph_bytes,microbatches,loss_units,cpu_threads,validation_loss,eval_ms,eval_tokens,"
           "eval_units,compute,timing_source,preparation_ms,gradient_norm,device_used_bytes,"
           "device_peak_bytes,device_capacity_bytes,learning_rate,backend").split(",")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def provider_path(name):
    return Path(__file__).resolve().with_name(PROVIDERS[name] + "_backend.py")


def backends():
    numpy = importlib.util.find_spec("numpy") is not None
    return dict(native=True, **{name: numpy and BRIDGE.is_file() and provider_path(name).is_file()
                               and importlib.util.find_spec(module) is not None
                               for name, module in PROVIDERS.items()})


def arguments(argv=None):
    p = argparse.ArgumentParser(prog="fyodor-train", allow_abbrev=False, description=__doc__)
    p.add_argument("--backend", choices=PROVIDERS, required=True)
    p.add_argument("--mode", choices=["pretrain", "cpt", "sft", "dpo"], default="pretrain")
    p.add_argument("--compute", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--base", type=Path)
    for key in ("data", "output", "eval-data", "checkpoint", "resume", "metrics"):
        p.add_argument("--" + key, type=Path, required=key in ("data", "output"))
    for key, default in (("steps",100),("accumulate",1),("threads",0),("seed",42),("context",None),
                         ("dimension",64),("ff",128),("layers",2),("heads",4),("kv-heads",2),
                         ("memory-mib",None),("eval-every",None),("eval-records",None),
                         ("control-stdin",0),("device-memory-mib",None),("rank",None)):
        p.add_argument("--"+key, type=int, default=default)
    p.add_argument("--qlora", action="store_true", help="Keep the GGUF base packed and export a LoRA adapter")
    p.add_argument("--qlora-gpu-mib", type=int, help="VRAM for frozen GGUF weights, within the device memory budget")
    p.add_argument("--qlora-cpu-mib", type=int, help="Host RAM for remaining frozen GGUF weights")
    p.add_argument("--qlora-recompute", choices=("on","off"), help="Checkpoint Gemma activations by block")
    p.add_argument("--lr", type=float)
    p.add_argument("--beta", type=float, default=.1)
    a = p.parse_args(argv)
    check(bool(a.base) == (a.mode != "pretrain"), "Supply --base only for cpt, sft and dpo")
    if a.context is None:
        a.context = 96 if a.qlora else 256
    if a.rank is None:
        a.rank = (4 if a.qlora else 8) if a.base else 0
    if a.device_memory_mib is None:
        a.device_memory_mib = 12288 if a.qlora else 1024
    if a.memory_mib is None:
        a.memory_mib = 4096 if a.qlora else 256
    if a.qlora:
        check(a.backend=="pytorch" and a.compute=="cuda" and a.base and a.rank>0,
              "QLoRA needs --backend pytorch --compute cuda, a quantized --base and a positive rank")
        if a.qlora_gpu_mib is None:
            a.qlora_gpu_mib = min(7168, a.device_memory_mib*3//4)
        if a.qlora_cpu_mib is None:
            a.qlora_cpu_mib = 12288
        check(0 <= a.qlora_gpu_mib < a.device_memory_mib and 0 <= a.qlora_cpu_mib <= 1048576,
              "Reserve space for activations and adapters within --device-memory-mib")
    else:
        check(a.qlora_gpu_mib is None and a.qlora_cpu_mib is None and a.qlora_recompute is None,
              "Packed training options require --qlora")
    check(0 <= a.rank <= 256 and (a.base or not a.rank), "Use rank 0 for pretraining and 0..256 with a base")
    check(math.isfinite(a.beta) and a.beta > 0 and a.device_memory_mib > 0, "Invalid beta or device budget")
    check(1 <= a.steps <= 10**8 and 1 <= a.accumulate <= 1024 and 0 <= a.threads <= 64
          and a.control_stdin in (0,1) and 0 <= a.seed < 2**64, "Invalid steps, accumulation, threads, control or seed")
    check(2 <= a.context <= 65536 and 1 <= a.layers <= 128 and 2 <= a.dimension <= 16384
          and 1 <= a.ff <= 65536 and 1 <= a.kv_heads <= a.heads <= a.dimension
          and a.heads % a.kv_heads == 0 and a.dimension % (2*a.heads) == 0,
          "Expected even head width, head count divisible by KV heads and valid decoder dimensions")
    check(1 <= a.memory_mib <= 65536 and (a.lr is None or 0 < a.lr <= 1), "Invalid memory budget or learning rate")
    check(a.eval_data or (a.eval_records is None and a.eval_every is None), "Evaluation options require --eval-data")
    a.eval_records = 0 if a.eval_records is None else a.eval_records
    a.eval_every = 10 if a.eval_every is None else a.eval_every
    check(a.eval_every > 0 and a.eval_records >= 0, "Invalid evaluation schedule")
    check(a.output.suffix.lower() == ".gguf", "Expected a .gguf output")
    for path in (a.checkpoint, a.resume):
        check(not path or path.suffix.lower() == ".npz", "Python checkpoints require .npz")
    outputs = [p.resolve() for p in (a.output, a.checkpoint, a.metrics) if p]
    check(len(set(outputs)) == len(outputs) and all(not p.exists() and p.parent.is_dir() for p in outputs),
          "Use distinct, new output files in existing directories")
    return a


def shapes(c):
    d, f = c["dimension"], c["ff"]
    k = d // c["heads"] * c["kv_heads"]
    result = {"token_embd.weight": (VOCAB,d), "output_norm.weight": (d,), "output.weight": (VOCAB,d)}
    for i in range(c["layers"]):
        for key, shape in (("attn_norm",(d,)), ("attn_q",(d,d)), ("attn_k",(k,d)), ("attn_v",(k,d)),
                           ("attn_output",(d,d)), ("ffn_norm",(d,)), ("ffn_gate",(f,d)),
                           ("ffn_up",(f,d)), ("ffn_down",(d,f))):
            result[f"blk.{i}.{key}.weight"] = shape
    return result


@contextmanager
def exclusive(path):
    out = path.open("xb")
    try:
        with out:
            yield out
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def restore(path, identity, specs, legacy=None):
    # Only accept our uncompressed numeric arrays. Bound each header and payload
    # before loading it and never deserialize a pickled object.
    expected = {group+name+".npy": math.prod(shape)*4+512
                for group in ("w.","m.","v.") for name,shape in specs.items()}
    expected["metadata.npy"] = 4096
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        check(len(entries)==len(expected) and set(archive.namelist())==set(expected)
              and all(i.compress_type==zipfile.ZIP_STORED and i.file_size<=expected[i.filename]
                      for i in entries), "Checkpoint contents differ from decoder")
        def array(key):
            buf = io.BytesIO(archive.read(key+".npy"))
            check(np.lib.format.read_magic(buf)==(1,0), "Unexpected NumPy array format")
            shape,fortran,dtype = np.lib.format.read_array_header_1_0(buf, max_header_size=512)
            if key=="metadata":
                check(len(shape)==1 and dtype==np.uint8, "Invalid checkpoint metadata")
            else:
                check(shape==specs[key[2:]] and dtype==np.float32, "Invalid checkpoint tensor "+key)
            payload = buf.read()
            check(not fortran and len(payload)==math.prod(shape)*dtype.itemsize, "Invalid checkpoint shape")
            return np.frombuffer(payload,dtype=dtype).reshape(shape).copy()
        raw = array("metadata")
        check(raw.dtype==np.uint8 and raw.ndim==1, "Invalid checkpoint metadata")
        info = json.loads(raw.tobytes())
        check((info["identity"]==identity or (legacy and info["identity"]==legacy)) and type(info["step"]) is int and 0<=info["step"]<=10**12 and
              0<info["lr"]<=1, "Checkpoint requires matching corpus, configuration and accumulation")
        def tensors(prefix):
            result = {}
            for name,shape in specs.items():
                a = array(prefix+name)
                check(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all()
                      and (prefix!="v." or (a>=0).all()), "Invalid checkpoint tensor "+name)
                result[name] = a
            return result
        return info["step"],info["lr"],tensors("w."),tensors("m."),tensors("v.")


def stop_requested(enabled):
    if not enabled:
        return False
    if os.name == "nt":
        import ctypes
        import msvcrt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(0))
        count = ctypes.c_uint32()
        if not kernel.PeekNamedPipe(handle,None,0,None,ctypes.byref(count),None):
            if ctypes.get_last_error() in (109,232,233):
                return True
            raise ValueError("--control-stdin requires a pipe on stdin")
        if not count.value:
            return False
    else:
        import select
        import stat
        check(stat.S_ISFIFO(os.fstat(0).st_mode), "--control-stdin requires a pipe on stdin")
        if not select.select([0],[],[],0)[0]:
            return False
    value = os.read(0,128)
    return not value or b"S" in value


def runtime(backend, compute, threads):
    global np
    if compute == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif backend == "pytorch" and (HERE/"cuda-torch"/"torch").is_dir():
        sys.path.insert(0, str(HERE/"cuda-torch"))
    os.environ.update(TF_CPP_MIN_LOG_LEVEL="2", OMP_NUM_THREADS=str(threads),
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS=str(threads), TF_ENABLE_ONEDNN_OPTS="0")
    import numpy as np
    spec = importlib.util.spec_from_file_location("fyodor_provider", provider_path(backend))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Dataset:
    """Read native tokenizer output lazily. Each SFT mask is a prefix length."""
    def __init__(self, path, mode, context, engine, stopping, limit=0):
        self.data = np.memmap(path, dtype="<u4", mode="r")
        self.context = context
        self.records = []
        self.corpus = mode in ("pretrain", "cpt")
        self.preference = mode == "dpo"
        if self.corpus:
            check(len(self.data) >= 4 and self.data[0] == len(self.data)-2, "Invalid corpus")
            self.count = (len(self.data)-3+context-1)//context
            return
        pos = 0
        while pos < len(self.data) and (not limit or len(self.records)<limit):
            if stopping():
                break
            start = pos
            for _ in range(2 if self.preference else 1):
                n, masked = map(int, self.data[pos:pos+2])
                check(0 <= masked < n-1 <= context and pos+2+n <= len(self.data), "Invalid training record")
                pos += 2+n
            # Reference log probabilities always use the original base, even
            # when the policy and AdamW moments will be restored below.
            reference = 0.
            if self.preference:
                chosen, rejected = self.pair(start)
                reference = engine.reference(chosen, rejected)
                check(math.isfinite(reference), "Non-finite reference score")
            self.records.append((start, reference))
        self.count = len(self.records)

    @staticmethod
    def sequence(tokens, masked=0):
        ids = tokens.astype(np.int64)
        mask = np.ones(len(ids)-1, dtype=np.int64)
        mask[:masked] = 0
        return ids[:-1], ids[1:], mask

    def pair(self, pos):
        def read(index):
            n, mask = map(int, self.data[index:index+2])
            return self.sequence(self.data[index+2:index+2+n], mask), index+2+n
        chosen, pos = read(pos)
        return chosen, read(pos)[0] if self.preference else None

    def __getitem__(self, i):
        if self.corpus:
            pos = 2+i*self.context
            return self.sequence(self.data[pos:pos+self.context+1]), None, 0.
        pos, reference = self.records[i]
        return (*self.pair(pos), reference)


def counts(records):
    tokens = sum(len(c[0])+(len(r[0]) if r else 0) for c, r, _ in records)
    units = sum(1 if r else int(c[2].sum()) for c, r, _ in records)
    return tokens, units


def read_model(work, a):
    c = json.loads((work/"model.json").read_text(encoding="utf-8"))
    info = c.pop("weights")
    trainable = {k:tuple(w["shape"]) for k,w in info.items() if w["trainable"]}
    elements = sum(map(math.prod, trainable.values()))
    size = sum(math.prod(w["shape"]) for w in info.values())
    ctx = c["context"]
    graph = 4*c["layers"]*ctx*(16*c["dimension"]+6*c["ff"]+6*c["heads"]*ctx)+16*ctx*c["vocab"]
    if a.mode == "dpo":
        graph *= 2
    # The dense graph estimate assumes fully expanded float32 matrices.
    # Packed training bounds transient CUDA tensors with the device allocator.
    check(max(elements*16,0 if a.qlora else graph) <= a.memory_mib*2**20,
          "Model or graph estimate exceeds --memory-mib")
    if a.qlora:
        check(c["rank"]==a.rank and trainable and all(k.endswith((".lora_a",".lora_b")) for k in trainable),
              "Expected only trainable low-rank factors")
        frozen = [w for w in info.values() if not w["trainable"]]
        check(any(w["type"] not in (0,1,30) for w in frozen), "Expected a quantized GGUF for --qlora")
        packed = sum(w["bytes"] for w in frozen)
        check(packed <= (a.qlora_gpu_mib+a.qlora_cpu_mib)*2**20,
              f"Frozen weights require {math.ceil(packed/2**20)} MiB of combined GPU and CPU storage")
        check(16*elements+min(packed,a.qlora_gpu_mib*2**20)<a.device_memory_mib*2**20,
              "Reduce --qlora-gpu-mib to leave space for adapter weights and AdamW")
    elif a.compute == "cuda":
        check(4*size+12*elements <= a.device_memory_mib*2**20, "Model and AdamW exceed --device-memory-mib")
    backing = {b:np.memmap(work/file, dtype="<f4", mode="c")
               for b,file in ((True,"params.bin"), (False,"frozen.bin"))
               if (b or not a.qlora) and (work/file).stat().st_size}
    weights = {}
    for key, meta in info.items():
        if a.qlora and not meta["trainable"]:
            continue
        offset = meta["offset"]//4
        shape = meta["shape"]
        weights[key] = backing[meta["trainable"]][offset:offset+math.prod(shape)].reshape(shape)
    lora = {key:(key+".lora_a",key+".lora_b") for key in info if key+".lora_a" in info}
    config = dict(c, eps=c["epsilon"], rope=c["rope_base"], trainable=list(trainable), lora=lora)
    if a.qlora:
        check(a.qlora_recompute!="on" or c["arch"]=="gemma4", "Block recomputation requires Gemma 4")
        config["qlora"] = dict(base=str(a.base.resolve()), info=info, gpu_mib=a.qlora_gpu_mib,
                               cpu_mib=a.qlora_cpu_mib, checkpoint_blocks=a.qlora_recompute=="on")
    if c["arch"] == "gemma4":
        config["gemma"] = c
    return config, weights, trainable, info


def train(a, work, remote=False):
    threads = a.threads or min(4,os.cpu_count() or 1)
    if a.qlora:
        sys.path.insert(0,str(HERE))
    module = runtime(a.backend, a.compute, threads)
    config, weights, specs, info = read_model(work, a)
    if a.qlora:
        print(f"loading=gguf-qlora layers={config['layers']} rank={a.rank} "
              f"gpu_cache_mib={a.qlora_gpu_mib} cpu_cache_mib={a.qlora_cpu_mib}",flush=True)
    engine = module.Trainer(config, weights, threads, a.compute, a.device_memory_mib)
    if a.qlora:
        a.base_hash = engine.base_sha256
        print("qlora_loaded="+json.dumps(engine.offload_stats(),sort_keys=True),flush=True)
    del weights
    ctx = config["context"]
    print(f"backend={a.backend} compute={a.compute} mode={a.mode} rank={a.rank} "
          f"parameters={sum(map(math.prod,specs.values()))} cpu_threads={threads} "
          f"device={engine.device_name} version={sys.modules[PROVIDERS[a.backend]].__version__}",flush=True)
    stopped = False

    def stopping():
        nonlocal stopped
        if not stopped and a.control_stdin:
            stopped = (work/"stop").is_file() if remote else stop_requested(True)
        return stopped

    data = Dataset(work/"data.bin", a.mode, ctx, engine, stopping)
    evaluation = Dataset(work/"eval.bin", a.mode, ctx, engine, stopping, a.eval_records) if a.eval_data else None
    lr, step = a.lr or (.00003 if a.qlora else .001), 0
    if a.resume or a.checkpoint:
        identity = dict(schema=2, model=fingerprint(work/"model.json"), data=fingerprint(work/"data.bin"),
                        seed=a.seed, accumulate=a.accumulate, mode=a.mode, beta=a.beta if data.preference else None,
                        base=a.base_hash, raw_data=a.data_hash)
        # Preserve byte-model checkpoints made before the native initializer.
        if a.resume:
            legacy = None
            if a.mode == "pretrain":
                keys = ("dimension","ff","layers","heads","kv_heads","context","eps","rope")
                legacy = dict(schema=1,config={k:config[k] for k in keys},data=a.data_hash,
                              seed=a.seed,accumulate=a.accumulate)
                legacy["config"]["eps"] = 1e-5  # v1 serialized the Python float before rounding to float32.
            step, lr, saved, m, v = restore(a.resume, identity, specs, legacy)
            check(a.lr is None or lr==a.lr,"Checkpoint learning rate mismatch")
            engine.load(saved)
            del saved
    if not a.resume:
        m,v = ({k:np.zeros(s,np.float32) for k,s in specs.items()} for _ in range(2))
    engine.optimizer(m,v,step,lr)
    del m,v
    final = step+a.steps

    def evaluate():
        n = min(evaluation.count,a.eval_records or evaluation.count)
        total,units,tokens = 0.,0,0
        start = time.perf_counter()
        for i in range(n):
            if stopping():
                return None
            records = [evaluation[i]]
            t,u = counts(records)
            loss,_ = engine.batch(records,a.beta,False)
            check(math.isfinite(loss),"Non-finite validation loss")
            total += loss*u
            units += u
            tokens += t
        loss = total/units
        duration = (time.perf_counter()-start)*1000
        print(f"eval_step={step} validation_loss={loss:.9g} eval_tokens={tokens} "
              f"eval_units={units} eval_records={n} eval_ms={duration:.3f}",flush=True)
        return dict(validation_loss=loss,eval_ms=duration,eval_tokens=tokens,eval_units=units)

    with (a.metrics.open("x",encoding="utf-8",newline="") if a.metrics else nullcontext()) as metrics:
        if metrics:
            csvout = csv.DictWriter(metrics,fieldnames=METRICS)
            csvout.writeheader()
            metrics.flush()
        if evaluation and not stopping():
            evaluate()
        while step < final and not stopping():
            begin = time.perf_counter()
            records = [data[(step*a.accumulate+i)%data.count] for i in range(a.accumulate)]
            tokens,units = counts(records)
            loss,norm = engine.batch(records,a.beta,True)
            elapsed = time.perf_counter()-begin
            check(math.isfinite(loss) and math.isfinite(norm), "Non-finite training result")
            step += 1
            used,peak = engine.memory()
            rate = tokens/elapsed
            row = dict(step=step, loss=loss, tokens=tokens, step_ms=elapsed*1000,
                       tokens_per_second=rate, microbatches=a.accumulate, loss_units=units, cpu_threads=threads,
                       gradient_norm=norm, compute=a.compute, timing_source=a.compute+"_wall", learning_rate=lr,
                       device_used_bytes=used, device_peak_bytes=peak, backend=a.backend,
                       device_capacity_bytes=a.device_memory_mib*2**20 if a.compute=="cuda" else 0)
            print(f"step={step} loss={loss:.7f} tokens_per_second={rate:.3f} microbatches={a.accumulate} "
                  f"cpu_threads={threads} compute={a.compute} backend={a.backend} gradient_norm={norm:.8g} "
                  f"device_used_bytes={used} device_peak_bytes={peak} learning_rate={lr:.9g}",flush=True)
            if evaluation and (step % a.eval_every==0 or step==final):
                row.update(evaluate() or {})
            if metrics:
                csvout.writerow(row)
                metrics.flush()
        if stopped:
            print(f"stopping step={step} saving_outputs=1",flush=True)
    if a.qlora:
        print("qlora_final="+json.dumps(engine.offload_stats(),sort_keys=True),flush=True)
    weights,m,v = engine.state()
    with (work/"params.bin").open("r+b") as f:
        for k, w in weights.items():
            check(w.shape==specs[k] and np.isfinite(w).all(),"Invalid updated weight "+k)
            f.seek(info[k]["offset"])
            w.astype("<f4",copy=False).tofile(f)
    if a.checkpoint:
        metadata = json.dumps(dict(identity=identity,step=step,lr=lr,backend=a.backend)).encode()
        arrays = {group+k:w for group,tensors in (("w.",weights),("m.",m),("v.",v)) for k,w in tensors.items()}
        with exclusive(a.checkpoint) as f:
            np.savez(f,metadata=np.frombuffer(metadata,dtype=np.uint8),**arrays)


def wsl_path(path):
    path = path.resolve()
    check(len(path.drive)==2 and path.drive[1]==":", "WSL runtime needs local drive paths")
    return "/mnt/"+path.drive[0].lower()+path.as_posix()[2:]


def wsl_command(*args):
    runtime = json.loads(WSL_CONFIG.read_text(encoding="utf-8"))
    prefix = Path(os.environ["SystemRoot"])/"System32"/"wsl.exe"
    return [prefix,"--distribution",runtime["distribution"],"--cd","/","--exec",
            runtime["launcher"],"-I","-B","-u","-X","utf8",wsl_path(Path(__file__)),*args]


def uses_wsl(backend):
    return os.name=="nt" and backend=="tensorflow" and WSL_CONFIG.is_file()


def run_worker(a, work):
    if a.compute!="cuda" or not uses_wsl(a.backend):
        return train(a, work)
    # The native process owns tokenizer and GGUF I/O. The Linux process sees
    # only the training buffers, checkpoint paths and metrics for this run.
    job = {k:wsl_path(v) if isinstance(v,Path) else v for k,v in vars(a).items()
           if k not in ("data","output","base","eval_data")}
    job["eval_data"] = bool(a.eval_data)
    (work/"job.json").write_text(json.dumps(job), encoding="utf-8")
    with subprocess.Popen(wsl_command("--worker",wsl_path(work)),stdin=subprocess.DEVNULL) as worker:
        while worker.poll() is None:
            if stop_requested(a.control_stdin):
                (work/"stop").touch()
                break
            time.sleep(.05)
        check(worker.wait()==0, "TensorFlow WSL CUDA worker failed")


def run(a):
    check(BRIDGE.is_file(),f"Missing native training bridge at {BRIDGE}")
    # Match native argument values even when the Python defaults are used.
    options = []
    for key in ("data","output","base","eval_data","compute","mode","rank","context","seed","dimension",
                "ff","layers","heads","kv_heads","memory_mib","device_memory_mib","threads","beta"):
        value = getattr(a,key)
        if value is not None:
            options.extend(["--"+key.replace("_","-"), str(value)])
    a.data_hash = fingerprint(a.data) if a.resume or a.checkpoint else None
    a.base_hash = fingerprint(a.base) if a.base and not a.qlora and (a.resume or a.checkpoint) else None
    suffix = "-qlora" if a.qlora else ""
    with tempfile.TemporaryDirectory(prefix="fyodor-",dir=os.environ.get("FYODOR_TRAIN_TMP")) as temp:
        work = Path(temp).resolve()
        subprocess.run([BRIDGE,"prepare"+suffix,work,*options],check=True)
        try:
            run_worker(a,work)
        except BaseException as error:
            # Release mapped files held by failed framework calls before
            # removing the job directory on Windows. Preserve the real error.
            traceback.clear_frames(error.__traceback__)
            raise
        subprocess.run([BRIDGE,"export"+suffix,work,*options],check=True)
    if a.qlora:
        print("artifact=gguf-lora-adapter requires_original_base=1",flush=True)
    print(f"exported={a.output}",flush=True)


def capabilities(backend):
    cpu = backends()[backend]
    if uses_wsl(backend):
        result = subprocess.run(wsl_command("--probe"),stdout=subprocess.PIPE)
        return dict(cpu=cpu,cuda=result.returncode==0 and result.stdout.strip()==b"true")
    cuda = False
    try:
        module = runtime(backend,"cuda",1)
        if backend == "pytorch":
            t = module.torch
            cuda = t.cuda.is_available() and (t.ones((1,1),device="cuda") @ t.ones((1,1),device="cuda")).item()==1.
        elif module.tf.config.list_physical_devices("GPU"):
            tf = module.tf
            tf.config.experimental.set_memory_growth(tf.config.list_physical_devices("GPU")[0],True)
            with tf.device("/GPU:0"):
                x = tf.matmul(tf.ones((1,1)),tf.ones((1,1)))
                cuda = "GPU:" in x.device and float(x.numpy()[0,0])==1.
    except (ImportError,RuntimeError,ValueError,OSError) as error:
        print(str(error),file=sys.stderr)
    return dict(cpu=cpu,cuda=cuda)


def main():
    args = sys.argv[1:]
    if args==["--backends"]:
        print(json.dumps(backends()))
    elif args==["--probe"]:
        print(json.dumps(capabilities("tensorflow")["cuda"]))
    elif len(args)==2 and args[0]=="--worker":
        work = Path(args[1])
        job = json.loads((work/"job.json").read_text(encoding="utf-8"))
        for key in ("metrics","resume","checkpoint"):
            if job[key]:
                job[key] = Path(job[key])
        train(argparse.Namespace(**job), work, remote=True)
    elif len(args)==3 and args[0]=="--backend" and args[1] in PROVIDERS and args[2]=="--capabilities":
        print(json.dumps(capabilities(args[1])))
    else:
        run(arguments())


if __name__=="__main__":
    try:
        main()
    except (ValueError,RuntimeError,ImportError,ArithmeticError,OSError,EOFError,zipfile.BadZipFile,
            KeyError,TypeError,subprocess.CalledProcessError) as error:
        print(f"training failed: {error}",file=sys.stderr)
        sys.exit(1)
