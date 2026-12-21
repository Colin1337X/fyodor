// Size a single-sequence, flash-attention Gemma 4 split without loading weights.
import fs from 'node:fs';
import { cli, options, check, sum, equal, clean_env, exec, stringify } from './bench_common.mjs';
export const MIB = 2 ** 20,
  CONTEXT = 66080,
  UBATCHES = [128, 256, 512, 1024],
  LAYERS = 60,
  WINDOW = 1024;
const SWA = Array.from({ length: LAYERS }, (_, i) => i % 6 !== 5);
const padded = (n, a = 256) => Math.ceil(n / a) * a;

export function tensor_index(data, fileBytes) {
  const types = { 0: [1, 4], 12: [256, 144], 14: [256, 210] };
  const format = [
    'UInt8',
    'Int8',
    'UInt16LE',
    'Int16LE',
    'UInt32LE',
    'Int32LE',
    'FloatLE',
    'UInt8',
    null,
    null,
    'BigUInt64LE',
    'BigInt64LE',
    'DoubleLE',
  ];
  const sizes = [1, 1, 2, 2, 4, 4, 4, 1, null, null, 8, 8, 8];
  let pos = 0;
  function skip(n) {
    const i = pos;
    check(
      Number.isSafeInteger(n) && n >= 0 && n <= data.length - pos,
      'GGUF metadata exceeds directory limit',
    );
    pos += n;
    return i;
  }
  function take(t) {
    check(format[t], 'Unexpected metadata type');
    const v = data['read' + format[t]](skip(sizes[t]));
    if (typeof v === 'bigint') check(Number.isSafeInteger(Number(v)), 'Out of range GGUF value');
    return t === 7 ? Boolean(v) : Number(v);
  }
  const u64 = () => take(10),
    u32 = () => take(4);
  const decoder = new TextDecoder('utf8', { fatal: true });
  function string() {
    const size = u64();
    check(size <= 1024, 'Invalid GGUF identifier');
    return decoder.decode(data.subarray(skip(size), pos));
  }
  function value(t, keep) {
    if (t === 8) return keep ? string() : skip(u64());
    if (t !== 9) return keep ? take(t) : skip(sizes[t]);
    const subtype = u32(),
      count = u64();
    check(count <= 2 ** 20 && (!keep || count <= LAYERS), 'Unexpected GGUF array length');
    if (subtype === 8 && !keep) {
      for (let n = 0; n < count; n++) skip(u64());
      return;
    }
    check(format[subtype], 'Unexpected GGUF array type');
    return keep ? Array.from({ length: count }, () => take(subtype)) : skip(sizes[subtype] * count);
  }
  check(data.toString('latin1', skip(4), pos) === 'GGUF' && u32() === 3, 'Expected GGUF v3');
  const count = u64(),
    fields = u64();
  check(count === 833 && fields <= 4096, 'Unexpected Gemma 4 31B directory size');
  const expected = {
    'general.architecture': 'gemma4',
    'general.alignment': 32,
    'gemma4.block_count': 60,
    'gemma4.embedding_length': 5376,
    'gemma4.feed_forward_length': 21504,
    'gemma4.attention.head_count': 32,
    'gemma4.attention.head_count_kv': SWA.map((local) => (local ? 16 : 4)),
    'gemma4.attention.shared_kv_layers': 0,
    'gemma4.attention.sliding_window': WINDOW,
    'gemma4.attention.sliding_window_pattern': SWA,
    'gemma4.attention.key_length': 512,
    'gemma4.attention.value_length': 512,
    'gemma4.attention.key_length_swa': 256,
    'gemma4.attention.value_length_swa': 256,
  };
  const meta = Object.create(null);
  for (let i = 0; i < fields; i++) {
    let key = string();
    check(!(key in meta), 'Duplicate GGUF metadata key');
    meta[key] = value(u32(), Object.hasOwn(expected, key));
  }
  meta['general.alignment'] ??= 32;
  for (const [key, wanted] of Object.entries(expected))
    check(equal(meta[key], wanted), 'Unsupported GGUF geometry at ' + key);
  const tensors = new Map(),
    bytes = { 0: 0, 12: 0, 14: 0 },
    spans = [];
  for (let i = 0; i < count; i++) {
    const key = string(),
      rank = u32();
    check(!tensors.has(key) && [1, 2].includes(rank), 'Duplicate or invalid tensor ' + key);
    const dims = Array.from({ length: rank }, u64),
      kind = u32(),
      offset = u64();
    check(
      types[kind] && dims.every((n) => n > 0) && dims[0] % types[kind][0] === 0,
      'Unsupported tensor ' + key,
    );
    const length = (dims[0] / types[kind][0]) * (dims[1] ?? 1) * types[kind][1];
    check(Number.isSafeInteger(length), 'Invalid tensor length');
    spans.push({ offset, length });
    bytes[kind] += length;
    tensors.set(key, { dims, length });
  }
  const start = padded(pos, 32);
  let end = 0;
  for (const { offset, length } of spans.sort((a, b) => a.offset - b.offset)) {
    check(
      offset === padded(end, 32) && start + offset + length <= fileBytes,
      'Invalid GGUF tensor extent',
    );
    end = offset + length;
  }
  return { tensors, bytes };
}
export function inventory(model) {
  const fd = fs.openSync(model, 'r');
  let size, header;
  try {
    size = fs.fstatSync(fd).size;
    header = Buffer.allocUnsafe(Math.min(size, 32 * MIB));
    for (let n = 0; n < header.length; ) {
      const k = fs.readSync(fd, header, n, header.length - n);
      check(k > 0, 'Truncated GGUF');
      n += k;
    }
  } finally {
    fs.closeSync(fd);
  }
  const { tensors, bytes } = tensor_index(header, size);
  function weight(name, ...dims) {
    const key = name + '.weight',
      entry = tensors.get(key);
    check(equal(entry?.dims, dims), 'Missing or malformed weight ' + name);
    tensors.delete(key);
    return entry.length;
  }
  const embedding = weight('token_embd', 5376, 262144),
    shared = embedding + weight('output_norm', 5376),
    rope = weight('rope_freqs', 256);
  const layers = SWA.map((sliding, layer) => {
    const head = sliding ? 256 : 512,
      width = sliding ? 4096 : 2048;
    const w = (name, ...dims) => weight('blk.' + layer + '.' + name, ...dims);
    const ffn = w('ffn_gate', 5376, 21504) + w('ffn_up', 5376, 21504) + w('ffn_down', 21504, 5376);
    const weights =
      ffn +
      w('layer_output_scale', 1) +
      sum(['attn_norm', 'ffn_norm', 'post_attention_norm', 'post_ffw_norm'], (n) => w(n, 5376)) +
      w('attn_q_norm', head) +
      w('attn_k_norm', head) +
      w('attn_q', 5376, head * 32) +
      w('attn_output', head * 32, 5376) +
      w('attn_k', 5376, width) +
      (sliding ? w('attn_v', 5376, width) : 0);
    return { layer, sliding, weights, ffn, kv_stride: 4 * width };
  });
  const weights_bytes = sum(Object.values(bytes));
  check(
    !tensors.size && shared + rope + sum(layers, (r) => r.weights) === weights_bytes,
    'Unaccounted GGUF weights',
  );
  return {
    file_bytes: size,
    weights_bytes,
    q4_k_bytes: bytes[12],
    q6_k_bytes: bytes[14],
    shared,
    embedding,
    rope,
    layers,
  };
}
export function split_budget(graph, native, { ubatch = 512, ram_mib, vram_mib } = {}) {
  check(UBATCHES.includes(ubatch), 'Unsupported microbatch size');
  const cells = (r, b) => (r.sliding ? padded(Math.min(padded(CONTEXT), WINDOW + b)) : padded(CONTEXT));
  const expected = {
    version: 1,
    ok: true,
    supported: true,
    architecture: 'gemma4',
    engine: native?.engine === 'llama-fyodor' ? 'llama-fyodor' : 'taffy',
    kv_type: 'f16',
    context_length: CONTEXT,
    window: WINDOW,
    local_layers: 50,
    global_layers: 10,
    tensors: 833,
    kv_bytes: sum(graph.layers, (r) => cells(r, 512) * r.kv_stride),
    active_kv_bytes: sum(graph.layers, (r) => (r.sliding ? WINDOW : CONTEXT) * r.kv_stride),
  };
  for (const k of ['file_bytes', 'weights_bytes', 'q4_k_bytes', 'q6_k_bytes']) expected[k] = graph[k];
  for (const [k, v] of Object.entries(expected))
    check(native?.[k] === v, 'fyodor-plan disagrees with GGUF or cache configuration at ' + k);
  const limits = {};
  for (const [dev, cap] of [
    ['ram', ram_mib],
    ['vram', vram_mib],
  ]) {
    const { free, total } = native[dev] ?? {};
    check(
      Number.isSafeInteger(free) &&
        Number.isSafeInteger(total) &&
        free >= 0 &&
        free <= total &&
        total > 0,
      'Missing or inconsistent memory snapshot for ' + dev,
    );
    check(cap == null || (Number.isSafeInteger(cap) && cap >= 0), 'Invalid memory cap for ' + dev);
    limits[dev] = { free, total, available: cap == null ? free : Math.min(free, cap * MIB) };
  }
  const layers = graph.layers.map((r) => ({
    ...r,
    cells: cells(r, ubatch),
    kv: cells(r, ubatch) * r.kv_stride,
  }));
  function budget(dev, weights, kv) {
    const payload = weights + kv,
      reserve = ((dev === 'ram' ? 1536 : 2048) + (ubatch > 512 ? 512 : 0)) * MIB,
      required = payload + reserve;
    return { weights, kv, payload, reserve, required, margin: limits[dev].available - required };
  }
  function placement(count, host = false) {
    const cut = LAYERS - count,
      cpu = layers.slice(0, cut),
      gpu = layers.slice(cut);
    const move = host ? sum(gpu, (r) => r.ffn) : 0;
    const weight = (a) => sum(a, (r) => r.weights) + (a.some((r) => !r.sliding) ? graph.rope : 0);
    // b10809 duplicates the tied token table in host memory. Count both copies.
    const ram = budget(
      'ram',
      graph.shared + graph.embedding + weight(cpu) + move,
      sum(cpu, (r) => r.kv),
    );
    const vram = budget(
      'vram',
      weight(gpu) - move,
      sum(gpu, (r) => r.kv),
    );
    return {
      fit: Math.min(ram.margin, vram.margin) >= 0,
      first_gpu_layer: cut,
      n_gpu_layers: host ? -1 : count + 1,
      ram,
      vram,
    };
  }
  const plans = {};
  let recommended = null;
  for (let i = LAYERS; i >= 1; i--) {
    plans[i] = placement(i);
    if (plans[i].fit) recommended ??= String(i);
  }
  plans['host-ffn'] = placement(LAYERS, true);
  if (plans['host-ffn'].fit) recommended ??= 'host-ffn';
  return {
    version: 1,
    fit: recommended !== null,
    recommended,
    context: CONTEXT,
    ubatch,
    flash: true,
    kv_type: 'f16',
    swa_full: false,
    offload_kqv: true,
    cpu_tied_output: true,
    weights_bytes: graph.weights_bytes,
    kv_bytes: sum(layers, (r) => r.kv),
    shared_cpu_bytes: graph.shared,
    tied_output_copy_bytes: graph.embedding,
    rope_bytes_per_global_backend: graph.rope,
    limits,
    layers,
    plans,
  };
}
export function plan_split(model, planner, opts = {}) {
  const graph = inventory(model);
  const env = clean_env();
  delete env.NYA_COMPUTE;
  delete env.NYA_CPU_THREADS;
  delete env.NYA_KV_TYPE;
  return split_budget(
    graph,
    JSON.parse(exec(planner, [model, CONTEXT, 'taffy'], { env, timeout: 120000 })),
    opts,
  );
}
cli(import.meta, (argv) => {
  const o = options(argv, ['model', 'planner'], { ubatch: 512, ram_mib: null, vram_mib: null });
  for (let k of ['ram_mib', 'vram_mib']) if (o[k] != null) o[k] = Number(o[k]);
  const report = plan_split(o.model, o.planner, o);
  process.stdout.write(stringify(report));
  if (!report.fit) process.exitCode = 2;
});
