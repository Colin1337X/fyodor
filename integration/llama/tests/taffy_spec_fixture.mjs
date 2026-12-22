// Small deterministic GGUF files exercise the real Gemma 4 and assistant
// graphs, both types of shared attention and top-level verification.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, rmdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const [executable, library, ...flags] = process.argv.slice(2);
const mode = flags.includes('--turbo'), cuda = flags.includes('--cuda');
if (!executable || !library || flags.some(f => f !== '--turbo' && f !== '--cuda')) {
  throw Error('Usage: node taffy_spec_fixture.mjs TAFFY_SPEC_EXECUTABLE TAFFY_MODULE [--turbo] [--cuda]');
}
const output = mkdtempSync(join(tmpdir(), 'taffy-spec-'));
function u32(n) { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; }
function u64(n) { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; }
function f32(n) { const b = Buffer.alloc(4); b.writeFloatLE(n); return b; }
function str(s) { return Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)]); }
function aligned(b) { return Buffer.concat([b, Buffer.alloc((32 - b.length % 32) % 32)]); }
function fixture(assistant, shared = 0) {
  const architecture = assistant ? 'gemma4-assistant' : 'gemma4';
  const meta = [], tensors = [], data = [];
  const width = assistant ? 32 : 64, vocab = ['<unk>','<bos>','<eos>','a','b','ab','\n','<turn|>'];
  const h = 128, layers = 4;
  function field(key, type, bytes) { meta.push(Buffer.concat([str(key), u32(type), bytes])); }
  function array(key, type, items) { field(key, 9, Buffer.concat([u32(type), u64(items.length), ...items])); }
  function scalar(key, n) { field(architecture + '.' + key, 4, u32(n)); }
  field('general.architecture', 8, str(architecture));
  field('general.file_type', 4, u32(0));
  field('tokenizer.ggml.model', 8, str('gemma4'));
  field('tokenizer.ggml.bos_token_id', 4, u32(1));
  field('tokenizer.ggml.eos_token_id', 4, u32(2));
  field('tokenizer.ggml.unknown_token_id', 4, u32(0));
  array('tokenizer.ggml.tokens', 8, vocab.map(str));
  array('tokenizer.ggml.scores', 6, vocab.map(() => f32(0)));
  array('tokenizer.ggml.token_type', 5, [2,3,3,1,1,1,1,3].map(u32));
  array('tokenizer.ggml.merges', 8, [str('a b')]);
  scalar('context_length', 512);
  scalar('embedding_length', width);
  scalar('block_count', layers);
  scalar('attention.head_count', 2);
  scalar('attention.head_count_kv', 1);
  scalar('feed_forward_length', h);
  scalar('attention.key_length', 64);
  scalar('attention.value_length', 64);
  scalar('attention.key_length_swa', 32);
  scalar('attention.value_length_swa', 32);
  scalar('rope.dimension_count', 64);
  scalar('rope.dimension_count_swa', 32);
  scalar('attention.sliding_window', 32);
  scalar('attention.shared_kv_layers', assistant ? layers : shared);
  scalar('embedding_length_per_layer_input', 0);
  field(architecture + '.attention.layer_norm_rms_epsilon', 6, f32(1e-6));
  field(architecture + '.final_logit_softcapping', 6, f32(assistant ? 0 : 5));
  array(architecture + '.attention.sliding_window_pattern', 7, [1,0,1,0].map(x => Buffer.from([x])));
  if (assistant) {
    scalar('embedding_length_out', 64);
    scalar('nextn_predict_layers', layers);
  }
  let offset = 0, seed = 42;
  function weight(key, ...dims) {
    tensors.push(Buffer.concat([str(key + '.weight'),u32(dims.length),...dims.map(u64),u32(0),u64(offset)]));
    const bytes = Buffer.alloc(4 * dims.reduce((a, b) => a * b));
    for (let i = 0; i < bytes.length; i += 4) {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      bytes.writeFloatLE(dims.length === 1 ? 1 : (seed / 2 ** 32 - .5) * .2, i);
    }
    data.push(aligned(bytes));
    offset += data.at(-1).length;
  }
  weight('token_embd', width, vocab.length);
  weight('output_norm', width);
  weight('rope_freqs', 32);
  if (assistant) {
    weight('nextn.pre_projection', 128, width);
    weight('nextn.post_projection', width, 64);
  }
  for (let i = 0; i < layers; ++i) {
    const head = i % 2 ? 64 : 32;
    const add = (name, ...dims) => weight('blk.' + i + '.' + name, ...dims);
    add('attn_norm', width);
    add('attn_q', width, 2 * head);
    add('attn_q_norm', head);
    add('attn_output', 2 * head, width);
    add('post_attention_norm', width);
    if (!assistant && i < layers - shared) {
      add('attn_k', width, head);
      if (!(i % 2)) add('attn_v', width, head);
      add('attn_k_norm', head);
    }
    add('ffn_norm', width);
    add('ffn_gate', width, h);
    add('ffn_up', width, h);
    add('ffn_down', h, width);
    add('post_ffw_norm', width);
    add('layer_output_scale', 1);
  }
  const header = Buffer.concat([Buffer.from('GGUF'),u32(3),u64(tensors.length),u64(meta.length),...meta,...tensors]);
  writeFileSync(join(output, architecture + '.gguf'), Buffer.concat([aligned(header), ...data]));
}
const target = join(output, 'gemma4.gguf');
const assistant = join(output, 'gemma4-assistant.gguf');
try {
  fixture(false);
  fixture(true);
  const cases = [[target], [assistant, '--mtp'], [assistant, '--mtp', '--q8']];
  if (mode) cases.push([target, '--tq3'], [assistant, '--mtp', '--tq3'], [assistant, '--mtp', '--tq4']);
  function run(...args) {
    execFileSync(resolve(executable), [resolve(library), target, ...args, '--fixture', ...(cuda ? ['--cuda'] : [])], {
      env: { ...process.env, FYODOR_LLAMA_PAGE_SIZE: '0', FYODOR_SPLIT: '0' },
      windowsHide: true, stdio: 'inherit',
    });
  }
  for (const args of cases) run(...args);
  // The last pair reads K/V from the first pair. Exercise reuse after the
  // sliding window wraps and check that speculative verification can rewind.
  fixture(false, 2);
  run(assistant, '--mtp', '--shared');
  if (mode) run(assistant, '--mtp', '--shared', '--tq4');
} finally {
  rmSync(target, { force: true });
  rmSync(assistant, { force: true });
  rmdirSync(output);
}
