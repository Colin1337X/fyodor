// Usage: node quant_block_index.mjs MODEL.gguf > tensors.txt
// Emit quantized tensor spans for quant_block_codec.cpp. No payload reads.
import { closeSync, fstatSync, openSync, readSync } from 'node:fs';
import assert from 'node:assert/strict';

const [model, ...extra] = process.argv.slice(2);
assert(model && !extra.length, 'Usage: node quant_block_index.mjs MODEL.gguf');
const fd = openSync(model, 'r');
const length = fstatSync(fd).size;
const fixed = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
// GGML type -> values per block and stored bytes per block.
const formats = new Map([
  [2, [32, 18]], [3, [32, 20]], [6, [32, 22]], [7, [32, 24]], [8, [32, 34]],
  [10, [256, 84]], [11, [256, 110]], [12, [256, 144]], [13, [256, 176]],
  [14, [256, 210]],
]);
let pos = 0;
const scratch = Buffer.alloc(1024);
function advance(n) {
  assert(Number.isSafeInteger(n) && n >= 0 && n <= length - pos, 'Invalid GGUF range');
  pos += n;
}
function read(n) {
  assert(n <= scratch.length, 'Oversized GGUF name');
  advance(n);
  assert.equal(readSync(fd, scratch, 0, n, pos - n), n, 'Truncated GGUF');
  return scratch;
}
function u32() { return read(4).readUInt32LE(); }
function u64() {
  const n = Number(read(8).readBigUInt64LE());
  assert(Number.isSafeInteger(n), 'Unsupported GGUF size');
  return n;
}
function skip(type, count) {
  if (fixed[type]) return advance(count * fixed[type]);
  assert.equal(type, 8, 'Unsupported GGUF metadata type');
  for (let i = 0; i < count; i++) advance(u64());
}

try {
  assert.equal(u32(), 0x46554747, 'Expected a GGUF model');
  assert.equal(u32(), 3, 'Expected GGUF v3');
  const tensors = u64(), fields = u64();
  let alignment = 32;
  for (let i = 0; i < fields; i++) {
    const n = u64(), key = read(n).toString('utf8', 0, n), type = u32();
    if (key === 'general.alignment') {
      assert.equal(type, 4);
      alignment = u32();
      assert(alignment > 0 && !(alignment & (alignment - 1)), 'Invalid alignment');
    } else if (type === 9) skip(u32(), u64());
    else skip(type, 1);
  }
  const spans = [];
  for (let i = 0; i < tensors; i++) {
    advance(u64());
    const rank = u32();
    assert(rank >= 1 && rank <= 4, 'Invalid tensor rank');
    const dims = Array.from({ length: rank }, u64);
    const type = u32(), offset = u64();
    const format = formats.get(type);
    if (!format) continue;
    const [block, size] = format;
    assert(dims[0] % block === 0 && dims.every(d => d > 0), 'Invalid tensor shape');
    const bytes = dims.reduce((a, b) => a * b, 1) / block * size;
    assert(Number.isSafeInteger(bytes));
    spans.push({ type, offset, bytes });
  }
  assert(spans.length, 'No supported quantized tensors');
  const base = Math.ceil(pos / alignment) * alignment;
  let end = base;
  const lines = spans.sort((a, b) => a.offset - b.offset).map(({ type, offset, bytes }) => {
    const start = base + offset;
    assert(start >= end && bytes <= length - start, 'Invalid tensor bounds');
    end = start + bytes;
    return [type, start, bytes].join(' ');
  });
  process.stdout.write(lines.join('\n') + '\n');
} finally {
  closeSync(fd);
}
