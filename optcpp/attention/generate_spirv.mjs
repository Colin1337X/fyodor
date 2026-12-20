// Optional developer tool. Ordinary C builds use the checked-in SPIR-V header.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

function generate(compiler) {
  const tmp = mkdtempSync(join(tmpdir(), 'fyodor-shader-'));
  let data;
  try {
    const binary = join(tmp, 'portable.spv');
    execFileSync(resolve(compiler), ['-V', join(import.meta.dirname, 'portable_f32.comp'), '-o', binary],
      { stdio: 'inherit', windowsHide: true });
    data = readFileSync(binary);
  } finally { rmSync(tmp, { recursive: true, force: true }); }
  if (!data.length || data.length % 4 || data.readUInt32LE(0) !== 0x07230203) throw new Error('Invalid SPIR-V');
  let header = '/* Generated from portable_f32.comp with glslang -V; no runtime shader compiler. */\n';
  header += 'static const uint32_t nya_attention_spv[] = {\n';
  for (let i = 0; i < data.length; i += 4) {
    header += '0x' + data.readUInt32LE(i).toString(16).padStart(8, '0') + 'U,';
    if (i % 32 === 28 || i + 4 === data.length) header += '\n';
  }
  return header + '};\n';
}

try {
  const { values, positionals } = parseArgs({
    allowPositionals: true, options: { check: { type: 'boolean' }, help: { type: 'boolean', short: 'h' } },
  });
  if (values.help || positionals.length !== 1) {
    console.log('Usage: node optcpp/attention/generate_spirv.mjs PATH/TO/glslang [--check]');
    if (!values.help) process.exitCode = 2;
  } else {
    const target = join(import.meta.dirname, 'portable_spv.h'), header = generate(positionals[0]);
    if (values.check) {
      if (readFileSync(target, 'utf8').replaceAll('\r\n', '\n') !== header) {
        throw new Error('Generated shader differs; inspect compiler version and source changes.');
      }
    } else writeFileSync(target, header);
  }
} catch (e) { console.error(e.message); process.exitCode = 1; }
