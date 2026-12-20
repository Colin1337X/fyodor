// Exercise SillyTavern's OpenAI-compatible routes against the train-export-decoder fixture.
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join, resolve } from 'node:path';
import { startBackend, terminate, text, waitExit } from './native_http.mjs';

async function check(server, modelPath) {
  async function request(path, data, { status = 200, auth = true, origin, method } = {}) {
    const reply = await server.request(path, {
      data, status, origin, method, timeout: 15_000, token: auth ? server.token : undefined,
    });
    const body = await text(reply);
    assert.equal(reply.headers['access-control-allow-origin'], status === 403 ? undefined : origin);
    if (status === 204) return;
    if (!data?.stream || status !== 200) return JSON.parse(body);
    assert.match(reply.headers['content-type'], /^text\/event-stream/);
    const frames = body.trim().split(/\r?\n\r?\n/);
    assert.equal(frames.pop(), 'data: [DONE]');
    assert.ok(frames.every(frame => frame.startsWith('data: ')));
    return frames.map(frame => JSON.parse(frame.slice(6)));
  }

  const chat = '/v1/chat/completions', origin = 'http://localhost:8000';
  await request('/v1/models', undefined, { auth: false, status: 401 });
  await request('/v1/models', undefined, { origin: 'https://untrusted.invalid', status: 403 });
  await request(chat, undefined, { auth: false, origin, method: 'OPTIONS', status: 204 });
  assert.deepEqual((await request('/v1/models')).data, []);
  const model = String((await request('/api/v1/model/load', { path: modelPath })).model.id);
  const models = await request('/openai/v1/models');
  assert.equal(models.object, 'list');
  assert.equal(models.data[0].id, model);
  assert.equal(models.data[0].name, basename(modelPath));
  const payload = {
    model, messages: [{ role: 'user', name: 'A', content: 'a' }], temperature: 0, max_tokens: 5,
    top_k: 0, top_p: 1, n: 1, seed: -1, stop: [], presence_penalty: 0, frequency_penalty: 0,
    logit_bias: {}, logprobs: false,
  };
  await request(chat, payload, { auth: false, status: 401 });
  const plain = await request(chat, payload);
  const content = plain.choices[0].message.content;
  assert.ok([...content].length >= 3);
  const stream = { ...payload, stream: true, stream_options: { include_usage: true } };
  const chunks = await request('/openai' + chat, stream, { origin });
  for (const field of ['id', 'created']) {
    assert.ok(chunks.every(chunk => field in chunk));
    assert.equal(new Set(chunks.map(chunk => chunk[field])).size, 1);
  }
  assert.ok(chunks.every(c => c.model === model && c.object === 'chat.completion.chunk'));
  assert.deepEqual(chunks.at(-1).choices, []);
  assert.ok('usage' in plain);
  assert.deepEqual(chunks.at(-1).usage, plain.usage);
  assert.ok(chunks.slice(0, -1).every(c => c.usage === null));
  const choices = chunks.slice(0, -1).map(c => c.choices[0]);
  assert.equal(choices[0].delta.role, 'assistant');
  assert.equal(choices.at(-1).finish_reason, 'length');
  assert.deepEqual(choices.at(-1).delta, {});
  assert.ok(choices.slice(0, -1).every(c => c.finish_reason === null));
  assert.equal(choices.map(c => c.delta.content ?? '').join(''), content);
  const stop = [...content].slice(1, 3).join('');
  const shortened = (await request(chat, { ...payload, stop })).choices[0];
  assert.equal(shortened.finish_reason, 'stop');
  assert.equal(shortened.message.content, content.split(stop, 1)[0]);
  const frames = await request(chat, { ...payload, stream: true, stop: [stop] });
  assert.equal(frames.at(-1).choices[0].finish_reason, 'stop');
  assert.equal(frames.map(c => c.choices[0].delta.content ?? '').join(''), shortened.message.content);
  assert.ok(frames.every(c => !('usage' in c)));
  for (const bad of [
    { n: 2 }, { presence_penalty: 2.5 }, { top_k: -2 }, { logit_bias: { 0: 1 } },
    { stop: Array(5).fill('x') }, { stream: true, stream_options: { include_usage: 1 } },
  ]) {
    const error = await request(chat, { ...payload, ...bad }, { status: 400 });
    assert.equal(error.error.type, 'invalid_request_error');
  }
  // Fixed sampling draws isolate the effect of token penalties.
  const completion = { model, prompt: 'a', temperature: 4, max_tokens: 15, top_k: 3, top_p: 1, seed: 13 };
  const ordinary = await request('/v1/completions', completion);
  const penalized = await request('/v1/completions', { ...completion, frequency_penalty: 2, presence_penalty: 2 });
  assert.notEqual(penalized.choices[0].text, ordinary.choices[0].text);
  await request('/api/v1/shutdown', {});
  assert.equal(await waitExit(server.child, 10_000), 0);
}

if (process.argv.length !== 4) {
  console.log('Usage: node backend/tests/test_sillytavern.mjs BACKEND MODEL');
  process.exitCode = process.argv.includes('--help') ? 0 : 2;
} else {
  const folder = mkdtempSync(join(tmpdir(), 'fyodor-sillytavern-'));
  const env = { ...process.env, NYA_COMPUTE: 'cpu', CUDA_VISIBLE_DEVICES: '-1' };
  delete env.FYODOR_STORE_PATH;
  try {
    const server = await startBackend(resolve(process.argv[2]), folder, env);
    try { await check(server, resolve(process.argv[3])); }
    finally { await terminate(server.child); }
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
  console.log('SillyTavern-compatible loopback chat, SSE, stops, sampling, authentication and CORS passed.');
}
