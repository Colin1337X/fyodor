// Exercise Neutrino with a streaming model double or a real Fyodor CPU backend.
import assert from 'node:assert/strict';
import { execFile, execFileSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { HOST, json, response, shutdown, startBackend, terminate, text } from './native_http.mjs';

const launcher = fileURLToPath(new URL('../../scripts/neutrino_fyodor.mjs', import.meta.url));
const key = randomBytes(24).toString('hex');
const reply = 'Snow drifts around the abandoned observatory.';
const prompt = 'I step into the snow.';

function localModel(received) {
  return createServer(async (req, res) => {
    if (req.headers.authorization !== 'Bearer ' + key) return res.writeHead(401).end();
    if (req.method === 'GET' && req.url === '/v1/models') {
      return res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"data":[{"id":"1"},{"id":"2"}]}');
    }
    if (req.method !== 'POST' || req.url !== '/v1/chat/completions') return res.writeHead(404).end();
    const payload = JSON.parse(await text(req));
    if (payload.model !== '2' || !payload.stream) return res.writeHead(400).end();
    received.push(payload);
    const chunk = { choices: [{ delta: { content: reply }, finish_reason: 'stop' }] };
    const body = 'data: ' + JSON.stringify(chunk) + '\n\ndata: [DONE]\n\n';
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Content-Length': Buffer.byteLength(body) });
    res.end(body);
  });
}

function action(port, input) {
  return json(response(port, input ? '/api/action' : '/api/state', {
    web: true, timeout: 3000, data: input ? { action: 'submit', text: input } : undefined,
  }));
}

function cli(workspace, env) {
  return (command, args = [], ok = true) => new Promise((accept, reject) => {
    const argv = [launcher, command, '--json', '--workspace', workspace, ...args];
    execFile(process.execPath, argv, { env, timeout: 25_000, windowsHide: true }, (error, stdout, stderr) => {
      try {
        assert.ok(!stdout.includes(env.FYODOR_API_KEY) && !stderr.includes(env.FYODOR_API_KEY), 'Leaked credential');
        const data = JSON.parse(stdout);
        assert.equal(!error, data.ok, stderr);
        assert.equal(data.ok, ok, JSON.stringify(data));
        accept(data);
      } catch (failure) { reject(failure); }
    });
  });
}

async function testSession(folder) {
  const received = [];
  const model = localModel(received).listen(0, HOST);
  await once(model, 'listening');
  const endpoint = 'http://' + HOST + ':' + model.address().port;
  const workspace = join(folder, 'A private story.json');
  const env = { ...process.env, FYODOR_API_BASE: endpoint + '/v1', FYODOR_API_KEY: key, FYODOR_MODEL: '2' };
  const run = cli(workspace, env);
  try {
    assert.equal((await run('status')).running, false);
    for (const url of ['http://invalid.example:8080/v1', endpoint + '/v1?query', endpoint.replace('http://', 'http://u@')]) {
      await run('doctor', ['--endpoint', url], false);
    }
    await run('doctor', ['--model', 'unknown'], false);
    assert.equal((await run('doctor')).model, '2');
    const session = await run('start', ['--port', '0', '--story', 'Observatory']);
    assert.ok(session.running && session.url.endsWith('/tau/'));
    assert.equal((await run('status')).session, session.session);
    await run('start', ['--port', '0'], false);
    const first = await action(session.port);
    assert.ok(first.roleplay && first.title === 'Observatory');
    await action(session.port, prompt);
    let state;
    for (let i = 0; i < 60; ++i) {
      state = await action(session.port);
      if (!state.busy && JSON.stringify(state.messages).includes(reply)) break;
      await delay(100);
    }
    assert.ok(!state.busy && JSON.stringify(state.messages).includes(reply));
    assert.ok(received.length && JSON.stringify(received).includes(prompt));
    const { report } = await run('sim');
    assert.ok(report.includes('81.525') && report.includes('"result":"TRUE"'), report);
    const staged = join(folder, 'plan.json');
    writeFileSync(staged, '{"neutrino_tool":"sim_plan","mode":"stage"}');
    await run('sim', ['--plan', staged], false);
    assert.equal((await run('stop')).running, false);
    assert.equal((await run('status')).running, false);
    for (const file of readdirSync(folder, { recursive: true, withFileTypes: true })) {
      if (file.isFile()) assert.ok(!readFileSync(join(file.parentPath, file.name)).includes(key), 'Key stored on disk');
    }
    const restart = await run('start', ['--port', '0']);
    assert.equal((await action(restart.port)).library.length, 1);
    console.log(session.version, 'verified gateway, roleplay, physics, lifecycle and workspace persistence');
  } finally {
    try { await run('stop', ['--force']); }
    finally { model.close(); }
  }
}

async function nativeSession(folder, backend, trainer) {
  const env = { ...process.env, NYA_COMPUTE: 'cpu', NYA_THREADS: '1' };
  delete env.FYODOR_STORE_PATH;
  const corpus = join(folder, 'corpus.txt'), model = join(folder, 'tiny.gguf');
  writeFileSync(corpus, 'Snow falls. '.repeat(10));
  // The tiny byte model needs plenty of context for the full system prompt.
  execFileSync(trainer, [
    '--compute', 'cpu', '--mode', 'pretrain', '--data', corpus, '--output', model,
    '--dimension', '16', '--ff', '32', '--heads', '2', '--kv-heads', '1',
    '--layers', '1', '--context', '32768', '--lr', '0.02', '--threads', '1', '--steps', '35',
  ], { cwd: folder, env, timeout: 30_000, windowsHide: true });
  const server = await startBackend(backend, folder, env);
  try {
    const loaded = await json(server.request('/api/v1/model/load', { data: { path: model } }));
    const run = cli(join(folder, 'story.json'), {
      ...env, FYODOR_API_BASE: 'http://' + HOST + ':' + server.port + '/v1',
      FYODOR_API_KEY: server.token, FYODOR_MODEL: String(loaded.model.id),
    });
    try {
      const info = await run('start', ['--port', '0']);
      let state = await action(info.port, prompt);
      for (let i = 0; i < 300 && state.busy; i++) {
        await delay(100);
        state = await action(info.port);
      }
      assert.ok(state.messages.some(message => message.role === 'assistant' && message.text));
      assert.ok((await run('sim')).report.includes('81.525'));
      console.log(info.version, 'verified roleplay with native Fyodor CPU inference and physics');
    } finally {
      await run('stop', ['--force']);
    }
    await shutdown(server);
  } finally {
    await terminate(server.child);
  }
}

const { values } = parseArgs({ options: {
  backend: { type: 'string' }, trainer: { type: 'string' }, help: { type: 'boolean', short: 'h' },
} });
if (values.help || Boolean(values.backend) !== Boolean(values.trainer)) {
  console.log('Usage: node backend/tests/neutrino_fyodor.mjs [--backend PATH --trainer PATH]');
  process.exitCode = values.help ? 0 : 2;
} else {
  const folder = mkdtempSync(join(tmpdir(), 'fyodor-neutrino-'));
  try {
    await testSession(folder);
    if (values.backend) await nativeSession(folder, resolve(values.backend), resolve(values.trainer));
  } finally {
    rmSync(folder, { recursive: true, force: true, maxRetries: 3 });
  }
}
