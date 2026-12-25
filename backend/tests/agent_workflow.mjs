// All tool edits happen inside a fresh fixture. Network calls use loopback.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { linkSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { Agent, clean, Connection, edit, workspaceFile } from '../../scripts/fyodor_agent.mjs';

const cli = process.argv[2] && resolve(process.argv[2]);
const script = fileURLToPath(new URL('../../scripts/fyodor_agent.mjs', import.meta.url));
const command = cli ? [cli, 'agent'] : [process.execPath, script];

function workspace(t) {
  const root = mkdtempSync(join(realpathSync.native(tmpdir()), 'fyodor-agent-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  return root;
}

async function run(cmd, args, env, input = '', timeout = 20000) {
  const child = spawn(cmd[0], [...cmd.slice(1), ...args], { env, timeout, windowsHide: true });
  let out = '', err = '';
  child.stdout.setEncoding('utf8').on('data', text => { out += text; });
  child.stderr.setEncoding('utf8').on('data', text => { err += text; });
  child.stdin.end(input);
  const [code] = await once(child, 'close');
  assert.equal(code, 0, err);
  return out;
}

async function serverAt(t, handler) {
  const server = createServer(handler);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => { server.closeAllConnections(); server.close(); });
  return 'http://127.0.0.1:' + server.address().port + '/v1';
}

test('agent entry point runs from a linked parent directory', async t => {
  const link = join(workspace(t), 'linked');
  symlinkSync(dirname(script), link, process.platform === 'win32' ? 'junction' : 'dir');
  const help = await run([process.execPath, join(link, 'fyodor_agent.mjs')], ['--help'], process.env);
  assert.match(help, /Usage: fyodor agent/);
});

test('loopback JSON and OpenAI calls each require approval, including through the stdio UI', async t => {
  const root = workspace(t), calls = [];
  const endpoint = await serverAt(t, async (request, response) => {
    if (request.method === 'GET') {
      assert.equal(request.url, '/v1/models');
      response.end(JSON.stringify({ data: [{ id: 'fixture' }] }));
      return;
    }
    assert.equal(request.url, '/v1/chat/completions');
    const chunks = [];
    for await (const part of request) chunks.push(part);
    const job = JSON.parse(Buffer.concat(chunks).toString());
    calls.push({ job, auth: request.headers.authorization });
    assert.equal(job.model, 'fixture');
    const args = { path: 'greeting.txt', old: 'hello', new: 'snow leopard' };
    const message = calls.length > 1 ? { content: 'Completed' } : job.tools
      ? { content: null, tool_calls: [{ id: 'one', type: 'function', function: {
        name: 'edit_file', arguments: JSON.stringify(args),
      } }] }
      : { content: JSON.stringify({ tool: 'edit_file', arguments: args }) };
    response.end(JSON.stringify({ choices: [{ message }] }));
  });
  for (const protocol of ['json', 'openai']) {
    for (const answer of ['y', 'n']) {
      calls.length = 0;
      const path = join(root, 'greeting.txt');
      writeFileSync(path, 'hello\n');
      const out = await run(command, ['--protocol', protocol, '--workspace', root, '--endpoint', endpoint,
        '--key-env', 'TEST_AGENT_DUMMY', '--stdio-ui', '--prompt', 'edit greeting'],
      { ...process.env, TEST_AGENT_DUMMY: 'temporary-fixture', FYODOR_MODEL: '' }, JSON.stringify({ answer }) + '\n');
      const events = out.trim().split(/\r?\n/).map(line => JSON.parse(line));
      const prompts = events.filter(e => e.type === 'confirm');
      assert.equal(prompts.length, 1);
      assert.match(prompts[0].text, /-hello\n\+snow leopard/);
      assert(!out.includes('temporary-fixture'));
      assert.equal(readFileSync(path, 'utf8'), answer === 'y' ? 'snow leopard\n' : 'hello\n');
      assert.equal(calls.length, answer === 'y' ? 2 : 1);
      assert.equal(calls[0].auth, 'Bearer temporary-fixture');
      if (answer === 'y') {
        const message = calls[1].job.messages.at(-1);
        assert.match(message.content, /Wrote/);
        if (protocol === 'openai') assert.equal(message.tool_call_id, 'one');
      }
    }
  }
});

test('unsafe endpoints and redirects are rejected before forwarding credentials', async t => {
  for (const url of ['http://example.org/v1', 'https://u:p@example.org', 'https://example.org/?secret=x',
    'file:///tmp/api', 'http://localhost.evil.example/v1', 'http://127.0.0.1\\@example.org']) {
    assert.throws(() => new Connection(url, 'MOCK', null, 5));
  }
  let count = 0;
  const endpoint = await serverAt(t, (request, response) => {
    count++;
    response.writeHead(307, { Location: '/v1/elsewhere' });
    response.end();
  });
  await assert.rejects(new Connection(endpoint, 'MOCK', null, 5).models(), /redirect refused/);
  assert.equal(count, 1);
});

test('workspace paths, hardlinks, stale edits and literal replacement', async t => {
  const root = workspace(t);
  for (const path of ['../escape', 'a/../x', 'C:/Windows/x', '/etc/passwd', '.git/config', '.env.local',
    'a.pem', 'foo:bar', '..\\x', 'NUL.txt', 'folder./note']) {
    assert.throws(() => workspaceFile(root, path));
  }
  const file = join(root, 'example');
  const args = { path: 'example', old: 'x', new: 'y' };
  writeFileSync(file, 'x x');
  await assert.rejects(edit(root, args, () => true), /one matching/);
  writeFileSync(file, 'x');
  await assert.rejects(edit(root, args, () => {
    writeFileSync(file, 'interference');
    return true;
  }), /changed during review/);
  assert.equal(readFileSync(file, 'utf8'), 'interference');
  await edit(root, { ...args, old: 'interference', new: '$&' }, () => true);
  assert.equal(readFileSync(file, 'utf8'), '$&');
  linkSync(file, join(root, 'hard'));
  await assert.rejects(edit(root, { ...args, old: '$&' }, () => true), /unlinked/);
  mkdirSync(join(root, 'inside'));
  symlinkSync(join(root, 'inside'), join(root, 'linked'), 'junction');
  assert.throws(() => workspaceFile(root, 'linked/child.txt'), /Links/);
});

test('commands require approval, and unsafe control characters never reach a shell', async t => {
  const api = new Connection('http://127.0.0.1', 'MOCK', null, 1);
  let runs = 0;
  const agent = new Agent(api, workspace(t), { ask: () => false, shell: () => { runs++; return 'mock'; } });
  await assert.rejects(agent.tool('terminal', { command: 'echo harmless' }), /Declined/);
  assert.equal(runs, 0);
  agent.ask = () => true;
  await assert.rejects(agent.tool('terminal', { command: 'x\rfoo' }), /Invalid/);
  assert.equal(await agent.tool('terminal', { command: 'echo harmless' }), 'mock');
  assert.equal(runs, 1);
});

test('declining remote disclosure discards partial messages', async t => {
  assert(!/[\x1b\u202e]/.test(clean('\x1b[2Jfoo\u202e')));
  const api = new Connection('https://fixture.invalid/v1', 'MOCK', null, 1);
  const root = workspace(t);
  writeFileSync(join(root, 'note'), 'sensitive');
  let calls = 0;
  api.chat = async () => {
    calls++;
    return { content: JSON.stringify({ tool: 'read_file', arguments: { path: 'note' } }) };
  };
  const approvals = [true, false];
  const agent = new Agent(api, root, { ask: () => approvals.shift(), tell: () => {} });
  await agent.turn('check');
  assert.equal(calls, 1);
  assert(!JSON.stringify(agent.messages).includes('sensitive'));
});

test('authenticated local CPU model through installed CLI', { skip: !cli, timeout: 100000 }, async t => {
  const root = workspace(t);
  const env = { ...process.env, NYA_COMPUTE: 'cpu', NYA_CPU_THREADS: '1', CUDA_VISIBLE_DEVICES: '-1',
    FYODOR_MODEL: '' };
  delete env.FYODOR_STORE_PATH;
  const data = join(root, 'corpus'), model = join(root, 'tiny.gguf');
  // Each byte has one successor. The tiny model learns a complete ASCII
  // cycle even when the server chooses a different sampling seed per turn.
  writeFileSync(data, 'Snow. '.repeat(20));
  await run([cli], ['train', '--compute', 'cpu', '--data', data, '--output', model, '--steps', '35',
    '--lr', '0.02', '--threads', '1', '--dimension', '16', '--ff', '32', '--layers', '1', '--heads', '2',
    '--kv-heads', '1', '--context', '32768'], env, '', 30000);
  const backend = join(dirname(cli), 'fyodor-backend' + extname(cli));
  const server = spawn(backend, ['--bind', '127.0.0.1', '--port', '0'], {
    cwd: root, env, stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true, timeout: 85000,
  });
  const closed = once(server, 'close');
  try {
    const lines = createInterface({ input: server.stdout });
    const [line] = await once(lines, 'line', { signal: AbortSignal.timeout(10000) });
    const [ready, host, port, token] = line.trim().split(/\s+/);
    assert.equal(ready, 'FYODOR_READY');
    assert.equal(host, '127.0.0.1');
    assert(token && /^[0-9]+$/.test(port));
    const endpoint = 'http://127.0.0.1:' + port;
    const api = new Connection(endpoint, 'FYODOR_API_KEY', null, 20);
    api.headers.Authorization = 'Bearer ' + token;
    await api.request('/api/v1/model/load', { path: model });
    const out = await run(command, ['--workspace', root, '--prompt', 'Describe snow.'],
      { ...env, FYODOR_API_BASE: endpoint + '/v1', FYODOR_API_KEY: token }, '', 50000);
    assert.match(out, /Contacting/);
    assert(!out.includes(token));
    await api.request('/api/v1/shutdown', {});
    const timer = setTimeout(() => server.kill(), 10000);
    try { assert.equal((await closed)[0], 0); } finally { clearTimeout(timer); }
  } finally {
    if (server.exitCode === null) server.kill();
    await closed;
  }
});
