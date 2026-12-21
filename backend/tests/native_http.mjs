// Native HTTP integration fixtures. Every connection stays on IPv4 loopback.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { request } from 'node:http';
import { createInterface } from 'node:readline';

export const HOST = '127.0.0.1';

export async function waitExit(child, timeout = 5000) {
  if (child.exitCode !== null || child.signalCode !== null) return child.exitCode;
  const [code] = await once(child, 'exit', { signal: AbortSignal.timeout(timeout) });
  return code;
}

export async function terminate(child) {
  if (child.pid && child.exitCode === null && child.signalCode === null) {
    child.kill('SIGKILL');
    await waitExit(child);
  }
}

export async function startBackend(binary, cwd, env, extra = [], startupTimeout = 10_000) {
  const child = spawn(binary, ['--bind', HOST, '--port', '0', ...extra], {
    env, cwd, stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true,
  });
  const lines = createInterface({ input: child.stdout });
  try {
    const signal = AbortSignal.timeout(startupTimeout);
    const line = await Promise.race([
      once(lines, 'line', { signal }).then(([line]) => line),
      once(child, 'exit', { signal }).then(([code]) => { throw Error('Backend exited early with ' + code); }),
    ]);
    const match = /^FYODOR_READY 127\.0\.0\.1 (\d+) (\S+)$/.exec(line);
    assert.ok(match, 'Expected authenticated loopback backend');
    const port = Number(match[1]), token = match[2];
    return { child, port, token, request: (path, options) => response(port, path, { token, ...options }) };
  } catch (error) {
    await terminate(child);
    throw error;
  } finally {
    lines.close();
    child.stdout.resume();
  }
}

export function response(port, path, {
  token, origin, data, raw, status = 200, timeout = 10_000, method, web = false,
} = {}) {
  const headers = { 'Content-Type': 'application/json' };
  if (token) headers.Authorization = 'Bearer ' + token;
  if (origin) headers.Origin = origin;
  if (web) headers['X-Neutrino-Web'] = '1';
  const body = raw ?? JSON.stringify(data);
  if (body !== undefined) headers['Content-Length'] = Buffer.byteLength(body);
  return new Promise((accept, reject) => {
    const req = request({
      hostname: HOST, port, path, headers, method: method ?? (body === undefined ? 'GET' : 'POST'),
      signal: AbortSignal.timeout(timeout), agent: false,
    }, reply => {
      if ([].concat(status).includes(reply.statusCode)) accept(reply);
      else {
        reply.destroy();
        reject(Error(path + ' returned HTTP ' + reply.statusCode + ', expected ' + status));
      }
    });
    req.once('error', reject);
    req.end(body);
  });
}

export async function text(reply) {
  const chunks = [];
  for await (const chunk of reply) chunks.push(chunk);
  return Buffer.concat(chunks).toString('utf8');
}

export async function json(response) {
  return JSON.parse(await text(await response));
}

export async function shutdown(server, timeout = 5000) {
  await text(await server.request('/api/v1/shutdown', { data: {}, timeout }));
  assert.equal(await waitExit(server.child, timeout), 0);
}
