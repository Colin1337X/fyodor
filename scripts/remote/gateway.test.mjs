import assert from 'node:assert/strict'
import { randomBytes } from 'node:crypto'
import { once, on } from 'node:events'
import { mkdtempSync, rmSync } from 'node:fs'
import http from 'node:http'
import https from 'node:https'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { WebSocket } from 'ws'
import { configuration, createGateway } from './gateway.mjs'
import { testTLS } from './test-tls.mjs'
import { payload, requestLimit, sanitize } from './protocol.mjs'

const env = {
  FYODOR_TOKEN: randomBytes(32).toString('hex'),
  FYODOR_REMOTE_TOKEN: randomBytes(32).toString('hex'),
}
const origin = 'https://ui.example'
const chat = { model: '1', messages: [{ role: 'user', content: 'Hello' }], stream: true }
const prompt = { model_id: 1, prompt: 'Hello', stream: true }
const frame = { choices: [{ delta: { content: 'Hello 🐆' } }] }

test('only inference routes with plain text bodies pass', () => {
  for (const path of ['/api/v1/model/load', '/api/v1/embedding/load', '/api/v1/shutdown',
    '/api/v1/tools', '/api/v1/generate?query', '/api/v1/models/../generate',
    '/api/v1/generate/cancel', '/v1/chat%2Fcompletions', 'http://127.0.0.1:8080/v1/models'])
    assert.throws(() => payload('POST', path, prompt))
  for (const extra of [{ tools: [] }, { model: '../x' }, { stream_options: { url: 'x' } },
    { messages: [{ role: 'tool', content: 'x' }] },
    { messages: [{ role: 'user', content: [{ type: 'image_url', image_url: 'x' }] }] }])
    assert.throws(() => payload('POST', '/v1/chat/completions', { ...chat, ...extra }))
  for (const key of ['path', 'engine', 'tools', 'authorization', 'generation_id'])
    assert.throws(() => payload('POST', '/api/v1/generate', { ...prompt, [key]: 'no' }))
  for (const path of ['health', 'runtime', 'capabilities', 'models', 'embedding'])
    assert.equal(payload('GET', '/api/v1/' + path), undefined)
  assert.equal(payload('POST', '/api/v1/tokenize', { model_id: 1, text: 'hi' }), '{"model_id":1,"text":"hi"}')
  assert.equal(payload('POST', '/api/v1/model/info', { model_id: 1 }), '{"model_id":1}')
  for (const path of ['/api/v1/embeddings', '/v1/embeddings'])
    assert.ok(payload('POST', path, { model: 'embedding', input: ['hello', 'world'] }))
})

test('Taffy and legacy availability remain public while local diagnostics remain private', () => {
  const flags = { taffy: true, taffy_controls: true, taffy_options: true, taffy_split: true, taffy_split_active: false,
    taffy_mtp: true, taffy_draft: true, taffy_turboquant: true, taffy_turboquant_cuda: true,
    llama_fyodor: true, llama_fyodor_split: true, llama_fyodor_split_active: false }
  assert.deepEqual(sanitize({ ...flags, taffy_error: 'private diagnostic',
    llama_fyodor_error: 'private diagnostic', taffy_library: 'local file' }, []), flags)
  const metrics = { engine: 'nya', requested_engine: 'taffy', fallback_reason: 'draft' }
  assert.deepEqual(sanitize({ metrics }, []), { metrics })
  const direct = { engine: 'taffy', draft_mode: 'mtp', draft_weights_bytes: 2048, draft_kv_bytes: 0,
    draft_device_kv_bytes: 0, draft_device_weights_bytes: 1024, verification_batches: 2,
    draft_tokens: 5, accepted_draft_tokens: 4, kv_type: 'turboquant3' }
  assert.deepEqual(sanitize({ metrics: { ...direct, draft_path: 'private path' } }, []), { metrics: direct })
})

test('generation settings are typed, bounded and confined to generation', () => {
  for (const [path, base] of [['/api/v1/generate', prompt], ['/v1/chat/completions', chat]]) {
    const encode = options => payload('POST', path, { ...base, ...options })
    for (const engine of ['taffy', 'llama-fyodor']) {
      const controls = { engine, taffy_threads: 4, taffy_batch: 256, temperature: 0.8,
        frequency_penalty: 0.5, presence_penalty: -1, kv_type: 'q8_0', seed: 73 }
      assert.deepEqual(JSON.parse(encode(controls)), { ...base, ...controls })
      for (const bad of [{ taffy_threads: 0 }, { taffy_threads: 513 }, { taffy_batch: 8193 },
        { taffy_batch: 1.5 }, { taffy_threads: '2' }, { taffy_batch: null }])
        assert.throws(() => encode({ engine, ...bad }), { status: 400 })
    }
    assert.equal(JSON.parse(encode({ engine: 'nya' })).engine, 'nya')
    for (const kv_type of ['f32', 'f16', 'q8_0', 'q4_0', 'turboquant3', 'turboquant4']) {
      for (const options of [{ kv_type, draft_model_id: 2, speculative_tokens: 1, gpu_ffn_layers: 0 },
        { kv_type, draft_model_id: Number.MAX_SAFE_INTEGER, speculative_tokens: 32, gpu_ffn_layers: 4096 }])
        assert.deepEqual(JSON.parse(encode(options)), { ...base, ...options })
    }
    for (const options of [
      { speculative_tokens: 2 }, { kv_type: 'Q4_0' }, { kv_type: 'q4_0\u0000' },
      { kv_type: ['f32'] }, { draft_model_id: Number.MAX_SAFE_INTEGER + 1 },
      { draft_model_id: 0 }, { gpu_ffn_layers: 4097 }, { draft_model_id: 2, speculative_tokens: 0 },
      { draft_model_id: 2, speculative_tokens: 33 }, { compute: 'cuda' }, { engine: 'custom.dll' },
      { engine: 'nya', taffy_threads: 4 }, { taffy_batch: 4 },
    ]) assert.throws(() => encode(options), { status: 400 })
    for (const bad of [-1, 1.5, '1', true, null, {}, []]) {
      assert.throws(() => encode({ draft_model_id: bad }), { status: 400 })
      assert.throws(() => encode({ draft_model_id: 2, speculative_tokens: bad }), { status: 400 })
      assert.throws(() => encode({ gpu_ffn_layers: bad }), { status: 400 })
    }
  }
  assert.throws(() => payload('POST', '/api/v1/tokenize', { model_id: 1, text: 'hi', kv_type: 'q4_0' }))
  assert.throws(() => payload('POST', '/v1/embeddings', { model: 'embedding', input: 'x', gpu_ffn_layers: 0 }))
})

test('real TLS transports with a loopback backend', { timeout: 30_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'fyodor-remote-test-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const { key, cert, ca } = testTLS(dir)
  const requests = []
  const { promise: disconnected, resolve: reportClose } = Promise.withResolvers()
  const backend = http.createServer(async (req, res) => {
    let text = ''
    for await (const chunk of req) text += chunk
    requests.push({ path: req.url, text, headers: req.headers })
    if (req.url === '/api/v1/runtime') {
      res.writeHead(302, { Location: '/api/v1/shutdown' }).end()
    } else if (req.url === '/api/v1/embedding') {
      res.writeHead(422).end('sensitive local message ' + env.FYODOR_TOKEN)
    } else if (req.url.endsWith('/generate') || req.url.endsWith('/completions')) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' })
      const event = Buffer.from('data: ' + JSON.stringify(frame) + '\r\n\r\n')
      const cut = event.indexOf('🐆') + 1
      res.write(event.subarray(0, cut))
      setImmediate(() => {
        res.write(event.subarray(cut))
        if (text.includes('hold')) res.once('close', reportClose)
        else if (text.includes('incomplete')) res.end()
        else res.end('data: [DONE]\n\n')
      })
    } else {
      res.writeHead(200, { 'Content-Type': 'application/json', 'X-Private': 'sensitive' })
      res.end(JSON.stringify({ ok: true, path: '/home/me/model.gguf', bind: '127.0.0.1',
        models: [{ id: 1, path: 'C:\\Users\\Private\\m.gguf', execution_error: 'oops', secret: 'sensitive' }],
        text: env.FYODOR_TOKEN + ' ' + env.FYODOR_REMOTE_TOKEN + ' E:\\Private\\m.gguf' }))
    }
  })
  backend.listen(0, '127.0.0.1')
  await once(backend, 'listening')
  const base = 'http://127.0.0.1:' + backend.address().port
  const args = ['--bind', '127.0.0.1', '--port', '8443', '--cert', cert, '--key', key,
    '--backend', base, '--origin', origin]
  const gateway = createGateway(configuration(args, env))
  gateway.listen(0, '127.0.0.1')
  await once(gateway, 'listening')
  const port = gateway.address().port
  const clients = new Set()
  t.after(() => {
    for (const ws of clients) ws.terminate()
    gateway.close()
    gateway.closeAllConnections()
    backend.close()
    backend.closeAllConnections()
  })
  function request(path, body, headers = {}) {
    return new Promise((resolve, reject) => {
      const wire = body === undefined ? undefined : JSON.stringify(body)
      const req = https.request({ ca, hostname: '127.0.0.1', port, path, agent: false,
        method: wire ? 'POST' : 'GET', headers: {
          Authorization: 'Bearer ' + env.FYODOR_REMOTE_TOKEN, 'Content-Type': 'application/json',
          ...headers,
        } }, async res => {
        let text = ''
        res.setEncoding('utf8')
        for await (const chunk of res) text += chunk
        resolve({ status: res.statusCode, headers: res.headers, text })
      })
      req.on('error', reject)
      req.end(wire)
    })
  }
  async function connect(options = {}) {
    const ws = new WebSocket('wss://127.0.0.1:' + port + '/ws', { ca, ...options })
    clients.add(ws)
    await once(ws, 'open')
    const messages = on(ws, 'message', { close: ['close'] })
    return {
      ws, send: message => ws.send(JSON.stringify(message)),
      read: async () => JSON.parse((await messages.next()).value[0].toString()),
    }
  }
  const auth = { type: 'auth', token: env.FYODOR_REMOTE_TOKEN }
  await t.test('rejects non-loopback endpoints, ambiguous origins, shared tokens and missing TLS settings', () => {
    for (const endpoint of ['http://localhost:80', 'http://127.0.0.1:80@localhost', base + '/', base + '?x', 'http://127.0.0.1:65536'])
      assert.throws(() => configuration(args.map(a => a === base ? endpoint : a), env))
    assert.throws(() => configuration(args.slice(2), env))
    assert.throws(() => configuration(args.map(a => a === origin ? '*' : a), env))
    assert.throws(() => configuration(args, { ...env, FYODOR_TOKEN: env.FYODOR_REMOTE_TOKEN }))
    assert.throws(() => configuration(args, { ...env, FYODOR_REMOTE_TOKEN: 'test' }))
    assert.throws(() => configuration(args.filter(a => a !== '--key' && a !== key), env))
  })
  await t.test('blocks unauthorized requests and disallowed origins before contacting backend', async () => {
    assert.equal((await request('/v1/models', undefined, { Authorization: 'Bearer ' + env.FYODOR_TOKEN })).status, 401)
    assert.equal((await request('/v1/models', undefined, { Origin: origin + '.evil' })).status, 403)
    assert.equal((await request('/api/v1/shutdown', {})).status, 404)
    assert.equal((await request('/api/v1/generate', { ...prompt, tools: [] })).status, 400)
    assert.equal((await request('/api/v1/generate', { ...prompt, prompt: 'a'.repeat(requestLimit) })).status, 413)
    await assert.rejects(connect({ origin: 'null' }), /403/)
    const client = await connect()
    const closed = once(client.ws, 'close')
    client.send({ id: '1', method: 'GET', path: '/v1/models' })
    client.send(auth)
    assert.equal((await client.read()).status, 401)
    assert.equal((await closed)[0], 1008)
    assert.equal(requests.length, 0)
  })
  await t.test('forwards only the local credential and public response fields', async () => {
    const res = await request('/api/v1/models', undefined, { Origin: origin, Cookie: 'blocked', 'X-Private': 'blocked' })
    assert.equal(res.status, 200)
    assert.equal(res.headers['access-control-allow-origin'], origin)
    assert.equal(res.headers['x-private'], undefined)
    assert.deepEqual(JSON.parse(res.text), { ok: true, models: [{ id: 1 }], text: '[redacted] [redacted] [path]' })
    const { headers } = requests.at(-1)
    assert.equal(headers.authorization, 'Bearer ' + env.FYODOR_TOKEN)
    assert.equal(headers.cookie, undefined)
    assert.equal(headers['x-private'], undefined)
    assert.equal(headers.origin, undefined)
    assert.equal((await request('/api/v1/runtime')).status, 502)
    assert.equal(requests.at(-1).path, '/api/v1/runtime')
    const rejected = await request('/api/v1/embedding')
    assert.equal(rejected.status, 422)
    assert.equal(rejected.text.includes(env.FYODOR_TOKEN), false)
  })
  await t.test('HTTPS and WSS transport JSON and split UTF-8 SSE events', async () => {
    const controls = { kv_type: 'q4_0', draft_model_id: 2, speculative_tokens: 4, gpu_ffn_layers: 0 }
    const res = await request('/api/v1/generate', { ...prompt, ...controls })
    assert.deepEqual(JSON.parse(requests.at(-1).text), { ...prompt, ...controls })
    assert.equal(res.text, 'data: ' + JSON.stringify(frame) + '\n\ndata: [DONE]\n\n')
    const c = await connect({ origin })
    c.send(auth)
    assert.deepEqual(await c.read(), { type: 'ready' })
    c.send({ id: 'a', method: 'GET', path: '/v1/models' })
    const response = await c.read()
    assert.equal(response.type, 'done')
    assert.deepEqual(response.data.models, [{ id: 1 }])
    c.send({ id: 'b', method: 'POST', path: '/v1/chat/completions', body: { ...chat, ...controls } })
    assert.deepEqual(await c.read(), { type: 'data', id: 'b', data: frame })
    assert.deepEqual(await c.read(), { type: 'done', id: 'b', data: null })
    assert.deepEqual(JSON.parse(requests.at(-1).text), { ...chat, ...controls })
    c.send({ id: 'c', method: 'POST', path: '/api/v1/generate', body: { ...prompt, prompt: 'incomplete' } })
    assert.equal((await c.read()).type, 'data')
    assert.equal((await c.read()).status, 502)
    c.ws.close()
  })
  await t.test('cancellation aborts backend sockets and bounded jobs reject duplicates or excess work', async () => {
    const c = await connect()
    c.send(auth)
    await c.read()
    const hold = { id: 'a', method: 'POST', path: '/api/v1/generate', body: { ...prompt, prompt: 'hold' } }
    c.send(hold)
    assert.equal((await c.read()).type, 'data')
    c.send(hold)
    assert.equal((await c.read()).status, 409)
    c.send({ ...hold, id: 'b' })
    assert.equal((await c.read()).type, 'data')
    c.send({ ...hold, id: 'c' })
    assert.equal((await c.read()).status, 429)
    c.send({ type: 'cancel', id: 'a' })
    assert.deepEqual(await c.read(), { id: 'a', type: 'error', status: 499, message: 'Cancelled' })
    await disconnected
    c.ws.close()
  })
})
