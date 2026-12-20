// Opt-in integration. A disposable native backend and gateway both use
// ephemeral IPv4 loopback listeners. No running desktop instance is touched.
import assert from 'node:assert/strict'
import { randomBytes } from 'node:crypto'
import { on, once } from 'node:events'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { WebSocket } from 'ws'
import { json, shutdown, startBackend, terminate } from '../../backend/tests/native_http.mjs'
import { configuration, createGateway } from './gateway.mjs'
import { testTLS } from './test-tls.mjs'

if (process.argv.length !== 5)
  throw Error('Usage: node smoke-native.mjs <backend executable> <text GGUF> <nomic-bert-moe GGUF>')
const [binary, text, embedding] = process.argv.slice(2).map(p => resolve(p))
const dir = mkdtempSync(join(tmpdir(), 'fyodor-remote-native-'))
const token = randomBytes(32).toString('hex')
const clients = new Set()
let server, gateway

try {
  const { key, cert, ca } = testTLS(dir)
  const env = { ...process.env, NYA_COMPUTE: 'cpu', NYA_CPU_THREADS: '4',
    FYODOR_STORE_PATH: join(dir, 'test.db'), CUDA_VISIBLE_DEVICES: '-1' }
  delete env.FYODOR_TOKEN
  delete env.FYODOR_REMOTE_TOKEN
  server = await startBackend(binary, dir, env)
  const load = (type, path) => json(server.request('/api/v1/' + type + '/load', { data: { path }, timeout: 60_000 }))
  const generator = (await load('model', text)).model
  const encoder = (await load('embedding', embedding)).model
  assert.equal(generator.generation_supported, true)
  assert.equal(encoder.id, 'embedding')
  const config = configuration(['--bind', '127.0.0.1', '--port', '8443', '--cert', cert,
    '--key', key, '--backend', 'http://127.0.0.1:' + server.port],
  { FYODOR_TOKEN: server.token, FYODOR_REMOTE_TOKEN: token })
  gateway = createGateway(config)
  gateway.listen(0, '127.0.0.1')
  await once(gateway, 'listening')
  async function connect(authenticate = true) {
    const socket = new WebSocket('wss://127.0.0.1:' + gateway.address().port + '/ws', { ca, handshakeTimeout: 5000 })
    clients.add(socket)
    await once(socket, 'open')
    const messages = on(socket, 'message', { close: ['close'], signal: AbortSignal.timeout(90_000) })
    const send = frame => socket.send(JSON.stringify(frame))
    async function read() {
      const { value, done } = await messages.next()
      assert.ok(!done, 'WebSocket disconnected early')
      const wire = value[0].toString()
      assert.ok(!wire.includes(server.token) && !wire.includes(token), 'Credential in remote response')
      return JSON.parse(wire)
    }
    if (authenticate) {
      send({ type: 'auth', token })
      assert.deepEqual(await read(), { type: 'ready' })
    }
    return { socket, send, read }
  }
  const controls = { kv_type: 'q4_0', gpu_ffn_layers: 0 }
  const stream = { id: 'chat', method: 'POST', path: '/v1/chat/completions',
    body: { ...controls, model: String(generator.id), messages: [{ role: 'user', content: 'Hi' }],
      stream: true, max_tokens: 3, temperature: 0, stream_options: { include_usage: true } } }
  const anonymous = await connect(false)
  const denied = once(anonymous.socket, 'close')
  anonymous.send(stream)
  assert.equal((await anonymous.read()).status, 401)
  assert.equal((await denied)[0], 1008)
  const c = await connect()
  for (const path of ['/api/v1/shutdown', '/api/v1/model/load', '/api/v1/embedding/unload', '/api/v1/tools']) {
    c.send({ id: 'blocked', method: 'POST', path, body: {} })
    assert.equal((await c.read()).status, 404)
  }
  c.send({ id: 'models', method: 'GET', path: '/v1/models' })
  const models = (await c.read()).data.data
  assert.deepEqual(models.map(m => m.id), [String(generator.id), 'embedding'])
  assert.ok(models.every(m => !m.path && !m.name))
  c.send({ id: 'generate', method: 'POST', path: '/api/v1/generate',
    body: { ...controls, model_id: generator.id, prompt: 'Hi', max_tokens: 2, temperature: 0 } })
  const generated = await c.read()
  assert.equal(generated.type, 'done', generated.message)
  assert.equal(generated.data.metrics.kv_type, controls.kv_type)
  assert.equal(generated.data.metrics.gpu_ffn_layers, controls.gpu_ffn_layers)
  c.send(stream)
  let chunks = 0, usage, finish
  for (;;) {
    const frame = await c.read()
    assert.equal(frame.id, stream.id)
    if (frame.type === 'done') { assert.equal(frame.data, null); break }
    assert.equal(frame.type, 'data', JSON.stringify(frame))
    if (frame.data.usage) usage = frame.data.usage
    if (frame.data.choices[0]?.finish_reason) finish = frame.data.choices[0].finish_reason
    chunks++
  }
  assert.ok(chunks >= 2 && finish && usage.prompt_tokens > 0)
  assert.equal(usage.total_tokens, usage.prompt_tokens + usage.completion_tokens)
  const embed = { id: 'vectors', method: 'POST', path: '/v1/embeddings',
    body: { model: 'embedding', input: ['search_query: capital of France',
      'search_document: Paris is the capital of France.', 'search_document: The moon orbits the Earth.'] } }
  c.send(embed)
  const vectors = await c.read()
  assert.equal(vectors.type, 'done', vectors.message)
  const [query, paris, moon] = vectors.data.data.map(item => item.embedding)
  const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0)
  for (const vector of [query, paris, moon]) {
    assert.equal(vector.length, encoder.dimensions)
    assert.ok(Math.abs(dot(vector, vector) - 1) < 1e-5)
  }
  assert.ok(dot(query, paris) > dot(query, moon))
  const interrupted = await connect()
  const closed = once(interrupted.socket, 'close')
  interrupted.send(stream)
  assert.equal((await interrupted.read()).type, 'data')
  interrupted.socket.terminate()
  await closed
  c.send({ id: 'health', method: 'GET', path: '/api/v1/health' })
  assert.equal((await c.read()).data.status, 'ready')
  console.log('WSS auth, access controls, model listing, stream, embeddings and disconnect passed.',
    JSON.stringify({ chunks, finish, usage, kv_type: generated.data.metrics.kv_type, dimensions: query.length,
      matching: dot(query, paris), unrelated: dot(query, moon) }))
} finally {
  for (const client of clients) client.terminate()
  gateway?.close()
  gateway?.closeAllConnections()
  try {
    if (server) {
      try { await shutdown(server) }
      finally { await terminate(server.child) }
    }
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 })
  }
}
