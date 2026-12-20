import { timingSafeEqual } from 'node:crypto'
import { readFileSync } from 'node:fs'
import http from 'node:http'
import https from 'node:https'
import { isIP } from 'node:net'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'
import { WebSocket, WebSocketServer } from 'ws'
import { Failure, fields, payload, readResponse, requestLimit, responseLimit, route } from './protocol.mjs'

const deadline = 120_000
const maxJobs = 4
const maxSockets = 32
const isToken = s => typeof s === 'string' && /^[0-9a-f]{64}$/i.test(s)
const authorized = (given, expected) => isToken(given) &&
  timingSafeEqual(Buffer.from(given), Buffer.from(expected))
const portNumber = s => /^[1-9][0-9]{0,4}$/.test(s) && Number(s) <= 65535
const asFailure = error => error instanceof Failure ? error : new Failure(502, 'Backend unavailable')
const abortReason = signal => signal.aborted ? signal.reason : undefined
const cancelled = () => new Failure(499, 'Cancelled')

export function configuration(args, env = process.env) {
  const { values } = parseArgs({ args, options: Object.fromEntries(
    ['backend', 'bind', 'port', 'cert', 'key', 'origin'].map(k => [k, { type: 'string' }])) })
  const match = /^http:\/\/127\.0\.0\.1:([0-9]+)$/.exec(values.backend)
  if (!match || !portNumber(match[1]) || !isIP(values.bind) || !portNumber(values.port) ||
      !values.key || !values.cert) throw new Error('Invalid gateway settings')
  if (values.origin !== undefined) {
    const url = new URL(values.origin)
    if (url.protocol !== 'https:' || url.origin !== values.origin) throw new Error('Invalid origin')
  }
  const local = env.FYODOR_TOKEN, remote = env.FYODOR_REMOTE_TOKEN
  if (!isToken(local) || !isToken(remote) || authorized(local.toLowerCase(), remote.toLowerCase()))
    throw new Error('Two distinct 64-hex tokens are required')
  return {
    local, remote, port: Number(values.port), bind: values.bind, backendPort: Number(match[1]),
    origin: values.origin, key: readFileSync(values.key), cert: readFileSync(values.cert),
  }
}

async function readBody(req) {
  if (req.method === 'GET') {
    if (req.headers['transfer-encoding'] || Number(req.headers['content-length'])) throw new Failure(400, 'Unexpected GET body')
    return undefined
  }
  if (!/^application\/json(?:\s*;\s*charset=utf-8)?$/i.test(req.headers['content-type'] ?? '') ||
      req.headers['content-encoding']) throw new Failure(415, 'Expected uncompressed JSON')
  const chunks = []
  let size = 0
  // Enforce the same bound for chunked and fixed bodies. A small overrun
  // should receive its 413 without a TLS close racing the client's upload.
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    if ((size += chunk.length) > requestLimit) throw new Failure(413, 'Payload too large')
    chunks.push(chunk)
  }
  try { return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks))) }
  catch { throw new Failure(400, 'Invalid JSON') }
}

function backend(config, method, path, body, signal) {
  // Fixed address, no proxy, redirects or client-supplied headers.
  return new Promise((resolve, reject) => {
    const headers = { Authorization: 'Bearer ' + config.local, Connection: 'close' }
    if (body !== undefined) {
      headers['Content-Type'] = 'application/json'
      headers['Content-Length'] = Buffer.byteLength(body)
    }
    const req = http.request({
      hostname: '127.0.0.1', port: config.backendPort, method, path, headers, signal, agent: false,
    }, resolve)
    req.on('error', reject)
    req.end(body)
  })
}

function writeSSE(res, event) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { res.destroy(); reject(cancelled()) }, 10_000)
    res.write('data: ' + JSON.stringify(event) + '\n\n', error => {
      clearTimeout(timer)
      if (error) reject(cancelled())
      else resolve()
    })
  })
}

export function createGateway(config) {
  const server = https.createServer({
    key: config.key, cert: config.cert, minVersion: 'TLSv1.2', handshakeTimeout: 5000,
    maxHeaderSize: 8192, headersTimeout: 8000, requestTimeout: 15_000,
    connectionsCheckingInterval: 1000, keepAliveTimeout: 5000,
  })
  server.maxConnections = maxSockets
  server.setTimeout(deadline + 10_000)
  const sockets = new WebSocketServer({ noServer: true, perMessageDeflate: false, maxPayload: requestLimit })
  const secrets = [config.local, config.remote]
  let active = 0

  function allowedOrigin(req) {
    const origins = req.headersDistinct.origin
    return !origins || (origins.length === 1 && origins[0] === config.origin)
  }

  async function run(method, path, body, controller, onEvent) {
    const wire = payload(method, path, body)
    if (active >= maxJobs) throw new Failure(429, 'Gateway busy')
    ++active
    const timer = setTimeout(() => controller.abort(new Failure(504, 'Request timed out')), deadline)
    const { signal } = controller
    let response
    try {
      response = await backend(config, method, path, wire, signal)
      const status = response.statusCode
      if (status !== 200) throw new Failure(
        status >= 400 && status < 500 && status !== 401 ? status : 502, 'Backend rejected request')
      const result = await readResponse(response, secrets, async data => {
        signal.throwIfAborted()
        await onEvent(data)
      })
      signal.throwIfAborted()
      return result
    } catch (error) {
      throw asFailure(abortReason(signal) ?? error)
    } finally {
      response?.destroy()
      clearTimeout(timer)
      --active
    }
  }

  server.on('request', async (req, res) => {
    const controller = new AbortController()
    res.once('close', () => controller.abort(cancelled()))
    res.on('error', () => controller.abort(cancelled()))
    res.setHeader('Cache-Control', 'no-store')
    res.setHeader('X-Content-Type-Options', 'nosniff')
    res.setHeader('Connection', 'close')
    try {
      if (!allowedOrigin(req)) throw new Failure(403, 'Origin denied')
      if (req.headers.origin) {
        res.setHeader('Access-Control-Allow-Origin', config.origin)
        res.setHeader('Vary', 'Origin')
        if (req.method === 'OPTIONS') {
          route(req.headers['access-control-request-method'], req.url)
          res.setHeader('Access-Control-Allow-Methods', 'GET, POST')
          res.setHeader('Access-Control-Allow-Headers', 'Authorization, Content-Type')
          res.writeHead(204).end()
          return
        }
      }
      const auth = req.headers.authorization
      if (req.headersDistinct.authorization?.length !== 1 || !auth?.startsWith('Bearer ') ||
          !authorized(auth.slice(7), config.remote)) throw new Failure(401, 'Authentication required')
      route(req.method, req.url)
      const body = await readBody(req)
      const result = await run(req.method, req.url, body, controller, async data => {
        if (!res.headersSent) res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' })
        await writeSSE(res, data)
      })
      if (result === null) {
        if (!res.headersSent) res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' })
        res.end('data: [DONE]\n\n')
      } else res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(result))
    } catch (error) {
      if (res.destroyed) return
      const { status, message } = asFailure(error)
      if (res.headersSent) res.end('data: ' + JSON.stringify({ error: { message, status } }) + '\n\n')
      else res.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: { message, status } }))
    }
  })

  server.on('upgrade', (req, socket, head) => {
    socket.on('error', () => socket.destroy())
    if (req.method !== 'GET' || req.url !== '/ws' || !allowedOrigin(req) ||
        req.headers['sec-websocket-protocol'] || req.headers['sec-websocket-version'] !== '13' ||
        sockets.clients.size >= 16) {
      socket.end('HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
      return
    }
    sockets.handleUpgrade(req, socket, head, ws => sockets.emit('connection', ws))
  })

  sockets.on('connection', ws => {
    const jobs = new Map()
    let ready = false, rejected = false, writes = 0
    const authTimer = setTimeout(() => ws.terminate(), 5000)
    let lastActivity = Date.now()
    const idle = setInterval(() => {
      if (Date.now() - lastActivity > 180_000) ws.terminate()
    }, 15_000)
    ws.on('error', () => ws.terminate())
    ws.on('close', () => {
      clearTimeout(authTimer)
      clearInterval(idle)
      for (const job of jobs.values()) job.abort(cancelled())
    })
    function send(frame) {
      if (ws.readyState !== WebSocket.OPEN) return Promise.reject(cancelled())
      const wire = JSON.stringify(frame)
      if (writes >= 16 || ws.bufferedAmount + Buffer.byteLength(wire) > responseLimit + 1024) {
        ws.terminate()
        return Promise.reject(cancelled())
      }
      return new Promise((resolve, reject) => {
        ++writes
        const timer = setTimeout(() => { ws.terminate(); reject(cancelled()) }, 10_000)
        ws.send(wire, error => {
          --writes
          clearTimeout(timer)
          if (error) reject(cancelled())
          else resolve()
        })
      })
    }
    async function handle(buffer, binary) {
      let frame, id = null
      try {
        if (binary) throw new Failure(400, 'Text JSON required')
        try { frame = JSON.parse(buffer.toString('utf8')) }
        catch { throw new Failure(400, 'Invalid JSON') }
        if (!ready) {
          if (!fields(frame, ['type', 'token']) || frame.type !== 'auth' ||
              !authorized(frame.token, config.remote)) throw new Failure(401, 'Authentication required')
          clearTimeout(authTimer)
          ready = true
          await send({ type: 'ready' })
          return
        }
        if (typeof frame?.id !== 'string' || !/^[A-Za-z0-9_-]{1,64}$/.test(frame.id))
          throw new Failure(400, 'Invalid request ID')
        id = frame.id
        if (frame.type === 'cancel' && fields(frame, ['type', 'id'])) {
          if (!jobs.has(id)) throw new Failure(404, 'Unknown request ID')
          jobs.get(id).abort(cancelled())
          return
        }
        if (!fields(frame, ['id', 'method', 'path', 'body'])) throw new Failure(400, 'Invalid envelope')
        if (jobs.has(id)) throw new Failure(409, 'Duplicate request ID')
        if (jobs.size >= 2) throw new Failure(429, 'Connection busy')
        const controller = new AbortController()
        jobs.set(id, controller)
        try {
          const data = await run(frame.method, frame.path, frame.body, controller,
            chunk => send({ id, type: 'data', data: chunk }))
          await send({ id, type: 'done', data })
        } finally {
          jobs.delete(id)
        }
      } catch (error) {
        const { status, message } = asFailure(error)
        const terminal = !ready
        if (terminal) rejected = true
        await send({ type: 'error', id, status, message })
        if (terminal) ws.close(1008, 'Authentication failed')
      }
    }
    ws.on('message', (buffer, binary) => {
      if (rejected || ws.readyState !== WebSocket.OPEN) return
      lastActivity = Date.now()
      handle(buffer, binary).catch(() => ws.terminate())
    })
  })
  return server
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const config = configuration(process.argv.slice(2))
    const server = createGateway(config)
    server.on('error', () => {
      console.error('Gateway listener failed')
      process.exitCode = 1
    })
    server.listen(config.port, config.bind, () => console.log('Fyodor HTTPS/WSS gateway listening on port', config.port))
  } catch {
    console.error('Supply --bind IP --port PORT --backend http://127.0.0.1:PORT --cert CERT --key KEY [--origin https://HOST] and two distinct 64-hex FYODOR_TOKEN and FYODOR_REMOTE_TOKEN values.')
    process.exitCode = 1
  }
}
