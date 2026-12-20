import assert from 'node:assert/strict'
import { execFile, execFileSync } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { once } from 'node:events'
import { mkdtempSync, readFileSync } from 'node:fs'
import http from 'node:http'
import { delimiter, join, resolve } from 'node:path'
import { promisify } from 'node:util'
import { configuration, createGateway } from '../../scripts/remote/gateway.mjs'
import { testTLS } from '../../scripts/remote/test-tls.mjs'

if (!process.argv[2]) throw new Error('Expected the APK output directory')
const output = resolve(process.argv[2])
const work = mkdtempSync(join(output, 'smoke-'))
const { key, cert } = testTLS(work)
const trust = join(work, 'test.p12')
const json = join(work, 'json.jar')
// Android provides org.json. Only the standalone JVM smoke test needs this jar.
execFileSync('curl', ['-fsSL', '--proto', '=https', '-o', json,
  'https://repo.maven.apache.org/maven2/org/json/json/20240303/json-20240303.jar'])
assert.equal(createHash('sha256').update(readFileSync(json)).digest('hex'),
  '3cf6cd6892e32e2b4c1c39e0f52f5248a2f5b37646fdfbb79a66b46b618414ed')
const cp = [json, join(output, 'deps', '*'), work].join(delimiter)
execFileSync('javac', ['-encoding', 'UTF-8', '-cp', cp, '-d', work,
  'android/src/ai/fyodor/remote/RemoteClient.java', 'android/tests/RemoteSmoke.java'])
execFileSync('keytool', ['-importcert', '-file', cert, '-keystore', trust, '-storepass', 'changeit', '-noprompt'])
const backend = http.createServer(async (req, res) => {
  if (req.url === '/v1/models') {
    res.setHeader('content-type', 'application/json')
    res.end(JSON.stringify({ data: [{ id: '1' }, { id: 'embedding', type: 'embedding' }] }))
    return
  }
  assert.equal(req.url, '/v1/chat/completions')
  let input = ''
  for await (const chunk of req) input += chunk
  const body = JSON.parse(input)
  assert.equal(body.model, '1')
  assert.equal(body.stream, true)
  assert.equal(body.max_tokens, 128)
  res.writeHead(200, { 'content-type': 'text/event-stream' })
  res.write('data: {"choices":[{"delta":{"content":"Hello 🐆"}}]}\n\n')
  if (body.messages[0].content !== 'stop') res.end('data: [DONE]\n\n')
})
backend.listen(0, '127.0.0.1')
await once(backend, 'listening')
const env = { FYODOR_TOKEN: randomBytes(32).toString('hex'), FYODOR_REMOTE_TOKEN: randomBytes(32).toString('hex') }
const gateway = createGateway(configuration(['--bind', '127.0.0.1', '--port', '8443', '--cert', cert,
  '--key', key, '--backend', 'http://127.0.0.1:' + backend.address().port], env))
gateway.listen(0, '127.0.0.1')
await once(gateway, 'listening')
try {
  await promisify(execFile)('java', ['-Djavax.net.ssl.trustStore=' + trust, '-Djavax.net.ssl.trustStorePassword=changeit',
    '-cp', cp, 'ai.fyodor.remote.RemoteSmoke', 'wss://127.0.0.1:' + gateway.address().port],
  { env: { ...process.env, TEST_REMOTE_TOKEN: env.FYODOR_REMOTE_TOKEN }, timeout: 20000 })
  console.log('WSS authentication, model listing, Unicode streaming, completion and cancellation passed.')
} finally {
  gateway.close()
  backend.close()
  backend.closeAllConnections()
}
