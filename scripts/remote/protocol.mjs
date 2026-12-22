// Exact (method, path) pairs. Never resolve a client-provided URL.
const get = new Set([
  '/api/v1/health', '/api/v1/capabilities', '/api/v1/models', '/api/v1/runtime',
  '/api/v1/embedding', '/v1/models',
])
const generation = ['max_tokens', 'temperature', 'top_p', 'top_k', 'seed', 'stream', 'stop',
  'kv_type', 'draft_model_id', 'speculative_tokens', 'gpu_ffn_layers',
  'engine', 'taffy_threads', 'taffy_batch', 'presence_penalty', 'frequency_penalty']
const kvTypes = new Set(['f32', 'f16', 'q8_0', 'q4_0', 'turboquant3', 'turboquant4'])
const embedding = ['model', 'input', 'encoding_format']
const post = new Map([
  ['/api/v1/model/info', ['model_id']],
  ['/api/v1/tokenize', ['model_id', 'text']],
  ['/api/v1/generate', ['model_id', 'prompt', 'max_output_bytes', ...generation]],
  ['/api/v1/embeddings', embedding],
  ['/v1/embeddings', embedding],
  ['/v1/chat/completions', ['model', 'messages', 'max_completion_tokens', 'stream_options',
    'n', ...generation]],
])

export class Failure extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

export function fields(obj, names) {
  return !!obj && typeof obj === 'object' && !Array.isArray(obj) &&
    Object.keys(obj).every(k => names.includes(k))
}

export function route(method, path) {
  if (method === 'GET' ? get.has(path) : method === 'POST' && post.has(path)) return
  throw new Failure(404, 'Route unavailable')
}

function strings(value, limit) {
  return typeof value === 'string' || (Array.isArray(value) && value.length > 0 &&
    value.length <= limit && value.every(item => typeof item === 'string'))
}

// Unknown keys and nested content fail closed, including tools, file inputs,
// URL media, model paths, process controls and arbitrary backend headers.
export function payload(method, path, body) {
  route(method, path)
  const invalid = () => { throw new Failure(400, 'Invalid or unsupported request fields') }
  if (method === 'GET') {
    if (body != null && !fields(body, [])) invalid()
    return undefined
  }
  if (!fields(body, post.get(path))) invalid()
  if (path.endsWith('/embeddings')) {
    if (!strings(body.input, 32) || (body.model !== 'embedding' &&
        (body.model !== undefined || path === '/v1/embeddings')) ||
        (body.encoding_format !== undefined && body.encoding_format !== 'float')) invalid()
  } else if (path === '/v1/chat/completions') {
    if (typeof body.model !== 'string' || !/^[1-9][0-9]{0,19}$/.test(body.model) ||
        !Array.isArray(body.messages) || !body.messages.length || body.messages.length > 256 ||
        !body.messages.every(m => fields(m, ['role', 'content']) &&
          ['system', 'user', 'assistant'].includes(m.role) && typeof m.content === 'string')) invalid()
    if (body.stream_options !== undefined && (!fields(body.stream_options, ['include_usage']) ||
        typeof body.stream_options.include_usage !== 'boolean')) invalid()
  } else {
    if (!Number.isSafeInteger(body.model_id) || body.model_id < 1) invalid()
    if (path === '/api/v1/generate' && typeof body.prompt !== 'string') invalid()
    if (path === '/api/v1/tokenize' && typeof body.text !== 'string') invalid()
  }
  if (body.stream !== undefined && typeof body.stream !== 'boolean') invalid()
  if (body.stop !== undefined && !strings(body.stop, 4)) invalid()
  if (body.engine !== undefined && !['nya', 'taffy', 'llama-fyodor'].includes(body.engine)) invalid()
  for (const [value, max] of [[body.taffy_threads, 512], [body.taffy_batch, 8192]]) {
    if (value !== undefined && (!['taffy', 'llama-fyodor'].includes(body.engine) ||
        !Number.isSafeInteger(value) || value < 1 || value > max)) invalid()
  }
  if (body.kv_type !== undefined && !kvTypes.has(body.kv_type)) invalid()
  if (body.draft_model_id !== undefined &&
      (!Number.isSafeInteger(body.draft_model_id) || body.draft_model_id < 1)) invalid()
  if (body.speculative_tokens !== undefined &&
      (body.draft_model_id === undefined || !Number.isSafeInteger(body.speculative_tokens) ||
       body.speculative_tokens < 1 || body.speculative_tokens > 32)) invalid()
  if (body.gpu_ffn_layers !== undefined &&
      (!Number.isSafeInteger(body.gpu_ffn_layers) || body.gpu_ffn_layers < 0 || body.gpu_ffn_layers > 4096)) invalid()
  for (const key of ['max_tokens', 'max_completion_tokens', 'max_output_bytes', 'temperature',
    'top_p', 'top_k', 'seed', 'presence_penalty', 'frequency_penalty', 'n']) {
    if (body[key] !== undefined && !Number.isFinite(body[key])) invalid()
  }
  return JSON.stringify(body)
}

// Only public fields survive a backend version change. Never relay a raw
// diagnostic, local filename, token, socket address or arbitrary HTTP header.
const publicKeys = new Set((
  'ok version status engine_version uptime_seconds native_streaming native_stop_sequences embeddings ' +
  'taffy taffy_split taffy_split_active llama_fyodor llama_fyodor_split llama_fyodor_split_active ' +
  'taffy_mtp taffy_draft taffy_turboquant taffy_turboquant_cuda draft_mode draft_weights_bytes draft_kv_bytes draft_device_kv_bytes draft_device_weights_bytes ' +
  'taffy_controls taffy_options taffy_threads taffy_batch base_compute requested_engine fallback_reason ' +
  'kv_types models model id file_size format format_version ' +
  'tensor_count metadata_count architecture inference_supported generation_supported draft_supported ' +
  'capabilities compiled cpu cuda vulkan rocm mlx limits request_bytes output_bytes generation_tokens ' +
  'model_id compute context_length embedding_length layers attention_heads kv_heads vocabulary_size ' +
  'experts sliding_window mtp_assistant count tokens data object dimensions type created owned_by ' +
  'embedding choices index message role content delta finish_reason text prompt_tokens generated_tokens ' +
  'seed stop_reason draft_tokens accepted_draft_tokens target_steps usage total_tokens completion_tokens metrics engine ' +
  'execution kv_type page_size paged_attention_calls host_kv_bytes device_kv_bytes device_weights_bytes ' +
  'device_scratch_bytes gpu_ffn_layers gpu_ffn_calls verification_batches verification_ms rollback_ms draft_ms prompt_ms ttft_ms ' +
  'decode_ms decode_tokens tokens_per_second logprobs'
).split(' '))

export function sanitize(value, secrets, depth = 0) {
  if (depth > 12) throw new Failure(502, 'Invalid backend response')
  if (Array.isArray(value)) return value.map(item => sanitize(item, secrets, depth + 1))
  if (value && typeof value === 'object') {
    if (Object.hasOwn(value, 'error')) throw new Failure(502, 'Backend inference failed')
    const clean = {}
    for (const [key, item] of Object.entries(value)) {
      if (publicKeys.has(key)) clean[key] = sanitize(item, secrets, depth + 1)
    }
    return clean
  }
  if (typeof value === 'string') {
    for (const token of secrets) value = value.replaceAll(token, '[redacted]')
    return value.replace(/(?:\b[a-z]:[\\/]|\\\\|file:\/\/\/|\/(?:home|Users|root|mnt|var|opt|tmp|private|etc)\/)[^\r\n"<>]*/gi, '[path]')
  }
  return value
}

export const requestLimit = 256 * 1024
export const responseLimit = 4 * 1024 * 1024

// SSE boundaries can split both UTF-8 scalars and CRLF pairs. Wait for each
// downstream write before reading more. A broken stream never signals success.
export async function readResponse(response, secrets, onEvent) {
  const mime = response.headers['content-type']?.split(';')[0].trim().toLowerCase()
  const sse = mime === 'text/event-stream'
  const malformed = () => { throw new Failure(502, 'Invalid or incomplete backend response') }
  if (!sse && mime !== 'application/json') malformed()
  let pending = '', bytes = 0, done = false
  const decoder = new TextDecoder('utf-8', { fatal: true })
  for await (const chunk of response) {
    bytes += chunk.length
    if (bytes > responseLimit) malformed()
    pending += decoder.decode(chunk, { stream: true })
    if (!sse) continue
    let boundary
    while ((boundary = /\r?\n\r?\n/.exec(pending))) {
      const frame = pending.slice(0, boundary.index)
      pending = pending.slice(boundary.index + boundary[0].length)
      const data = frame.split(/\r?\n/).filter(line => line.startsWith('data:'))
        .map(line => line.slice(5).trimStart()).join('\n')
      if (!data) continue
      if (done) malformed()
      if (data === '[DONE]') { done = true; continue }
      await onEvent(sanitize(JSON.parse(data), secrets))
    }
    if (pending.length > requestLimit) malformed()
  }
  pending += decoder.decode()
  if (!sse) return sanitize(JSON.parse(pending), secrets)
  if (!done || pending.trim()) malformed()
  return null
}
