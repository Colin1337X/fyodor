# Fyodor remote inference

This optional Node.js process serves HTTPS and WSS for models already loaded on
the same computer. It starts only when you run it. Keep the Fyodor backend
bound to `127.0.0.1`. The gateway accepts only `http://127.0.0.1:PORT` as its
backend and never follows redirects.

## Start the gateway

Use Node.js 22 or newer. Extract the remote gateway ZIP from the [Fyodor release](https://github.com/Colin1337X/fyodor/releases/latest) and open its top-level folder. The ZIP includes the locked dependency. For a source checkout, install it from the repository root instead.

```sh
npm ci --prefix scripts/remote --ignore-scripts
```

Start the local Fyodor backend and load your models locally. Obtain the local
port and 64-hex token from its private `FYODOR_READY` line. Keep that token on
the host. Set `FYODOR_TOKEN` in the gateway environment only. Use a separate
random 32-byte secret encoded as 64 hexadecimal digits for `FYODOR_REMOTE_TOKEN`.
Give remote clients only the second token through a private channel. Keep both
tokens, certificates and private keys out of source control.

The following PowerShell 7 example prompts for the local token and creates a
fresh remote token. Save the generated remote token in your password manager
before starting the gateway. In a private session you can copy it with
`Set-Clipboard -Value $env:FYODOR_REMOTE_TOKEN`. Clear the clipboard after
saving it. Replace the ports, certificate chain and PEM key
paths with your own.

```powershell
$env:FYODOR_TOKEN = Read-Host -MaskInput 'Local Fyodor token'
$env:FYODOR_REMOTE_TOKEN = node -e "process.stdout.write(require('node:crypto').randomBytes(32).toString('hex'))"
node scripts/remote/gateway.mjs --bind 127.0.0.1 --port 8443 --backend http://127.0.0.1:8080 --cert /secure/fullchain.pem --key /secure/key.pem
```

This example listens only on loopback. For your phone, explicitly bind the
gateway to the host's private LAN or VPN IP and restrict the firewall to the
intended clients. Use a certificate trusted by the client that covers the
hostname or IP used to connect. Keep TLS verification enabled. If a remote
token leaks, stop the gateway and restart it with a new random token. Restart
with the new local token whenever the backend rotates its credential.

Native clients can omit `Origin`. Browser access requires one exact canonical
HTTPS origin, such as `--origin https://chat.example.org`. Values with paths,
wildcards, or a trailing slash are invalid. Any other supplied origin is
rejected, including `null`. Authentication is still required. The gateway
answers preflight only for a permitted method, path and configured origin.

## HTTPS

Send `Authorization: Bearer <remote token>` and use `Content-Type: application/json`
for POST. The same method, path and request fields are available over WSS.
Query strings, redirects, unknown fields and arbitrary upstream headers are
disallowed.

| Method | Path | Input |
| --- | --- | --- |
| GET | `/api/v1/health`, `/api/v1/capabilities`, `/api/v1/runtime` | None |
| GET | `/api/v1/models`, `/v1/models`, `/api/v1/embedding` | None |
| POST | `/api/v1/model/info` | Numeric `model_id` |
| POST | `/api/v1/tokenize` | Numeric `model_id` and `text` |
| POST | `/api/v1/generate` | Numeric `model_id`, `prompt`, optional sampling settings and `max_output_bytes` |
| POST | `/v1/chat/completions` | Decimal model ID string and 1–256 plain-text `messages` with `system`, `user` or `assistant` roles |
| POST | `/v1/embeddings`, `/api/v1/embeddings` | `model: "embedding"` and `input` containing one string or 1–32 strings. Only float encoding is supported. The native route also accepts an omitted model. |

Both generation routes accept `max_tokens`, `temperature`, `top_p`, `top_k`,
`seed`, `presence_penalty`, `frequency_penalty`, `stop` and `stream`.
Chat also accepts `max_completion_tokens`, `n: 1` and
`stream_options: {"include_usage":true}`. Use only one output token limit.

Both generation routes also accept the following per-request settings over HTTPS and WSS.

| Field | Allowed values |
| --- | --- |
| `engine` | `nya` (default), `taffy` or its original ID `llama-fyodor` |
| `taffy_threads` | 1 through 512 for direct Taffy execution |
| `taffy_batch` | 1 through 8192 for direct Taffy execution |
| `kv_type` | `f32`, `f16`, `q8_0`, `q4_0`, `turboquant3` or `turboquant4` |
| `draft_model_id` | Positive safe integer identifying a compatible draft or Gemma 4 MTP assistant already loaded locally |
| `speculative_tokens` | Integer from 1 through 32, requires `draft_model_id` |
| `gpu_ffn_layers` | Integer from 0 through 4096, subject to backend support |

These options apply only to that call. The backend checks model compatibility.

### Taffy from a remote client

1. Check `GET /api/v1/capabilities` for `taffy`, then look for `taffy_draft`
   for a regular draft, `taffy_mtp` for a Gemma 4 assistant and
   `taffy_turboquant` for packed 3-bit or 4-bit KV.
2. Use `GET /api/v1/models` for IDs and `GET /api/v1/runtime` for the base
   providers. Direct Taffy speculation needs both models loaded on CPU.
   A `gemma4-assistant` accepts draft requests only. Ordinary text models
   can also have `draft_supported` set to true.
3. For TurboQuant with GPU placement, also check `taffy_turboquant_cuda`.
   If `taffy_split_active` is true, the host keeps the entire packed target
   cache on CUDA even with `gpu_ffn_layers` set to zero. With no active
   split, offloading only FFN layers keeps the cache on CPU. The host must
   disable Taffy paging for either speculation or TurboQuant.
   See [host configuration](../../docs/INFERENCE.md#configuring-taffy).

After checking the host’s MTP and TurboQuant flags, send this body to
`POST /api/v1/generate` over HTTPS or as the `body` of a WSS request.
Replace 1 and 2 with your loaded Gemma 4 target and matching assistant IDs.

```json
{"model_id":1,"engine":"taffy","prompt":"Describe the phases of the Moon.",
 "draft_model_id":2,"speculative_tokens":4,"kv_type":"turboquant4",
 "gpu_ffn_layers":0,"max_tokens":64}
```

Inspect `metrics.engine`, `metrics.draft_mode`, `metrics.kv_type` and
`metrics.verification_batches` to confirm execution. A compatible older
library may delegate to nya. Check `metrics.requested_engine` and
`metrics.fallback_reason`. Omit thread and batch overrides on delegated
calls and keep both penalties at zero for speculation on nya.

### Responses and access limits

HTTPS streaming uses SSE with JSON data and a final `[DONE]` marker.
Non-streaming calls return JSON. Error responses contain `error.message` and
`error.status`. The gateway removes private fields such as model paths,
filenames, local addresses and diagnostic details. Model IDs remain available.

The gateway cannot load or unload models, run tools, change process settings,
access the workspace or shut down the backend. It does not classify generated
text for sensitive information. Anyone with the remote token can run inference
on the loaded models.

## WSS

Connect to `wss://HOST:PORT/ws` using UTF-8 text frames. Send one JSON object
per frame. Send authentication within five seconds and wait for `ready` before
requesting work. A rejected authentication closes the connection.

```json
{"type":"auth","token":"<remote token>"}
{"type":"ready"}
```

Choose a unique active ID of 1–64 ASCII letters, digits, hyphens or underscores.
The following exchange assumes a text model with ID 1.

```json
{"id":"list","method":"GET","path":"/v1/models"}
{"id":"list","type":"done","data":{"object":"list","data":[{"id":"1","object":"model","owned_by":"local","created":0}]}}
{"id":"chat","method":"POST","path":"/v1/chat/completions","body":{"model":"1","messages":[{"role":"user","content":"Hello"}],"stream":true,"max_tokens":32}}
{"id":"chat","type":"data","data":{"choices":[{"index":0,"delta":{"content":"Hello"}}]}}
{"id":"chat","type":"done","data":null}
```

Streaming delivers a `data` frame for each parsed SSE event. Some events carry
only role, completion or usage information. The final `done` has null data
for a stream and the full JSON result for other calls. An `error` ends an
unsuccessful call. To interrupt an active request on the same connection,
send its ID with `cancel`.

```json
{"type":"cancel","id":"chat"}
{"type":"error","id":"chat","status":499,"message":"Cancelled"}
```

Cancellation or disconnect aborts the local HTTP request. Backend processing
stops when its handler detects the closed socket. Non-streaming work may run
to completion. There is no remote backend-wide cancellation operation.

## Limits and verification

The gateway allows 32 incoming connections, 16 WSS clients, four simultaneous
backend calls and two per WSS connection. Requests are limited to 256 KiB,
backend replies to 4 MiB and individual inference calls to 120 seconds.
Streaming waits for client writes and disconnects stalled readers after ten
seconds. WSS clients idle for three minutes are disconnected. Local backend
limits also apply.

Tests require OpenSSL on PATH. Both tests use fresh, explicitly trusted TLS
certificates and ephemeral IPv4 loopback ports. Run the real backend test
with paths to a native backend, a generation-capable GGUF and a Nomic Embed
Text v2 MoE GGUF. It starts a separate disposable backend, loads models through
the local API, and checks WSS authentication, restricted routes, model listing,
native generation and chat streaming with `q4_0` KV, embedding similarity, and
recovery after disconnect.

```sh
npm --prefix scripts/remote test
node scripts/remote/smoke-native.mjs ./build/fyodor-backend ./build/backend/test_models/pretraining.trained.gguf /models/nomic-embed-text-v2-moe-q8_0.gguf
```

See the [Node.js HTTPS API](https://nodejs.org/docs/latest-v22.x/api/https.html)
and [ws server options](https://github.com/websockets/ws/blob/master/doc/ws.md#class-websocketserver)
for the underlying transport settings.
