# Cache, offloading and auxiliary models

Open **Models** and select a text model with **nya** or **Taffy**. The controls under **Cache and decoding** apply to the next local generation. Leave a field at its runtime default to inherit the backend setting. Choose **Estimate memory** to see RAM and VRAM for the chosen context length. Direct Taffy plans with a selected draft include its weights and any separate cache. Allow extra memory for the encoder, other programs and any draft outside the estimate.

## Pick a cache and a device

- **FP32** is the standard nya cache. Choose **CPU** for compressed KV and leave nya paging off (`NYA_PAGE_SIZE=0`). FP16, Q8_0 and Q4_0 trade precision for space. The nya TurboQuant 3-bit and 4-bit reference kernels have additional head-size constraints. A smaller cache can change output and can cost extra compute.
- **GPU FFN layers** uses CUDA for the last N dense feed-forward blocks during CPU decoding. Start with a few layers. The count cannot exceed the target depth. Set it to 0 to disable this split. The CPU retains the mapped weights, attention, KV cache and batched prefill. The split uses additional VRAM and does not eliminate the host memory requirement.
- **Load draft or MTP** adds a second GGUF to the registry. Select it under **Speculative decoding** and choose a window of 1–32 tokens. Start with 4. Use the same tokenizer and normalization. Gemma 4 MTP assistants also require compatible target hidden width and local and global KV geometry. For compressed KV, select CPU for both models. Direct Taffy speculation supports presence and frequency penalties. Leave both at zero for speculative requests that run on nya.
- **Taffy** uses Fyodor’s sampler. Set temperature, top-p, top-k, seed and repetition penalties for each request. The default KV format is `f16`. Other choices include `f32`, `q8_0`, `q4_0`, `turboquant3` and `turboquant4`. With the CUDA module, select the final dense FFN layers to place on the GPU or enable **Use CUDA with Taffy on next launch** in Models and restart Fyodor. Keep the model loaded on CPU. The split handles GPU placement separately. For terminal chat use `--engine taffy --device cuda`. Check `taffy_split` for availability and `taffy_split_active` for the current selection in `GET /api/v1/capabilities`.

### Configuring Taffy

In **Models**, select **CPU** for the target, choose **Taffy**, and leave
`FYODOR_LLAMA_PAGE_SIZE` unset or set to `0` for the features below.
If a selected draft is using another provider, choose **Run draft on CPU**.
For API clients, check the corresponding flags in `GET /api/v1/capabilities`.

| Feature | Capability | How to use it |
| --- | --- | --- |
| Ordinary draft | `taffy_draft` | Load a smaller text model on CPU. It has its own cache and uses FP16 when the target uses TurboQuant. |
| Gemma 4 MTP | `taffy_mtp` | Load the matching assistant on CPU. It shares the target’s final sliding and global KV layers. With GPU attention the split places the assistant on CUDA. |
| TurboQuant | `taffy_turboquant` | Choose 3-bit or 4-bit KV. Supported Llama and Gemma 4 models need matching key and value head widths from 32 to 512. |
| TurboQuant with GPU placement | `taffy_turboquant_cuda` | Check this additional flag before enabling the CUDA split or offloading FFN layers with TurboQuant. |

You can combine TurboQuant with an ordinary draft or MTP in each of these configurations.

- For **CPU** execution, leave the CUDA split off and set **GPU FFN layers** to **0**.
- For **CUDA attention**, enable **Use CUDA with Taffy on next launch** and restart. The GPU holds the entire packed target cache and runs the MTP assistant. With `FYODOR_SPLIT=host-ffn` you can also offload the final dense FFN layers. A numeric `FYODOR_SPLIT` already places those layers, so keep **GPU FFN layers** at **0**.
- For **FFN offload only**, leave the split off and set **GPU FFN layers** above **0** on a supported dense model. Attention, the packed cache and the MTP assistant stay on CPU.

For the API, substitute your loaded target and assistant IDs in this
`POST /api/v1/generate` body. Setting `gpu_ffn_layers` to zero preserves
any attention split selected at server startup.

```json
{"engine":"taffy","model_id":1,"prompt":"What causes a lunar eclipse?",
 "draft_model_id":2,"speculative_tokens":4,"kv_type":"turboquant4",
 "gpu_ffn_layers":0,"max_tokens":64,"temperature":0.7,"seed":42}
```

For a single model with explicit thread and batch settings, try this body.

```json
{"engine":"taffy","model_id":1,"prompt":"Write a haiku","max_tokens":48,
 "temperature":0.7,"top_p":0.95,"top_k":40,"seed":42,"presence_penalty":0.2,
 "frequency_penalty":0.1,"kv_type":"q8_0","taffy_threads":6,"taffy_batch":256}
```

`taffy_threads` accepts 1–512 CPU workers and `taffy_batch` accepts 1–8192
prompt tokens per batch. Omit them to use the defaults. On older deployments
check `taffy_controls` in capabilities before using the shared controls.
`taffy_options` indicates that the loaded library implements the extended
cache, placement, thread and batch options. Remove any old library override
and restart to use the new bundled version.

The former `llama-fyodor` engine ID remains an alias. An absolute
`FYODOR_TAFFY_LIBRARY` override takes precedence over `FYODOR_LLAMA_LIBRARY`
and the bundled library. A compatible older library can lack individual
features. Fyodor can route those requests, non-CPU base providers and
projected media tokens to nya. Omit `taffy_threads` and `taffy_batch` on
those requests. The desktop preserves your overrides for the next direct run.

To verify a run, check `metrics.engine` for `taffy` and `metrics.draft_mode`
for `draft` or `mtp` when using speculation. A fallback reports
`metrics.engine` as `nya`, `metrics.requested_engine` as `taffy` and a
`metrics.fallback_reason`. The request still needs settings supported by nya.

The planner estimates memory before work starts. Actual use varies with prompt length, generated tokens and device availability. Check `metrics.kv_type`, `host_kv_bytes`, `device_kv_bytes`, `device_weights_bytes`, `gpu_ffn_layers` and `gpu_ffn_calls` on the native response. Compare `accepted_draft_tokens` with `draft_tokens` along with wall time. Rejected proposals cost work.

## Gemma 4 26B A4B

Select **nya → CPU** and set **GPU FFN layers** to **0** for this mixture-of-experts model. Load the main GGUF first. For speculative decoding, use **Load draft or MTP** with the matching 26B A4B assistant. The image projector is separate.

The HauhauCS QAT Q4_K_M file contains Q5_0 down projections in shared and routed experts. Fyodor reads the mixed formats directly on CPU. The native CUDA resident and dense FFN split paths do not support this layout.

The planner reports the full mapped size and `ram_working_set_bytes`. For CPU MoE inference the smaller estimate budgets shared weights, two sets of selected experts per layer, page boundaries, KV, scratch and reserve. When only this estimate fits, the preview warns about possible disk reads. Actual page usage depends on the sequence of selected experts. Large contexts still require memory for their KV caches.

## Local API

Start the backend on loopback with `fyodor-backend --port 0`. Use the port and token from its private `FYODOR_READY` line. In another PowerShell 7 window, replace the port and paths in this example. The first request previews the target. Check the returned fit and memory estimates before loading.

```powershell
$base = 'http://127.0.0.1:51837/api/v1'
$token = Read-Host -MaskInput 'Local Fyodor token'
$headers = @{ Authorization = "Bearer $token" }
function Invoke-FyodorPost($route, $payload) {
    Invoke-RestMethod -Method Post -Uri "$base/$route" -Headers $headers -ContentType 'application/json' -Body ($payload | ConvertTo-Json -Depth 8)
}
$path = 'E:/models/target.gguf'
Invoke-FyodorPost 'models/plan' @{ path=$path; context_length=4096; compute='cpu'; kv_type='q8_0'; gpu_ffn_layers=2 }
```

With CPU selected and a CUDA build, try a greedy request. Use 0 for GPU layers on a CPU-only build. Omit both draft fields and the draft load for ordinary decoding.

```powershell
$main = (Invoke-FyodorPost 'model/load' @{path=$path}).model
$draft = (Invoke-FyodorPost 'model/load' @{path='E:/models/assistant.gguf'}).model
Invoke-FyodorPost 'generate' @{
    model_id=$main.id; prompt='Hello'; max_tokens=32; temperature=0
    kv_type='q8_0'; gpu_ffn_layers=2
    draft_model_id=$draft.id; speculative_tokens=4
}
```

`GET /api/v1/capabilities` advertises the controls. The same four optional fields work on `/v1/chat/completions` and `/v1/completions`. To request Taffy on either route, add `"engine":"taffy"`. Use a decimal string for the OpenAI-compatible `model` and a numeric `draft_model_id`. Model IDs are local to the running process. The benchmark executable accepts `-b cpu --kv-type q8_0 --gpu-ffn-layers 2` with its usual model and prompt arguments.

## Run a text encoder alongside chat

In **Models → Text encoder**, load a Nomic Embed Text v2 MoE Q8_0 GGUF. The native encoder runs independently on CPU. Enter one text to get a vector or two texts to compare cosine similarity. Include the task prefixes you need. The example below compares a question and a passage.

```powershell
Invoke-FyodorPost 'embedding/load' @{path='E:/models/nomic-embed-text-v2-moe-q8_0.gguf'}
Invoke-RestMethod -Uri "$base/embedding" -Headers $headers
$batch = Invoke-FyodorPost 'embeddings' @{
    model='embedding'
    input=@('search_query: Where do snow leopards live?', 'search_document: Snow leopards inhabit high mountain ranges of Asia.')
}
$batch.data[0].embedding.Length
Invoke-FyodorPost 'embedding/unload' @{}
```

The status response includes the encoder's context limit and output dimensions. This version supports the Nomic v2 MoE Q8_0 architecture and produces normalized 768-component vectors. Supply one string or 1–32 strings and use float encoding. The server also accepts `POST /v1/embeddings` and `POST /openai/v1/embeddings` with model `embedding`. A failed replacement leaves the previous encoder available. Unloading the encoder leaves the text model running.

## Remote access

Load models locally first. The [optional gateway](../scripts/remote/README.md) exposes a restricted set of HTTPS and WSS routes to authorized clients. Keep the backend on loopback. Give the [Android client](../android/README.md) the gateway's WSS address and separate remote token. The client runs chat inference on the host computer.
