# Cache, offloading and auxiliary models

Open **Models** and select a text model with the **nya** engine. The controls under **Cache and decoding** apply to the next native generation. Leave a field at its runtime default to inherit the backend setting. Choose **Estimate memory** to see RAM and VRAM for a target at the chosen context length. Allow extra memory for the draft, encoder and other programs.

## Pick a cache and a device

- **FP32** is the standard native cache. Choose **CPU** for compressed KV and leave paging off (`NYA_PAGE_SIZE=0`). FP16, Q8_0 and Q4_0 trade precision for space. TurboQuant 3 and 4 use a reference implementation with additional head-size constraints. A smaller cache can change output and can cost extra compute.
- **GPU FFN layers** uses CUDA for the last N dense feed-forward blocks during CPU decoding. Start with a few layers. The count cannot exceed the target depth. Set it to 0 to disable this split. The CPU retains the mapped weights, attention, KV cache and batched prefill. The split uses additional VRAM and does not eliminate the host memory requirement.
- **Load draft or MTP** adds a second GGUF to the registry. Select it under **Speculative decoding** and choose a window of 1–32 tokens. Start with 4. Use the same tokenizer and normalization. Gemma 4 MTP assistants also require compatible target hidden width and local and global KV geometry. For compressed KV, select CPU for both models. Leave presence and frequency penalties at zero for speculative requests.
- **Taffy** is the bundled CPU companion with greedy decoding and a fixed FP16 cache. Use the native engine for the controls above. Use `engine: "taffy"` in a generation request. The former `llama-fyodor` ID remains an alias. A trusted absolute `FYODOR_TAFFY_LIBRARY` override takes precedence over `FYODOR_LLAMA_LIBRARY` and the bundled library. Use a CUDA-capable override for split execution.

The planner estimates memory before work starts. Actual use varies with prompt length, generated tokens and device availability. Check `metrics.kv_type`, `host_kv_bytes`, `device_weights_bytes`, `gpu_ffn_layers` and `gpu_ffn_calls` on the native response. Compare `accepted_draft_tokens` with `draft_tokens` along with wall time. Rejected proposals cost work.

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

`GET /api/v1/capabilities` advertises the controls. The same four optional fields work on `/v1/chat/completions` and `/v1/completions`. Use a decimal string for the OpenAI-compatible `model` and a numeric `draft_model_id`. Model IDs are local to the running process. The benchmark executable accepts `-b cpu --kv-type q8_0 --gpu-ffn-layers 2` with its usual model and prompt arguments.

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
