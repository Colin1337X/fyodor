// Render-only workspace components. All model paths and remote/imported text are
// escaped; controls carry only validated numeric registry IDs and fixed enums.
import {deploymentMarkup} from './inference.js';
import {engineLabel,isTaffy,legacyTaffy} from './engines.js';
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const name=m=>m?.path?.split(/[\\/]/).pop()||'No model selected';
const chip='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4"/></svg>';
// A valid assistant also has a generation_error with pairing instructions.
// It is a usable draft, so don't present those instructions as a load failure.
export function generationIssue(model) {
  if (model?.generation_supported || model?.draft_supported || typeof model?.generation_error!=='string') return '';
  const reason=model.generation_error.trim();
  return reason ? 'Generation unavailable. '+reason : '';
}
function splitPreference(s) {
  const preference=s.taffyPreference;
  if(!preference||(!s.taffy?.split&&!preference.enabled&&!preference.overridden))return '';
  const active=s.taffy?.splitActive;
  const status=preference.overridden
    ? 'FYODOR_SPLIT controls this launch. The saved choice applies when you start without that override.'
    : !s.taffy?.available?'Taffy is unavailable. You can still turn off this preference.'
    : !s.taffy.split?'CUDA is unavailable. Taffy is using the CPU.'
    : active!==preference.enabled?'Restart Fyodor when ready to switch to '+(preference.enabled?'CPU + CUDA.':'CPU only.')
    : active?'CUDA split is active. Check Memory for placement.'
    : 'Taffy uses the CPU. Enable the split to run attention on the GPU.';
  return `<div><label class="check"><input type="checkbox" data-taffy-split aria-describedby="taffy-split-status" ${preference.enabled?'checked':''} ${preference.saving||(!preference.enabled&&!s.taffy?.split)?'disabled':''}>Use CUDA with Taffy on next launch</label>
    <p id="taffy-split-status" class="fine-print" role="status">${esc(status)}</p></div>`;
}
export function engineControl(s, modelsOnly=false) {
  const taffy=isTaffy(s.engine);
  const provider=s.runtime?.models?.find(m=>m.model_id===s.selected)?.compute;
  const reason=!s.taffy?.available ? s.taffy?.reason||'Taffy is unavailable. Check the local installation.'
    : !s.taffy.controls && provider && provider!=='cpu' ? 'Select CPU in Models to use Taffy.' : '';
  const device=s.taffy?.splitActive?'CPU + CUDA split. Check Memory for placement. '
    : s.taffy?.split?'CPU selected. CUDA split is available. ':'CPU only. ';
  const description=!taffy ? 'Taffy runs the bundled llama.cpp fork locally. This selection is saved for chat, Tavern, Playground and benchmarks.'
    : legacyTaffy(s) ? device+'Update the backend to enable sampling and draft controls.'
    : provider && provider!=='cpu' ? 'This provider uses nya. Choose CPU for direct Taffy execution.'
    : device+'Memory shows which engine will run your settings.';
  return `<div class="engine-choice"><label>Local generation engine<select data-engine ${s.busy||s.actionBusy?'disabled':''}>
    <option value="nya" ${taffy?'':'selected'}>nya</option>
    <option value="taffy" ${taffy?'selected':''} ${reason?'disabled':''}>Taffy${s.taffy?.controls?'':' · greedy, FP16 KV'}</option>
  </select></label><small>${esc(reason || description)}</small></div>${modelsOnly?splitPreference(s):''}`;
}
export function workspaceMarkup(s, modelsOnly=false){
  const selected=s.models.find(m=>m.id===s.selected),runtime=s.runtime?.models?.find(m=>m.model_id===s.selected);
  const available=s.runtime?.compiled;
  const recents=(s.recents||[]).map((path,index)=>s.models.some(m=>m.path===path)?'':`<button data-recent="${index}" ${s.busy||s.actionBusy?'disabled':''}><span>${esc(name({path}))}</span><small>Preview</small></button>`).join('');
  const rows=s.models.map(m=>{
    const active=s.runtime?.models?.find(r=>r.model_id===m.id);
    const issue=generationIssue(m);
    return `<article class="model-row ${m.id===s.selected?'selected':''}"><span class="model-emblem">${chip}</span><div class="model-info"><button data-model="${m.id}" ${m.generation_supported?'':'disabled'}>${esc(name(m))}</button><p>${esc(m.architecture||m.format)} <span>·</span> ${m.file_size>=1024**3?(m.file_size/1024**3).toFixed(2)+' GiB':m.file_size>=1024**2?(m.file_size/1024**2).toFixed(1)+' MiB':Math.ceil(m.file_size/1024)+' KiB'} <span>·</span> ${m.generation_supported?'Text generation':m.draft_supported?'MTP assistant':m.inference_supported?'Tensor execution':'Inspection only'}</p>
      ${issue?`<p>${esc(issue)}</p>`:''}</div><span class="provider-tag ${active?.compute==='cuda'?'cuda':''}">${esc(active?.compute||'—')}</span><button data-inspect="${m.id}" ${s.actionBusy?'disabled':''}>Inspect</button><button class="icon-button" data-unload="${m.id}" aria-label="Unload ${esc(name(m))}" ${s.busy||s.actionBusy?'disabled':''}>×</button></article>`;
  }).join('');
  return `<div class="workspace-view ${modelsOnly?'models-page':''}"><section class="workspace-intro"><div><label class="eyebrow">${isTaffy(s.engine)?'TAFFY':'NYA'} · LOCAL RUNTIME</label><h1>${modelsOnly?'Models':'Your workspace'}</h1><p>${modelsOnly?'Manage loaded weights and choose execution hardware.':s.models.length?'Models, conversations and runtime activity.':'Choose a GGUF to check memory and compatibility before loading.'}</p></div>${s.models.length?`<button class="load-model primary" ${s.busy||s.actionBusy?'disabled':''}>${s.actionBusy?'Loading…':'+ Load model'}</button>`:''}</section>
  <div class="metric-strip"><div><label>ENGINE STATUS</label><b><i class="status-dot ${s.health?'online':''}"></i>${s.health?'Connected':'Offline'}</b></div><div><label>LOADED MODELS</label><b>${String(s.models.length).padStart(2,'0')}<small> / 32</small></b></div><div><label>SELECTED COMPUTE</label><b class="warm">${esc(runtime?.compute?.toUpperCase()||'—')}<small>${selected?'active model':'load a model'}</small></b></div><div><label>CONVERSATIONS</label><b>${String(s.chats.length).padStart(2,'0')}</b></div></div>
  ${!s.health?'<div class="offline-note"><span>The local engine is offline. Reconnect to continue.</span><button data-refresh>Reconnect ↻</button></div>':''}
  <div class="workspace-grid"><section class="panel model-library"><header><div><label>01 / MODEL LIBRARY</label><h2>Loaded models</h2></div><button data-refresh>Refresh ↻</button></header><div class="model-stack">${rows||`<div class="empty-library"><span>${chip}</span><h3>Open a local model</h3><p>Preview GGUF files or inspect ONNX and SafeTensors.</p><button class="load-model primary" ${s.busy||s.actionBusy?'disabled':''}>${s.actionBusy?'Loading…':'Choose model file'}</button></div>`}</div>${recents?`<section class="recent-models"><header><h3>Recently opened</h3><button data-forget>Forget paths</button></header>${recents}</section>`:''}<div class="panel-foot"><span>FILES STAY ON YOUR DEVICE</span><span>GGUF / ONNX / SAFETENSORS</span></div></section>
  <section class="panel runtime-panel"><header><div><label>02 / ACCELERATION</label><h2>Execution backend</h2></div><span class="chip-outline">${chip}</span></header><p class="muted">Choose how your selected model runs.</p><div class="runtime-target">${esc(name(selected))}</div><div class="compute-switch" role="group" aria-label="Compute provider">${['cpu','cuda','vulkan','rocm','mlx'].map(p=>`<button data-compute="${p}" data-id="${s.selected||0}" aria-pressed="${runtime?.compute===p}" class="${runtime?.compute===p?'active':''}" ${!runtime?.selectable||!available?.[p]||s.actionBusy||s.busy||(legacyTaffy(s)&&p!=='cpu')?'disabled':''}>${p.toUpperCase()}</button>`).join('')}</div>${engineControl(s,modelsOnly)}<dl class="runtime-details"><div><dt>Selected engine</dt><dd>${esc(engineLabel(s.engine||'nya'))} · ${s.nativeStreaming?'Streaming':'Complete responses'}</dd></div><div><dt>CUDA build</dt><dd>${available?available.cuda?'Included':'Not included':'—'}</dd></div><div><dt>Vulkan build</dt><dd>${available?available.vulkan?'Included':'Not included':'—'}</dd></div><div><dt>Training</dt><dd>Native autograd</dd></div></dl>${selected?'<div class="runtime-actions"><button data-memory>Memory</button><button data-view="chat" class="primary">Open chat</button></div>':'<p class="fine-print">Provider controls activate when a supported model is loaded. An included provider still needs a compatible device.</p>'}</section>
  ${modelsOnly?deploymentMarkup(s):''}
  <section class="panel recent-panel"><header><div><label>03 / PICK UP A THREAD</label><h2>Recent conversations</h2></div><button data-new-chat>New chat +</button></header>${s.chats.slice(0,4).map(c=>`<button class="recent-row" data-chat="${c.id}"><span class="recent-icon">◌</span><span><b>${esc(c.title)}</b><small>${new Date(c.created).toLocaleDateString(undefined,{month:'short',day:'numeric'})} · ${c.messages.length} messages</small></span><em>↗</em></button>`).join('')||'<p class="quiet-empty">Your next conversation starts with a question.</p>'}</section>
  <section class="tool-cards"><button data-view="playground" class="tool-card blue"><label>EXPLORE / 01</label><h3>Playground</h3><p>Test prompts and compare sampling settings.</p><b>Open playground ↗</b></button><button data-view="training" class="tool-card orange"><label>BUILD / 02</label><h3>Training</h3><p>Train a model with your own data.</p><b>Open training ↗</b></button></section></div></div>`;
}
export function apiMarkup(s){return `<div class="workspace-view api-page"><section class="workspace-intro"><div><label class="eyebrow">INTEGRATIONS / LOCAL REST</label><h1>API access</h1><p>Connect an SDK or application to the same local engine.</p></div><span class="provider-tag">${s.nativeStreaming?'NATIVE STREAMING':'COMPLETE RESPONSES'}</span></section><div class="api-cards">${[['Native REST','/api/v1','Model lifecycle, runtime selection, tokenization and draft controls.'],['OpenAI compatible','/openai/v1','Streaming chat, completions, embeddings and model listing.'],['Anthropic compatible','/anthropic','Messages, model listing and token counting.']].map(([label,path,description])=>`<section class="panel"><label>LOCAL ENDPOINT</label><h2>${label}</h2><p class="muted">${description}</p><code>${esc(s.baseUrl+path)}</code><button data-copy-url="${path}">Copy base URL ↗</button></section>`).join('')}</div><section class="panel api-example"><header><div><label>NATIVE / PER-MODEL CONTROL</label><h2>Native runtime controls</h2></div></header><pre>${esc(`POST ${s.baseUrl}/api/v1/model/compute\nAuthorization: Bearer <local process token>\nContent-Type: application/json\n\n{"model_id": ${s.selected||1}, "compute": "cuda"}\n\nGET  /api/v1/runtime\nPOST /api/v1/model/info   {"model_id": ${s.selected||1}}\nPOST /api/v1/tokenize     {"model_id": ${s.selected||1}, "text": "Hello"}`)}</pre><p class="fine-print">Use the local process token, not a vendor key. OpenAI-compatible chat supports streaming. Use kv_type, gpu_ffn_layers, draft_model_id and speculative_tokens for native decoding. ${s.nativeStreaming?'POST /api/v1/generate accepts stream=true for incremental text. Send the same generation_id to /api/v1/generate/cancel to stop.':''}</p><button class="secondary" data-copy-token>Copy local API token</button></section><section class="panel api-example"><header><div><label>TEXT VECTORS</label><h2>Embedding encoder</h2></div></header><p>Load an encoder in Models alongside your chat model. Send up to 32 strings per request.</p><pre>GET  /api/v1/embedding\nPOST /api/v1/embeddings\n{"input":["search_query: mountain cats","search_document: The snow leopard inhabits high mountains."]}</pre></section><section class="panel api-example"><header><div><label>ANDROID AND REMOTE CLIENTS</label><h2>Secure WebSocket access</h2></div></header><p>The optional remote gateway uses a separate access key and a TLS certificate. Run it on the same computer as Fyodor. The local API token stays on this host.</p><pre>wss://your-host:8443/ws</pre><p>Launch instructions are in scripts/remote/README.md. Remote clients can generate and embed text. Model management stays local.</p></section></div>`;}
