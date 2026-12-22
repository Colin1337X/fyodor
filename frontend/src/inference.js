import {escapeHtml as esc} from './message.js';
import {isTaffy,legacyTaffy} from './engines.js';
import {generationOptions} from './session.js';

export const precisions = {
  f32:'FP32 · full precision', f16:'FP16 · 16 bit', q8_0:'Q8_0 · 8 bit', q4_0:'Q4_0 · 4 bit',
  turboquant4:'TurboQuant · 4 bit', turboquant3:'TurboQuant · 3 bit',
};
const key = m => m.id ?? m.model_id;
const name = m => m.name || m.path?.split(/[\\/]/).pop() || 'Model '+key(m);
export const candidates = s => s.models.filter(m=>key(m)!==s.selected && (m.generation_supported||m.draft_supported));
export const providerFor = (s,id=s.selected) => s.runtime?.models?.find(m=>m.model_id===id)?.compute;
// Ordinary text models also advertise draft_supported. Only an assistant
// needs a Gemma target and the separate MTP capability.
const isMtp = model => model.architecture==='gemma4-assistant' || (model.draft_supported && !model.generation_supported);
const selectedDraft = s => candidates(s).find(m=>key(m)===Number(s.params.draft_model_id));
const turboquant = kv => kv==='turboquant3'||kv==='turboquant4';
export function draftToMove(s) {
  const draft=selectedDraft(s);
  return draft && providerFor(s,key(draft))!=='cpu' ? key(draft) : null;
}
export function placementOptions(s) {
  if (legacyTaffy(s)) return {};
  const result={};
  if (s.params.kv_type) {
    if (!Object.hasOwn(precisions,s.params.kv_type)) throw Error('Choose a supported KV format.');
    result.kv_type=s.params.kv_type;
  }
  if (s.params.gpu_ffn_layers!=null && s.params.gpu_ffn_layers!=='') {
    const n=Number(s.params.gpu_ffn_layers);
    if (!Number.isInteger(n)||n<0||n>4096) throw Error('Choose a whole number of GPU FFN layers from 0 to the model depth.');
    result.gpu_ffn_layers=n;
  }
  return result;
}

function draftOptions(s,compressed) {
  if (!s.params.draft_model_id) return {};
  const id=Number(s.params.draft_model_id);
  const draft=selectedDraft(s);
  if (!draft) throw Error('Choose a different loaded draft or turn off speculative decoding.');
  if (isMtp(draft) &&
      s.models.find(m=>key(m)===s.selected)?.architecture!=='gemma4')
    throw Error('This MTP assistant requires a compatible Gemma 4 target.');
  if (compressed && providerFor(s,id)!=='cpu')
    throw Error('Select CPU for the draft or assistant when using compressed KV.');
  const window=Number(s.params.speculative_tokens);
  if (!Number.isInteger(window)||window<1||window>32) throw Error('Use a draft window of 1 to 32 tokens.');
  return {draft_model_id:id,speculative_tokens:window};
}

export function taffyRoute(s) {
  if (!isTaffy(s.engine) || !s.taffy?.controls) return '';
  const provider=providerFor(s);
  if (provider && provider!=='cpu') return 'nya runs this provider. Select CPU as the base for direct Taffy execution.';
  if (s.params?.draft_model_id) {
    const draft=selectedDraft(s);
    if (!draft) return 'Choose a loaded draft or assistant.';
    if (isMtp(draft) ? !s.taffy.mtp : !s.taffy.draft)
      return isMtp(draft) ? 'nya handles speculative decoding with this MTP assistant.' : 'nya handles speculative decoding with this draft model.';
    if (providerFor(s,key(draft))!=='cpu') return 'nya handles this draft provider. Choose CPU for direct Taffy execution.';
  }
  const kv=s.params?.kv_type;
  const offload=Number(s.params?.gpu_ffn_layers)>0;
  if (turboquant(kv)) {
    if (!s.taffy.turboquant) return 'nya handles TurboQuant KV caches on this backend.';
    if ((s.taffy.splitActive || offload) && !s.taffy.turboquantCuda)
      return 'nya handles TurboQuant with GPU placement on this backend. Turn off the split and GPU FFN layers for direct Taffy execution.';
  }
  if (offload && !s.taffy.split)
    return 'nya handles FFN offloading when Taffy CUDA is unavailable.';
  if (!s.taffy.options && ((kv && kv!=='f16' && !turboquant(kv)) || offload))
    return 'nya handles these cache or placement settings with the installed Taffy library.';
  return '';
}

export function taffyHint(s,route=taffyRoute(s)) {
  if (route || !isTaffy(s.engine) || !s.taffy?.controls) return route;
  const draft=s.params?.draft_model_id && selectedDraft(s);
  const kv=s.params?.kv_type;
  const cache=turboquant(kv) ? kv.slice(-1)+'-bit TurboQuant KV' : '';
  const action=draft ? 'Taffy will verify '+(isMtp(draft)?'MTP':'draft')+' proposals'+(cache?' with '+cache:'')+'.'
    : cache ? 'Taffy will use '+cache+'.' : '';
  if (cache && s.taffy.splitActive) return action+' The entire target KV cache stays in GPU memory.';
  if (cache && Number(s.params.gpu_ffn_layers)>0)
    return action+' CUDA runs the selected FFN layers. The target KV cache stays on CPU.';
  return action;
}

function taffyOverrides(s) {
  const result={};
  if (!isTaffy(s.engine) || !s.taffy?.controls || !s.taffy.options || taffyRoute(s)) return result;
  for (const [key,label,max] of [['taffy_threads','CPU threads',512],['taffy_batch','Batch size',8192]]) {
    const input=s.params[key];
    if (input==null || input==='') continue;
    const value=Number(input);
    if (!Number.isInteger(value)||value<1||value>max) throw Error(label+' must be a whole number from 1 to '+max+'.');
    result[key]=value;
  }
  return result;
}

export function planOptions(s,target,current) {
  if (!isTaffy(target)) return placementOptions(s);
  if (!s.taffy?.controls) return {};
  const result=placementOptions(s);
  // A newly opened GGUF has no model ID or assigned compute provider yet.
  if (current) {
    const base=providerFor(s);
    if (base && base!=='cpu') result.base_compute=base;
    Object.assign(result,draftOptions(s,result.kv_type && result.kv_type!=='f32'));
  }
  return {...result,...taffyOverrides(s)};
}

export function inferenceOptions(s) {
  const result=placementOptions(s);
  if (legacyTaffy(s)) return result;
  const compressed=result.kv_type && result.kv_type!=='f32';
  if ((compressed || result.gpu_ffn_layers) && providerFor(s)!=='cpu')
    throw Error('Select CPU in Models to use compressed KV or partial CUDA offloading.');
  if (result.gpu_ffn_layers && !s.runtime?.compiled?.cuda)
    throw Error('Feed-forward offloading requires a CUDA build.');
  return {...result,...draftOptions(s,compressed),...taffyOverrides(s)};
}

export function localGenerationOptions(s,params=s.params) {
  const sampling=generationOptions(params);
  if (isTaffy(s.engine)) {
    if (!s.taffy?.available) throw Error(s.taffy?.reason||'Taffy unavailable. Choose nya in Models.');
    sampling.engine=s.taffy.id;
    if (legacyTaffy(s)) {
      if (providerFor(s)!=='cpu') throw Error('Select CPU as the base provider in Models. Taffy manages its own GPU placement.');
      return {...sampling,temperature:0,top_p:1,top_k:1};
    }
  }
  // Older native servers accepted penalties only on the OpenAI routes.
  if (s.taffy?.controls) for (const key of ['frequency_penalty','presence_penalty']) {
    const value=Number(params[key]??0);
    if (!Number.isFinite(value)||Math.abs(value)>2) throw Error('Use a '+key.replace('_',' ')+' between -2 and 2.');
    if (value) sampling[key]=value;
  }
  return {...sampling,...inferenceOptions(s)};
}

export function inferenceFields(s) {
  if (legacyTaffy(s)) return '';
  const id=String(s.params.draft_model_id||'');
  const disabled=s.busy||s.actionBusy?'disabled':'';
  const route=taffyRoute(s);
  const hint=taffyHint(s,route);
  return `<div class="inference-fields">
    <label>KV cache<select data-param="kv_type" ${disabled}><option value="">Runtime default</option>${Object.entries(precisions).map(([k,label])=>`<option value="${k}" ${s.params.kv_type===k?'selected':''}>${label}</option>`).join('')}</select></label>
    <label>GPU FFN layers<input data-param="gpu_ffn_layers" type="number" min="0" step="1" max="4096" value="${esc(s.params.gpu_ffn_layers??'')}" placeholder="${s.runtime?.compiled?.cuda?'Default':'CUDA required'}" ${!s.runtime?.compiled?.cuda && !s.params.gpu_ffn_layers?'disabled':disabled}></label>
    <label>Speculative decoding<select data-param="draft_model_id" ${disabled}><option value="">Off</option>${candidates(s).map(m=>`<option value="${key(m)}" ${String(key(m))===id?'selected':''}>${isMtp(m)?'MTP':'Draft'} · ${esc(name(m))}</option>`).join('')}</select></label>
    <label>Draft window<input data-param="speculative_tokens" type="number" min="1" max="32" step="1" value="${esc(s.params.speculative_tokens)}" ${disabled}></label>
    ${isTaffy(s.engine)&&s.taffy.options?`<label data-taffy-direct ${route?'hidden':''}>CPU threads<input data-param="taffy_threads" type="number" min="1" max="512" step="1" placeholder="Auto" value="${esc(s.params.taffy_threads??'')}" ${disabled}></label>
    <label data-taffy-direct ${route?'hidden':''}>Batch size<input data-param="taffy_batch" type="number" min="1" max="8192" step="1" placeholder="Auto" value="${esc(s.params.taffy_batch??'')}" ${disabled}></label>`:''}
  </div>${isTaffy(s.engine)?`<p class="fine-print" data-taffy-route role="status" ${hint?'':'hidden'}>${esc(hint)}</p>`:''}`;
}
export function deploymentMarkup(s) {
  const disabled=s.busy||s.actionBusy?'disabled':'';
  const local=!legacyTaffy(s);
  const encoder=s.encoder;
  const draft=draftToMove(s);
  return `<section class="panel deployment-panel"><header><div><label>03 / GENERATION</label><h2>Cache and decoding</h2></div></header>
    ${local?`<p class="muted">Choose a smaller cache to save RAM or let a compatible model propose several tokens at once.</p>
      ${inferenceFields(s)}
      <div class="deploy-actions"><button data-load-draft ${!s.selected?'disabled':disabled}>Load draft or MTP</button>
      <button data-draft-cpu data-compute="cpu" data-id="${draft??''}" ${draft?'':'hidden'} ${disabled}>Run draft on CPU</button>
      <button data-memory ${!s.selected?'disabled':disabled}>Estimate memory</button></div>
      <p class="fine-print">For compressed KV, choose CPU as the base provider for both models and disable paging. Use GPU FFN layers to offload the last dense feed-forward blocks to CUDA. Set 0 to disable FFN offloading.</p>
      ${isTaffy(s.engine)&&s.taffy?.turboquantCuda?'<p class="fine-print">Taffy supports TurboQuant on CUDA. A numeric layer split already controls FFN placement, so leave GPU FFN layers at 0 with that split.</p>':''}
      ${isTaffy(s.engine)&&s.taffy?.options?'<p class="fine-print">Thread and batch overrides apply only when Taffy runs directly.</p>':''}
      ${s.lastDecode?.id===s.selected?`<p class="decode-receipt">${esc(s.lastDecode.text)}</p>`:''}`:
      '<p class="muted">Taffy uses greedy decoding and FP16 KV. Switch to nya for cache precision, speculative decoding and FFN offloading.</p>'}
    </section>
    <section class="panel deployment-panel"><header><div><label>04 / EMBEDDINGS</label><h2>Text encoder</h2></div></header>
    <p class="muted">Run a Nomic Embed v2 MoE Q8_0 GGUF on CPU alongside your chat model.</p>
    ${encoder?`<div class="encoder-name">${esc(encoder.name)}</div><p class="fine-print">${esc(encoder.dimensions)} dimensions · ${esc(encoder.context_length)} tokens</p>
       <label class="encoder-field">Text to embed<textarea data-embed-text rows="2" maxlength="65536" placeholder="search_query: What is a snow leopard?"></textarea></label>
       <label class="encoder-field">Compare with another text (optional)<textarea data-embed-compare rows="2" maxlength="65536" placeholder="search_document: A snow leopard is a mountain cat."></textarea></label>
       <div class="deploy-actions"><button class="primary" data-embed-run>Embed text</button><button data-encoder-unload ${disabled}>Unload</button></div>
       <output class="encoder-result" aria-live="polite"></output>`:''}
    <div class="deploy-actions"><button data-encoder-load ${disabled}>${encoder?'Replace encoder':'Load encoder'}</button></div>
    <p class="fine-print">POST /v1/embeddings · Model ID <code>embedding</code></p></section>`;
}

export async function runEncoder(root,api) {
  const input=['[data-embed-text]','[data-embed-compare]'].map(k=>root.querySelector(k).value.trim());
  const out=root.querySelector('.encoder-result'),button=root.querySelector('[data-embed-run]');
  if(!input[0]) {out.textContent='Enter text to embed.'; return;}
  button.disabled=true;
  out.textContent='Encoding…';
  try {
    const result=await api.embed(input.filter(Boolean));
    const [a,b]=result.data.map(d=>d.embedding);
    const score=b?' · Cosine similarity '+a.reduce((sum,x,i)=>sum+x*b[i],0).toFixed(4):'';
    out.textContent=a.length+' dimensions · '+result.usage.prompt_tokens+' tokens'+score;
    const copy=document.createElement('button');
    copy.type='button'; copy.textContent='Copy vectors';
    copy.onclick=async()=>{try{await navigator.clipboard.writeText(JSON.stringify(result.data.map(d=>d.embedding)));copy.textContent='Copied';}catch{copy.textContent='Clipboard unavailable';}};
    out.append(copy);
  } catch(error){out.textContent=error.message;}
  finally {button.disabled=false;}
}
