import {escapeHtml as esc} from './message.js';
import {isTaffy} from './engines.js';

export const precisions = {
  f32:'FP32 · full precision', f16:'FP16 · 16 bit', q8_0:'Q8_0 · 8 bit', q4_0:'Q4_0 · 4 bit',
  turboquant4:'TurboQuant · 4 bit', turboquant3:'TurboQuant · 3 bit',
};
const key = m => m.id ?? m.model_id;
const name = m => m.name || m.path?.split(/[\\/]/).pop() || 'Model '+key(m);
export const candidates = s => s.models.filter(m=>key(m)!==s.selected && (m.generation_supported||m.draft_supported));
export const providerFor = (s,id=s.selected) => s.runtime?.models?.find(m=>m.model_id===id)?.compute;
export function placementOptions(s) {
  if (isTaffy(s.engine)) return {};
  const result={};
  if (s.params.kv_type) {
    if (!Object.hasOwn(precisions,s.params.kv_type)) throw Error('Choose a supported KV format.');
    result.kv_type=s.params.kv_type;
  }
  if (s.params.gpu_ffn_layers!=='') {
    const n=Number(s.params.gpu_ffn_layers);
    if (!Number.isInteger(n)||n<0||n>4096) throw Error('Choose a whole number of GPU FFN layers from 0 to the model depth.');
    result.gpu_ffn_layers=n;
  }
  return result;
}
export function inferenceOptions(s) {
  const result=placementOptions(s);
  if (isTaffy(s.engine)) return result;
  const compressed=result.kv_type && result.kv_type!=='f32';
  if ((compressed || result.gpu_ffn_layers) && providerFor(s)!=='cpu')
    throw Error('Select CPU in Models to use compressed KV or partial CUDA offloading.');
  if (result.gpu_ffn_layers && !s.runtime?.compiled?.cuda)
    throw Error('Feed-forward offloading requires a CUDA build.');
  const id=Number(s.params.draft_model_id);
  if (s.params.draft_model_id) {
    const draft=candidates(s).find(m=>key(m)===id);
    if (!draft) throw Error('Choose a different loaded draft or turn off speculative decoding.');
    if (draft.draft_supported && !draft.generation_supported &&
        s.models.find(m=>key(m)===s.selected)?.architecture!=='gemma4')
      throw Error('This MTP assistant requires a compatible Gemma 4 target.');
    if (compressed && providerFor(s,id)!=='cpu')
      throw Error('Select CPU for the draft or assistant when using compressed KV.');
    const window=Number(s.params.speculative_tokens);
    if (!Number.isInteger(window)||window<1||window>32) throw Error('Use a draft window of 1 to 32 tokens.');
    result.draft_model_id=id; result.speculative_tokens=window;
  }
  return result;
}

export function inferenceFields(s) {
  if (isTaffy(s.engine)) return '';
  const id=String(s.params.draft_model_id||'');
  const disabled=s.busy||s.actionBusy?'disabled':'';
  return `<div class="inference-fields">
    <label>KV cache<select data-param="kv_type" ${disabled}><option value="">Runtime default</option>${Object.entries(precisions).map(([k,label])=>`<option value="${k}" ${s.params.kv_type===k?'selected':''}>${label}</option>`).join('')}</select></label>
    <label>GPU FFN layers<input data-param="gpu_ffn_layers" type="number" min="0" step="1" max="4096" value="${esc(s.params.gpu_ffn_layers??'')}" placeholder="${s.runtime?.compiled?.cuda?'Default':'CUDA required'}" ${!s.runtime?.compiled?.cuda && !s.params.gpu_ffn_layers?'disabled':disabled}></label>
    <label>Speculative decoding<select data-param="draft_model_id" ${disabled}><option value="">Off</option>${candidates(s).map(m=>`<option value="${key(m)}" ${String(key(m))===id?'selected':''}>${m.generation_supported?'Draft':'MTP'} · ${esc(name(m))}</option>`).join('')}</select></label>
    <label>Draft window<input data-param="speculative_tokens" type="number" min="1" max="32" step="1" value="${esc(s.params.speculative_tokens)}" ${disabled}></label>
  </div>`;
}
export function deploymentMarkup(s) {
  const disabled=s.busy||s.actionBusy?'disabled':'';
  const local=!isTaffy(s.engine);
  const encoder=s.encoder;
  const draft=candidates(s).find(m=>key(m)===Number(s.params.draft_model_id));
  return `<section class="panel deployment-panel"><header><div><label>03 / GENERATION</label><h2>Cache and decoding</h2></div></header>
    ${local?`<p class="muted">Choose a smaller cache to save RAM or let a compatible model propose several tokens at once.</p>
      ${inferenceFields(s)}
      <div class="deploy-actions"><button data-load-draft ${!s.selected?'disabled':disabled}>Load draft or MTP</button>
      ${draft && providerFor(s,key(draft))!=='cpu'?`<button data-compute="cpu" data-id="${key(draft)}" ${disabled}>Run draft on CPU</button>`:''}
      <button data-memory ${!s.selected?'disabled':disabled}>Estimate memory</button></div>
      <p class="fine-print">For compressed KV, choose CPU for both models and disable paging. Use GPU FFN layers to offload the last dense feed-forward blocks to CUDA during decoding. Attention and cache stay on CPU. Set 0 to disable offloading.</p>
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
