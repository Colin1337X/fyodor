import {escapeHtml as esc} from './message.js';
import {engineLabel,fallbackNote,isTaffy} from './engines.js';

const count = n => Number.isSafeInteger(n) && n >= 0;
const format = n => count(n) ? n.toLocaleString() : '—';
const bytes = n => {
  if (!count(n)) return 'Unknown';
  if (n < 1024) return n + ' B';
  const power = Math.min(4, Math.floor(Math.log(n) / Math.log(1024)));
  return (n / 1024 ** power).toFixed(power > 2 ? 2 : 1) + ' ' + ['B','KiB','MiB','GiB','TiB'][power];
};
const categories = [
  ['weights','Weights'], ['kv','KV cache'], ['scratch','Workspace'], ['draft','Draft'],
  ['staging','Staging'], ['overhead','Overhead'], ['reserve','Reserve'],
];
const entry = (key,label,n) =>
  `<div><dt><i class="mem-${key}"></i>${label}</dt><dd>${bytes(n)}</dd></div>`;

// The strip describes a fresh allocation. Measured availability already excludes
// the OS, other processes and currently resident models.
function memoryStrip(label, pool={}, original={}) {
  const {free, total, required} = pool;
  const available = count(free);
  if (!available && required===0)
    return `<section class="memory-pool"><header><strong>${label}</strong><span>No allocation planned</span></header><p class="fine-print">Free capacity unavailable</p></section>`;
  const short = available && count(required) && required > free;
  const delta = count(original.required) && count(required) ? required - original.required : 0;
  const rows = categories.filter(([key])=>count(pool[key])).map(([key,name])=>[key,name,pool[key]]);
  const assigned = rows.reduce((sum,[,,size])=>sum+size,0);
  if (count(required) && required > assigned) rows.push(['overhead','Other costs',required-assigned]);
  if (available && count(required) && !short) rows.push(['free','Free after plan',free-required]);
  if (available && count(total) && total >= free) rows.unshift(['used','In use now',total-free]);
  const sum = rows.reduce((sum,[,,size])=>sum+size,0);
  return `<section class="memory-pool"><header><strong>${label}</strong><span>${bytes(required)} planned${delta ? ` <b>${delta > 0 ? '+' : '−'}${bytes(Math.abs(delta))}</b>` : ''}</span></header>
    ${available ? `<small>${bytes(free)} free now${count(total) ? ' of '+bytes(total) : ''} · Measured</small>` : '<small>Free capacity unavailable</small>'}
    ${short ? `<p class="plan-warning">Short by ${bytes(required-free)}</p>` : ''}
    ${sum && !short ? `<div class="memory-strip" aria-hidden="true">${rows.filter(([,,n])=>n>0).map(([key,,n])=>`<span class="mem-${key}" style="width:${100*n/sum}%"></span>`).join('')}</div>` : ''}
    <dl>${rows.map(row=>entry(...row)).join('')}</dl></section>`;
}

function measured(usage,limit) {
  if (!usage) return '';
  const m=usage.metrics;
  const values=[['Prompt tokens',format(usage.prompt)],['Output tokens',format(usage.output)]];
  if(count(limit) && limit>0 && count(usage.prompt) && count(usage.output))
    values.push(['Sequence / model limit',format(usage.prompt+usage.output)+' / '+format(limit)]);
  if(usage.stop) values.push(['Stop reason',usage.stop]);
  if (m) {
    values.push(['Engine',engineLabel(m.engine)],['Execution',m.execution],['KV precision',m.kv_type],['Host KV',bytes(m.host_kv_bytes)],
      ['Device KV',bytes(m.device_kv_bytes)],['Device weights',bytes(m.device_weights_bytes)],['Device scratch',bytes(m.device_scratch_bytes)]);
    if (Number.isFinite(m.ttft_ms)) values.push(['First token',m.ttft_ms.toFixed(1)+' ms']);
    if (Number.isFinite(m.tokens_per_second)) values.push(['Decode',m.tokens_per_second.toFixed(2)+' tok/s']);
    if (m.gpu_ffn_layers) values.push(['GPU FFN layers',format(m.gpu_ffn_layers)],['FFN calls',format(m.gpu_ffn_calls)]);
    if (count(m.taffy_threads) && m.taffy_threads) values.push(['CPU threads',format(m.taffy_threads)]);
    if (count(m.taffy_batch) && m.taffy_batch) values.push(['Batch size',format(m.taffy_batch)]);
    if (fallbackNote(m)) values.push(['Engine selection',fallbackNote(m)]);
    if (usage.draft) values.push(['Draft accepted',format(usage.accepted)+' / '+format(usage.draft)]);
    if (count(m.paged_attention_calls)) values.push(['Paged calls',format(m.paged_attention_calls)]);
    if (count(m.page_size) && m.page_size) values.push(['Page size',format(m.page_size)]);
  }
  return `<h3>Last request · measured</h3><dl class="plan-fields">${values.map(([name,value])=>`<div><dt>${esc(name)}</dt><dd>${esc(value??'—')}</dd></div>`).join('')}</dl>
    <p class="fine-print">Target buffer allocations only. The next request sends the full conversation again.</p>`;
}
export function placementMarkup(plan, baseline, usage) {
  if (!plan.supported && !plan.context_limit)
    return `<dl class="plan-fields"><div><dt>Architecture</dt><dd>${esc(plan.architecture||'Unknown')}</dd></div>
      <div><dt>GGUF file</dt><dd>${bytes(plan.file_bytes)}</dd></div></dl><p class="fine-print">No allocation estimate is available for this architecture.</p>`;
  const fields = [
    ['Engine', engineLabel(plan.engine)], ['Provider', plan.compute?.toUpperCase()],
    ['Architecture', plan.architecture], ['Quantization', plan.quantization],
    ['GGUF file', bytes(plan.file_bytes)], ['KV precision', plan.kv_type?.toUpperCase()],
    ['Context limit', format(plan.context_limit)], ['Planned tokens', format(plan.context_length)],
    ['Active KV payload', bytes(plan.active_kv_bytes)], ['Allocated KV', bytes(plan.kv_bytes)],
    ['Global layers', format(plan.global_layers)], ['Sliding layers', format(plan.local_layers)],
  ];
  if (isTaffy(plan.engine) && count(plan.gpu_layers) && plan.gpu_layers>0) {
    fields[1]=['Provider','CPU + CUDA'];
    const hostFfn=plan.gpu_ffn_layers?'GPU attention · split feed-forward':'GPU attention · CPU feed-forward';
    fields.push(['Placement',plan.split==='host-ffn'?hostFfn:`Last ${format(plan.gpu_layers)} layers on GPU`],
      ['GPU KV',bytes(plan.vram?.kv)],['CPU KV',bytes(plan.ram?.kv)],['Microbatch',format(plan.ubatch)]);
    if (plan.gpu_ffn_layers) fields.push(['GPU FFN layers',format(plan.gpu_ffn_layers)]);
  } else if (plan.compute==='cpu' && count(plan.gpu_ffn_layers) && plan.gpu_ffn_layers>0) {
    fields[1]=['Provider','CPU + CUDA'];
    fields.push(['Placement','CPU attention and KV · CUDA feed-forward'],
      ['GPU FFN layers',format(plan.gpu_ffn_layers)],['GPU FFN weights',bytes(plan.vram?.weights)]);
  }
  const mapped=count(plan.ram_working_set_bytes) && count(plan.ram?.required) &&
    plan.ram_working_set_bytes<plan.ram.required;
  if (mapped) fields.push(['Active RAM estimate',bytes(plan.ram_working_set_bytes)]);
  if (plan.window) fields.push(['Sliding window',format(plan.window)]);
  return `${measured(usage,plan.context_limit)}${usage?'<h3>Model plan · estimate</h3>':''}<dl class="plan-fields">${fields.map(([name,value])=>`<div><dt>${name}</dt><dd>${esc(value || '—')}</dd></div>`).join('')}</dl>
    <h3>Estimated memory</h3>
    ${memoryStrip(mapped?'RAM with all experts resident':'RAM',plan.ram ?? {},baseline?.ram)}
    ${memoryStrip('VRAM',plan.vram ?? {},baseline?.vram)}
    <p class="fine-print">${!count(plan.ram?.draft) && !count(plan.vram?.draft) ? 'Draft model memory is outside this estimate. ' : ''}${!count(plan.ram?.staging) && !count(plan.vram?.staging) ? 'Staging is not reported separately.' : ''}</p>`;
}

export function planStatus(plan) {
  const title = !plan.supported ? 'Unavailable for generation'
    : plan.context_limit && plan.context_length>plan.context_limit ? 'Context limit exceeded'
    : plan.fit === false ? 'Insufficient memory'
    : plan.fit === true ? 'Estimated to fit'
    : count(plan.ram_working_set_bytes) && count(plan.ram?.free) && plan.ram_working_set_bytes<=plan.ram.free &&
      plan.ram.required>plan.ram.free ? 'Load with memory-mapped experts' : 'Fit unverified';
  const fallback=fallbackNote(plan);
  return `<strong>${title}</strong>${fallback?`<span>${esc(fallback)}</span>`:''}${plan.reason ? `<span>${esc(plan.reason)}</span>` : ''}`;
}

// Never reopen or load a remembered file automatically.
export function recentModels(paths) {
  return Array.isArray(paths) ? [...new Set(paths.filter(path=>typeof path==='string' && path.length<=4096 &&
    !/[\u0000-\u001f?#]/.test(path) && !path.includes('://') && /\.gguf$/i.test(path)))].slice(0,3) : [];
}

export function placementTarget(plan) {
  return isTaffy(plan.engine)||isTaffy(plan.requested_engine)?'taffy':plan.compute;
}

export function previewModel({api, path, current, usage, compute, taffy, onLoad, getOptions=()=>({}), onDisableFfn}) {
  const dialog = document.createElement('dialog');
  dialog.id='placement';
  dialog.setAttribute('aria-labelledby','plan-title');
  dialog.innerHTML=`<header class="drawer-heading"><div><span class="eyebrow">${current ? 'MEMORY INSPECTOR' : 'BEFORE LOADING'}</span><h2 id="plan-title">${esc(path.split(/[\\/]/).pop())}</h2></div>
    <button class="icon-button" aria-label="Close preview" autofocus data-dismiss>×</button></header>
    <section class="plan-content">
      <div id="plan-status" role="status">Reading GGUF metadata…</div>
      ${current ? '<p class="fine-print">Fit estimates apply to a fresh load. Free memory already reflects loaded models.</p>' : ''}
      <p class="fine-print">Adjust provider and token capacity for a what-if estimate. Each run uses its prompt length plus the requested output limit.</p>
      <form id="plan-options" hidden>
        <label>Engine and provider<select name="provider"><option value="cpu">nya · CPU</option><option value="cuda">nya · CUDA</option>${taffy?.available?'<option value="taffy">Taffy</option>':''}</select></label>
        <label>Context tokens<input name="tokens" type="number" required min="1" step="1" max="4294967295"></label>
        <button>Preview</button><button type="reset">Reset</button>
      </form>
      <div id="plan-details"></div>
    </section>
    <footer><button data-dismiss>${current ? 'Done' : 'Cancel'}</button>${current ? '' : '<button id="plan-load" class="primary" disabled>Load model</button>'}</footer>`;
  document.body.append(dialog);
  const query = selector => dialog.querySelector(selector);
  const status = query('#plan-status'), form = query('form'), details = query('#plan-details'), load = query('#plan-load');
  const {provider, tokens} = form.elements;
  let active, baseline, result;
  dialog.addEventListener('close',()=>{active?.abort();dialog.remove();});
  dialog.querySelectorAll('[data-dismiss]').forEach(button=>button.onclick=()=>dialog.close());
  load?.addEventListener('click',()=>{
    if (load.disabled) return;
    dialog.close();
    onLoad(result);
  });
  function invalidate() {
    active?.abort();
    if (load) load.disabled=true;
    status.className='';
    status.textContent='Preview the changed settings to update this estimate.';
    details.replaceChildren();
  }
  form.oninput=invalidate;
  form.onsubmit=event=>{
    event.preventDefault();
    void preview(provider.value,tokens.valueAsNumber);
  };
  form.onreset=event=>{
    event.preventDefault();
    if (!baseline) return;
    provider.value=placementTarget(baseline);
    tokens.value=baseline.context_length;
    void preview(compute);
  };
  function offerFfnRetry(reason) {
    if (!onDisableFfn || !/\bFFN\b/i.test(reason)) return;
    const retry=document.createElement('button');
    retry.type='button';
    retry.textContent='Save 0 GPU FFN layers and retry';
    retry.onclick=()=>{
      onDisableFfn();
      onDisableFfn=null;
      // Start a fresh baseline. A what-if provider must never become the load target.
      baseline=null;
      form.hidden=true;
      void preview(compute);
    };
    status.append(retry);
  }
  async function preview(selected, context) {
    invalidate();
    const controller=active=new AbortController();
    status.textContent='Reading GGUF metadata…';
    try {
      // Resolve the default provider before applying CPU-only settings. An
      // explicit zero also disables an environment split for this first plan.
      const options=getOptions(selected);
      const initial=!selected && options.gpu_ffn_layers===0 ? {gpu_ffn_layers:0} : {};
      const request=target=>api.plan({path,compute:isTaffy(target)?taffy?.id||'taffy':target,
        context_length:context,...(target==='cpu'||(isTaffy(target)&&taffy?.controls)?options:initial)},controller.signal);
      let plan=await request(selected);
      if (!dialog.open || controller.signal.aborted) return;
      if (!selected && plan.supported && placementTarget(plan)==='cpu' && Object.keys(options).length)
        plan=await request('cpu');
      if (!dialog.open || controller.signal.aborted) return;
      if (typeof plan.supported !== 'boolean' || ![true,false,null].includes(plan.fit))
        throw Error('The backend returned an invalid memory plan.');
      result=plan;
      const target=placementTarget(plan);
      if (isTaffy(selected) && target!=='taffy')
        throw Error('The Taffy estimate is unavailable. Switch to nya in Models for a native estimate.');
      if (!baseline && plan.context_length && plan.compute) {
        baseline=plan;
        if (![...provider.options].some(option=>option.value===target)) provider.add(new Option(target.toUpperCase(),target));
        provider.value=target;
        tokens.value=plan.context_length;
        form.hidden=false;
      }
      const changed=baseline && (placementTarget(baseline)!==target || baseline.context_length!==plan.context_length || provider.value!==target);
      status.className=plan.supported && plan.fit===true?'fits':'review';
      status.innerHTML=planStatus(plan);
      if (plan.fit===false) offerFfnRetry(plan.reason);
      if (changed) status.insertAdjacentHTML('beforeend','<span>What-if estimate only. No settings have changed.</span>');
      details.innerHTML=placementMarkup(plan,baseline,usage);
      if (load) {
        load.disabled=!!changed || plan.fit===false;
        load.textContent=changed ? 'Reset to load' : plan.supported ? 'Load model' : 'Register for inspection';
      }
    } catch(error) {
      if (!dialog.open || controller.signal.aborted) return;
      status.className='review';
      status.textContent=error.message;
      offerFfnRetry(error.message);
      if (load && error.status===404 && !baseline) {
        status.textContent='This backend has no memory preview. Check available memory before continuing.';
        load.textContent='Load without preview';
        load.disabled=false;
      }
    }
  }
  dialog.showModal();
  void preview(compute);
  return dialog;
}
