import {escapeHtml as esc} from './message.js';
import {engineLabel,isTaffy} from './engines.js';
import {benchmarkMarkup, parseBenchmark} from './benchmark.js';
import {parseParity, parityMarkup} from './benchmark-parity.js';

const job = {running:false, progress:''};
const settings = {model:0, tokens:32, repeats:3};
const workload = 'moon-greedy-v1';
const prompt = 'Explain in detail why the Moon appears to change shape during the month. Use examples.\n\nAnswer: The Moon appears to change shape because';
let active;
export const getBenchmarkJob = () => ({...job});
const number = v => typeof v === 'number' && Number.isFinite(v) && v >= 0;
const leaf = s => String(s || '').split(/[\\/]/).pop();
const fmt = n => number(n) ? n.toFixed(2) : '—';

export function percentile(values, fraction) {
  if (!values.length) return null;
  const a = [...values].sort((x,y)=>x-y);
  const i = (a.length-1)*fraction, lo = Math.floor(i);
  return a[lo]+(a[Math.ceil(i)]-a[lo])*(i-lo);
}

// Only retain numeric telemetry and short provider identifiers. Never export
// prompt text, output, connection details, request IDs or filesystem paths.
export function trialEvidence(result, gaps, wallMs) {
  const m = result.metrics;
  if (!m || !number(m.decode_ms) || !m.decode_ms || !Number.isSafeInteger(m.decode_tokens) ||
      m.decode_tokens < 1 || !Number.isSafeInteger(result.prompt_tokens))
    throw Error('No timed continuation. Check for early EOS or update the native sidecar.');
  const record = {prompt_tokens:result.prompt_tokens, generated_tokens:result.tokens,
    wall_ms:wallMs, delivery_gaps_ms:gaps, rate:m.decode_tokens*1000/m.decode_ms};
  for (const key of ['compute','engine','kv_type','execution'])
    if (/^[\w.-]{1,48}$/.test(m[key] || '')) record[key] = m[key];
  for (const key of ['decode_tokens','decode_ms','ttft_ms','prompt_ms','page_size','paged_attention_calls',
    'host_kv_bytes','device_kv_bytes','device_weights_bytes','device_scratch_bytes','verification_batches'])
    if (number(m[key])) record[key] = m[key];
  return record;
}

function publish(progress) {
  job.progress = progress;
  window.dispatchEvent(new Event('fyodor-benchmark'));
  const status = document.querySelector('#bench-status');
  if (status) status.textContent = progress;
}

export async function runTrials(api, config, signal, report, results) {
  if (!Number.isSafeInteger(config.model) || config.model <= 0 ||
      ![16,32,64,128].includes(config.tokens) || ![1,3,5].includes(config.repeats))
    throw Error('Select a loaded model and a supported run length.');
  for (let i=0; i<config.repeats; ++i) {
    signal.throwIfAborted();
    report(`Trial ${i+1} of ${config.repeats} · waiting for output`);
    const gaps = [], start = performance.now();
    let last, lastPaint = start;
    const payload = {model_id:config.model,prompt,temperature:0,top_p:1,seed:42,max_tokens:config.tokens,stream:true};
    if (isTaffy(config.engine)) payload.engine = config.taffy?.id || 'taffy';
    if (config.canCancel) payload.generation_id = crypto.randomUUID();
    const cancel = () => { if (payload.generation_id) api.cancelGeneration(payload.generation_id).catch(()=>{}); };
    signal.addEventListener('abort',cancel,{once:true});
    try {
      const response = await api.generate(payload,{signal,onUpdate:()=>{
        const now = performance.now();
        if (last !== undefined && gaps.length < 512) gaps.push(now-last);
        last = now;
        if (now-lastPaint >= 120) {
          report(`Trial ${i+1} of ${config.repeats} · ${gaps.length+1} text updates`);
          lastPaint = now;
        }
      }});
      signal.throwIfAborted();
      const trial = trialEvidence(response,gaps,performance.now()-start);
      results.push(trial);
      if (config.engine && trial.engine!==config.engine && !(isTaffy(config.engine) && isTaffy(trial.engine)))
        throw Error('Requested engine did not execute.');
      if (trial.generated_tokens !== config.tokens || trial.decode_tokens !== config.tokens-1)
        throw Error(`Stopped early at ${trial.generated_tokens} of ${config.tokens} outputs. Trial retained.`);
      if (['compute','engine','kv_type','execution','page_size','prompt_tokens'].some(k=>trial[k]!==results[0][k]))
        throw Error('The execution path or input changed between trials.');
    } finally {
      signal.removeEventListener('abort',cancel);
    }
  }
}

function summarize(entry) {
  const t = entry.attempts[0] || {};
  const median = key => percentile(entry.attempts.map(r=>r[key]).filter(number),.5);
  const rate = median('rate');
  const mean = entry.attempts.reduce((sum,t)=>sum+t.rate,0)/entry.attempts.length;
  const gaps = entry.attempts.flatMap(t=>t.delivery_gaps_ms);
  return {schema_version:1,model:entry.model,backend:t.compute||'cpu',execution:t.execution,engine:t.engine,
    kv_type:t.kv_type,repetitions:entry.attempts.length,diagnostic:entry,
    results:entry.status==='Measured'?[{test:workload,prefix_tokens:t.prompt_tokens,tokens_per_second:rate,
      ms_per_token:1000/rate,stddev:Math.sqrt(entry.attempts.reduce((sum,r)=>sum+(r.rate-mean)**2,0)/entry.attempts.length)}]:[],
    p95:percentile(gaps,.95),ttft:median('ttft_ms')};
}

// Imported files never establish a local measurement or a release pass.
export function importEvidence(text) {
  if (text.length > 1024*1024) throw Error('Benchmark files are limited to 1 MiB.');
  const raw = JSON.parse(text);
  if (raw?.schema_version===1) return parseBenchmark(text);
  if (raw?.protocol==='four-model-mtp-1' && raw.mode===undefined) return parseParity(raw);
  const invalid = () => { throw Error('Invalid Fyodor diagnostic or decode report.'); };
  if (!raw || typeof raw.model!=='string' || raw.model.length>4096) invalid();
  if (raw.protocol===workload) {
    if (!Array.isArray(raw.attempts) || ![1,3,5].includes(raw.repetitions) ||
        ![16,32,64,128].includes(raw.max_tokens) || raw.attempts.length>raw.repetitions ||
        !['Measured','Failed','Cancelled'].includes(raw.status)) invalid();
    const attempts = raw.attempts.map(t=>{
      if (!t || !Array.isArray(t.delivery_gaps_ms) || t.delivery_gaps_ms.length>512 ||
          !t.delivery_gaps_ms.every(number) || !number(t.wall_ms) || !Number.isSafeInteger(t.generated_tokens)) invalid();
      return trialEvidence({prompt_tokens:t.prompt_tokens,tokens:t.generated_tokens,metrics:t},t.delivery_gaps_ms,t.wall_ms);
    });
    if (raw.status==='Measured' && (attempts.length!==raw.repetitions ||
        attempts.some(t=>t.decode_tokens!==raw.max_tokens-1 || t.generated_tokens!==raw.max_tokens))) invalid();
    return summarize({protocol:workload,imported:true,model:leaf(raw.model),status:raw.status,
      repetitions:raw.repetitions,max_tokens:raw.max_tokens,release_gate:'UNVERIFIED',attempts});
  }
  if (!['fixture','hardware'].includes(raw.mode) || !raw.configs || !Array.isArray(raw.summary) ||
      raw.summary.length>128 || !Array.isArray(raw.blockers) || raw.blockers.length>16 ||
      !raw.blockers.every(x=>typeof x==='string' && x.length<1024)) invalid();
  const rows = raw.summary.map(r=>{
    if (!r || typeof r.config!=='string' || r.config.length>64 ||
        !['prose','code','retrieval'].includes(r.workload) || ![0,512,32768,65536].includes(r.size) ||
        !Number.isSafeInteger(r.trials) || r.trials<0 || (r.trials && (!number(r.median) || !number(r.p95_ms))) ||
        !['f16','f32'].includes(raw.configs[r.config]?.kv)) invalid();
    return {config:r.config,workload:r.workload,size:r.size,trials:r.trials,kv:raw.configs[r.config].kv,
      median:r.median,p95:r.p95_ms,peak:r.peak_rss_bytes,failed:r.status==='FAIL',
      reason:typeof r.reason==='string'?r.reason.slice(0,256):''};
  });
  return {model:leaf(raw.model),results:[],matrix:{mode:raw.mode,rows,blockers:raw.blockers}};
}

export function matrixMarkup(record) {
  const {mode,rows,blockers} = record.matrix;
  if (mode==='parity') return parityMarkup(record);
  const show = rows.filter(r=>r.trials || r.failed);
  const miss = mode==='hardware' && show.some(r=>r.failed && r.size===65536 && r.trials>=5 && r.median<30);
  return `<section class="panel benchmark-result"><label>Imported · ${mode==='fixture'?'fixture':'hardware'} · 64K ${miss?'target missed':'gate unverified'}</label>
    <h2>${esc(record.model)}</h2>${blockers.map(reason=>`<p role="alert">${esc(reason)}</p>`).join('')}
    ${show.length?`<div class="table-scroll" tabindex="0" role="region" aria-label="Imported decode results"><table><thead><tr><th>Build</th><th>Workload</th><th>KV</th><th>Trials</th><th>Median tok/s</th><th>p95 ms</th><th>Peak RAM</th><th>Result</th></tr></thead>
    <tbody>${show.map(r=>`<tr><td>${esc(engineLabel(r.config))}</td><td>${esc(r.workload)} · ${r.size||'short'}</td><td>${r.kv}</td><td>${r.trials}</td>
      <td>${r.trials?fmt(r.median):'—'}</td><td>${fmt(r.p95)}</td><td>${number(r.peak)&&r.peak?fmt(r.peak/1048576)+' MiB':'—'}</td>
      <td>${r.failed?'Failed · '+esc(r.reason):'Unverified'}</td></tr>`).join('')}</tbody></table></div>`:
    '<p>No completed trials.</p>'}</section>`;
}

export function comparisonIssue(a,b) {
  if (!a || !b) return '';
  if (!!a.diagnostic !== !!b.diagnostic || a.matrix || b.matrix) return 'Different protocols';
  if (a.diagnostic?.imported || b.diagnostic?.imported) return 'Imported diagnostic · identity unverified';
  if (a.diagnostic && (a.diagnostic.status !== 'Measured' || b.diagnostic.status !== 'Measured')) return 'Incomplete trials';
  if (a.model !== b.model || (a.diagnostic && a.diagnostic.model_id!==b.diagnostic.model_id)) return 'Different models';
  if (a.machine !== b.machine || a.backend !== b.backend) return 'Different hardware or providers';
  if (a.kv_type !== b.kv_type) return 'Different KV precision';
  if (a.diagnostic?.max_tokens !== b.diagnostic?.max_tokens ||
      a.results[0]?.test !== b.results[0]?.test || a.results[0]?.prefix_tokens !== b.results[0]?.prefix_tokens)
    return 'Different workloads';
  return a.diagnostic ? 'Same local session · model hash unverified' : 'Imported evidence · hardware and model identity unverified';
}

function compare(records) {
  if (records.length < 2 || records[0].matrix || records[1].matrix) return '';
  const pair = records.slice(0,2);
  return `<section class="panel bench-pair"><h2>Latest two runs</h2><p class="muted">${comparisonIssue(...pair)}</p>
    <div class="table-scroll"><table><thead><tr><th>Model</th><th>Workload</th><th>tok/s</th><th>p95 delivery</th><th>KV</th></tr></thead><tbody>${pair.map(r=>`<tr>
      <td>${esc(leaf(r.model))}</td><td>${esc(r.results[0]?.test || 'Incomplete')}</td><td>${fmt(r.results[0]?.tokens_per_second)}</td>
      <td>${number(r.p95)?fmt(r.p95)+' ms':'—'}</td><td>${esc(r.kv_type||'Unknown')}</td></tr>`).join('')}</tbody></table></div></section>`;
}

function resultMarkup(r,index) {
  if (r.matrix) return matrixMarkup(r);
  if (!r.diagnostic) return `<div class="bench-import"><small>Imported · schema 1</small>${benchmarkMarkup([r])}</div>`;
  const d = r.diagnostic, trial = d.attempts[0], rate = r.results[0]?.tokens_per_second;
  return `<section class="panel benchmark-result"><header><div><label>${d.imported?'Imported · ':''}${esc(d.status)} · ${d.attempts.length} / ${d.repetitions} trials</label>
    <h2>${esc(d.model)}</h2></div><button class="secondary" data-bench-export="${index}">Export JSON</button></header>
    ${d.reason?`<p role="alert">${esc(d.reason)}</p>`:''}
    ${trial?`<p class="muted">${esc(engineLabel(trial.engine))} · ${esc(trial.compute)} · ${esc(trial.execution)} · ${esc(trial.kv_type)} KV · ${trial.prompt_tokens} input tokens · ${d.max_tokens} requested</p>`:''}
    ${rate?`<dl class="bench-vitals"><div><dt>Median tok/s</dt><dd>${fmt(rate)}</dd></div><div><dt>First token</dt><dd>${fmt(r.ttft)} ms</dd></div><div><dt>p95 delivery gap</dt><dd>${fmt(r.p95)} ms</dd></div>
      <div><dt>KV allocated · MiB</dt><dd>${number(trial.host_kv_bytes)||number(trial.device_kv_bytes)?fmt(((trial.host_kv_bytes||0)+(trial.device_kv_bytes||0))/1048576):'—'}</dd></div></dl>`:''}
    <details><summary>Raw evidence</summary><pre>${esc(JSON.stringify(d,null,2))}</pre></details></section>`;
}

export function benchmarkView(root,state,records,api,render,download) {
  const models = state.models.filter(m=>m.generation_supported);
  const selected = models.find(m=>+m.id===settings.model) || models.find(m=>+m.id===+state.selected) || models[0];
  const options = (list,value) => list.map(n=>`<option ${value===n?'selected':''}>${n}</option>`).join('');
  const unavailable = isTaffy(state.engine) && !state.taffy?.available;
  const enabled = selected && state.nativeStreaming && !state.busy && !unavailable;
  const featured=records[0]?.matrix?.mode==='parity' && !job.running;
  root.innerHTML = `<div class="workspace-view benchmark-view"><section class="workspace-intro"><div><label class="eyebrow">MEASURE</label>
    <h1>Benchmarks</h1><p>Run a local diagnostic or import a result, including a four-model comparison.</p></div><button class="secondary" id="bench-import">Import result</button><input id="benchmark-file" type="file" accept=".json" hidden></section>
    ${featured?matrixMarkup(records[0]):''}
    <section class="panel"><h2>Local decode</h2><p class="muted">${isTaffy(state.engine)?'Taffy':'nya'} · fixed Moon prompt · greedy · seed 42. Decode starts after the first token. Delivery gaps measure text updates in this window.</p>
    <form id="bench-form"><fieldset class="bench-controls" ${job.running?'disabled':''}>
    <label>Model<select name="model" required>${models.map(m=>`<option value="${Number(m.id)}" ${selected===m?'selected':''}>${esc(leaf(m.path))}</option>`).join('') || '<option value="">No local model</option>'}</select></label>
    <label>Output tokens<select name="tokens">${options([16,32,64,128],settings.tokens)}</select></label>
    <label>Trials<select name="repeats">${options([1,3,5],settings.repeats)}</select></label></fieldset>
    <div class="bench-actions">${job.running?'<button class="secondary" type="button" id="bench-stop">Cancel run</button>':`<button class="primary" ${enabled?'':'disabled'}>${records.some(r=>r.diagnostic)?'Run again':'Run benchmark'}</button>`}
    <span role="status" id="bench-status">${esc(job.running?job.progress:!selected?'Load a text model in Models.':unavailable?'Taffy unavailable. Choose nya in Models.':!state.nativeStreaming?'Requires native streaming.':state.busy?'Wait for generation to finish.':'Diagnostic only · 64K gate unverified')}</span></div></form></section>
    ${compare(records)}${records.map((record,i)=>featured&&i===0?'':resultMarkup(record,i)).join('')}</div>`;
  root.querySelector('#bench-stop')?.addEventListener('click',()=>active?.abort());
  root.querySelector('#bench-import').onclick = () => root.querySelector('#benchmark-file').click();
  for (const button of root.querySelectorAll('[data-bench-export]')) button.onclick = () => download(records[+button.dataset.benchExport].diagnostic);
  root.querySelector('#bench-form').onsubmit = async event=>{
    event.preventDefault();
    if (!enabled || job.running) return;
    const form = new FormData(event.currentTarget);
    for (const k of Object.keys(settings)) settings[k] = Number(form.get(k));
    const model = models.find(m=>+m.id===settings.model);
    if (!model) return;
    const entry = {title:'Fyodor decode diagnostic',protocol:workload,release_gate:'UNVERIFIED',
      model:leaf(model.path),model_id:settings.model,max_tokens:settings.tokens,repetitions:settings.repeats,
      started:new Date().toISOString(),attempts:[],status:'Measured'};
    active = new AbortController();
    job.running = true;
    publish('Starting…');
    render();
    try { await runTrials(api,{...settings,engine:state.engine || 'nya',taffy:state.taffy,canCancel:state.nativeCancel},active.signal,publish,entry.attempts); }
    catch(error) {
      entry.status = active.signal.aborted?'Cancelled':'Failed';
      entry.reason = active.signal.aborted?'Stopped by user.':String(error.message).slice(0,320);
    } finally {
      active = null;
      job.running = false;
      records.unshift(summarize(entry));
      records.splice(12);
      publish(entry.status);
      if (state.view==='benchmark') render();
    }
  };
}
