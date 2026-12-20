import {escapeHtml as esc} from './message.js';

const cases = [['prose','Prose'],['code','Code'],['retrieval','Retrieval']];
const roles = [['target','Target'],['mtp','MTP assistant'],['projector','Image projector'],['embedding','Text embeddings']];
const valid = ok => { if (!ok) throw Error('Invalid four-model comparison. Choose an audit_parity.mjs comparison JSON file.'); };
const positive = n => Number.isFinite(n) && n>0;
const count = (n,max) => Number.isSafeInteger(n) && n>=0 && n<=max;
const hash = s => typeof s==='string' && /^[a-f0-9]{64}$/.test(s);

function timings(run) {
  valid(hash(run?.output_hash) && Array.isArray(run.rates) && run.rates.length===5 &&
    run.rates.every(positive) && Number.isFinite(run.p95_ms) && run.p95_ms>=0 &&
    positive(run.decode_s) && positive(run.min_overlap_ms) && positive(run.ttft_s) &&
    count(run.proposed,7680) && run.proposed>0 && count(run.accepted,Math.min(2560,run.proposed)));
  const median=[...run.rates].sort((x,y)=>x-y)[2];
  valid(median===run.median && Math.abs(median*run.decode_s-512)<.001);
  return {median,rates:run.rates,p95:run.p95_ms,ttft:run.ttft_s,acceptance:run.accepted/run.proposed};
}

// Retain only fields used by the view. Recompute summaries from the reported
// trial data. Imported JSON cannot establish a local run or a release pass.
export function parseParity(raw) {
  const {settings:s,selection} = raw;
  valid(raw.protocol==='four-model-mtp-1' && raw.pairs===15 && raw.outputs_per_engine===7680 &&
    s?.kv==='f16' && s.capacity===66304 && s.mtp==='shared-kv-cuda' && s.policy==='host-ffn' &&
    s.projector==='cpu' && s.embedding==='cpu' && s.aux_calls_per_trial===1 &&
    raw.stock?.build?.engine==='stock' && ['zen','fork'].includes(raw.candidate?.build?.engine) &&
    typeof raw.stock.build.revision==='string' && /^[a-f0-9]{40}$/.test(raw.stock.build.revision) &&
    raw.stock.build.revision===raw.candidate.build.revision && Array.isArray(raw.results) && raw.results.length===3);
  const files=roles.map(([key,title])=>{
    const item=raw.files?.[key];
    valid(typeof item?.name==='string' && item.name.length<=4096 && hash(item.sha256));
    const name=item.name.split(/[\\/]/).pop();
    valid(/.\.gguf$/i.test(name));
    return {title,name,sha:item.sha256};
  });
  const rows=cases.map(([name,title])=>{
    const row=raw.results.find(item=>item?.name===name);
    valid(row && count(row.matched,5) && count(row.identical_commit_groups,5) && hash(raw.inputs?.[name]));
    const stock=timings(row.stock), candidate=timings(row.candidate);
    valid(row.matched<5 || row.stock.output_hash===row.candidate.output_hash);
    valid(row.identical_commit_groups<5 ||
      row.stock.accepted===row.candidate.accepted && row.stock.proposed===row.candidate.proposed);
    const comparable=row.matched===5 && row.identical_commit_groups===5;
    const ratio=comparable?candidate.median/stock.median:null;
    valid(!comparable || positive(ratio));
    if(selection)valid(positive(row.original_stock_median) && positive(row.original_candidate_median));
    return {title,stock,candidate,matched:row.matched,groups:row.identical_commit_groups,ratio,
      original:selection?[row.original_stock_median,row.original_candidate_median]:null};
  });
  const sum=key=>rows.reduce((total,r)=>total+r[key],0);
  valid(raw.matched===sum('matched'));
  let excluded=null;
  if(selection){
    const lists=[selection.excluded,selection.excluded_candidate];
    valid(selection.rule?.floor_mib===900 && lists.every(list=>Array.isArray(list) && list.length<=27 &&
      list.every(i=>count(i,26)) && new Set(list).size===list.length));
    excluded=lists.map(list=>list.length);
  }
  return {model:files[0].name,results:[],matrix:{mode:'parity',files,rows,excluded,
    revision:raw.stock.build.revision,matched:sum('matched'),groups:sum('groups'),
    baseline:rows.filter(r=>r.ratio!==null && r.ratio>=1).length,
    target:rows.filter(r=>r.candidate.median>=30).length}};
}

function bars({title,ratio,stock,candidate}) {
  const line=(label,value,kind)=>`<div class="parity-bar ${kind}"><span>${label}</span>
    <div aria-hidden="true"><i style="--rate:${value}"></i></div><b>${value.toFixed(3)}</b></div>`;
  return `<div class="parity-row"><h3>${title}<small>${ratio===null?'Outputs or groups differ':ratio.toFixed(3)+'×'}</small></h3>
    <div>${line('llama.cpp',stock.median,'stock')}${line('Fyodor',candidate.median,'candidate')}</div></div>`;
}

function timingDetails(row) {
  const {title,stock,candidate,original}=row;
  return `<div><h3>${title}</h3><p class="muted">${row.matched}/5 sequences matched · ${row.groups}/5 commit groups matched</p>
    <dl>${[
      ['Trial rates · tok/s',run=>run.rates.map(n=>n.toFixed(3)).join(', ')],
      ...(original?[['Original median · tok/s',(_,i)=>original[i].toFixed(3)]]:[]),
      ['First token',run=>run.ttft.toFixed(2)+' s'],
      ['p95 delivery gap',run=>run.p95.toFixed(2)+' ms'],
      ['MTP acceptance',run=>(run.acceptance*100).toFixed(1)+'%']
    ].map(([label,format])=>`<div><dt>${label}</dt>
      <dd>llama.cpp <b>${format(stock,0)}</b></dd><dd>Fyodor <b>${format(candidate,1)}</b></dd></div>`).join('')}</dl>
    </div>`;
}

export function parityMarkup({model,matrix:m}) {
  const {rows,matched,groups,baseline,target,excluded}=m;
  const scale=Math.max(1,Math.ceil(Math.max(...rows.flatMap(row=>[row.stock.median,row.candidate.median]))));
  const stat=(label,value,total)=>`<div><dt>${label}</dt><dd>${value}<small> / ${total}</small></dd></div>`;
  return `<section class="panel benchmark-result parity" aria-label="Imported four-model comparison">
    <header><div><span class="eyebrow">IMPORTED · 64K · ${excluded?'VRAM SCREENED':'ORIGINAL TRIALS'}</span>
      <h2>Fyodor vs llama.cpp</h2></div>
      <strong class="parity-goal">${target===3?'Release unverified':'30 tok/s target missed'}</strong></header>
    <p class="muted">${esc(model)} · FP16 KV · 65,536 input tokens · 512 timed outputs · 5 trials per workload</p>
    <dl class="parity-summary">
      ${stat('Identical sequences',matched,15)}${stat('Same MTP groups',groups,15)}
      ${stat('Workloads at parity',baseline,3)}${stat('Fyodor ≥ 30 tok/s',target,3)}
    </dl>
    <div class="parity-chart" style="--range:${scale}">
      <div class="parity-caption"><b>Median decode · tok/s</b>
        <label class="check"><input type="checkbox">Show the 30 tok/s goal</label></div>
      ${rows.map(bars).join('')}
    </div>
    <p class="muted">Parity requires identical sequences and MTP commit groups plus a median at least as fast as llama.cpp. Imported files cannot verify local hardware or certify a release.</p>
    <details><summary>Trials, timing and acceptance</summary>
      ${excluded?`<p>The 900 MiB free VRAM screen excluded ${excluded[0]} llama.cpp and ${excluded[1]} Fyodor trials. Original medians include those runs.</p>`:''}
      <p>Timing starts after the first token and continues for the full output length, including generation after a turn ends.</p>
      <div class="parity-timings">${rows.map(timingDetails).join('')}</div>
    </details>
    <details><summary>Four models and placement</summary>
      <p>llama.cpp revision <code>${m.revision}</code></p>
      <p>The CPU runs feed-forward layers, image projection and embeddings. CUDA runs target attention and the MTP assistant with shared KV. Both encoders run once per decode.</p>
      <dl class="parity-files">${m.files.map(f=>`<div><dt>${f.title}</dt><dd>${esc(f.name)}<code>SHA-256 ${f.sha}</code></dd></div>`).join('')}</dl>
    </details>
  </section>`;
}
