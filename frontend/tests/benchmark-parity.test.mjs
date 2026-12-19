import {test} from 'node:test';
import assert from 'node:assert/strict';
import {importEvidence,matrixMarkup} from '../src/benchmark-runner.js';

const parse=data=>importEvidence(JSON.stringify(data));
function audit() {
  const sha='a'.repeat(64);
  const fields=(names,fn)=>Object.fromEntries(names.map(name=>[name,fn(name)]));
  const engine=engine=>({build:{engine,revision:'b'.repeat(40)}});
  const cases=['prose','code','retrieval'];
  const run=median=>({median,rates:[median+3,median-1,median,median+1,median-2],
    output_hash:sha,ttft_s:241,decode_s:512/median,min_overlap_ms:12,proposed:2000,accepted:1200,p95_ms:525});
  return {protocol:'four-model-mtp-1',pairs:15,outputs_per_engine:7680,matched:15,
    files:fields(['target','projector','embedding','mtp'],name=>({name:'C:/private/<'+name+'>.gguf',sha256:sha})),
    inputs:fields(cases,()=>sha),stock:engine('stock'),candidate:engine('zen'),
    settings:{kv:'f16',capacity:66304,mtp:'shared-kv-cuda',policy:'host-ffn',
      projector:'cpu',embedding:'cpu',aux_calls_per_trial:1},
    results:cases.map(name=>({name,stock:run(4),candidate:run(6),matched:5,
      identical_commit_groups:5,original_stock_median:4.5,original_candidate_median:5.5,speedup:200})),
    candidate_gate:'PASS',baseline_parity:true,secret:'never retain'};
}

test('import recomputes pace, matches and release coverage, stripping unknown fields and paths',()=>{
  const raw=audit();
  const record=parse(raw);
  const {baseline,groups,matched,target}=record.matrix;
  assert.deepEqual({baseline,groups,matched,target},{baseline:3,groups:15,matched:15,target:0});
  assert.doesNotMatch(JSON.stringify(record),/never retain|C:|private|PASS/);
  const html=matrixMarkup(record);
  assert.match(html,/1\.500×/);
  assert.match(html,/30 tok\/s target missed/);
  assert.match(html,/&lt;target&gt;/);
  assert.doesNotMatch(html,/<target>|<mtp>|200×/);
  raw.results[0].candidate=raw.results[0].stock;
  assert.equal(parse(raw).matrix.baseline,3);
  raw.results[1].stock.rates=raw.results[1].candidate.rates.map(n=>n+1);
  raw.results[1].stock.median=7;
  raw.results[1].stock.decode_s=512/7;
  assert.equal(parse(raw).matrix.baseline,2);
});

test('different committed sequences or burst groups suppress a ratio even with imported success labels',()=>{
  const raw=audit();
  raw.results[0].matched=0;
  raw.matched=10;
  raw.results[0].candidate.output_hash='d'.repeat(64);
  raw.results[1].identical_commit_groups=4;
  const {rows,baseline,groups}=parse(raw).matrix;
  assert.deepEqual(rows.map(r=>r.ratio),[null,null,1.5]);
  assert.equal(baseline,1);
  assert.equal(groups,14);
  for(const row of raw.results) {
    Object.assign(row.candidate,{median:32,rates:[30,31,32,33,34],decode_s:16});
  }
  assert.match(matrixMarkup(parse(raw)),/Release unverified/);
});

test('screened comparison keeps original medians and reports exclusions',()=>{
  const raw=audit();
  raw.selection={rule:{floor_mib:900},excluded:[5,6],excluded_candidate:[3]};
  const html=matrixMarkup(parse(raw));
  assert.match(html,/900 MiB free VRAM screen excluded 2 llama.cpp and 1 Fyodor trials/);
  assert.match(html,/Original median/);
  assert.match(html,/4\.500/);
  raw.selection.rule.floor_mib=20;
  assert.throws(()=>parse(raw),/Invalid/);
});

test('import rejects invalid runtime and incomplete or inconsistent trial evidence',()=>{
  for(const tamper of [
    d=>d.results.pop(),d=>d.results[1].name='prose',d=>delete d.files.mtp,
    d=>d.matched=0,d=>d.outputs_per_engine=42,d=>d.results[1].stock.median=700,
    d=>d.results[2].candidate.output_hash='d'.repeat(64),d=>d.results[1].stock.rates.pop(),
    d=>d.results[1].stock.p95_ms='NaN',d=>d.results[1].candidate.min_overlap_ms=0,
    d=>d.results[0].candidate.accepted=1300,
    d=>d.results[2].candidate.decode_s=-1,d=>d.settings.kv='q8',
    d=>d.candidate.build.revision='a'.repeat(40),d=>d.settings.mtp='disabled',
  ]){
    const data=audit();tamper(data);
    assert.throws(()=>parse(data),/Invalid/);
  }
});
