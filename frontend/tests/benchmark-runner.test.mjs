import {test} from 'node:test';
import assert from 'node:assert/strict';
import {trialEvidence, runTrials, percentile, comparisonIssue, importEvidence, matrixMarkup} from '../src/benchmark-runner.js';
import {benchmarkMarkup,parseBenchmark} from '../src/benchmark.js';
import {taffyStatus} from '../src/engines.js';

const response = {text:'private',tokens:16,prompt_tokens:4,metrics:{
  engine:'nya',compute:'cpu',execution:'cpu-paged',page_size:32,kv_type:'f32',
  decode_tokens:15,decode_ms:500,ttft_ms:42,password:'do not export'}};
const config = {model:2,tokens:16,repeats:1,engine:'nya'};

test('trial uses only timed commits and keeps credentials and output out of evidence',()=>{
  const trial = trialEvidence(response,[3,4,5],1120);
  assert.equal(trial.rate,30);
  assert.equal(trial.ttft_ms,42);
  assert.doesNotMatch(JSON.stringify(trial),/private|password|do not export/);
  assert.equal(percentile([1,2,3,4],.5),2.5);
  assert.equal(percentile([],.95),null);
  assert.throws(()=>trialEvidence({...response,metrics:{}},[],8),/No timed/);
});

test('benchmark runs sequential requests, validates structured choices and retains early stops',async()=>{
  const results=[], requests=[], signal = new AbortController().signal;
  const api = {async generate(payload,{onUpdate}) {
    requests.push(payload);
    assert.equal(payload.temperature,0);
    assert.equal(payload.stream,true);
    onUpdate('a'); onUpdate('ab');
    return requests.length===2?{...response,tokens:5}:response;
  }};
  await assert.rejects(runTrials(api,{...config,tokens:999},signal,()=>{},results),/supported/);
  await assert.rejects(runTrials(api,{...config,repeats:3},signal,()=>{},results),/Stopped early/);
  assert.equal(requests.length,2);
  assert.equal(results.length,2);
  assert.equal(results[0].delivery_gaps_ms.length,1);
  await assert.rejects(runTrials(api,{...config,engine:'llama-fyodor'},signal,()=>{},[]),/engine did not/);
  assert.equal(requests[2].engine,'taffy');
});

test('Taffy benchmarks target the reported backend and preserve raw evidence from older engines',async()=>{
  const signal=new AbortController().signal;
  for (const [caps,id] of [[{taffy:true,llama_fyodor:true},'taffy'],[{llama_fyodor:true},'llama-fyodor']]) {
    const attempts=[];
    const api={async generate(payload) {
      assert.equal(payload.engine,id);
      return {...response,metrics:{...response.metrics,engine:id}};
    }};
    await runTrials(api,{...config,engine:'taffy',taffy:taffyStatus(caps)},signal,()=>{},attempts);
    assert.equal(attempts[0].engine,id);
    const html=benchmarkMarkup([{engine:id,model:'m.gguf',backend:'cpu',results:[],repetitions:1}]);
    assert.match(html,/Taffy/);
    assert.doesNotMatch(html,/llama-fyodor/);
  }
});

test('cancelling only the active benchmark aborts subsequent trials',async()=>{
  const controller = new AbortController(), cancelled=[];
  const api = {async generate(payload) {controller.abort();return response;},
    async cancelGeneration(id) {cancelled.push(id);}};
  const attempts=[];
  await assert.rejects(runTrials(api,{...config,canCancel:true,repeats:5},controller.signal,()=>{},attempts),{name:'AbortError'});
  assert.equal(cancelled.length,1);
  assert.ok(cancelled[0]);
  assert.deepEqual(attempts,[]);
});

test('schema 1 imports cannot claim a local run or establish identity',()=>{
  const a=parseBenchmark(JSON.stringify({schema_version:1,model:'a',backend:'cpu',machine:'A',
    results:[],diagnostic:{status:'Measured'},matrix:{rows:[]},p95:10}));
  assert.equal(a.diagnostic,undefined);
  assert.equal(a.matrix,undefined);
  assert.equal(a.p95,undefined);
  assert.match(comparisonIssue(a,{...a,machine:'B'}),/hardware/);
  assert.match(comparisonIssue(a,{...a,model:'b'}),/models/);
  assert.match(comparisonIssue(a,a),/unverified/);
});

test('a below-target workload keeps its measured rate and reports the miss separately',()=>{
  const report={mode:'hardware',model:'test.gguf',configs:{fork:{kv:'f16'}},blockers:[],
    summary:[{config:'fork',workload:'code',size:65536,trials:5,status:'FAIL',
      median:3.023,p95_ms:376.17,reason:'Median below 30 tok/s'}]};
  const html=matrixMarkup(importEvidence(JSON.stringify(report)));
  assert.match(html,/64K target missed/);
  assert.match(html,/<td>3\.02<\/td>/);
  assert.match(html,/Failed · Median below 30 tok\/s/);
});

test('failed preflight and fixture imports remain unverified and render text only',()=>{
  const raw={mode:'hardware',model:'C:/user/<model>',selected_gate:'PASS',blockers:['<b>Insufficient RAM</b>'],
    configs:{'<x>':{kv:'f16'}},summary:[]};
  const blocked=matrixMarkup(importEvidence(JSON.stringify(raw)));
  assert.match(blocked,/Insufficient RAM/);
  assert.match(blocked,/No completed trials/);
  assert.doesNotMatch(blocked,/<b>|<model>|C:|PASS/);
  raw.mode='fixture';
  raw.summary=[{config:'<x>',workload:'code',size:0,trials:1,status:'PASS',median:300,p95_ms:4}];
  const html=matrixMarkup(importEvidence(JSON.stringify(raw)));
  assert.doesNotMatch(html,/<x>|PASS/);
  assert.match(html,/fixture · 64K gate unverified/);
  assert.match(html,/300\.00/);
  raw.summary[0].median='bad';
  assert.throws(()=>importEvidence(JSON.stringify(raw)),/Invalid/);
});

test('imported diagnostic recomputes rate and cannot certify a local run',()=>{
  const attempt=trialEvidence(response,[1,4],510);
  const raw={model:'some/path/model',protocol:'moon-greedy-v1',status:'Measured',
    max_tokens:16,repetitions:1,release_gate:'PASS',attempts:[{...attempt,rate:12345,secret:'text'}]};
  const result=importEvidence(JSON.stringify(raw));
  assert.equal(result.results[0].tokens_per_second,30);
  assert.equal(result.diagnostic.imported,true);
  assert.doesNotMatch(JSON.stringify(result),/12345|secret|some\/path|PASS/);
  raw.attempts[0].generated_tokens=14;
  assert.throws(()=>importEvidence(JSON.stringify(raw)),/Invalid/);
});
