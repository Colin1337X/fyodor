import test from 'node:test';
import assert from 'node:assert/strict';
import {placementMarkup,placementTarget,planStatus,recentModels} from '../src/placement.js';
import {redact} from '../src/activity.js';
import {engineControl,workspaceMarkup} from '../src/workspace.js';
import {engineLabel,restoreEngine,taffyStatus} from '../src/engines.js';
import {readCompletionStream} from '../src/stream.js';

test('Native streaming requires both terminal frames and preserves usage and actual execution',async()=>{
  const item={usage:{completion_tokens:3,prompt_tokens:26},seed:7,choices:[{finish_reason:'length'}],metrics:{execution:'cpu-optimized',ttft_ms:47}};
  const chunk='data: {"choices":[{"delta":{"content":"ok"}}]}\r\n\r\n';
  const terminal='data: '+JSON.stringify(item)+'\n\n';
  const done='data: [DONE]\n\n';
  const run=text=>readCompletionStream(new Response(text),()=>{},{native:true});
  assert.deepEqual(await run(chunk+terminal+done),{text:'ok',tokens:3,seed:7,prompt_tokens:26,metrics:item.metrics});
  await assert.rejects(run(chunk+terminal),/before completion/);
  await assert.rejects(run(chunk+done),/before completion/);
  await assert.rejects(run(chunk+'data: {"error":{"message":"Cancelled"}}\n\n'),/Cancelled/);
});
test('Memory accounting distinguishes measured availability, estimated allocations and unobserved capacity',()=>{
  const plan={supported:true,context_limit:2048,compute:'cpu',engine:'nya',architecture:'<img onerror=foo>',quantization:'Q4_K + Q6_K',
    ram:{required:4096,weights:3072,kv:1024,free:8192,total:16384},vram:{free:null,total:null,required:0}};
  const html=placementMarkup(plan,{ram:{required:2048}},{prompt:12,output:7,
    metrics:{engine:'nya',tokens_per_second:2.3,execution:'<script>',host_kv_bytes:1024}});
  assert.doesNotMatch(html,/<img|<script|NaN|Infinity/);
  assert.match(html,/2\.30 tok\/s/);
  assert.match(html,/8\.0 KiB free now of 16\.0 KiB/);
  assert.match(html,/Free capacity unavailable/);
  assert.match(html,/\+2\.0 KiB/);
  assert.match(html,/Free after plan/);
  assert.match(html,/Last request · measured/);
  assert.ok(html.includes('19 / '+(2048).toLocaleString()));
  assert.match(placementMarkup({supported:false,context_limit:0}),/No allocation estimate/);
  assert.match(placementMarkup({...plan,ram:{...plan.ram,free:3072}}),/Short by 1\.0 KiB/);
  assert.match(planStatus({supported:true,fit:null}),/Fit unverified/);
  assert.match(planStatus({supported:true,fit:false,context_limit:10,context_length:11}),/Context limit/);
  assert.doesNotMatch(planStatus({supported:false,fit:null,reason:'<script>'}),/<script>/);
});
test('Recent model choices are bounded local paths, de-duplicated and never URLs',()=>{
  assert.deepEqual(recentModels([{},null,'/model.gguf','/model.gguf','C:\\한글.GGUF','https://key@host/a.gguf',
    'a?token=secret.gguf','example.safetensors','a.gguf','extra.gguf']),['/model.gguf','C:\\한글.GGUF','a.gguf']);
});
test('Logs and exports redact bearer tokens, key fields, launcher readiness and known credentials',()=>{
  const text='FYODOR_READY 1 9432 secret1\nAuthorization: Bearer secret2\n{"api_key":"secret3"} password=secret4 secret5';
  assert.doesNotMatch(redact(text,['secret5']),/secret/);
  assert.equal(redact('10 tokens and no key'),'10 tokens and no key');
});
test('Saved local engines migrate to Taffy without selecting the standalone llama.cpp server',()=>{
  for (const id of ['llama-fyodor','taffy']) {
    assert.equal(restoreEngine(id),'taffy');
    assert.equal(engineLabel(id),'Taffy');
    assert.equal(placementTarget({compute:'cpu',engine:id}),'taffy');
  }
  for(const bad of ['llama.cpp','llama-server','llama','<x>',null,{},['taffy']])
    assert.equal(restoreEngine(bad),'nya');
  assert.equal(engineLabel('llama.cpp'),'llama.cpp');
  assert.deepEqual(taffyStatus(),{available:false,split:false,splitActive:false,controls:false,options:false,draft:false,mtp:false,turboquant:false,turboquantCuda:false,id:'taffy',reason:''});
  assert.deepEqual(taffyStatus({llama_fyodor:true,llama_fyodor_split:true}),
    {available:true,split:true,splitActive:true,controls:false,options:false,draft:false,mtp:false,turboquant:false,turboquantCuda:false,id:'llama-fyodor',reason:''});
  assert.deepEqual(taffyStatus({llama_fyodor:true,taffy:false,taffy_error:'unavailable',taffy_split:true}),
    {available:false,split:false,splitActive:false,controls:false,options:false,draft:false,mtp:false,turboquant:false,turboquantCuda:false,id:'taffy',reason:'unavailable'});
  assert.equal(taffyStatus({taffy:true,taffy_split:false,taffy_split_active:true}).splitActive,false);
  assert.equal(taffyStatus({taffy:true,taffy_split:true,taffy_split_active:true}).splitActive,true);
  assert.equal(taffyStatus({taffy:'false',llama_fyodor:true}).available,false);
  assert.equal(taffyStatus({llama_fyodor:false,llama_fyodor_error:'llama-fyodor offline'}).reason,'Taffy offline');
});
test('Engine selection exposes unavailable Taffy or CPU requirement and escapes untrusted reasons',()=>{
  assert.equal(placementTarget({compute:'cpu',engine:'nya'}),'cpu');
  assert.equal(placementTarget({compute:'cuda',engine:'nya'}),'cuda');
  const missing=engineControl({engine:'nya',taffy:taffyStatus({taffy:false,taffy_error:'<script>incompatible'})});
  assert.match(missing,/taffy"[^>]*disabled/);
  assert.match(missing,/&lt;script&gt;incompatible/);
  const taffy=taffyStatus({taffy:true,taffy_split:true});
  assert.match(engineControl({taffy,selected:1,runtime:{models:[{model_id:1,compute:'cuda'}]}}),/Select CPU/);
  assert.match(engineControl({engine:'llama-fyodor',taffy}),/taffy" selected/);
  assert.match(engineControl({engine:'taffy',taffy}),/CPU \+ CUDA split/);
  const idle=taffyStatus({taffy:true,taffy_split:true,taffy_split_active:false});
  assert.equal(idle.split,true);
  assert.match(engineControl({engine:'taffy',taffy:idle}),/CPU selected.*CUDA split is available/);
  // Recover a saved engine even before loading the first model.
  const empty=workspaceMarkup({engine:'taffy',taffy:taffyStatus(),models:[],chats:[]});
  assert.match(empty,/value="nya"[^>]*>nya/);
  assert.match(empty,/value="taffy" selected disabled>Taffy/);
  assert.doesNotMatch(empty,/llama-fyodor/);
})
test('Taffy draft, MTP and TurboQuant features require explicit booleans on a configurable host',()=>{
  for (const feature of ['draft','mtp','turboquant']) {
    const key='taffy_'+feature;
    assert.equal(taffyStatus({taffy:true,taffy_controls:true,[key]:true})[feature],true);
    assert.equal(taffyStatus({taffy:true,taffy_controls:true,[key]:'true'})[feature],false);
    assert.equal(taffyStatus({taffy:true,[key]:true})[feature],false);
    assert.equal(taffyStatus({llama_fyodor:true,taffy_controls:true,[key]:true})[feature],false);
    assert.equal(taffyStatus({taffy:false,taffy_controls:true,[key]:true})[feature],false);
  }
});
test('CUDA TurboQuant needs a working split module and an explicit capability, even before selecting the split',()=>{
  const supported={taffy:true,taffy_controls:true,taffy_turboquant:true,taffy_split:true,
    taffy_split_active:false,taffy_turboquant_cuda:true};
  assert.equal(taffyStatus(supported).turboquantCuda,true);
  assert.equal(taffyStatus({...supported,taffy_split_active:true}).turboquantCuda,true);
  for(const key of ['taffy','taffy_controls','taffy_turboquant','taffy_split','taffy_turboquant_cuda']){
    for(const value of [undefined,false,'true',1])
      assert.equal(taffyStatus({...supported,[key]:value}).turboquantCuda,false);
  }
});
test('Models offers next-launch CUDA and keeps saved preferences reversible on fallback',()=>{
  const s={engine:'taffy',models:[],chats:[],
    taffy:taffyStatus({taffy:true,taffy_split:true,taffy_split_active:false})};
  const panel=()=>workspaceMarkup(s,true);
  assert.doesNotMatch(panel(),/data-taffy-split/);
  s.taffyPreference={enabled:false,overridden:false};
  assert.match(panel(),/data-taffy-split[^>]*>Use CUDA with Taffy on next launch/);
  assert.doesNotMatch(workspaceMarkup(s),/data-taffy-split/);
  s.taffyPreference.enabled=true;
  assert.match(panel(),/data-taffy-split[^>]*checked/);
  assert.match(panel(),/Restart Fyodor when ready to switch to CPU \+ CUDA/);
  s.taffy=taffyStatus({taffy:true,taffy_split:false});
  assert.match(panel(),/CUDA is unavailable. Taffy is using the CPU/);
  assert.doesNotMatch(panel(),/data-taffy-split[^>]*disabled/);
  s.taffyPreference.overridden=true;
  assert.match(panel(),/FYODOR_SPLIT controls this launch/);
  s.taffyPreference={enabled:false,overridden:false};
  assert.doesNotMatch(panel(),/data-taffy-split/);
});
test('Companion previews identify split policy and separate KV pools',()=>{
  const plan={engine:'llama-fyodor',supported:true,compute:'cuda',gpu_layers:60,split:'host-ffn',
    ubatch:512,ram:{kv:0},vram:{kv:1073741824}};
  assert.match(placementMarkup(plan),/GPU attention · CPU feed-forward/);
  assert.match(placementMarkup({...plan,engine:'taffy'}),/GPU attention · CPU feed-forward/);
  assert.match(placementMarkup(plan),/Taffy/);
  assert.doesNotMatch(placementMarkup(plan),/llama-fyodor/);
  assert.match(placementMarkup(plan),/GPU KV/);
  assert.match(placementMarkup({...plan,gpu_layers:29,split:'29'}),/Last 29 layers on GPU/);
});
