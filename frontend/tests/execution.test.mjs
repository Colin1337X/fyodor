import test from 'node:test';
import assert from 'node:assert/strict';
import {placementMarkup,placementTarget,planStatus,recentModels} from '../src/placement.js';
import {redact} from '../src/activity.js';
import {engineControl} from '../src/workspace.js';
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
test('Engine selection exposes unavailable companion or CPU requirement and escapes untrusted reasons',()=>{
  assert.equal(placementTarget({compute:'cpu',engine:'llama-fyodor'}),'llama-fyodor');
  assert.equal(placementTarget({compute:'cpu',engine:'nya'}),'cpu');
  assert.equal(placementTarget({compute:'cuda',engine:'nya'}),'cuda');
  const missing=engineControl({engine:'nya',forkAvailable:false,forkReason:'<script>incompatible'});
  assert.match(missing,/llama-fyodor"[^>]*disabled/);
  assert.match(missing,/&lt;script&gt;incompatible/);
  assert.match(engineControl({forkAvailable:true,selected:1,runtime:{models:[{model_id:1,compute:'cuda'}]}}),/Select CPU/);
  assert.match(engineControl({engine:'llama-fyodor',forkAvailable:true}),/llama-fyodor" selected/);
  assert.match(engineControl({engine:'llama-fyodor',forkAvailable:true,forkSplit:true}),/CPU \+ CUDA split/);
})
test('Companion previews identify split policy and separate KV pools',()=>{
  const plan={engine:'llama-fyodor',supported:true,compute:'cuda',gpu_layers:60,split:'host-ffn',
    ubatch:512,ram:{kv:0},vram:{kv:1073741824}};
  assert.match(placementMarkup(plan),/GPU attention · CPU feed-forward/);
  assert.match(placementMarkup(plan),/GPU KV/);
  assert.match(placementMarkup({...plan,gpu_layers:29,split:'29'}),/Last 29 layers on GPU/);
});
