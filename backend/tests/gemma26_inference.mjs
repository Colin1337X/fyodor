// Opt-in integration with the HauhauCS Gemma 4 26B A4B QAT Q4_K_M and its MTP assistant.
// Supply real files locally. The inspection mode never reads weight values for inference.
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve,join} from 'node:path';
import {startBackend,json,shutdown,terminate} from './native_http.mjs';

const [exe,target,assistant,mode]=process.argv.slice(2);
if (!exe || !target || !assistant || (mode && mode!=='--inspect'))
  throw Error('Usage: node backend/tests/gemma26_inference.mjs BACKEND MODEL ASSISTANT [--inspect]');
const root=mkdtempSync(join(tmpdir(),'fyodor-gemma26-'));
let server;
try {
  server=await startBackend(resolve(exe),root,{...process.env,NYA_COMPUTE:'cpu',
    NYA_PAGE_SIZE:'0',NYA_DECODE_FFN_LAYERS:'0',NYA_KV_TYPE:'f32',FYODOR_STORE_PATH:join(root,'workspace.db')});
  async function post(route,data) {
    const reply=await server.request('/api/v1/'+route,{data,timeout:900000,status:[200,400,409,422,500]});
    const body=await json(reply);
    assert.equal(reply.statusCode,200,body?.error?.message);
    return body;
  }
  const plan=await post('models/plan',{path:resolve(target),compute:'cpu',context_length:4096});
  assert.equal(plan.supported,true,plan.reason);
  assert.equal(plan.architecture,'gemma4');
  assert.equal(plan.tensors,658);
  assert.equal(plan.q5_0_bytes,2856730624);
  assert.ok(plan.ram_working_set_bytes < plan.ram.required);
  assert.ok(plan.ram_working_set_bytes > plan.ram.kv+plan.ram.reserve+plan.ram.overhead+plan.ram.scratch);
  if (plan.ram.free != null && plan.ram.required>plan.ram.free)
    assert.equal(plan.fit,plan.ram_working_set_bytes>plan.ram.free ? false : null);
  const load=async path=>(await post('model/load',{path:resolve(path)})).model;
  const main=await load(target),draft=await load(assistant);
  assert.equal(main.generation_supported,true,main.generation_error);
  assert.equal(draft.draft_supported,true,draft.generation_error);
  console.log('26B A4B QAT and MTP registered.',plan.reason);
  if (!mode) {
    const request={model_id:main.id,prompt:'The capital of France is',max_tokens:4,
      temperature:0,top_k:1,seed:3,gpu_ffn_layers:0};
    const ordinary=await post('generate',request);
    console.log('Ordinary',JSON.stringify(ordinary.text),ordinary.generated_tokens);
    assert.match(ordinary.text, /\bParis\b/i);
    // Keep the same mapping warm. Admission must not charge the shared
    // weights again when the next request enables the assistant.
    const speculative=await post('generate',{...request,draft_model_id:draft.id,speculative_tokens:2});
    console.log('MTP',JSON.stringify(speculative.text),speculative.accepted_draft_tokens,'of',speculative.draft_tokens);
    assert.ok(speculative.draft_tokens>0);
    assert.equal(speculative.text,ordinary.text);
    assert.equal(speculative.generated_tokens,ordinary.generated_tokens);
  }
  await shutdown(server);
} finally {
  if (server) await terminate(server.child);
  rmSync(root,{recursive:true,force:true,maxRetries:3});
}
