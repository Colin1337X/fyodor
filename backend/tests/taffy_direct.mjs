// Real module and weights, with no network downloads. Pass an independent
// draft or a matching Gemma 4 assistant. For TinyLlama, pass the same path
// twice to exercise acceptance and a forced rejection in taffy_spec.c.
import assert from 'node:assert/strict';
import { basename, dirname, join, resolve, sep } from 'node:path';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { json, shutdown, startBackend, terminate, text } from './native_http.mjs';

const [dir, mainFile, draftFile, ...flags] = process.argv.slice(2);
if (!draftFile || flags.some(f => !['--mtp', '--turbo', '--turbo4', '--legacy', '--quick'].includes(f)))
  throw Error('Usage: node backend/tests/taffy_direct.mjs BACKEND_DIR TARGET DRAFT [--mtp] [--turbo|--turbo4] [--legacy] [--quick]');
const assistant = flags.includes('--mtp'), turbo = flags.includes('--turbo') || flags.includes('--turbo4'), legacy = flags.includes('--legacy');
const path = resolve(mainFile), draftPath = resolve(draftFile);
const cwd = mkdtempSync(join(tmpdir(), 'taffy-direct-'));
const env = { ...process.env, NYA_COMPUTE:'cpu', NYA_PAGE_SIZE:'0', NYA_DECODE_FFN_LAYERS:'0',
  FYODOR_LLAMA_PAGE_SIZE:'0', FYODOR_SPLIT:process.env.FYODOR_SPLIT || '0', FYODOR_STORE_PATH:join(cwd,'test.db') };
delete env.NYA_KV_TYPE;
let server;
try {
  server = await startBackend(resolve(dir,process.platform === 'win32' ? 'fyodor-backend.exe' : 'fyodor-backend'), cwd, env, [], 120000);
  const call = async (route, data, status=200) => server.request('/api/v1/'+route, {data,status,timeout:480000});
  const api = async (...args) => json(call(...args));
  const caps = await api('capabilities');
  assert.equal(caps.taffy,true,caps.taffy_error);
  assert.equal(caps[assistant?'taffy_mtp':'taffy_draft'], !legacy);
  if (turbo) {
    assert.equal(caps.taffy_turboquant,!legacy);
    if (caps.taffy_split_active && !legacy) assert.equal(caps.taffy_turboquant_cuda,true);
  }
  const target = (await api('model/load',{path})).model;
  assert.ok(target.generation_supported);
  // Distinct registry records for a self-draft, without another model copy.
  const other = path === draftPath ? dirname(path)+sep+'.'+sep+basename(path) : draftPath;
  const draft = (await api('model/load',{path:other})).model;
  assert.notEqual(target.id,draft.id);
  assert.ok(draft.draft_supported);
  const prompt = 'The capital of France is';
  const options = { draft_model_id:draft.id, speculative_tokens:3 };
  const max_tokens = assistant?6:10;
  const base = { model_id:target.id,engine:'taffy',prompt,max_tokens,temperature:0,seed:42 };
  const kv_type = flags.includes('--turbo4') ? 'turboquant4' : turbo ? 'turboquant3' : 'f16';
  const plan = await api('models/plan',{path,compute:'taffy',kv_type,context_length:128,...options});
  const mode = assistant?'mtp':'draft';
  const partialMoe = plan.architecture==='gemma4' && plan.tensors===658 && plan.gpu_layers>0 && plan.gpu_layers<30;
  const expertsOnly = partialMoe && env.FYODOR_CUDA_VOCAB==='1' && env.FYODOR_CUDA_EXPERTS_ONLY==='1';
  if (!legacy) {
    assert.equal(plan.engine,'taffy');
    assert.equal(plan.draft_mode,mode);
    assert.ok(plan.draft_weights_bytes>0);
    assert.equal(plan.draft_kv_bytes>0,!assistant);
    assert.equal(plan.fit,true,plan.reason);
    if (assistant && caps.taffy_split_active && plan.architecture==='gemma4' && plan.tensors===658) {
      // Gemma 4 26B A4B places full expert banks with their layers for
      // numeric splits. An independent dense FFN suffix is unsupported.
      assert.equal(plan.execution,plan.split==='host-ffn'?'cuda-attn-cpu-ffn':'cpu-cuda-layers');
      const targetPlan=await api('models/plan',{path,compute:'taffy',kv_type,context_length:128});
      assert.equal(plan.ram.weights,targetPlan.ram.weights);
      assert.equal(plan.vram.weights,targetPlan.vram.weights+plan.draft_weights_bytes);
      assert.equal(plan.kv_bytes,targetPlan.kv_bytes);
      if (expertsOnly) {
        assert.equal(targetPlan.ram.weights+targetPlan.vram.weights,targetPlan.weights_bytes);
        assert.equal(targetPlan.ram.kv,0);
        assert.equal(targetPlan.vram.kv,targetPlan.kv_bytes);
      }
      await call('models/plan',{path,compute:'taffy',kv_type,context_length:128,...options,gpu_ffn_layers:1},422);
    }
  } else assert.equal(plan.requested_engine,'taffy');
  const spec = { ...base, ...options, kv_type, ...(!legacy?{taffy_threads:3,taffy_batch:16}:{}) };
  if (legacy) {
    // A delegated penalties request must fail before starting an SSE response.
    await call('generate',{...spec,stream:true,presence_penalty:0.5},400);
  }
  const out = await api('generate',spec);
  const m = out.metrics;
  console.log(JSON.stringify({mode, engine:m.engine,kv:m.kv_type,generated:out.generated_tokens,
    proposals:out.draft_tokens,accepted:out.accepted_draft_tokens, verification:m.verification_batches,
    device:m.device_weights_bytes, assistant_device:m.draft_device_weights_bytes, cache:m.host_kv_bytes+m.device_kv_bytes}));
  assert.ok(out.draft_tokens>0 && out.accepted_draft_tokens<=out.draft_tokens);
  assert.equal(m.engine,legacy?'nya':'taffy');
  if (legacy) {
    assert.equal(m.requested_engine,'taffy');
    assert.ok(m.fallback_reason);
  } else {
    assert.equal(m.fallback_reason,undefined);
    assert.equal(m.draft_mode,mode);
    assert.equal(m.kv_type,kv_type);
    assert.ok(m.verification_batches>0 && m.verification_ms>0);
    assert.equal(m.draft_tokens,out.draft_tokens);
    assert.equal(m.accepted_draft_tokens,out.accepted_draft_tokens);
    assert.equal(m.draft_kv_bytes>0,!assistant);
    if (caps.taffy_split_active) {
      assert.ok(m.device_kv_bytes>0);
      if (expertsOnly) assert.equal(m.host_kv_bytes,0);
      if (turbo) {
        assert.equal(m.host_kv_bytes,0);
        const exact = await api('models/plan',{path,compute:'taffy',kv_type,context_length:out.prompt_tokens+max_tokens,...options});
        assert.equal(m.device_kv_bytes,exact.kv_bytes);
        assert.equal(m.device_kv_bytes,exact.vram.kv);
        if (assistant) assert.equal(m.draft_device_kv_bytes,0);
      }
      if (assistant) assert.ok(m.draft_device_weights_bytes>0);
    }
    if (!flags.includes('--quick')) {
      const control = await api('generate',{...base,kv_type,taffy_threads:3,taffy_batch:16});
      if (assistant && !caps.taffy_split_active) {
        const single = await api('generate',{...spec,max_tokens:1});
        assert.equal(single.generated_tokens,1);
        assert.equal(single.draft_tokens,0);
        const sampling = {temperature:0.8,top_k:4,seed:27,presence_penalty:0.5,frequency_penalty:-0.25};
        const penalized = await api('generate',{...spec,...sampling});
        const expected = await api('generate',{...base,kv_type,taffy_threads:3,taffy_batch:16,...sampling});
        assert.equal(penalized.text,expected.text);
        assert.equal(penalized.metrics.engine,'taffy');
      }
      assert.equal(out.text,control.text);
      assert.equal(out.generated_tokens,control.generated_tokens);
      const events = (await text(await call('generate',{ ...spec,engine:'llama-fyodor',stream:true })))
        .split(/\r?\n/).filter(line=>line.startsWith('data: ')).map(line=>line.slice(6));
      assert.equal(events.pop(),'[DONE]');
      const final = JSON.parse(events.pop());
      assert.equal(final.metrics.draft_mode,mode);
      assert.ok(final.draft_tokens>0);
      assert.equal(events.map(s=>JSON.parse(s).choices[0].delta.content).join(''),control.text);
    }
  }
  await shutdown(server,30000);
  console.log('Verified '+mode+' with '+kv_type+' on '+m.engine);
} finally {
  if (server) await terminate(server.child);
  rmSync(cwd,{recursive:true,force:true,maxRetries:3});
}
