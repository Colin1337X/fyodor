import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  candidates, deploymentMarkup, inferenceFields, inferenceOptions,
  placementOptions, precisions, providerFor, runEncoder,
} from '../src/inference.js';
import {workspaceMarkup} from '../src/workspace.js';
import {placementMarkup} from '../src/placement.js';

function state(params={}) {
  const models=[
    {id:11,path:'target.gguf',architecture:'gemma4',generation_supported:true},
    {id:22,path:'C:\\models\\small.gguf',generation_supported:true},
    {id:33,path:'/models/assistant.gguf',draft_supported:true,generation_supported:false},
    {id:44,path:'weights.safetensors',inference_supported:true},
  ].map(m=>({...m,file_size:1024}));
  return {
    engine:'nya',health:{ok:true},chats:[],models,selected:11,
    params:{kv_type:'',gpu_ffn_layers:'',draft_model_id:'',speculative_tokens:4,...params},
    runtime:{compiled:{cpu:true,cuda:true},models:models.map(m=>({model_id:m.id,compute:'cpu',selectable:true}))},
  };
}

test('runtime defaults omit overrides and every native KV type round-trips through the selector',()=>{
  const s=state();
  assert.deepEqual(inferenceOptions(s),{});
  for (const kv_type of ['f32','f16','q8_0','q4_0','turboquant4','turboquant3']) {
    s.params.kv_type=kv_type;
    assert.deepEqual(inferenceOptions(s),{kv_type});
    assert.ok(inferenceFields(s).includes(`value="${kv_type}" selected>${precisions[kv_type]}`));
  }
  for (const kv_type of ['q2','constructor','__proto__'])
    assert.throws(()=>placementOptions(state({kv_type})),/KV format/);
});

test('target and draft CPU requirements apply to compressed caches, not full precision',()=>{
  const s=state({kv_type:'q4_0',draft_model_id:'22'});
  s.runtime.models[0].compute='cuda';
  assert.equal(providerFor(s),'cuda');
  assert.throws(()=>inferenceOptions(s),/Select CPU in Models/);
  assert.deepEqual(placementOptions(s),{kv_type:'q4_0'});
  s.runtime.models[0].compute='cpu';
  s.runtime.models[1].compute='vulkan';
  assert.throws(()=>inferenceOptions(s),/CPU for the draft/);
  assert.match(deploymentMarkup(s),/data-compute="cpu" data-id="22"/);
  s.params.kv_type='f32';
  assert.deepEqual(inferenceOptions(s),{kv_type:'f32',draft_model_id:22,speculative_tokens:4});
  s.params.kv_type='q8_0';
  s.runtime=null;
  assert.throws(()=>inferenceOptions(s),/Select CPU/);
});

test('GPU FFN offload validates layer counts, the CPU base and CUDA capability',()=>{
  const s=state({gpu_ffn_layers:'12'});
  assert.deepEqual(inferenceOptions(s),{gpu_ffn_layers:12});
  for (const gpu_ffn_layers of ['1.5','NaN','-1','4097'])
    assert.throws(()=>placementOptions(state({gpu_ffn_layers})),/whole number/);
  s.runtime.models[0].compute='cuda';
  assert.throws(()=>inferenceOptions(s),/Select CPU/);
  s.runtime.models[0].compute='cpu';
  s.runtime.compiled.cuda=false;
  assert.throws(()=>inferenceOptions(s),/CUDA build/);
  s.params.gpu_ffn_layers='0';
  assert.deepEqual(inferenceOptions(s),{gpu_ffn_layers:0});
  s.params.gpu_ffn_layers='';
  assert.match(inferenceFields(s),/<input data-param="gpu_ffn_layers"[^>]*disabled/);
});

test('speculation accepts loaded draft IDs and rejects self, inspect-only, stale and malformed IDs',()=>{
  const s=state({draft_model_id:'22',speculative_tokens:'32'});
  s.models[1]={model_id:22,path:'draft.gguf',generation_supported:true};
  assert.deepEqual(candidates(s),s.models.slice(1,3));
  assert.deepEqual(inferenceOptions(s),{draft_model_id:22,speculative_tokens:32});
  assert.match(inferenceFields(s),/value="22" selected>Draft · draft.gguf/);
  for(const draft_model_id of ['11','44','0','999','22x','22.5'])
    assert.throws(()=>inferenceOptions(state({draft_model_id})),/loaded draft/);
  s.models.splice(1,1);
  assert.throws(()=>inferenceOptions(s),/loaded draft/);
});

test('MTP requires a Gemma 4 target and both kinds of draft enforce the window bounds',()=>{
  const s=state({draft_model_id:'33',speculative_tokens:1});
  assert.match(inferenceFields(s),/value="33" selected>MTP · assistant.gguf/);
  assert.deepEqual(inferenceOptions(s),{draft_model_id:33,speculative_tokens:1});
  s.models[0].architecture='llama';
  assert.throws(()=>inferenceOptions(s),/Gemma 4/);
  s.params.draft_model_id='22';
  assert.equal(inferenceOptions(s).draft_model_id,22);
  for(const draft_model_id of ['22','33']) for(const speculative_tokens of [0,-1,33,2.5,'x'])
    assert.throws(()=>inferenceOptions(state({draft_model_id,speculative_tokens})),/draft window/);
  assert.deepEqual(inferenceOptions(state({speculative_tokens:0})),{});
});

test('Models shows native deployment controls and escaped names without promoting MTP to a target',()=>{
  const s=state({draft_model_id:'22'});
  s.models[1].name='</option><script>evil()</script>';
  s.models[2].path='folder/"><img src=x>.gguf';
  s.encoder={name:'<svg onload="bad">',dimensions:768,context_length:2048};
  const html=workspaceMarkup(s,true);
  assert.doesNotMatch(html,/<script|<img|<svg onload/);
  assert.match(html,/&lt;script&gt;/);
  assert.match(html,/&quot;&gt;&lt;img src=x&gt;.gguf/);
  assert.match(html,/&lt;svg onload=&quot;bad&quot;&gt;/);
  assert.match(html,/data-model="33" disabled/);
  assert.match(html,/MTP assistant/);
  assert.match(html,/data-load-draft/);
  assert.match(html,/768 dimensions · 2048 tokens/);
  assert.match(html,/data-embed-run/);
  assert.match(html,/data-encoder-unload/);
  assert.doesNotMatch(workspaceMarkup(s),/data-load-draft|data-encoder-load/);
  s.selected=null;
  s.encoder=null;
  assert.match(deploymentMarkup(s),/data-load-draft disabled/);
  assert.match(deploymentMarkup(s),/data-encoder-load [^>]*>Load encoder/);
  assert.doesNotMatch(deploymentMarkup(s),/data-embed-run/);
});

test('busy controls lock settings and companion mode excludes native options while keeping the encoder',()=>{
  for(const flag of ['busy','actionBusy']){
    const s=state();
    s[flag]=true;
    for(const control of inferenceFields(s).match(/<(?:input|select) [^>]*>/g))
      assert.match(control,/disabled/);
    assert.match(deploymentMarkup(s),/data-encoder-load disabled/);
  }
  const s=state({kv_type:'q4_0',draft_model_id:'33',gpu_ffn_layers:'12'});
  s.engine='llama-fyodor';
  assert.deepEqual(inferenceOptions(s),{});
  assert.deepEqual(placementOptions(s),{});
  assert.equal(inferenceFields(s),'');
  assert.doesNotMatch(deploymentMarkup(s),/data-load-draft/);
  assert.match(deploymentMarkup(s),/data-encoder-load/);
});

test('decode receipt belongs to its target and memory inspector separates measured KV and draft metrics',()=>{
  const s=state();
  s.lastDecode={id:11,text:'Q4_0 · 3 of 4 draft tokens accepted <img>'};
  assert.match(deploymentMarkup(s),/Q4_0 · 3 of 4 draft tokens accepted &lt;img&gt;/);
  s.selected=22;
  assert.doesNotMatch(deploymentMarkup(s),/decode-receipt/);
  const plan={supported:true,engine:'nya',compute:'cpu',context_limit:512,kv_type:'f16'};
  const usage={prompt:20,output:8,draft:4,accepted:3,metrics:{
    kv_type:'q4_0',host_kv_bytes:2048,device_kv_bytes:0,gpu_ffn_layers:2,gpu_ffn_calls:16,
    tokens_per_second:12.345,ttft_ms:45.25,
  }};
  const html=placementMarkup(plan,null,usage);
  for(const [label,value] of [['KV precision','q4_0'],['Host KV','2.0 KiB'],['GPU FFN layers','2'],
    ['FFN calls','16'],['Draft accepted','3 / 4'],['First token','45.3 ms'],['Decode','12.35 tok/s'],
    ['KV precision','F16']]) assert.ok(html.includes(`<dt>${label}</dt><dd>${value}</dd>`));
  assert.doesNotMatch(placementMarkup(plan),/Draft accepted|FFN calls|Last request/);
});

test('embedding preview trims input, compares unit vectors, reports errors and releases its button',async t=>{
  const out={append(button){this.copy=button;}},button={disabled:false};
  const fields={'[data-embed-text]':{value:' '},'[data-embed-compare]':{value:''},
    '.encoder-result':out,'[data-embed-run]':button};
  const root={querySelector:k=>fields[k]};
  const previous=globalThis.document;
  t.after(()=>{if(previous===undefined) delete globalThis.document; else globalThis.document=previous;});
  globalThis.document={createElement:()=>({})};
  const requests=[];
  const api={async embed(input){
    requests.push(input);
    assert.equal(button.disabled,true);
    return {usage:{prompt_tokens:8},data:input.map((_,i)=>({embedding:i?[.6,.8]:[1,0]}))};
  }};
  await runEncoder(root,api);
  assert.equal(requests.length,0);
  assert.match(out.textContent,/Enter text/);
  fields['[data-embed-text]'].value=' snow ';
  await runEncoder(root,api);
  assert.deepEqual(requests[0],['snow']);
  assert.equal(out.textContent,'2 dimensions · 8 tokens');
  fields['[data-embed-compare]'].value=' ice ';
  await runEncoder(root,api);
  assert.deepEqual(requests[1],['snow','ice']);
  assert.match(out.textContent,/Cosine similarity 0\.6000/);
  assert.equal(out.copy.textContent,'Copy vectors');
  assert.equal(button.disabled,false);
  await runEncoder(root,{async embed(){throw Error('Missing encoder');}});
  assert.equal(out.textContent,'Missing encoder');
  assert.equal(button.disabled,false);
});
