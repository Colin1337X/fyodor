import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  candidates, deploymentMarkup, inferenceFields, inferenceOptions,
  placementOptions, precisions, providerFor, runEncoder, localGenerationOptions, planOptions, taffyRoute, taffyHint, draftToMove,
} from '../src/inference.js';
import {generationIssue, workspaceMarkup} from '../src/workspace.js';
import {placementMarkup, placementTarget, planStatus, previewModel} from '../src/placement.js';
import {taffyStatus} from '../src/engines.js';
import {endpointRequest} from '../src/providers.js';

test('MoE reports the active working set separately from fully resident weights',()=>{
  const plan={supported:true,fit:null,engine:'nya',compute:'cpu',ram_working_set_bytes:4*1024**3,
    ram:{free:8*1024**3,required:17*1024**3},vram:{required:0}};
  assert.match(planStatus(plan),/Load with memory-mapped experts/);
  const markup=placementMarkup(plan);
  assert.match(markup,/Active RAM estimate<\/dt><dd>4.00 GiB/);
  assert.match(markup,/RAM with all experts resident/);
  assert.match(planStatus({...plan,fit:false}),/Insufficient memory/);
  assert.match(planStatus({...plan,ram_working_set_bytes:undefined}),/Fit unverified/);
});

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

test('Models and the load notification explain failed generation without treating a valid MTP as a failure',()=>{
  const s=state();
  const failure={id:55,path:'moe.gguf',generation_supported:false,file_size:1024,
    generation_error:'Missing <tensor> & "scale" in layer 3'};
  s.models.push(failure);
  s.models[2].generation_error='Assistant pairing instructions';
  assert.equal(generationIssue(failure),'Generation unavailable. '+failure.generation_error);
  for(const model of s.models.slice(0,4)) assert.equal(generationIssue(model),'');
  for(const modelsOnly of [true,false]){
    const html=workspaceMarkup(s,modelsOnly);
    assert.match(html,/data-model="55" disabled/);
    assert.match(html,/Generation unavailable\. Missing &lt;tensor&gt; &amp; &quot;scale&quot; in layer 3/);
    assert.doesNotMatch(html,/<tensor>|Assistant pairing instructions/);
  }
});

test('a rejected saved FFN count can be reset explicitly from the first preview without changing KV',async t=>{
  const previous=globalThis.document;
  t.after(()=>{if(previous===undefined)delete globalThis.document;else globalThis.document=previous;});
  const next=()=>new Promise(resolve=>setImmediate(resolve));
  for(const count of ['12','1.5','0']){
    const s=state({gpu_ffn_layers:count,kv_type:'q4_0'}), requests=[];
    const status={append(button){this.retry=button;}};
    const form={hidden:true,elements:{provider:{options:[{value:'cpu'}]},tokens:{}}};
    const load={disabled:true,addEventListener(_,fn){this.click=fn;}};
    const nodes={'#plan-status':status,form,'#plan-load':load,'#plan-details':{replaceChildren(){}}};
    const dialog={setAttribute(){},addEventListener(){},showModal(){this.open=true;},close(){this.open=false;},
      querySelector:k=>nodes[k],querySelectorAll:()=>[]};
    globalThis.document={body:{append(){}},createElement:tag=>tag==='dialog'?dialog:{}};
    const api={async plan(request){
      requests.push(request);
      if(count==='0')throw Error('Invalid GGUF file.');
      if(request.gpu_ffn_layers>0)throw Object.assign(Error('Choose FFN layers on a dense target.'),{status:422});
      return {supported:true,fit:true,compute:'cpu',context_length:512,engine:'nya'};
    }};
    let loaded;
    previewModel({api,path:'moe.gguf',getOptions:()=>placementOptions(s),
      onDisableFfn:()=>{s.params.gpu_ffn_layers='0';},onLoad:plan=>loaded=plan});
    await next();
    assert.equal(s.params.gpu_ffn_layers,count);
    assert.ok(load.disabled && form.hidden);
    if(count==='0'){
      assert.equal(status.retry,undefined);
      assert.equal(status.textContent,'Invalid GGUF file.');
      continue;
    }
    assert.match(status.retry.textContent,/Save 0 GPU FFN layers/);
    status.retry.onclick();
    await next();
    assert.equal(s.params.gpu_ffn_layers,'0');
    assert.equal(requests.at(-2).gpu_ffn_layers,0);
    assert.equal(requests.at(-1).gpu_ffn_layers,0);
    assert.equal(requests.at(-1).kv_type,'q4_0');
    assert.equal(load.disabled,false);
    assert.equal(form.hidden,false);
    assert.equal(loaded,undefined);
    load.click();
    assert.equal(loaded.compute,'cpu');
  }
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

test('busy controls lock settings and legacy Taffy excludes native options while keeping the encoder',()=>{
  for(const flag of ['busy','actionBusy']){
    const s=state();
    s[flag]=true;
    for(const control of inferenceFields(s).match(/<(?:input|select) [^>]*>/g))
      assert.match(control,/disabled/);
    assert.match(deploymentMarkup(s),/data-encoder-load disabled/);
  }
  const s=state({kv_type:'q4_0',draft_model_id:'33',gpu_ffn_layers:'12'});
  for (const engine of ['taffy','llama-fyodor']) {
    s.engine=engine;
    assert.deepEqual(inferenceOptions(s),{});
    assert.deepEqual(placementOptions(s),{});
    assert.equal(inferenceFields(s),'');
    assert.doesNotMatch(deploymentMarkup(s),/data-load-draft/);
    assert.match(deploymentMarkup(s),/Taffy uses greedy decoding/);
    assert.match(deploymentMarkup(s),/data-encoder-load/);
  }
});

function taffyState(params={},caps={}) {
  const s=state({temperature:.67,top_p:.89,top_k:45,max_tokens:24,seed:'702',stop:'',
    frequency_penalty:-.4,presence_penalty:.5,taffy_threads:'6',taffy_batch:'512',...params});
  s.engine='taffy';
  s.taffy=taffyStatus({taffy:true,taffy_controls:true,taffy_options:true,taffy_split:true,taffy_split_active:false,...caps});
  return s;
}

test('Taffy shares the native sampler, KV controls and GPU FFN placement without modifying endpoint requests',()=>{
  const s=taffyState({kv_type:'q8_0',gpu_ffn_layers:'4'});
  const expected={kv_type:'q8_0',gpu_ffn_layers:4,taffy_threads:6,taffy_batch:512};
  assert.deepEqual(planOptions(s,'taffy',true),expected);
  const options=localGenerationOptions(s);
  assert.deepEqual(options,{...expected,engine:'taffy',temperature:.67,top_p:.89,top_k:45,
    max_tokens:24,seed:702,frequency_penalty:-.4,presence_penalty:.5});
  assert.equal(localGenerationOptions(s,{...s.params,temperature:1.2}).temperature,1.2);
  const markup=workspaceMarkup(s,true);
  for (const key of ['kv_type','gpu_ffn_layers','draft_model_id','speculative_tokens','taffy_threads','taffy_batch'])
    assert.match(markup,new RegExp('data-param="'+key+'"'));
  assert.doesNotMatch(markup,/greedy|inactive/);
  assert.match(markup,/Load draft or MTP/);
  const remote=endpointRequest({type:'openai',model:'remote'},s.params,[]);
  for (const key of ['engine',...Object.keys(expected)]) assert.ok(!(key in remote));
  s.engine='nya';
  assert.deepEqual(inferenceOptions(s),{gpu_ffn_layers:4,kv_type:'q8_0'});
  assert.doesNotMatch(inferenceFields(s),/taffy_threads|taffy_batch/);
});

test('Older Taffy hosts preserve saved direct overrides and omit them from draft, MTP, TurboQuant and GPU base requests',()=>{
  const s=taffyState({kv_type:'q4_0',speculative_tokens:'7'});
  for (const id of ['22','33']) {
    s.params.draft_model_id=id;
    const expected={draft_model_id:Number(id),speculative_tokens:7,kv_type:'q4_0'};
    assert.deepEqual(inferenceOptions(s),expected);
    assert.deepEqual(planOptions(s,'taffy',true),expected);
    assert.match(taffyRoute(s),/nya handles speculative/);
    assert.match(inferenceFields(s),/data-taffy-direct hidden/);
    assert.equal(localGenerationOptions(s).engine,'taffy');
  }
  s.params.draft_model_id='';
  for (const kv_type of ['turboquant3','turboquant4']) {
    s.params.kv_type=kv_type;
    assert.deepEqual(inferenceOptions(s),{kv_type});
    assert.match(taffyRoute(s),/TurboQuant/);
  }
  s.params.kv_type='';
  s.runtime.models[0].compute='cuda';
  assert.deepEqual(planOptions(s,'taffy',true),{base_compute:'cuda'});
  assert.deepEqual(inferenceOptions(s),{});
  assert.doesNotMatch(workspaceMarkup(s,true),/value="taffy" selected disabled/);
  s.runtime.models[0].compute='cpu';
  assert.deepEqual(inferenceOptions(s),{taffy_threads:6,taffy_batch:512});
  s.params.gpu_ffn_layers='2';
  s.taffy.split=false;
  assert.deepEqual(inferenceOptions(s),{gpu_ffn_layers:2});
  assert.match(taffyRoute(s),/nya handles FFN/);
});

test('Taffy distinguishes ordinary drafts from Gemma MTP and requires the matching capability',()=>{
  const s=taffyState({draft_model_id:'22',speculative_tokens:5},{taffy_draft:true});
  s.models[1].draft_supported=true;
  s.models[2].architecture='gemma4-assistant';
  for (const [id,feature,label] of [[22,'draft','draft'],[33,'mtp','MTP']]) {
    s.params.draft_model_id=String(id);
    s.taffy=taffyStatus({taffy:true,taffy_controls:true,taffy_options:true,['taffy_'+feature]:true});
    const expected={draft_model_id:id,speculative_tokens:5,taffy_threads:6,taffy_batch:512};
    assert.deepEqual(inferenceOptions(s),expected);
    assert.deepEqual(planOptions(s,'taffy',true),expected);
    assert.equal(taffyRoute(s),'');
    assert.match(taffyHint(s),new RegExp('Taffy will verify '+label));
    assert.doesNotMatch(inferenceFields(s),/data-taffy-direct hidden|nya handles/);
    assert.equal(localGenerationOptions(s).engine,'taffy');
    s.params.draft_model_id=id===22?'33':'22';
    assert.match(taffyRoute(s),/nya handles speculative/);
    assert.equal(localGenerationOptions(s).taffy_threads,undefined);
  }
  s.params.draft_model_id='33';
  delete s.models[2].architecture;
  assert.match(taffyHint(s),/verify MTP/);
});

test('CPU-only TurboQuant hosts delegate to nya when a CUDA placement is requested',()=>{
  const caps={taffy_mtp:true,taffy_draft:true,taffy_turboquant:true};
  for (const kv_type of ['turboquant3','turboquant4']) {
    const s=taffyState({kv_type},caps);
    for (const draft of ['','22','33']) {
      s.params.draft_model_id=draft;
      const options=localGenerationOptions(s);
      assert.equal(options.engine,'taffy');
      assert.equal(options.kv_type,kv_type);
      assert.equal(options.taffy_threads,6);
      assert.equal(options.draft_model_id,draft?Number(draft):undefined);
      assert.deepEqual(planOptions(s,'taffy',true),inferenceOptions(s));
      assert.match(taffyHint(s),/Taffy will .*TurboQuant KV/);
    }
    s.taffy.splitActive=true;
    assert.match(taffyRoute(s),/nya handles TurboQuant/);
    assert.equal(planOptions(s,'taffy',true).taffy_batch,undefined);
    s.taffy.splitActive=false;
    s.params.gpu_ffn_layers='2';
    assert.equal(localGenerationOptions(s).taffy_threads,undefined);
    s.params.gpu_ffn_layers='0';
    assert.equal(localGenerationOptions(s).taffy_threads,6);
    s.taffy.turboquant=false;
    assert.match(taffyRoute(s),/nya handles TurboQuant/);
  }
});

test('CUDA TurboQuant accepts split and FFN-only placement with a single target, draft or MTP',()=>{
  const caps={taffy_turboquant:true,taffy_turboquant_cuda:true,taffy_draft:true,taffy_mtp:true};
  for (const kv_type of ['turboquant3','turboquant4']) {
    for (const [active,layers] of [[true,0],[true,3],[false,3],[false,0]]) {
      const s=taffyState({kv_type,gpu_ffn_layers:String(layers)}, {...caps,taffy_split_active:active});
      for (const id of ['','22','33']) {
        s.params.draft_model_id=id;
        const expected={kv_type,gpu_ffn_layers:layers,taffy_threads:6,taffy_batch:512};
        if (id) Object.assign(expected,{draft_model_id:Number(id),speculative_tokens:4});
        assert.deepEqual(inferenceOptions(s),expected);
        assert.deepEqual(planOptions(s,'taffy',true),expected);
        const call=localGenerationOptions(s);
        assert.equal(call.engine,'taffy');
        assert.equal(call.taffy_threads,6);
        assert.equal(call.presence_penalty,.5);
        assert.equal(call.frequency_penalty,-.4);
        assert.equal(taffyRoute(s),'');
        const fields=inferenceFields(s);
        assert.doesNotMatch(fields,/data-taffy-direct hidden|nya handles/);
        if (id) assert.match(fields,id==='33'?/verify MTP/:/verify draft/);
        if (active) assert.match(fields,/entire target KV cache stays in GPU memory/);
        else if (layers) assert.match(fields,/CUDA runs the selected FFN layers.*cache stays on CPU/);
        else assert.doesNotMatch(fields,/stays in GPU memory|CUDA runs/);
      }
    }
  }
});

test('CUDA TurboQuant still requires a CPU base, compatible draft and no paging',()=>{
  const s=taffyState({kv_type:'turboquant4',draft_model_id:'33'},
    {taffy_turboquant:true,taffy_turboquant_cuda:true,taffy_mtp:true,taffy_split_active:true});
  s.runtime.models[0].compute='cuda';
  assert.throws(()=>localGenerationOptions(s),/Select CPU in Models/);
  s.runtime.models[0].compute='cpu';
  s.runtime.models[2].compute='cuda';
  assert.throws(()=>localGenerationOptions(s),/CPU for the draft/);
  s.runtime.models[2].compute='cpu';
  s.taffy.mtp=false;
  assert.match(taffyHint(s),/nya handles speculative/);
  assert.equal(planOptions(s,'taffy',true).taffy_threads,undefined);
  s.params.draft_model_id='';
  // The host disables the feature flags when the paged path is active.
  s.taffy=taffyStatus({taffy:true,taffy_controls:true,taffy_options:true,taffy_split:true,
    taffy_split_active:true,taffy_turboquant:false,taffy_turboquant_cuda:false});
  assert.match(taffyHint(s),/nya handles TurboQuant/);
  assert.equal(localGenerationOptions(s).taffy_batch,undefined);
});

test('Non-CPU draft providers delegate and can be moved without losing saved Taffy settings',()=>{
  const s=taffyState({draft_model_id:'22'},{taffy_draft:true,taffy_mtp:true});
  s.runtime.models[1].compute='cuda';
  assert.equal(draftToMove(s),22);
  assert.match(taffyHint(s),/nya handles this draft provider/);
  assert.equal(localGenerationOptions(s).taffy_threads,undefined);
  s.params.draft_model_id='33';
  assert.equal(draftToMove(s),null);
  assert.equal(localGenerationOptions(s).taffy_threads,6);
  s.params.draft_model_id='22';
  s.runtime.models[1].compute='cpu';
  assert.equal(draftToMove(s),null);
  assert.equal(localGenerationOptions(s).taffy_threads,6);
});

test('Thread and batch overrides are opt-in, bounded and version gated',()=>{
  assert.deepEqual(inferenceOptions(taffyState({taffy_threads:'',taffy_batch:''})),{});
  for (const [key,limit] of [['taffy_threads',512],['taffy_batch',8192]]) {
    for (const value of ['-1',0,'1.5',limit+1,'nan'])
      assert.throws(()=>localGenerationOptions(taffyState({[key]:value})),/whole number/);
    for (const value of [1,limit])
      assert.equal(localGenerationOptions(taffyState({[key]:value}))[key],value);
  }
  const s=taffyState({kv_type:'f32'},{taffy_options:false});
  assert.deepEqual(inferenceOptions(s),{kv_type:'f32'});
  assert.match(taffyRoute(s),/nya/);
  assert.doesNotMatch(inferenceFields(s),/taffy_threads|taffy_batch/);
  const old=taffyState({kv_type:'q8_0',draft_model_id:'33'},{taffy_controls:'true'});
  assert.deepEqual(localGenerationOptions(old),{engine:'taffy',temperature:0,top_p:1,top_k:1,max_tokens:24,seed:702});
  assert.throws(()=>localGenerationOptions(taffyState({presence_penalty:2.1})),/presence penalty/);
});

test('Memory reports the actual engine while preserving the requested Taffy selector',()=>{
  const plan={requested_engine:'taffy',engine:'nya',compute:'cpu',supported:true,fit:true,
    fallback_reason:'Speculative <draft> & target',kv_type:'q8_0',context_limit:4096};
  assert.equal(placementTarget(plan),'taffy');
  assert.match(planStatus(plan),/nya handles this Taffy request.*&lt;draft&gt; &amp; target/);
  const html=placementMarkup(plan,null,{metrics:plan});
  assert.match(html,/Engine selection.*&lt;draft&gt;/);
  assert.doesNotMatch(html,/<draft>/);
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
