// Optional desktop controls smoke test. The existing harness supplies a private
// browser profile. The local HTTP fixture and simulated Tauri commands exercise
// the UI without starting GPU inference, training or paid API requests.
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {readFile,writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {join,resolve} from 'node:path';

export async function parityBrowser({evaluate,reload,call,sessionId,output,file}) {
  const pause=ms=>new Promise(done=>setTimeout(done,ms));
  async function waitFor(condition) {
    for(let i=0;i<160;i++){
      if(await evaluate(condition))return;
      await pause(50);
    }
    const status=await evaluate(`['#connection-status','#toast','.error-banner','#training-backend-note'].map(s=>document.querySelector(s)?.textContent)`);
    throw Error(`Time out waiting for ${condition} (${status})`);
  }
  const click=selector=>evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
  const set=(id,value,event='input')=>evaluate(`(()=>{
    const el=document.getElementById(${JSON.stringify(id)});
    el.value=${JSON.stringify(value)};
    el.dispatchEvent(new Event('${event}',{bubbles:true}));
  })()`);
  async function capture(name,width=1280,theme='fyodor') {
    await call('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false},sessionId);
    await evaluate(`window.fyodorAppearance.set({theme:'${theme}',motion:'reduced'})`);
    await pause(180);
    const overflow=await evaluate(`[...document.querySelectorAll('html, .stage>header, .stage>main, dialog[open], .training-engine, .parity')].filter(el=>el.scrollWidth>el.clientWidth+1).map(el=>el.tagName+'.'+el.className)`);
    assert.deepEqual(overflow,[],name);
    const screenshot=await call('Page.captureScreenshot',{format:'png'},sessionId);
    await writeFile(join(output,name+'.png'),Buffer.from(screenshot.data,'base64'));
  }
  await evaluate('document.querySelector("#settings")?.close(); window.fyodorAppearance.reset();localStorage.removeItem("fyodor-state")');
  await reload();
  await waitFor('document.querySelector("#engine-state").textContent!=="starting"');
  const observed=[];
  const server=createServer(async(req,res)=>{
    res.setHeader('Access-Control-Allow-Origin','*');
    res.setHeader('Access-Control-Allow-Headers','authorization, content-type');
    res.setHeader('Access-Control-Allow-Methods','GET, POST, OPTIONS');
    if(req.method==='OPTIONS')return res.writeHead(204).end();
    let raw='';
    for await(const data of req)raw+=data;
    observed.push({url:req.url,token:req.headers.authorization,raw});
    if(req.url==='/v1/models')return res.end(JSON.stringify({data:[{id:'demo-one'},{id:'demo-two'}]}));
    res.writeHead(200,{'Content-Type':'text/event-stream'});
    res.write('data: {"choices":[{"delta":{"content":"Partial fixture text"}}]}\n\n');
    if(raw.includes('Wait here'))return;
    res.end('data: {"usage":{"completion_tokens":3}}\n\ndata: [DONE]\n\n');
  });
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  try {
    await click('#open-settings');
    await set('provider-type','openai');
    await set('provider-key','test-only-remote');
    await click('#save-settings');
    await waitFor('!document.querySelector("#settings").open');
    await click('#open-settings');
    await set('provider-type','llama.cpp');
    assert.equal(await evaluate('document.querySelector("#llama-key").value'),'');
    await set('llama-endpoint','https://example.invalid/v1');
    await click('#llama-discover');
    await waitFor('document.querySelector("#connection-status").textContent.includes("loopback")');
    await set('llama-endpoint','http://127.0.0.1:'+server.address().port+'/v1');
    await set('llama-key','test-only-local');
    await click('#llama-discover');
    await waitFor('document.querySelector("#llama-model").options.length===2');
    await capture('llama-settings');
    await capture('llama-settings-mobile',390,'catppuccin-mocha');
    await click('#save-settings');
    await waitFor('!document.querySelector("#settings").open');
    await evaluate('window.fyodorAppearance.set({theme:"fyodor"})');
    await call('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false},sessionId);
    await click('.rail [data-view=chat]');
    await set('global-model','demo-two','change');
    await set('prompt','Wait here');
    await click('.send');
    await waitFor('document.querySelector("#typing")?.textContent.includes("Partial fixture text")');
    await click('#stop-generation');
    await waitFor('document.querySelector(".message.assistant")?.textContent.includes("Partial fixture text")');
    assert.doesNotMatch(await evaluate('localStorage.getItem("fyodor-state")'),/test-only-/);
    await click('.rail [data-view=playground]');
    await set('lab-prompt','Finish now');
    await click('#run-lab');
    await waitFor('document.querySelector("#lab-output pre")?.textContent.includes("Partial fixture text")');
    assert.deepEqual(observed.map(r=>r.url),['/v1/models','/v1/chat/completions','/v1/chat/completions']);
    assert.ok(observed.every(r=>r.token==='Bearer test-only-local' && !r.raw.includes('test-only-remote')));
    assert.equal(JSON.parse(observed[1].raw).model,'demo-two');
    await waitFor('!document.querySelector("#toast").classList.contains("show")');
    await click('#open-settings');
    await set('provider-type','openai');
    assert.equal(await evaluate('document.querySelector("#provider-key").value'),'test-only-remote');
    await set('provider-type','local');
    await click('#save-settings');
    await waitFor('!document.querySelector("#settings").open');
  } finally {
    server.closeAllConnections();
    server.close();
  }

  // Opt-in smoke test against a running loopback llama-server, with a fresh
  // profile and short deterministic continuation on its advertised model.
  const live=process.env.FYODOR_QA_LLAMA;
  if(live) {
    assert.match(live,/^http:\/\/127\.0\.0\.1:\d+\/v1$/);
    await click('#open-settings');
    await set('provider-type','llama.cpp');
    await set('llama-endpoint',live);
    await click('#llama-discover');
    await waitFor('document.querySelector("#llama-model")?.value.length>0');
    const model=await evaluate('document.querySelector("#llama-model").value');
    await capture('llama-live-settings');
    await click('#save-settings');
    await click('.rail [data-view=chat]');
    await click('#new-chat');
    assert.equal(await evaluate('document.querySelector("#global-model").value'),model);
    await evaluate(`for (const [key,value] of [['temperature',0],['max_tokens',32]]){
      const field=document.querySelector('[data-param="'+key+'"]');
      field.value=value;
      field.dispatchEvent(new Event('input',{bubbles:true}));
    }`);
    await set('prompt','What is the capital of France? Answer in one sentence.');
    await click('.send');
    await waitFor('document.querySelector(".message.assistant p, .message.assistant code")?.textContent.trim().length>0');
    assert.equal(await evaluate('!!document.querySelector(".error-banner")'),false);
    assert.equal(await evaluate('document.querySelector("#provider-pill").textContent'),'llama.cpp');
    await capture('llama-live-chat');
    await capture('llama-live-chat-mobile',390,'catppuccin-mocha');
    await call('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false},sessionId);
    await click('#open-settings');
    await set('provider-type','local');
    await click('#save-settings');
    console.log('Live llama-server discovery and chat passed for',model);
  }

  const data=JSON.parse(await readFile(file,'utf8'));
  await click('.rail [data-view=benchmark]');
  const {root}=await call('DOM.getDocument',{},sessionId);
  const {nodeId}=await call('DOM.querySelector',{nodeId:root.nodeId,selector:'#benchmark-file'},sessionId);
  await call('DOM.setFileInputFiles',{nodeId,files:[resolve(file)]},sessionId);
  await waitFor('!!document.querySelector(".parity")');
  const values=await evaluate('[...document.querySelectorAll(".parity-bar b")].map(el=>el.textContent)');
  assert.deepEqual(values,data.results.flatMap(r=>[r.stock.median.toFixed(3),r.candidate.median.toFixed(3)]));
  assert.ok(await evaluate('[...document.querySelectorAll(".parity-bar i")].every(bar=>bar.offsetWidth>0)'));
  await capture('four-model-parity');
  await click('.parity-caption input');
  await capture('four-model-target',1280,'catppuccin-mocha');
  await capture('four-model-mobile',390);
  await click('.parity summary');
  await evaluate('document.querySelector(".parity details").scrollIntoView({block:"start"})');
  await capture('four-model-timings',1280);
  await evaluate('document.querySelector("#workspace").scrollTop=0');

  // Only the disposable browser uses this command fixture. Native lifecycle
  // tests exercise the actual Rust supervisor and trainer separately.
  await evaluate(`(()=>{
    window.qa={running:false,cuda:true};
    window.__TAURI_INTERNALS__={invoke:async (cmd,payload)=>{
      if(cmd==='training_capabilities')return {cpu:true,cuda:qa.cuda,...('qlora' in qa?{qlora:qa.qlora}:{})};
      if(cmd==='start_training'){qa.running=true;qa.args=payload.args;return;}
      if(cmd==='training_status')return {running:qa.running,stopping:false,exitCode:qa.stopped?0:null};
      if(cmd==='stop_training'){qa.running=false;qa.stopped=true;return;}
      if(cmd==='runtime_logs')return [];
      if(cmd==='plugin:dialog|open')return 'E:/test-workspace';
      if(cmd==='launch_companion'){qa.companion=payload;return;}
      throw Error('Unexpected fixture command');
    }};
  })()`);
  await click('.rail [data-view=agents]');
  await waitFor('!!document.querySelector("#agent-companion")');
  await click('#agent-companion');
  await waitFor('!!document.querySelector("#companion-launch[open]")');
  if(await evaluate('!document.querySelector("#companion-options").hidden')){
    assert.ok(await evaluate('document.querySelector("#companion-start").disabled'));
    await click('#companion-browse');
    await waitFor('!document.querySelector("#companion-start").disabled');
    await capture('companion',1280);
    await capture('companion-mobile',390);
    await click('#companion-start');
    await waitFor('!!window.qa.companion');
    assert.deepEqual(await evaluate('window.qa.companion'),{workspace:'E:/test-workspace',hosted:null});
  }else await click('#companion-cancel');
  await call('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false},sessionId);
  await click('.rail [data-view=training]');
  await waitFor('document.querySelector("#train-compute option[value=cuda]")?.disabled===false');
  assert.ok(await evaluate('!document.querySelector("#train-backend") && document.querySelector(".training-engine").textContent.includes("Native Fyodor")'));
  assert.ok(await evaluate('!document.querySelector("#train-qlora")'));
  await set('train-mode','dpo');
  await set('train-qlora','packed','change');
  assert.equal(await evaluate('document.querySelector("#train-recompute").value'),'auto');
  assert.equal(await evaluate('document.querySelector("#train-compute").value'),'cuda');
  await set('train-recompute','off');
  await set('train-base','original.gguf');
  await set('train-data','training.tsv');
  await evaluate(`(()=>{ const rank=document.querySelector('[data-train="rank"]');
    rank.value='8';rank.dispatchEvent(new Event('input',{bubbles:true})); })()`);
  await set('train-output','weights.gguf');
  await set('train-checkpoint','progress.ckpt');
  await set('train-resume','previous.ckpt');
  await set('train-metrics','metrics.csv');
  await capture('training-native');
  await capture('training-native-mobile',390);
  await click('#start-training');
  await waitFor('window.qa.running && !document.querySelector("#stop-training").disabled');
  const args=await evaluate('window.qa.args');
  assert.equal(args.backend,'native');
  assert.equal(args.checkpoint,'progress.ckpt');
  assert.equal(args.resume,'previous.ckpt');
  assert.equal(args.metrics,'metrics.csv');
  assert.equal(args.compute,'cuda');
  assert.equal(args.mode,'dpo');
  assert.equal(args.rank,8);
  assert.equal(args.qlora,true);
  assert.equal(args.qloraGpuMib,7168);
  assert.equal(args.qloraRecompute,'off');
  assert.equal(args.context,96);
  assert.equal(args.qloraCpuMib,12288);
  assert.equal(args.deviceMemoryMib,12288);
  assert.equal(args.base,'original.gguf');
  await click('#stop-training');
  await waitFor('window.qa.stopped && !document.querySelector("#start-training").disabled');
  await evaluate('window.qa.qlora=false');
  await click('#refresh-training');
  await waitFor('document.querySelector("#train-qlora option[value=packed]").disabled && document.querySelector("#training-device-note").textContent.includes("cuBLAS")');
  assert.ok(await evaluate('!document.querySelector("#train-compute option[value=cuda]").disabled && document.querySelector("#start-training").disabled'));
  await evaluate('window.qa.qlora=true');
  await click('#refresh-training');
  await waitFor('!document.querySelector("#train-qlora option[value=packed]").disabled && !document.querySelector("#start-training").disabled');
  assert.equal(await evaluate('document.querySelector("#train-recompute").value'),'off');
  await evaluate('window.qa.cuda=false');
  await click('#refresh-training');
  await waitFor('document.querySelector("#train-compute option[value=cuda]").disabled && document.querySelector("#start-training").disabled');
  await set('train-compute','cpu');
  assert.ok(await evaluate('document.querySelector("#train-qlora option[value=packed]").disabled'));
  assert.equal(await evaluate('document.querySelector("#train-checkpoint").value'),'');
  assert.equal(await evaluate('document.querySelector("#train-resume").value'),'');
  await set('train-checkpoint','new.ckpt');
  await reload();
  await waitFor('!!document.querySelector("#train-checkpoint")');
  assert.equal(await evaluate('document.querySelector("#train-checkpoint").value'),'new.ckpt');
  assert.ok(await evaluate('!JSON.parse(localStorage.getItem("fyodor-state")).trainingDrafts'));
  console.log('Local HTTP fixture, Stop, comparison import, responsive layout and training UI command fixture passed.');
}
