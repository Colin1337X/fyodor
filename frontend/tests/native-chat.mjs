import assert from 'node:assert/strict';
import {writeFile,readFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';

export async function testNativeChat({evaluate,reload,call,sessionId,output,profile,path}){
  const waitFor=async condition=>{
    for(let i=0;i<500;++i){
      if(await evaluate(condition))return;
      await new Promise(resolve=>setTimeout(resolve,60));
    }
    const error=await evaluate("document.querySelector('.error-banner,#plan-status,.benchmark-result [role=alert]')?.textContent");
    throw Error(`Timed out waiting for ${condition}. ${error||''}`);
  };
  const click=selector=>evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
  const field=(selector,value)=>evaluate(`(()=>{const el=document.querySelector(${JSON.stringify(selector)});el.value=${JSON.stringify(value)};el.dispatchEvent(new Event('input',{bubbles:true}));})()`);
  const capture=async (name,width=1280,theme='fyodor')=>{
    await call('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false},sessionId);
    await evaluate(`window.fyodorAppearance.set({theme:'${theme}',motion:'reduced'})`);
    await new Promise(resolve=>setTimeout(resolve,180));
    if(name.startsWith('native-import-'))
      await evaluate('document.querySelector(".benchmark-result").scrollIntoView({block:"start"})');
    const overflow=await evaluate(`[...document.querySelectorAll('html, .stage>header, .stage>main, .message-list, dialog[open],.plan-content,.chat-view')].filter(el=>el.scrollWidth>el.clientWidth+1).map(el=>el.tagName+'.'+el.className)`);
    assert.deepEqual(overflow,[],name);
    await writeFile(join(output,name+'.png'),Buffer.from((await call('Page.captureScreenshot',{format:'png'},sessionId)).data,'base64'));
  };
  await waitFor(`document.body.classList.contains('connected')`);
  await capture('native-empty');
  await capture('native-empty-mobile',390);
  await evaluate(`window.prompt=()=>${JSON.stringify(path+'.missing.gguf')};void 0`);
  await evaluate('document.querySelector(".empty-library .load-model").focus()');
  await click('.empty-library .load-model');
  await waitFor("document.querySelector('#plan-status')?.classList.contains('review')");
  assert.ok(await evaluate('document.querySelector("#plan-load").disabled'));
  for(const type of ['keyDown','keyUp'])await call('Input.dispatchKeyEvent',{type,key:'Escape',code:'Escape',windowsVirtualKeyCode:27},sessionId);
  await waitFor('!document.querySelector("#placement")');
  assert.equal(await evaluate('document.activeElement.classList.contains("load-model")'),true);
  await evaluate(`window.prompt=()=>${JSON.stringify(path)};void 0`);
  await click('.workspace-intro .load-model, .empty-library .load-model');
  await waitFor(`document.querySelector('#plan-load')?.disabled===false`);
  assert.equal(await evaluate('document.querySelectorAll(".model-row").length'),0);
  assert.equal(await evaluate('document.activeElement.closest("#placement")!==null'),true);
  await capture('native-preview-mobile',390);
  await capture('native-preview');
  const n=await evaluate(`document.querySelector('#plan-options input').valueAsNumber`);
  await field('#plan-options input',Math.max(1,Math.floor(n/2)));
  assert.ok(await evaluate('document.querySelector("#plan-load").disabled'));
  await click('#plan-options button');
  await waitFor(`document.querySelector('#plan-status').textContent.includes('What-if')`);
  await click('#plan-options button[type=reset]');
  await waitFor(`!document.querySelector('#plan-load').disabled`);
  await click('#plan-load');
  await waitFor(`!!document.querySelector('#prompt')&&document.querySelector('#global-model').value!==''`);
  await waitFor(`['.wordmark','.chat-empty'].every(parent=>document.querySelector(parent+' > img.brand-mark')?.naturalWidth===512)`);
  assert.equal(await evaluate('document.querySelector(".wordmark img").src'),await evaluate('document.querySelector(".chat-empty img").src'));
  await capture('native-leopard-chat');
  await click('#toggle-sessions');
  assert.equal(await evaluate('getComputedStyle(document.querySelector("#sessions")).display'),'none');
  await click('#toggle-sessions');
  await field('[data-param=temperature]',0);
  await field('[data-param=max_tokens]',16);
  await field('#prompt','Explain why the Moon changes shape during a month.');
  await click('.send');
  await waitFor(`!!document.querySelector('.message.assistant')`);
  await capture('native-chat');
  await click('[data-memory]');
  await waitFor(`!!document.querySelector('#plan-details dl')`);
  assert.ok(await evaluate('document.querySelector("#plan-details").textContent.includes("Last request")'));
  await capture('native-memory',1280,'fyodor-dark');
  await click('#placement [data-dismiss]');
  await capture('native-chat-mobile',390);
  await click('[data-edit]');
  assert.equal(await evaluate('document.querySelectorAll(".history-item").length'),2);
  await field('#prompt','Explain this in detail. Give an example of an algorithm and describe it in 100 paragraphs.');
  await field('[data-param=max_tokens]',256);
  await click('.send');
  await waitFor(`!!document.querySelector('#stop-generation') && document.querySelector('#typing').textContent!=='Generating response…' && document.querySelector('#typing').textContent.trim().length>=2`);
  await click('#open-jobs');
  await click('#job-abort');
  await click('#jobs .icon-button');
  await waitFor(`document.querySelector('.error-banner')?.textContent.includes('stopped')`);
  assert.ok(await evaluate(`!!document.querySelector('.message.assistant')?.textContent.trim()`));
  await field('#prompt','A draft survives history reload');
  await reload();
  await waitFor(`document.body.classList.contains('connected')`);
  assert.equal(await evaluate('document.querySelector("#prompt").value'),'A draft survives history reload');
  // A wide code block stays inside its own scroller. Reading history must
  // survive both incremental updates and the final rich-text render.
  await field('[data-param=max_tokens]',12);
  await field('#prompt','Review the following list of sample names.\n```text\n'+
    'sample_name '.repeat(14)+'\n'+'line\n'.repeat(38)+'</code><script>throw Error()</script>\n```');
  await click('.send');
  await evaluate('document.querySelector(".message-list").scrollTop=0');
  await waitFor('!document.querySelector("#stop-generation")');
  assert.ok(await evaluate('!document.querySelector(".error-banner")'));
  assert.equal(await evaluate('document.querySelector(".message-list").scrollTop'),0);
  assert.equal(await evaluate('document.querySelector(".code-block script")'),null);
  assert.ok(await evaluate('Array.from(document.querySelectorAll(".code-block pre")).some(el=>el.scrollWidth>el.clientWidth)'));
  await capture('native-code-mobile',390);
  await click('button[data-view=benchmark]');
  await field('[name=tokens]',16);
  await field('[name=repeats]',1);
  await click('#bench-form .primary');
  await waitFor(`!!document.querySelector('.benchmark-result')`);
  assert.ok(await evaluate(`!!document.querySelector('.bench-vitals')`),await evaluate('document.querySelector(".benchmark-result").textContent.slice(0,220)'));
  await capture('native-benchmark-mobile',390);
  await capture('native-benchmark');
  await click('[data-bench-export]');
  let exportText;
  for(let i=0;i<100;++i){
    try{exportText=await readFile(join(profile,'fyodor-decode-diagnostic.json'),'utf8');break;}catch{}
    await new Promise(resolve=>setTimeout(resolve,40));
  }
  const diagnostic=JSON.parse(exportText);
  assert.equal(diagnostic.release_gate,'UNVERIFIED');
  assert.equal(diagnostic.attempts.length,1);
  assert.equal(diagnostic.attempts[0].decode_tokens,15);
  assert.doesNotMatch(exportText,/Bearer |api_key|generation_id|Explain in detail/i);
  await writeFile(join(output,'native-diagnostic.json'),exportText);
  await click('#bench-form .primary');
  await click('#bench-stop');
  await waitFor(`document.querySelector('.benchmark-result')?.textContent.includes('Cancelled')`);
  // Optional real decode reports from the hardware preflight and matched fixture.
  for(const [mode,file] of [['hardware',process.env.FYODOR_QA_PREFLIGHT],['fixture',process.env.FYODOR_QA_MATCHED]]){
    if(!file)continue;
    const report=JSON.parse(await readFile(file,'utf8'));
    assert.equal(report.mode,mode);
    const {root}=await call('DOM.getDocument',{},sessionId);
    const {nodeId}=await call('DOM.querySelector',{nodeId:root.nodeId,selector:'#benchmark-file'},sessionId);
    await call('DOM.setFileInputFiles',{nodeId,files:[resolve(file)]},sessionId);
    const gate=mode==='hardware'&&report.summary.some(row=>row.status==='FAIL'&&row.size===65536&&row.trials>=5&&row.median<30)?'target missed':'gate unverified';
    await waitFor(`document.querySelector('.benchmark-result label')?.textContent.includes('Imported · ${mode} · 64K ${gate}')`);
    const displayed=await evaluate(`(()=>{const el=document.querySelector('.benchmark-result');
      return {title:el.querySelector('h2').textContent,blockers:[...el.querySelectorAll('[role=alert]')].map(p=>p.textContent),
        rows:[...el.querySelectorAll('tbody tr')].map(tr=>[...tr.cells].map(td=>td.textContent))};})()`);
    assert.equal(displayed.title,report.model.split(/[\\/]/).pop());
    assert.deepEqual(displayed.blockers,report.blockers);
    const expected=report.summary.filter(row=>row.trials || row.status==='FAIL');
    assert.equal(displayed.rows.length,expected.length);
    for(const [i,row] of expected.entries()){
      assert.equal(displayed.rows[i][0],row.config);
      assert.equal(displayed.rows[i][2],report.configs[row.config].kv);
      assert.equal(displayed.rows[i][3],String(row.trials));
      if(row.trials)assert.equal(displayed.rows[i][4],row.median.toFixed(2));
      if(row.status==='FAIL')assert.ok(displayed.rows[i][7].includes(row.reason));
    }
    await capture('native-import-'+mode);
    await capture('native-import-'+mode+'-mobile',390);
    if(displayed.rows.length){
      await evaluate('document.querySelector(".benchmark-result .table-scroll").focus()');
      assert.ok(await evaluate('document.activeElement.matches(".table-scroll[role=region][aria-label]")'));
      for(const type of ['keyDown','keyUp'])await call('Input.dispatchKeyEvent',{type,key:'ArrowRight',code:'ArrowRight',windowsVirtualKeyCode:39},sessionId);
      await waitFor('document.activeElement.scrollLeft>0');
    }
    console.log(`Imported ${mode} report · ${displayed.rows.length} displayed rows · ${displayed.blockers.length} blockers · ${gate}.`);
  }
  await click('button[data-view=models]');
  const hasTaffy=await evaluate('!!document.querySelector("[data-engine] option[value=taffy]:not(:disabled)")');
  if(process.env.FYODOR_TAFFY_LIBRARY||process.env.FYODOR_LLAMA_LIBRARY||process.env.FYODOR_TEST_TAFFY)
    assert.ok(hasTaffy,'Expected an available Taffy engine');
  if(hasTaffy){
    await evaluate('(()=>{const el=document.querySelector("[data-engine]");el.value="taffy";el.dispatchEvent(new Event("change",{bubbles:true}));})()');
    assert.equal(await evaluate('JSON.parse(localStorage.getItem("fyodor-state")).engine'),'taffy');
    await reload();
    await waitFor(`document.body.classList.contains('connected')`);
    assert.equal(await evaluate('document.querySelector("[data-engine]").value'),'taffy');
    await click('button[data-view=chat]');
    await click('#new-chat');
    const controls=await evaluate('!!document.querySelector("[data-param=kv_type]")');
    assert.equal(await evaluate('document.querySelector("[data-param=temperature]").disabled'),!controls);
    if(controls){
      for (const key of ['draft_model_id','speculative_tokens','top_k','top_p'])
        assert.ok(await evaluate(`!!document.querySelector("[data-param=${key}]:not(:disabled)")`));
      await field('[data-param=temperature]',0);
    }
    await field('[data-param=max_tokens]',16);
    await field('#prompt','Explain why the Moon changes shape during a month.');
    await click('.send');
    await waitFor('!!document.querySelector(".message.assistant")');
    await click('[data-memory]');
    await waitFor('document.querySelector("#plan-details")?.textContent.includes("Taffy")');
    assert.equal(await evaluate('document.querySelector("#plan-options select").value'),'taffy');
    assert.ok(await evaluate('document.querySelector("#plan-details dl:last-of-type").textContent.includes("F16")'));
    const split=process.env.FYODOR_SPLIT;
    if(split && split!=='0'){
      const expected=split==='host-ffn'?'cuda-attn-cpu-ffn':'cpu-cuda-layers';
      assert.ok(await evaluate('document.querySelector("#plan-details").textContent.includes("CPU + CUDA")'));
      assert.ok(await evaluate('document.querySelector("#footer-stat").textContent.includes("CPU + CUDA")'));
      assert.ok(await evaluate('document.querySelector(".message.assistant .brand-mark").naturalWidth===512'));
      assert.ok(await evaluate(`document.querySelector("#plan-details dl:first-of-type").textContent.includes("${expected}")`));
      console.log('Measured CPU/CUDA execution verified.',expected);
    }
    await capture('native-companion',1280,'fyodor-dark');
    await field('#plan-options select','cpu');
    await click('#plan-options button');
    await waitFor('document.querySelector("#plan-details dl:last-of-type")?.textContent.includes("F32")');
    await click('#plan-options button[type=reset]');
    await waitFor('document.querySelector("#plan-details dl:last-of-type")?.textContent.includes("F16")');
    await click('#placement [data-dismiss]');
    console.log('Taffy selection, persistence and execution verified.');
  }
  await click('button[data-view=workspace]');
  await capture('native-loaded-mobile',390);
  await click('[data-unload]');
  await waitFor(`!!document.querySelector('[data-recent]')`);
  await capture('native-recent');
  console.log('Live GGUF preview, chat, cancellation, drafts, benchmark and unload passed.');
}
