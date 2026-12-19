import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {once} from 'node:events';
import {backend} from '../src/api.js';
import {LLAMA,endpointBase,restoreProviders,savedProviders,serverModels,selectedModels,endpointRequest} from '../src/providers.js';
import {llamaOptions} from '../src/provider-controls.js';

test('llama.cpp accepts loopback /v1 and rejects URLs that could carry a request elsewhere',()=>{
  const base=endpoint=>endpointBase({type:LLAMA,endpoint});
  assert.equal(base('http://127.0.0.1:8080'),'http://127.0.0.1:8080/v1');
  assert.equal(base('http://localhost:4567/v1/'),'http://localhost:4567/v1');
  assert.equal(base('https://[::1]/v1'),'https://[::1]/v1');
  for (const value of ['http://localhost.example','http://127.0.0.1@example.test','http://[::2]',
    'https://192.168.1.2','http://localhost:9/v1?key=x','http://localhost/#','https://x:y@localhost',
    'file:///model','http://localhost/openai/v1','http://127.0.0.1.bad/','https://remote.test','bad'])
    assert.throws(()=>base(value),/loopback/);
});

test('migration retains the hosted endpoint without sharing keys or model lists with llama.cpp',()=>{
  const old={type:'local',endpoint:'https://remote.test/v1',model:'hosted',remember:true,apiKey:'PRIVATE_HOSTED'};
  const {active,profiles}=restoreProviders({provider:old});
  assert.deepEqual(active,{type:'local'});
  assert.equal(profiles.openai.apiKey,old.apiKey);
  const llama=profiles[LLAMA];
  assert.equal(llama.apiKey,'');
  assert.equal(llama.model,'');
  Object.assign(llama,{model:'chosen',models:['chosen','unused'],apiKey:'PRIVATE_LOOPBACK'});
  const saved=savedProviders(llama,profiles);
  assert.doesNotMatch(JSON.stringify(saved),/PRIVATE_LOOPBACK|unused/);
  assert.doesNotMatch(JSON.stringify(saved.connections[LLAMA]),/PRIVATE_HOSTED|hosted/);
  const restored=restoreProviders(saved);
  assert.equal(restored.active.type,LLAMA);
  assert.deepEqual(selectedModels(restored.active),['chosen']);
  assert.equal(restored.active.apiKey,'');
  assert.equal(restored.profiles.openai.apiKey,'PRIVATE_HOSTED');
  llama.remember=true;
  assert.equal(restoreProviders(savedProviders(llama,profiles)).active.apiKey,'PRIVATE_LOOPBACK');
  llama.endpoint='https://remote.test';
  assert.equal(restoreProviders(savedProviders(llama,profiles)).active.apiKey,'');
});

test('discovery accepts unique bounded IDs, escapes markup and rejects unusable lists',()=>{
  const list=serverModels({data:[{id:'one'},{id:'one'},{id:'<two> & "2"'}]});
  assert.deepEqual(list,['one','<two> & "2"']);
  const html=llamaOptions(list,list[1]);
  assert.doesNotMatch(html,/<two>/);
  assert.match(html,/selected>&lt;two&gt;/);
  for(const data of [null,[],[{}],[{id:9}],[{id:'bad\nvalue'}],[{id:'x'.repeat(513)}],Array(513).fill({id:'a'})])
    assert.throws(()=>serverModels({data}),/model/i);
});

const params={temperature:.5,top_p:1,top_k:15,max_tokens:32,seed:'7',stop:'a, b'};
const serverProfile={type:LLAMA,model:'a.gguf',apiKey:'server-secret'};
test('llama.cpp request contains the model and sampler, with no imported agent tools',()=>{
  const body=endpointRequest(serverProfile,params,[],{stream:true,tools:['private-tool']});
  assert.deepEqual(body,{model:'a.gguf',messages:[],temperature:.5,top_p:1,top_k:15,
    max_tokens:32,seed:7,stop:['a','b'],stream:true,stream_options:{include_usage:true}});
  assert.throws(()=>endpointRequest({...serverProfile,model:''},params,[]),/Settings/);
  const remote=endpointRequest({type:'openai',model:'r'},params,[],{tools:['tool']});
  assert.deepEqual(remote.tools,['tool']);
  assert.equal(remote.top_k,undefined);
});

test('loopback model list, streaming chat, cancellation and rejected redirects use the same transport',
  {timeout:8000},async t=>{
    const seen=[];
    let mode='normal';
    const server=createServer(async(req,res)=>{
      let body='';
      for await(const chunk of req)body+=chunk;
      seen.push({path:req.url,auth:req.headers.authorization,body});
      if(mode==='redirect')return res.writeHead(302,{Location:'/other'}).end();
      if(mode==='unauthorized')return res.writeHead(401).end();
      if(req.url==='/v1/models')return res.end(JSON.stringify({data:[{id:'a.gguf'},{id:'b.gguf'}]}));
      res.writeHead(200,{'Content-Type':'text/event-stream'});
      res.write('data: {"choices":[{"delta":{"content":"hello"}}]}\n\n');
      if(mode!=='hold')res.end('data: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n');
    });
    server.listen(0,'127.0.0.1');
    await once(server,'listening');
    t.after(()=>{server.closeAllConnections();server.close();});
    const provider={...serverProfile,endpoint:'http://127.0.0.1:'+server.address().port};
    const models=serverModels(await backend.openaiModels(provider));
    assert.deepEqual(models,['a.gguf','b.gguf']);
    const messages=[{role:'user',content:'Test'}];
    const payload=endpointRequest({...provider,model:models[1]},params,messages,{stream:true});
    const stream=[];
    const result=await backend.openaiChat(provider,payload,{onUpdate:s=>stream.push(s)});
    assert.deepEqual(result,{text:'hello',tokens:1});
    assert.deepEqual(stream,['hello']);
    assert.deepEqual(seen.map(r=>r.path),['/v1/models','/v1/chat/completions']);
    assert.equal(JSON.parse(seen[1].body).model,models[1]);
    assert.ok(seen.every(r=>r.auth==='Bearer server-secret' && !r.body.includes('server-secret')));
    mode='hold';
    const controller=new AbortController();
    await assert.rejects(backend.openaiChat(provider,payload,{signal:controller.signal,
      onUpdate:text=>{assert.equal(text,'hello');controller.abort();}}),{name:'AbortError'});
    mode='unauthorized';
    await assert.rejects(backend.openaiModels(provider),/key/);
    mode='redirect';
    await assert.rejects(backend.openaiModels(provider),/Cannot reach/);
    assert.ok(seen.every(r=>r.path!=='/other'));
  });
