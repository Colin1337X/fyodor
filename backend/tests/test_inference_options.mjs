// Native HTTP regression. Optional encoder weights stay on the test host.
import assert from 'node:assert/strict';
import {mkdtempSync, copyFileSync, rmSync} from 'node:fs';
import {connect} from 'node:net';
import {resolve,join} from 'node:path';
import {tmpdir} from 'node:os';
import {startBackend,shutdown,terminate,json} from './native_http.mjs';

const [exe,file,encoder]=process.argv.slice(2);
const root=mkdtempSync(join(tmpdir(),'fyodor-options-'));
const server=await startBackend(resolve(exe),root,{...process.env,NYA_COMPUTE:'cpu',NYA_PAGE_SIZE:'0',
  NYA_KV_TYPE:'f32',NYA_DECODE_FFN_LAYERS:'0',FYODOR_STORE_PATH:join(root,'db')});
async function api(path,data,status=200) {
  const reply=await server.request(path,{data,status:[status,400,409,422,500],timeout:90000});
  const body=await json(reply);
  assert.equal(reply.statusCode,status,body?.error?.message);
  return body;
}
const load=async path=>(await api('/api/v1/model/load',{path})).model;
const embed='/api/v1/embedding';
async function disconnectEmbeddingBatch(input) {
  // Deliver a complete request and TCP FIN together. Retain the read side to
  // detect a server that processed the remaining batch despite the disconnect.
  const body=JSON.stringify({input});
  const client=connect({host:'127.0.0.1',port:server.port,signal:AbortSignal.timeout(30000)});
  try {
    client.end('POST /api/v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n'+
      'Authorization: Bearer '+server.token+'\r\nContent-Type: application/json\r\n'+
      'Content-Length: '+Buffer.byteLength(body)+'\r\n\r\n'+body);
    let bytes=0;
    for await (const chunk of client) bytes+=chunk.length;
    assert.equal(bytes,0,'Disconnected embedding batch sent a response');
  } finally { client.destroy(); }
  assert.equal((await api(embed)).model.id,'embedding','Encoder lock was not released after disconnect');
}
try {
  assert.equal((await api(embed)).model,null);
  await api('/v1/embeddings',{model:'embedding',input:'missing'},404);
  await api('/api/v1/embeddings',{input:[]},400);
  await api('/api/v1/embeddings',{input:['a',12]},400);
  await api('/api/v1/embeddings',{input:Array(33).fill('a')},400);
  await api(embed+'/load',{path:resolve(file)},422);
  const main=await load(resolve(file));
  const clone=join(root,'second.gguf');
  copyFileSync(resolve(file),clone);
  const draft=await load(clone);
  const req={model_id:main.id,prompt:'Snow',temperature:0,max_tokens:8,seed:12};
  const gen='/api/v1/generate';
  for (const item of [{kv_type:'invalid'},{kv_type:12},{gpu_ffn_layers:-1},{gpu_ffn_layers:1.2},
    {draft_model_id:main.id},{speculative_tokens:2}]) await api(gen,{...req,...item},400);
  await api(gen,{...req,gpu_ffn_layers:4096},422);
  const sizes={};
  for (const kv_type of ['q4_0','q8_0','f16','f32']) {
    const result=await api(gen,{...req,kv_type,gpu_ffn_layers:0});
    const assisted=await api(gen,{...req,kv_type,draft_model_id:draft.id,speculative_tokens:3});
    assert.equal(assisted.text,result.text);
    assert.ok(assisted.accepted_draft_tokens>0);
    assert.equal(result.metrics.kv_type,kv_type);
    assert.equal(assisted.metrics.kv_type,kv_type);
    const plan=await api('/api/v1/models/plan',{path:resolve(file),compute:'cpu',context_length:256,kv_type});
    assert.equal(plan.kv_type,kv_type);
    sizes[kv_type]=plan.kv_bytes;
  }
  assert.ok(sizes.q4_0<sizes.q8_0 && sizes.q8_0<sizes.f16 && sizes.f16<sizes.f32,JSON.stringify(sizes));
  console.log('KV sizes at 256 tokens',sizes);
  const plain=await api(gen,req);
  assert.equal(plain.metrics.kv_type,'f32');
  if (process.env.FYODOR_TEST_CUDA==='1') {
    const result=await api(gen,{...req,gpu_ffn_layers:1,kv_type:'q8_0'});
    assert.equal(result.metrics.gpu_ffn_layers,1);
    assert.ok(result.metrics.gpu_ffn_calls>0 && result.metrics.device_weights_bytes>0);
    console.log('CUDA FFN calls', result.metrics.gpu_ffn_calls);
  }
  if (encoder) {
    const status=await api(embed+'/load',{path:resolve(encoder)});
    assert.equal(status.model.dimensions,768);
    assert.ok((await api('/v1/models')).data.some(m=>m.id==='embedding'));
    await api(embed+'/load',{path:resolve(file)},422);
    assert.equal((await api(embed)).model.id,'embedding');
    const input=['search_query: What is the capital of France?', 'search_document: Paris is the capital of France.',
      'search_document: The moon orbits Earth.'];
    const [out,reply]=await Promise.all([api('/v1/embeddings',{input,model:'embedding'}),api(gen,req)]);
    assert.equal(reply.text,plain.text);
    const vectors=out.data.map(o=>o.embedding);
    const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
    for (const v of vectors) assert.ok(v.length===768 && Math.abs(dot(v,v)-1)<1e-4);
    assert.ok(dot(vectors[0],vectors[1])>dot(vectors[0],vectors[2]));
    assert.deepEqual((await api('/api/v1/embeddings',{input:input[0]})).data[0].embedding,vectors[0]);
    await api('/openai/v1/embeddings',{input:'a',model:'invalid'},404);
    await disconnectEmbeddingBatch(input);
    assert.equal((await api(embed+'/unload',{})).model,null);
    assert.equal((await api(gen,req)).text,plain.text);
    console.log('Nomic batch, independent load, replacement safety, concurrent generation, disconnect and unload passed.');
  }
  await shutdown(server);
} finally {
  await terminate(server.child);
  rmSync(root,{recursive:true,force:true});
}
