// From the repository root, supply a local backend and a generative GGUF.
// The private browser profile and database are disposable. Captures are kept.
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
import {createServer} from 'vite';

const [binary,model]=process.argv.slice(2);
assert.ok(binary && model,'node frontend/tests/native-browser.mjs <backend> <GGUF>');
const dir=await mkdtemp(path.join(tmpdir(),'fyodor-chat-'));
const output=process.env.FYODOR_QA_OUTPUT || await mkdtemp(path.join(tmpdir(),'fyodor-captures-'));
let server, vite;
try {
  server=spawn(path.resolve(binary),['--port','0'],{cwd:dir,windowsHide:true,stdio:['ignore','pipe','ignore'],
    env:{...process.env,NYA_COMPUTE:'cpu',FYODOR_STORE_PATH:path.join(dir,'workspace.db')}});
  const ready=await new Promise((resolve,reject)=>{
    const split=process.env.FYODOR_SPLIT && process.env.FYODOR_SPLIT!=='0';
    const timer=setTimeout(()=>reject(Error('Backend startup timeout')),split?60000:15000);
    let line='';
    server.stdout.on('data',part=>{
      line+=part;
      if(line.includes('\n')){
        clearTimeout(timer);
        resolve(line.split('\n')[0].trim().split(' '));
      }
    });
    server.once('error',reject);
  });
  assert.equal(ready[0],'FYODOR_READY');
  process.env.VITE_FYODOR_URL='http://127.0.0.1:'+ready[2];
  process.env.VITE_FYODOR_TOKEN=ready[3];
  vite=await createServer({root:path.resolve('frontend'),configFile:false,logLevel:'error',
    server:{host:'127.0.0.1',port:5180,strictPort:false,watch:null,hmr:false}});
  await vite.listen();
  const child=spawn(process.execPath,['frontend/tests/theme-browser.mjs'],{windowsHide:true,stdio:'inherit',env:{
    ...process.env,FYODOR_PREVIEW:`http://localhost:${vite.httpServer.address().port}/`,
    FYODOR_QA_OUTPUT:output,FYODOR_NATIVE_QA:path.resolve(model)}});
  const [status]=await once(child,'exit');
  assert.equal(status,0);
  console.log('Browser evidence saved to '+output);
} finally {
  await vite?.close();
  if(server?.pid && server.exitCode===null){const exited=once(server,'exit');server.kill();await exited;}
  assert.ok(dir.startsWith(path.join(tmpdir(),'fyodor-chat-')));
  await rm(dir,{recursive:true,force:true,maxRetries:4});
}
