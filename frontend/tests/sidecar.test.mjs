import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,copyFile,writeFile,readFile,stat,rm} from 'node:fs/promises';
import {resolve,dirname,basename} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';

async function prepareScripts(root,script){
  await mkdir(dirname(script),{recursive:true});
  await mkdir(resolve(root,'scripts'));
  await mkdir(resolve(root,'frontend/public'));
  for(const notice of ['theme-licenses.txt','font-licenses.txt'])
    await writeFile(resolve(root,'frontend/public',notice),notice);
  await copyFile(new URL('../scripts/prepare-sidecar.mjs',import.meta.url),script);
  await copyFile(new URL('../../scripts/package_resources.mjs',import.meta.url),resolve(root,'scripts/package_resources.mjs'));
  await mkdir(resolve(root,'scripts/release'));
  await copyFile(new URL('../../scripts/release/taffy-runtime.mjs',import.meta.url),resolve(root,'scripts/release/taffy-runtime.mjs'));
  for(const name of companions)await writeFile(resolve(root,'scripts',name),name);
}
const companions=['fyodor_agent.mjs','fyodor_desktop_tools.mjs','fyodor_desktop_win32.cs', 'Fyodor-Companion.ps1','neutrino_fyodor.mjs'];

// Packaging fixtures are inert bytes: never launch a backend or load a DLL.
test('an incomplete CUDA bundle is rejected and CPU restaging retires only known GPU files',
  {skip:!['win32','linux'].includes(process.platform)},async()=>{
  const root=await mkdtemp(resolve(tmpdir(),'fyodor-taffy-sidecar-'));
  try {
    const script=resolve(root,'frontend/scripts/prepare-sidecar.mjs');
    await prepareScripts(root,script);
    const win=process.platform==='win32';
    const library=win?'taffy.dll':'libtaffy.so';
    const gpu=win?['taffy-cuda.dll','cublas64_13.dll','cublasLt64_13.dll','cudart64_13.dll']:['libtaffy-cuda.so'];
    const dest=resolve(root,'frontend/src-tauri/resources/backend/taffy');
    const dir=resolve(root,'taffy');
    await mkdir(dir);
    const env={...process.env,FYODOR_BACKEND_BIN:resolve(root,'backend'),FYODOR_TRAIN_BIN:resolve(root,'trainer'),
      FYODOR_TAFFY_DIR:dir,FYODOR_EXPECT_TAFFY_CUDA:'1'};
    for(const name of ['NYA_CUDA_NVRTC','NYA_CUDA_BLAS_LIBRARY','NYA_CUDA_CUTLASS_LIBRARY'])delete env[name];
    for(const path of [env.FYODOR_BACKEND_BIN,env.FYODOR_TRAIN_BIN])await writeFile(path,'fixture');
    for(const file of [library,'LICENSE.txt',...gpu])await writeFile(resolve(dir,file),file);
    const run=()=>spawnSync(process.execPath,[script],{env,encoding:'utf8',windowsHide:true});
    const packaged=run();
    assert.equal(packaged.status,0,packaged.stderr);
    for(const file of gpu)assert.equal(await readFile(resolve(dest,file),'utf8'),file);
    await rm(resolve(dir,gpu.at(-1)));
    assert.notEqual(run().status,0);
    for(const file of gpu.slice(0,-1))await rm(resolve(dir,file));
    env.FYODOR_EXPECT_TAFFY_CUDA='0';
    const cpu=run();
    assert.equal(cpu.status,0,cpu.stderr);
    for(const file of gpu)await assert.rejects(stat(resolve(dest,file)),{code:'ENOENT'});
    assert.equal(await readFile(resolve(dest,library),'utf8'),library);
  } finally {
    assert.equal(dirname(root),resolve(tmpdir()));
    assert.ok(basename(root).startsWith('fyodor-taffy-sidecar-'));
    await rm(root,{recursive:true,force:true});
  }
});
test('native trainer packages alone and removes previously generated adapters',async()=>{
  const root=await mkdtemp(resolve(tmpdir(),'fyodor-native-sidecar-'));
  try {
    const script=resolve(root,'frontend/scripts/prepare-sidecar.mjs');
    const destination=resolve(root,'frontend/src-tauri/resources/backend');
    const extension=process.platform==='win32'?'.exe':'';
    await prepareScripts(root,script);
    const backend=resolve(root,'backend'+extension),trainer=resolve(root,'trainer'+extension);
    await writeFile(backend,'backend fixture');
    await writeFile(trainer,'trainer fixture');
    const env={...process.env,FYODOR_BACKEND_BIN:backend,FYODOR_TRAIN_BIN:trainer};
    for(const key of ['NYA_CUDA_NVRTC','NYA_CUDA_BLAS_LIBRARY','NYA_CUDA_CUTLASS_LIBRARY'])delete env[key];
    const run=()=>spawnSync(process.execPath,[script],{env,encoding:'utf8',windowsHide:true});
    let result=run();
    assert.equal(result.status,0,result.stderr);
    assert.equal(await readFile(resolve(destination,'fyodor-train'+extension),'utf8'),'trainer fixture');
    if(process.platform==='win32')for(const notice of ['theme-licenses.txt','font-licenses.txt'])
      assert.equal(await readFile(resolve(destination,notice),'utf8'),notice);
    for(const name of companions)assert.equal(await readFile(resolve(destination,'companions',name),'utf8'),name);
    const obsolete=resolve(destination,'companions','fyodor_agent.py');
    await writeFile(obsolete,'obsolete');
    result=run();
    assert.equal(result.status,0,result.stderr);
    await assert.rejects(stat(obsolete),{code:'ENOENT'});
    const runtime=resolve(destination,'companions','node.exe');
    await writeFile(runtime,'keep');
    result=run();
    assert.notEqual(result.status,0);
    assert.match(result.stderr,/previous companion runtime/);
    assert.equal(await readFile(runtime,'utf8'),'keep');
    await rm(runtime);
    for(const name of ['companions/plugins/helper.py','old-modules/custom.PYD','python311.dll']){
      const local=resolve(destination,name);
      await mkdir(dirname(local),{recursive:true});
      await writeFile(local,'keep');
      result=run();
      assert.notEqual(result.status,0);
      assert.match(result.stderr,/Python resource/);
      assert.equal(await readFile(local,'utf8'),'keep');
      await rm(local);
    }
    const bridge=resolve(destination,'fyodor-train-bridge'+extension),old=resolve(destination,'training');
    await assert.rejects(stat(bridge),{code:'ENOENT'});
    await assert.rejects(stat(old),{code:'ENOENT'});
    await mkdir(old);
    await writeFile(bridge,'obsolete');
    for(const name of ['runner.py','torch_backend.py','tensorflow_backend.py','qlora.py','qlora_cuda.py'])
      await writeFile(resolve(old,name),'obsolete');
    result=run();
    assert.equal(result.status,0,result.stderr);
    await assert.rejects(stat(bridge),{code:'ENOENT'});
    await assert.rejects(stat(old),{code:'ENOENT'});
    await mkdir(resolve(old,'venv'),{recursive:true});
    const saved=resolve(old,'venv','local.txt');
    await writeFile(saved,'keep');
    result=run();
    assert.notEqual(result.status,0);
    assert.match(result.stderr,/previous training runtime/);
    assert.equal(await readFile(saved,'utf8'),'keep');
  } finally {
    assert.equal(dirname(root),resolve(tmpdir()));
    assert.ok(basename(root).startsWith('fyodor-native-sidecar-'));
    await rm(root,{recursive:true,force:true});
  }
});

test('CUTLASS packaging requires its license and removes stale artifacts', {skip:process.platform!=='win32'}, async()=>{
  const root=await mkdtemp(resolve(tmpdir(),'fyodor-sidecar-test-'));
  try {
    const script=resolve(root,'frontend/scripts/prepare-sidecar.mjs');
    await prepareScripts(root,script);
    const backend=resolve(root,'backend.exe'),trainer=resolve(root,'trainer.exe');
    const library=resolve(root,'fyodor-cutlass.dll'),license=resolve(root,'CUTLASS-LICENSE.txt');
    for(const [path,content] of [[backend,'backend fixture'],[trainer,'trainer fixture'],[library,'DLL fixture']])await writeFile(path,content);
    const env={...process.env,FYODOR_BACKEND_BIN:backend,FYODOR_TRAIN_BIN:trainer};
    for(const key of ['NYA_CUDA_NVRTC','NYA_CUDA_BLAS_LIBRARY','NYA_CUDA_CUTLASS_LIBRARY'])delete env[key];
    const run=extra=>spawnSync(process.execPath,[script],{env:{...env,...extra},encoding:'utf8',windowsHide:true});
    let result=run({NYA_CUDA_CUTLASS_LIBRARY:library});
    assert.notEqual(result.status,0);assert.match(result.stderr,/missing CUTLASS-LICENSE/);
    await writeFile(license,'license fixture');
    result=run({NYA_CUDA_CUTLASS_LIBRARY:library});assert.equal(result.status,0,result.stderr);
    const destination=resolve(root,'frontend/src-tauri/resources/backend');
    for(const name of companions)assert.equal(await readFile(resolve(destination,'companions',name),'utf8'),name);
    assert.equal(await readFile(resolve(destination,'fyodor-cutlass.dll'),'utf8'),'DLL fixture');
    assert.equal(await readFile(resolve(destination,'CUTLASS-LICENSE.txt'),'utf8'),'license fixture');
    result=run({});assert.equal(result.status,0,result.stderr);
    await assert.rejects(stat(resolve(destination,'fyodor-cutlass.dll')), {code:'ENOENT'});
    await assert.rejects(stat(resolve(destination,'CUTLASS-LICENSE.txt')), {code:'ENOENT'});
    assert.equal(await readFile(resolve(destination,'fyodor-backend.exe'),'utf8'),'backend fixture');
    // A CPU backend can be bundled with a separately built CUDA trainer.
    const gpuDir=resolve(root,'gpu-trainer');await mkdir(gpuDir);
    const gpuTrainer=resolve(gpuDir,'fyodor-train.exe'),nvrtc=resolve(gpuDir,'nvrtc64_130_0.dll');
    await writeFile(gpuTrainer,'GPU trainer fixture');await writeFile(nvrtc,'NVRTC fixture');
    await writeFile(resolve(gpuDir,'nvrtc-builtins64_130.dll'),'builtins fixture');
    await writeFile(resolve(gpuDir,'LICENSE.txt'),'CUDA license fixture');
    await writeFile(resolve(gpuDir,'CMakeCache.txt'),`NYA_CUDA_NVRTC_LIBRARY:FILEPATH=${nvrtc}\n`);
    result=run({FYODOR_TRAIN_BIN:gpuTrainer});assert.equal(result.status,0,result.stderr);
    assert.equal(await readFile(resolve(destination,'fyodor-train.exe'),'utf8'),'GPU trainer fixture');
    assert.equal(await readFile(resolve(destination,'nvrtc64_130_0.dll'),'utf8'),'NVRTC fixture');
    assert.equal(await readFile(resolve(destination,'CUDA-LICENSE.txt'),'utf8'),'CUDA license fixture');
    result=run({NYA_CUDA_CUTLASS_LIBRARY:resolve(root,'missing.dll')});
    assert.notEqual(result.status,0);assert.match(result.stderr,/existing fyodor-cutlass/);
  } finally {
    // Verify the resolved temporary target before recursive Windows cleanup.
    assert.equal(dirname(root),resolve(tmpdir()));
    assert.ok(basename(root).startsWith('fyodor-sidecar-test-'));
    await rm(root,{recursive:true,force:true});
  }
});
