import {copyFile,mkdir,stat,readFile,readdir,unlink,rmdir} from 'node:fs/promises';
import {resolve,dirname,basename} from 'node:path';
import process from 'node:process';
import {checkTaffyRuntime} from '../../scripts/release/taffy-runtime.mjs';
import {checkResource,checkResourceTree} from '../../scripts/package_resources.mjs';
const root=resolve(import.meta.dirname,'../..'),ext=process.platform==='win32'?'.exe':'';
const destination=resolve(root,'frontend/src-tauri/resources/backend');
await mkdir(destination,{recursive:true});
const exists=async path=>{try{return (await stat(path)).isFile()}catch{return false}};
// An explicit override is authoritative. A typo must not quietly package an old
// CPU executable. Otherwise prefer an existing CUDA build, then Vulkan, then CPU.
const nativeSources=[];
for(const [stem,env] of [['fyodor-backend','FYODOR_BACKEND_BIN'],['fyodor-train','FYODOR_TRAIN_BIN']]){
  const candidates=process.env[env]?[resolve(process.env[env])]:['build-cuda','build-vulkan','build-cpu'].flatMap(dir=>[resolve(root,dir,stem+ext),resolve(root,dir,'Release',stem+ext)]);
  let source;
  for(const file of candidates)if(await exists(file)){source=file;break;}
  if(!source)throw new Error(`Build ${stem} or set ${env} to a valid native executable.`);
  checkResource(source);
  await copyFile(source,resolve(destination,stem+ext));
  nativeSources.push(source);
  console.log(`Prepared ${stem} from ${source}`);
}
// Tauri recursively bundles resources. Remove only the obsolete generated
// trainer files on an incremental build, preserving unrelated local files.
for(const entry of await readdir(destination,{withFileTypes:true})){
  if(entry.isFile() && ['fyodor-train-bridge','fyodor-train-bridge.exe'].includes(entry.name))
    await unlink(resolve(destination,entry.name));
  if(entry.name!=='training' || !entry.isDirectory())continue;
  const training=resolve(destination,entry.name);
  if((await readdir(training)).some(name=>['venv','cuda-torch','tensorflow-wsl.json'].includes(name)))
    throw new Error('Move the previous training runtime out of the generated sidecar directory before packaging.');
  const obsolete=['runner.py','torch_backend.py','tensorflow_backend.py','qlora.py','qlora_cuda.py'];
  for(const item of await readdir(training,{withFileTypes:true}))
    if(item.isFile() && obsolete.includes(item.name))await unlink(resolve(training,item.name));
  if(!(await readdir(training)).length)await rmdir(training);
}
// Package the exact platform library and its notices. Never copy a compiler tree.
if (process.env.FYODOR_TAFFY_DIR) {
  const dir=resolve(process.env.FYODOR_TAFFY_DIR);
  const target=resolve(destination,'taffy');
  checkTaffyRuntime(dir,process.platform,process.env.FYODOR_EXPECT_TAFFY_CUDA);
  if(dir===target)throw Error('Use a separate Taffy build directory.');
  await mkdir(target,{recursive:true});
  const existing=await readdir(target);
  if(existing.length)checkTaffyRuntime(target,process.platform);
  const names=await readdir(dir);
  for(const item of names)await copyFile(resolve(dir,item),resolve(target,item));
  for(const item of existing)if(!names.includes(item))await unlink(resolve(target,item));
}
// The separate Companion tools still ship alongside the native executables.
const companions=resolve(destination,'companions');
await mkdir(companions,{recursive:true});
for(const file of await readdir(companions,{withFileTypes:true})){
  if(/^(?:venv|\.venv|__pycache__|node(?:\.exe)?)$/i.test(file.name))
    throw Error('Move the previous companion runtime out of the generated sidecar directory before packaging.');
  if(file.isFile() && ['fyodor_agent.py','fyodor_desktop_tools.py','neutrino_fyodor.py'].includes(file.name))await unlink(resolve(companions,file.name));
}
checkResourceTree(destination);
for(const name of ['fyodor_agent.mjs','fyodor_desktop_tools.mjs','fyodor_desktop_win32.cs', 'Fyodor-Companion.ps1','neutrino_fyodor.mjs'])
  await copyFile(resolve(root,'scripts',name),resolve(companions,name));
// Only remove known generated CUDA compiler resources in this exact bundle
// directory. This prevents an old compiler surviving a subsequent CPU package.
for(const name of await readdir(destination))if(/^nvrtc(?:64_|-builtins64_).*\.dll$/.test(name))await unlink(resolve(destination,name));
// Optional BLAS is independent of CUDA's native kernels. Bundle only when
// explicitly supplied; removing these DLLs preserves the custom CUDA path.
for(const name of await readdir(destination))if(/^cublas(?:Lt)?64_\d+\.dll$/.test(name))await unlink(resolve(destination,name));
if(process.platform==='win32'&&process.env.NYA_CUDA_BLAS_LIBRARY){
  const library=resolve(process.env.NYA_CUDA_BLAS_LIBRARY),match=basename(library).match(/^cublas64_(\d+)\.dll$/);
  if(!match||!await exists(library))throw new Error('NYA_CUDA_BLAS_LIBRARY must name an existing cublas64 DLL.');
  const companion=resolve(dirname(library),`cublasLt64_${match[1]}.dll`);
  if(!await exists(companion))throw new Error('Optional cuBLAS package is missing its matching cuBLASLt DLL.');
  for(const file of [library,companion])await copyFile(file,resolve(destination,basename(file)));
  console.log('Prepared optional cuBLAS and cuBLASLt (native CUDA remains available without them).');
}
// A standalone CUTLASS build exposes only a C ABI DLL. Its presence is optional,
// and a subsequent package without the override must remove the generated copy.
for(const name of ['fyodor-cutlass.dll','CUTLASS-LICENSE.txt'])if(await exists(resolve(destination,name)))await unlink(resolve(destination,name));
if(process.platform==='win32'&&process.env.NYA_CUDA_CUTLASS_LIBRARY){
  const library=resolve(process.env.NYA_CUDA_CUTLASS_LIBRARY);
  if(basename(library)!=='fyodor-cutlass.dll'||!await exists(library))throw new Error('NYA_CUDA_CUTLASS_LIBRARY must name an existing fyodor-cutlass.dll.');
  const license=resolve(dirname(library),'CUTLASS-LICENSE.txt');
  if(!await exists(license))throw new Error('Optional CUTLASS package is missing CUTLASS-LICENSE.txt; reconfigure its standalone CMake build.');
  await copyFile(library,resolve(destination,'fyodor-cutlass.dll'));
  await copyFile(license,resolve(destination,'CUTLASS-LICENSE.txt'));
  console.log('Prepared optional CUTLASS bridge and upstream license (cuBLAS retains priority).');
}
if(process.platform==='win32'){
  // Windows portable bundles use the staged backend as their notices directory.
  for(const notice of ['theme-licenses.txt','font-licenses.txt'])
    await copyFile(resolve(root,'frontend/public',notice),resolve(destination,notice));
  let runtime=process.env.NYA_CUDA_NVRTC;
  if(!runtime){
    for(const dir of nativeSources.flatMap(source=>[dirname(source),resolve(dirname(source),'..')])){
      try{const cache=await readFile(resolve(dir,'CMakeCache.txt'),'utf8');runtime=cache.match(/^NYA_CUDA_NVRTC_LIBRARY:FILEPATH=(.+)$/m)?.[1].trim();if(runtime)break;}catch{}
    }
  }
  if(runtime&&await exists(runtime)){
    const dir=dirname(runtime);
    const names=(await readdir(dir)).filter(name=>/^nvrtc(?:64_|-builtins64_).*\.dll$/.test(name));
    for(const name of names)await copyFile(resolve(dir,name),resolve(destination,name));
    // Preserve the SDK archive's license alongside redistributed runtime files.
    for(const dirCandidate of [dir,resolve(dir,'..'),resolve(dir,'../..')]){
      for(const name of ['LICENSE','LICENSE.txt'])if(await exists(resolve(dirCandidate,name)))await copyFile(resolve(dirCandidate,name),resolve(destination,'CUDA-LICENSE.txt'));
    }
    console.log(`Prepared CUDA runtime: ${basename(runtime)} and sibling builtins`);
  }else console.log('No bundled NVRTC compiler; CUDA requires a runtime installed on the target machine.');
}
