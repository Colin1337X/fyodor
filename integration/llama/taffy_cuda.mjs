// Shared by source installers and the direct Taffy build. Driver capability
// alone cannot establish that this toolkit can target the installed card.
import { execFileSync } from 'node:child_process';
import { realpathSync, statSync } from 'node:fs';
import { delimiter, dirname, isAbsolute, join } from 'node:path';

const windows = process.platform === 'win32';
const file = path => statSync(path, {throwIfNoEntry:false})?.isFile();
const disabled = reason => ({enabled:false,arch:'',root:'',reason});
function executable(name) {
  const leaf = windows ? name + '.exe' : name;
  for (const dir of (process.env.PATH || '').split(delimiter)) {
    if (isAbsolute(dir) && file(join(dir,leaf))) return join(dir,leaf);
  }
}
function read(program, ...args) {
  return execFileSync(program,args,{encoding:'utf8',windowsHide:true,timeout:15000,stdio:['ignore','pipe','pipe']});
}

// The NVML budget check in CUDA/cuda.c requires an unambiguous device.
// Never compile a plugin which would fail the installer's live split check.
export function gpuTarget(list, visible) {
  if (visible !== undefined) return disabled('Unset CUDA_VISIBLE_DEVICES to enable the split VRAM check.');
  const cards = list.trim().split(/\r?\n/);
  if (cards.length > 1) return disabled('Taffy split currently requires a single NVIDIA GPU.');
  const cap = cards[0].trim().match(/^(\d{1,2})\.(\d)$/);
  if (!cap) return disabled('No visible NVIDIA GPU with a known compute capability.');
  return {enabled:true,arch:cap[1]+cap[2]};
}

export function supportsTarget(codes, arch) {
  return codes.trim().split(/\s+/).includes('sm_'+arch);
}

function toolkitPaths() {
  const env = process.env;
  const paths = [env.CUDAToolkit_ROOT,env.CUDA_PATH,env.CUDA_HOME];
  if (env.CUDACXX && isAbsolute(env.CUDACXX)) paths.unshift(dirname(dirname(env.CUDACXX)));
  const nvcc = executable('nvcc');
  if (nvcc) paths.push(dirname(dirname(realpathSync(nvcc))));
  if (windows) {
    for (const key of Object.keys(env).filter(k=>/^CUDA_PATH_V\d+_\d+$/i.test(k)).sort().reverse()) paths.push(env[key]);
  } else paths.push('/usr/local/cuda','/usr');
  return [...new Set(paths.filter(p=>p && isAbsolute(p)))];
}

export function probeCuda(mode) {
  if (!['auto','cpu','cuda'].includes(mode)) throw Error('Choose --gpu auto, cpu or cuda.');
  if (mode==='cpu') return disabled('CPU explicitly selected.');
  if (!['win32','linux'].includes(process.platform)) return disabled('CUDA requires Windows or Linux.');
  const smi = windows && process.env.SystemRoot && join(process.env.SystemRoot,'System32','nvidia-smi.exe');
  let list;
  try {
    list = read(smi && file(smi) ? smi : executable('nvidia-smi'),
      '--query-gpu=compute_cap','--format=csv,noheader,nounits');
  } catch { return disabled('No working NVIDIA driver or nvidia-smi with compute capability reporting.'); }
  const target = gpuTarget(list,process.env.CUDA_VISIBLE_DEVICES);
  if (!target.enabled) return target;
  const {arch} = target;
  const reasons = [];
  for (const root of toolkitPaths()) {
    const nvcc=join(root,'bin',windows?'nvcc.exe':'nvcc');
    if (!file(nvcc)) continue;
    let major, codes;
    try {
      major = read(nvcc,'--version').match(/release (\d+)\./)?.[1];
      codes = read(nvcc,'--list-gpu-code');
    } catch { reasons.push('Cannot query nvcc.'); continue; }
    if (!['12','13'].includes(major)) { reasons.push('A CUDA 12 or 13 toolkit is required.'); continue; }
    if (!supportsTarget(codes,arch)) { reasons.push('nvcc cannot target sm_'+arch+'.'); continue; }
    const nvrtc = windows && process.env.NYA_NVRTC_INCLUDE_DIR || join(root,'include');
    if (!file(join(nvrtc,'nvrtc.h')) || ['cuda.h','cuda_runtime.h','cublas_v2.h'].some(h=>!file(join(root,'include',h)))) {
      reasons.push('CUDA development headers for the runtime, NVRTC and cuBLAS are required.');
      continue;
    }
    const runtime = {};
    if (windows) {
      if (!executable('cl') || !executable('ninja')) {
        reasons.push('CUDA needs an x64 MSVC developer environment and Ninja.'); continue;
      }
      if (['cuda','cudart','cublas','cublasLt'].some(n=>!file(join(root,'lib','x64',n+'.lib')))) {
        reasons.push('CUDA x64 import libraries are missing.'); continue;
      }
      const dirs = [process.env.FYODOR_TAFFY_CUDA_RUNTIME_DIR,join(root,'bin','x64'),join(root,'bin')].filter(d=>d && isAbsolute(d));
      for (const name of ['cudart','cublas','cublasLt']) {
        const dll = name+'64_'+major+'.dll';
        const dir=dirs.find(d=>file(join(d,dll)));
        if (dir) runtime[dll] = join(dir,dll);
      }
      if (Object.keys(runtime).length !== 3) { reasons.push('Install the matching CUDA runtime and cuBLAS DLLs.'); continue; }
    }
    return {enabled:true,root,nvcc,arch,major,runtime,reason:'CUDA '+major+' for sm_'+arch};
  }
  return {...disabled(reasons[0] || 'No CUDA toolkit with nvcc found. Set CUDA_PATH to the toolkit root.'),arch};
}
