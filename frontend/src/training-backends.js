export const trainers = {native:'Native Fyodor · C', pytorch:'PyTorch', tensorflow:'TensorFlow'};
const modes=['pretrain','cpt','sft','dpo'], computes=['cpu','cuda'];

export function normalizeTraining(config) {
  if (!Object.hasOwn(trainers,config.backend)) config.backend='native';
  if (!modes.includes(config.mode)) config.mode='pretrain';
  if (!computes.includes(config.compute)) config.compute='cpu';
  if (config.qlora && (config.backend!=='pytorch' || config.mode==='pretrain')) config.qlora=false;
  return config;
}

// Keep output paths and optimizer state attached to their original framework.
// A workspace switch should never overwrite an earlier run by default.
export function switchTrainer(config, backend, drafts) {
  if (!Object.hasOwn(trainers,backend)) throw Error('Unknown training backend.');
  if (config.backend===backend) return config;
  drafts.set(config.backend,config);
  if (drafts.has(backend)) return drafts.get(backend);
  return normalizeTraining({...config,backend,output:'',checkpoint:'',resume:'',metrics:''});
}

export function hasTrainer(backend, availability) {
  // An older native trainer can predate --backends.
  return Object.hasOwn(trainers,backend) &&
    (availability ? availability[backend]===true : backend==='native');
}

export function trainingArgs(config, availability, devices) {
  if (!hasTrainer(config.backend,availability)) throw Error('Selected trainer is unavailable. Check the installed backends.');
  if (!modes.includes(config.mode) || !computes.includes(config.compute)) throw Error('Unknown training mode or device.');
  if (config.mode!=='pretrain' && !config.base?.trim()) throw Error('Select a base model for this training mode.');
  if (config.qlora) {
    if (config.backend!=='pytorch' || config.compute!=='cuda' || config.mode==='pretrain' || !(config.rank>0))
      throw Error('QLoRA needs PyTorch, CUDA, a base model and a positive LoRA rank.');
    if (![config.qloraGpuMib,config.qloraCpuMib].every(n=>Number.isInteger(n) && n>=0) ||
        !(config.qloraGpuMib<config.deviceMemoryMib))
      throw Error('Leave room in the GPU training budget for activations and LoRA updates.');
  }
  // Desktop startup probes only the native CUDA runtime. Each Python framework
  // checks its own device when the user starts the job.
  if (config.backend==='native' && config.compute==='cuda' && devices?.cuda!==true)
    throw Error('Native CUDA training is unavailable.');
  if (config.backend!=='native') {
    if (!/\.gguf$/i.test(config.output)) throw Error('Choose a .gguf output model.');
    if ([config.checkpoint,config.resume].some(v=>v && !/\.npz$/i.test(v)))
      throw Error('Use a Python checkpoint (.npz) from PyTorch or TensorFlow.');
  }
  return config.mode==='pretrain' ? {...config,rank:0,base:''} : {...config};
}
