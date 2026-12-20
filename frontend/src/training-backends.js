const modes=['pretrain','cpt','sft','dpo'], computes=['cpu','cuda'];
const activationPolicies=['auto','on','off'];
const newPaths={output:'',checkpoint:'',resume:'',metrics:''};
const uint32=n=>Number.isInteger(n) && n>=0 && n<=0xffffffff;

// Trainers predating the dedicated QLoRA check reported CUDA readiness only.
export function supportsQLoRA(devices) {
  return devices?.cuda===true && devices.qlora!==false;
}

// Older workspaces could leave a different trainer active. Prefer the saved
// native draft. Otherwise retain shared inputs without reusing its run files.
export function savedTraining({training,trainingDrafts}) {
  if (training?.backend && training.backend!=='native' && trainingDrafts?.native?.backend==='native')
    return trainingDrafts.native;
  return training;
}

export function normalizeTraining(config) {
  if (config.backend && config.backend!=='native') Object.assign(config,newPaths,{qlora:false,qloraRecompute:'auto'});
  config.backend='native';
  if (!modes.includes(config.mode)) config.mode='pretrain';
  if (!computes.includes(config.compute)) config.compute='cpu';
  if (!activationPolicies.includes(config.qloraRecompute)) config.qloraRecompute='auto';
  if (config.qlora && (config.compute!=='cuda' || config.mode==='pretrain')) setQLoRA(config,false);
  return config;
}

export function setQLoRA(config, enabled) {
  if (!!config.qlora===enabled) return;
  Object.assign(config,newPaths,{qlora:enabled});
  if (!enabled) return;
  config.compute='cuda';
  config.qloraRecompute??='auto';
  if (!config.rank) config.rank=4;
  if (config.deviceMemoryMib===1024) config.deviceMemoryMib=12288;
  if (config.memoryMib===256) config.memoryMib=4096;
  if (config.context===256) config.context=96;
  if (config.learningRate===.001) config.learningRate=.00003;
}

export function trainingArgs(config, devices) {
  if (config.backend!=='native') throw Error('Only Native Fyodor can start training.');
  if (!modes.includes(config.mode) || !computes.includes(config.compute)) throw Error('Unknown training mode or device.');
  if (devices?.[config.compute]!==true) throw Error(`Native ${config.compute.toUpperCase()} training is unavailable.`);
  if (!config.data?.trim()) throw Error('Select a training dataset.');
  if (config.mode!=='pretrain' && !config.base?.trim()) throw Error('Select a base model for this training mode.');
  if (!/\.gguf$/i.test(config.output)) throw Error('Choose a new .gguf output path.');
  if ([config.checkpoint,config.resume].some(path=>path && /\.npz$/i.test(path.trim())))
    throw Error('Use a native Fyodor checkpoint (.ckpt).');
  const inputs=[config.data,config.evalData,config.resume,config.mode==='pretrain'?'':config.base];
  const outputs=[config.output,config.checkpoint,config.metrics].filter(Boolean);
  if (new Set(outputs).size!==outputs.length || outputs.some(path=>inputs.includes(path)))
    throw Error('Choose a new, separate path for each output, checkpoint and metrics file.');
  if (config.qlora) {
    if (!supportsQLoRA(devices)) throw Error('QLoRA requires an SM 80 or newer CUDA GPU and cuBLAS.');
    if (config.compute!=='cuda' || config.mode==='pretrain' || !uint32(config.rank) || config.rank<1 || config.rank>256)
      throw Error('QLoRA needs CUDA, a base model and a LoRA rank from 1 to 256.');
    if (![config.qloraGpuMib,config.qloraCpuMib,config.deviceMemoryMib].every(uint32) ||
        config.qloraGpuMib<1 || config.qloraGpuMib>=config.deviceMemoryMib)
      throw Error('Set the frozen GPU cache to at least 1 MiB and below the total GPU budget.');
    if (!activationPolicies.includes(config.qloraRecompute)) throw Error('Choose whether to recompute activations.');
  }
  return config.mode==='pretrain' ? {...config,rank:0,base:''} : {...config};
}
