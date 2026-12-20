import {test} from 'node:test';
import assert from 'node:assert/strict';
import {savedTraining, normalizeTraining, setQLoRA, supportsQLoRA, trainingArgs} from '../src/training-backends.js';

const devices={cpu:true,cuda:true};
const fixture={backend:'native',mode:'sft',compute:'cuda',base:'base.gguf',data:'pairs.tsv',evalData:'eval.tsv',
  rank:16,output:'native.gguf',checkpoint:'saved.ckpt',resume:'prev.ckpt',metrics:'native.csv',steps:4};
const packed={...fixture,qlora:true,qloraRecompute:'on',qloraGpuMib:7168,qloraCpuMib:12288,deviceMemoryMib:12288};

test('native CPU and CUDA cover all objectives, with no base or LoRA in pretraining',()=>{
  for (const mode of ['pretrain','cpt','sft','dpo']) {
    for (const compute of ['cpu','cuda']) {
      for (const rank of [0,16]) {
        const config={...fixture,mode,compute,rank};
        const args=trainingArgs(config,devices);
        assert.deepEqual(args,mode==='pretrain'?{...config,rank:0,base:''}:config);
        assert.equal(config.rank,rank);
        assert.throws(()=>trainingArgs(config,{...devices,[compute]:false}),/unavailable/);
      }
    }
  }
  assert.throws(()=>trainingArgs(fixture,null),/unavailable/);
  for (const change of [{mode:'unknown'},{compute:'auto'},{base:' '},{data:''},{backend:'legacy'}])
    assert.throws(()=>trainingArgs({...fixture,...change},devices));
});

test('old workspaces prefer the native draft and never transfer incompatible paths',()=>{
  const old={...packed,backend:'legacy',checkpoint:'old.npz',resume:'oldest.npz',qloraRecompute:'off'};
  assert.deepEqual(savedTraining({training:old,trainingDrafts:{native:fixture}}),fixture);
  assert.deepEqual(savedTraining({training:fixture,trainingDrafts:{native:packed}}),fixture);
  const converted=normalizeTraining({...savedTraining({training:old})});
  assert.equal(converted.backend,'native');
  for (const field of ['output','resume','checkpoint','metrics'])assert.equal(converted[field],'');
  for (const field of ['data','evalData','mode','base','rank','compute'])assert.equal(converted[field],old[field]);
  assert.equal(converted.qlora,false);
  assert.equal(converted.qloraRecompute,'auto');
  const legacyNative=normalizeTraining({...fixture,backend:undefined});
  assert.equal(legacyNative.backend,'native');
  assert.equal(legacyNative.checkpoint,'saved.ckpt');
  assert.equal(legacyNative.qloraRecompute,'auto');
  for(const qloraRecompute of ['auto','on','off'])
    assert.deepEqual(normalizeTraining({...packed,qloraRecompute}),{...packed,qloraRecompute});
});

test('checkpoint and output paths stay native, distinct and separate from inputs',()=>{
  for (const change of [{output:'bad.npz'},{checkpoint:'wrong.npz'},{resume:'wrong.NPZ'},
    {output:fixture.base},{checkpoint:fixture.resume},{metrics:fixture.checkpoint},
    {checkpoint:fixture.data},{metrics:fixture.evalData}])
    assert.throws(()=>trainingArgs({...fixture,...change},devices));
  const valid={...fixture,checkpoint:'next run.ckpt',resume:'previous snapshot.ckpt'};
  assert.deepEqual(trainingArgs(valid,devices),valid);
});

test('QLoRA switches to CUDA, starts with a fresh output and keeps user overrides',()=>{
  const config=normalizeTraining({...fixture,compute:'cpu',rank:0,deviceMemoryMib:1024,
    memoryMib:256,learningRate:.001,context:256});
  setQLoRA(config,true);
  assert.deepEqual([config.compute,config.rank,config.deviceMemoryMib,config.memoryMib,config.context,
    config.learningRate,config.qloraRecompute],['cuda',4,12288,4096,96,.00003,'auto']);
  for (const field of ['output','resume','checkpoint','metrics'])assert.equal(config[field],'');
  const dense=normalizeTraining({...packed,compute:'cpu'});
  assert.equal(dense.qlora,false);
  assert.equal(dense.output,'');
  const custom={...config,qlora:false,deviceMemoryMib:8192,learningRate:.0001,rank:8,context:128};
  setQLoRA(custom,true);
  assert.deepEqual([custom.deviceMemoryMib,custom.learningRate,custom.rank,custom.context],[8192,.0001,8,128]);
});

test('QLoRA honors the device probe while legacy trainers fall back to CUDA readiness',()=>{
  for(const caps of [devices,{...devices,qlora:true}]){
    assert.equal(supportsQLoRA(caps),true);
    assert.deepEqual(trainingArgs(packed,caps),packed);
  }
  for(const caps of [null,{cpu:true,cuda:false},{cpu:true,cuda:false,qlora:true},{...devices,qlora:false}]){
    assert.equal(supportsQLoRA(caps),false);
    assert.throws(()=>trainingArgs(packed,caps),/unavailable|cuBLAS/);
  }
  assert.deepEqual(trainingArgs(fixture,{...devices,qlora:false}),fixture);
});

test('native QLoRA requires a base, valid cache budgets, rank and recompute policy',()=>{
  for(const mode of ['cpt','sft','dpo'])for(const qloraRecompute of ['auto','on','off']){
    const job={...packed,mode,qloraRecompute};
    assert.deepEqual(trainingArgs(job,devices),job);
  }
  for(const change of [{backend:'legacy'},{compute:'cpu'},{mode:'pretrain'},{base:''},
    {rank:0},{rank:1.5},{rank:257},{qloraGpuMib:12288},{qloraCpuMib:-1},{qloraCpuMib:1.5},
    {qloraGpuMib:0},{qloraCpuMib:0,qloraGpuMib:0},{deviceMemoryMib:2**32},{qloraRecompute:'invalid'}])
    assert.throws(()=>trainingArgs({...packed,...change},devices));
  for(const change of [{rank:256,qloraCpuMib:0},{rank:1,qloraGpuMib:1}])
    assert.deepEqual(trainingArgs({...packed,...change},devices),{...packed,...change});
});
