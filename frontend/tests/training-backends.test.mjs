import {test} from 'node:test';
import assert from 'node:assert/strict';
import {normalizeTraining, switchTrainer, hasTrainer, trainingArgs} from '../src/training-backends.js';

const installed={native:true,pytorch:true,tensorflow:true};
test('QLoRA is explicit and leaves GPU memory available for training',()=>{
  const options={backend:'pytorch',compute:'cuda',mode:'sft',rank:4,base:'frozen.gguf',output:'adapter.gguf',
    qlora:true,qloraGpuMib:9216,qloraCpuMib:12288,deviceMemoryMib:12288};
  assert.deepEqual(trainingArgs(options,installed,{}),options);
  for(const bad of [{compute:'cpu'},{mode:'pretrain'},{rank:0},{backend:'tensorflow'},
                    {qloraGpuMib:12288},{qloraCpuMib:-1}])
    assert.throws(()=>trainingArgs({...options,...bad},installed,{}));
  assert.equal(switchTrainer(options,'native',new Map()).qlora,false);
});
const fixture={mode:'sft',compute:'cuda',base:'base.gguf',data:'pairs.tsv',evalData:'eval.tsv',
  rank:16,output:'native.gguf',checkpoint:'saved.ckpt',resume:'prev.ckpt',metrics:'native.csv',steps:4};

test('old desktops keep native training, including CUDA and tuning modes',()=>{
  const old=normalizeTraining({...fixture});
  assert.equal(old.backend,'native');
  assert.equal(hasTrainer('native',null),true);
  assert.equal(hasTrainer('pytorch',null),false);
  assert.equal(hasTrainer('tensorflow',{native:true}),false);
  assert.equal(hasTrainer('typo',{typo:true}),false);
  assert.throws(()=>trainingArgs(old,installed,{cuda:false}),/CUDA/);
  assert.deepEqual(trainingArgs(old,installed,{cuda:true}),old);
});

test('each trainer retains its own run settings and checkpoint paths',()=>{
  const drafts=new Map(), native=normalizeTraining({...fixture});
  const torch=switchTrainer(native,'pytorch',drafts);
  for (const path of ['output','checkpoint','resume','metrics'])assert.equal(torch[path],'');
  for (const field of ['base','data','evalData','compute','mode','rank'])assert.equal(torch[field],native[field]);
  Object.assign(torch,{data:'examples.tsv',checkpoint:'torch.npz',output:'torch.gguf'});
  const tf=switchTrainer(torch,'tensorflow',drafts);
  assert.equal(tf.data,'examples.tsv');
  assert.equal(tf.output,'');
  assert.equal(tf.checkpoint,'');
  tf.output='tensorflow.gguf';
  tf.resume='torch.npz';
  assert.equal(trainingArgs(tf,installed,{}).resume,'torch.npz');
  assert.deepEqual(switchTrainer(tf,'pytorch',drafts),torch);
  assert.deepEqual(switchTrainer(torch,'native',drafts),{...fixture,backend:'native'});
});

test('Python trainers support all objectives with independent CUDA runtimes',()=>{
  for (const backend of ['tensorflow','pytorch']) {
    const config=normalizeTraining({...fixture,backend,
      output:'model.gguf',resume:'saved.npz',checkpoint:'next.npz',metrics:'output.csv'});
    for (const mode of ['pretrain','cpt','sft','dpo']) {
      for (const compute of ['cpu','cuda']) {
        for (const rank of [0,16]) {
          const job={...config,mode,compute,rank};
          const args=trainingArgs(job,installed,{cuda:false});
          assert.deepEqual(args,mode==='pretrain'?{...job,rank:0,base:''}:job);
        }
      }
    }
    assert.throws(()=>trainingArgs(config,{...installed,[backend]:false}),/unavailable/);
    for (const change of [{mode:'unknown'},{compute:'auto'},{base:' '},{output:'bad.npz'},{checkpoint:'wrong.ckpt'},{resume:'wrong.ckpt'}])
      assert.throws(()=>trainingArgs({...config,...change},installed,{cuda:true}));
  }
});
