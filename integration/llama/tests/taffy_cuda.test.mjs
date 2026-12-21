import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import test from 'node:test';
import {gpuTarget,probeCuda,supportsTarget} from '../taffy_cuda.mjs';

test('GPU capability comes from one visible device and exactly matches an nvcc target',()=>{
  for (const [report,arch] of [['12.0\r\n','120'],[' 8.9\n','89'],['7.5','75']]) {
    assert.deepEqual(gpuTarget(report),{enabled:true,arch});
    assert.ok(supportsTarget('sm_75\nsm_89\r\nsm_120\n',arch));
  }
  assert.equal(supportsTarget('sm_12 sm_120a sm_121','120'),false);
  assert.equal(supportsTarget('sm_90 sm_120','89'),false);
});

test('unsupported or ambiguous NVML device selection always has a reason to stay on CPU',()=>{
  for (const report of ['', 'N/A', '12.0;foo', '12.0\n12.0', '8.9\n7.5', '12.0.0']) {
    const choice = gpuTarget(report);
    assert.equal(choice.enabled,false);
    assert.ok(choice.reason);
  }
  for(const mask of ['', '-1','0','GPU-1234'])assert.equal(gpuTarget('12.0',mask).enabled,false);
});

test('probe is read-only, machine readable and supports a forced CPU install',()=>{
  const builder=join(import.meta.dirname,'..','build_taffy.mjs');
  const run=(...args)=>spawnSync(process.execPath,[builder,...args],{
    encoding:'utf8',env:{...process.env,CUDA_VISIBLE_DEVICES:'-1'},windowsHide:true,timeout:30000,
  });
  for(const mode of ['cpu','auto','cuda']){
    const p=run('--probe','--gpu',mode);
    assert.equal(p.status,0,p.stderr);
    const selection=JSON.parse(p.stdout);
    assert.equal(selection.enabled,false);
    assert.equal(selection.root,'');
    assert.ok(selection.reason);
  }
  assert.throws(()=>probeCuda('maybe'),/--gpu/);
  assert.notEqual(run('--gpu','cuda','--output','unused').status,0);
});
