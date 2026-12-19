import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
import run_split as run
import qualify_decode as bench
import audit_split


class SplitTrials(unittest.TestCase):
    def setUp(self):
        self.config=run.plan_config("fork","host-ffn")
        self.log="""
llama_context: flash_attn            = enabled
load_tensors:          CPU model buffer size = 14220.55 MiB
load_tensors:        CUDA0 model buffer size =  4688.27 MiB
llama_kv_cache:      CUDA0 KV buffer size =  5180.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =  1200.00 MiB
sched_reserve:      CUDA0 compute buffer size =   326.14 MiB
"""
        self.expected={"ram":{"weights":int(14220.55*run.MIB),"kv":0},
                       "vram":{"weights":int(4688.27*run.MIB),"kv":6380*run.MIB}}
        self.row=dict(engine="llama-fyodor",execution="cuda-attn-cpu-ffn",kv="f16",
                      depth=65536,final_depth=66048,committed=512,ids=[1]*513,seconds=51.2,
                      gaps_ms=[100]*512,prefill_ms=655360,paged_heads=0,allocated_context=66304,
                      ubatch=512,gpu_layers=60,vram_free_before=14,vram_free_weights=9,vram_free_context=2,
                      device_weights_bytes=int(4688.27*run.MIB),device_kv_bytes=6380*run.MIB)

    def test_validate(self):
        run.validate(self.row,self.config,self.log,self.expected)
        self.assertEqual(self.row["rate"],10)
        self.assertNotIn("ids",self.row)
        self.assertEqual(self.row["buffer_mib"]["CUDA0_KV"],6380)
        self.assertEqual(self.row["prefill_rate"],100)

    def test_deny_unsupported(self):
        for bad in ("-1","0","61","blah","02"):
            with self.assertRaises(ValueError):
                run.plan_config("fork",bad)
        for key,value in (("gpu_layers",59),("allocated_context",66048),("device_kv_bytes",0),
                          ("vram_free_context",9),("device_weights_bytes",0),("ubatch",128),
                          ("committed",511),("depth",65535),("execution","cpu")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                run.validate({**self.row,key:value},self.config,self.log,self.expected)
        for log in (self.log.replace("enabled","disabled"),self.log.replace("5180","1234")):
            with self.assertRaises(ValueError):
                run.validate(copy.deepcopy(self.row),self.config,log,self.expected)

    def test_exact_tied_table_and_layered_kv(self):
        self.expected["tied_output_copy_bytes"]=1156055040
        for size,shared in (("14220.55",False),("13118.05",True)):
            row=copy.deepcopy(self.row)
            run.validate(row,self.config,self.log.replace("14220.55",size),self.expected)
            self.assertEqual(row["cpu_output_table_reused"],shared)
        with self.assertRaises(ValueError):
            run.validate(copy.deepcopy(self.row),self.config,self.log.replace("14220.55","13000.55"),self.expected)
        self.assertEqual(run.buffers("CPU KV buffer size = 2590.00 MiB\nCPU KV buffer size = 624.00 MiB")["CPU_KV"],3214)

    def test_predeclared_rounds(self):
        order=run.schedule(bench.CASES,1,5)
        self.assertEqual(len(order),18)
        self.assertEqual([name for r,name in order if r<0],list(bench.CASES))
        for name in bench.CASES:
            self.assertEqual([r for r,n in order if name==n],[-1,0,1,2,3,4])

    def test_retrieval_uses_first_answer_only(self):
        class Text:
            @staticmethod
            def decode(sequence):
                return sequence
        target="0123456789ab"
        sequences=[target+"<turn|>extra", "wrong<turn|>"+target, "extra "+target,
                   "wrong<eos>"+target, target+"<channel|>wrong"]
        score=audit_split.score_lookup(Text(),"Orchid-65536 inventory code: "+target,sequences)
        self.assertEqual(score["exact"],1)
        self.assertEqual(score["contains"],2)

    def test_resume_revalidates_driver_and_repeats_warmup(self):
        cfg=self.config
        rounds=run.schedule(["prose"],1,5)
        hardware=dict(os="Windows",cpu="CPU",logical_processors=6,dimms=[],
                      gpu_snapshot="GPU, 1, 16311, 9000")
        data=dict(mode="hardware",protocol="split-64k-v1",scope="primary",model_sha256="test",
                  build={},inputs=[],configs={"test":cfg},warmups=1,repetitions=5,sampler="greedy",
                  seed=42,sizes=[65536],outputs=512,lookahead=32,hardware=hardware,
                  schedule=rounds,started="start",limits={},placement=self.expected)
        with tempfile.TemporaryDirectory() as tmp, patch.object(run.monitor_split,"summary",return_value={"exited":False}):
            root=Path(tmp)
            out=root/"next"
            out.mkdir()
            (root/"manifest.json").write_text(json.dumps(data))
            log=self.log
            rows=[]
            for i,(r,name) in enumerate(rounds[:2]):
                log+=f"FY_ROUND index={i} initial_depth=0\n"
                (root/f"driver-{i:02d}.json").write_text(json.dumps(self.row))
                row=copy.deepcopy(self.row)
                run.validate(row,cfg,log,self.expected)
                rows.append(dict(row,config="test",name=name,round=r,size=65536,warmup=r<0,valid=True))
            log+="FY_ROUND index=2 initial_depth=0\nFY_PREFILL position=4096\n"
            (root/"run.log").write_text(log)
            (root/"attempts.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
            for bad in (dict(model_sha256="changed"),dict(build={"lib":"changed"}),
                        dict(hardware=dict(hardware,gpu_snapshot="GPU, 2, 16311, 9000"))):
                with self.assertRaises(ValueError):
                    run.resume(root,out,dict(data,**bad),cfg,self.expected,rounds)
            resumed=copy.deepcopy(data)
            actual=run.resume(root,out,resumed,cfg,self.expected,rounds)
            self.assertEqual(actual,[rounds[0],*rounds[2:]])
            self.assertEqual(resumed["attempts"],rows)
            self.assertEqual(resumed["previous_sessions"][0]["interrupted"]["last_prefill"],4096)
            (root/"driver-01.json").write_text(json.dumps(dict(self.row,ids=[2]*513)))
            with self.assertRaisesRegex(ValueError,"evidence mismatch"):
                run.resume(root,out,dict(data),cfg,self.expected,rounds)


if __name__=="__main__":
    unittest.main()
