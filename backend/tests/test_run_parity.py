"""No model required. Exercise timing, burst and parity evidence checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
import run_parity as parity


class Coverage(unittest.TestCase):
    def setUp(self):
        self.job=parity.schedule(65536,7,[3],1,0,["code"])[0]
        self.record=dict(engine="stock",depth=65536,final_depth=65543,kv="f16",allocated_context=66304,
                         committed=7,draft=3,cycles=3,proposed=6,accepted=4,rollbacks=1,
                         seconds=.6,verify_s=.48,draft_s=.1,aux_ms=215,overlap_ms=50,
                         prefill_ms=256000,ttft_ms=256001,vram_free=1000000000,ram_free=2000000000,
                         ids=list(range(8)),gaps_ms=[200,0,200,0,0,0,200],groups=[2,4,1],four_calls=0)
        self.log="""CPU model buffer size = 13118.05 MiB
CUDA0 model buffer size = 4688.27 MiB
CUDA0 KV buffer size = 5180.00 MiB
CUDA0 KV buffer size = 1200.00 MiB
flash_attn = enabled
FY_TARGET_END
FY_MTP arch=gemma4-assistant ctx_other=target shared_kv=1
FY_AUX_LOAD_END
FY_AUX_PROBE phase=before
FY_READY
FY_ROUND index=0 initial_depth=0 n=65536
FY_DECODE depth=65536 prefill=224.000
FY_AUX_PROBE phase=during
"""

    def test_bursts(self):
        parity.verify(self.record,self.job,"stock")
        self.assertEqual(self.record["p95_ms"],200)
        self.assertEqual(self.record["rate"],7/.6)
        self.assertNotIn("ids",self.record)
        self.assertEqual(self.record["acceptance"],4/6)

    def test_missing_work(self):
        for key,bad in (("overlap_ms",0),("seconds",.2),("draft",0),("accepted",5),
                        ("proposed",5),("groups",[4,3]),("rollbacks",0),("four_calls",10),
                        ("ids",[1]*7),("depth",65535),("final_depth",65544),("kv","q8"),
                        ("verify_s",.55),("draft_s",float("inf")),("ttft_ms",1),("prefill_ms",float("nan"))):
            with self.subTest(key=key),self.assertRaises(ValueError):
                parity.verify(dict(self.record,**{key:bad}),self.job,"stock")
        with self.assertRaises(ValueError):
            parity.verify(dict(self.record,engine="fyodor"),self.job,"zen")
        parity.verify(dict(self.record,engine="fyodor",four_calls=100),self.job,"zen")

    def test_log(self):
        parity.verify_log(self.log,0,self.job,"stock")
        for missing in ("FY_MTP","FY_READY","initial_depth=0","phase=before","phase=during",
                        "CUDA0 KV","flash_attn","ctx_other=target"):
            with self.subTest(missing=missing),self.assertRaises(ValueError):
                parity.verify_log(self.log.replace(missing,""),0,self.job,"stock")

    def test_plan(self):
        jobs=parity.schedule(65536,512,[3],5,1,parity.bench.CASES)
        self.assertEqual(len(jobs),18)
        self.assertEqual(sum(j["warmup"] for j in jobs),3)
        self.assertEqual(sum(j["outputs"] for j in jobs if not j["warmup"]),7680)

    def test_summary(self):
        parity.verify(self.record,self.job,"stock")
        rows=[dict(self.job,**self.record,valid=True) for _ in range(5)]
        rows.append(dict(rows[0],rate=200,warmup=True))
        data=dict(names=["code"],widths=[3],attempts=rows)
        result=parity.summarise(data)[0]
        self.assertEqual(result["valid"],5)
        self.assertEqual(result["max_rate"],7/.6)
        self.assertEqual(result["status"],"UNVERIFIED")


if __name__=="__main__":
    unittest.main()
