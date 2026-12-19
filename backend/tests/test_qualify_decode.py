import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
import qualify_decode as bench


class TrialTests(unittest.TestCase):
    def test_dispatch_depth_and_wall_time(self):
        page = bench.configurations(32,False)["fork-paged"]
        row = dict(engine="llama-fyodor",execution="cpu-paged",kv="f16",depth=65536,
                   final_depth=66048,committed=512,ids=[1]*513,gaps_ms=[10]*512,
                   paged_heads=512,seconds=5.12)
        bench.verify(row,page,65536,512)
        self.assertEqual(row["rate"],100)
        for field,value in [("seconds",math.nan),("seconds",1.0),("depth",65535),
                            ("final_depth",66047),("committed",511),("ids",[]),
                            ("paged_heads",0),("kv","q4"),("engine","llama-stock")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.verify({**row,field:value},page,65536,512)

    def test_fixture_never_qualifies(self):
        data = dict(mode="fixture",sizes=[65536],selected_gate="UNVERIFIED",reference_gate="UNVERIFIED",
                    configs=bench.configurations(32,False),attempts=[])
        for name in bench.CASES:
            for _ in range(5):
                data["attempts"].append(dict(config="fork-paged",size=65536,name=name,valid=True,
                                             warmup=False,rate=1000,gaps_ms=[1]))
        bench.assess(data)
        self.assertTrue(all(row["status"]=="UNVERIFIED" for row in data["summary"]))
        data.update(mode="hardware",model_sha256=bench.OWNER)
        for row in data["attempts"]:
            if row["name"]=="code":
                row["rate"]=29
        bench.assess(data)
        self.assertEqual(data["selected_gate"],"FAIL")
        self.assertEqual(data["reference_gate"],"UNVERIFIED")

    def test_admission_errors_do_not_get_averaged_away(self):
        data = dict(mode="hardware",sizes=[65536],configs=bench.configurations(32,False),
                    attempts=[dict(config="fork-paged",name="code",size=65536,valid=False,error="OOM")])
        bench.assess(data)
        self.assertEqual(data["selected_gate"],"FAIL")
        self.assertTrue(any(row["reason"]=="OOM" for row in data["summary"]))


if __name__ == "__main__":
    unittest.main()
