"""Test packed training argument boundaries without requiring CUDA or a model."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training"))
from runner import arguments


class Options(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dest = Path(work.name)/"adapter.gguf"
        self.base = ["--backend","pytorch","--compute","cuda","--data","input.tsv",
                     "--output",str(self.dest),"--base","model.gguf","--mode","sft"]

    def test_defaults(self):
        dense = arguments(self.base)
        self.assertEqual((dense.rank,dense.context,dense.memory_mib,dense.device_memory_mib),(8,256,256,1024))
        packed = arguments(["--qlora"]+self.base)
        self.assertEqual((packed.rank,packed.context,packed.qlora_cpu_mib,packed.qlora_gpu_mib),
                         (4,96,12288,7168))
        self.assertEqual(arguments(self.base+["--qlora","--device-memory-mib","4096"]).qlora_gpu_mib,3072)

    def test_rejections(self):
        for options in (["--compute","cpu"], ["--backend","tensorflow"], ["--rank","0"],
                        ["--qlora-gpu-mib","12288"], ["--qlora-cpu-mib","-1"],
                        ["--mode","pretrain"], ["--checkpoint",str(self.dest)]):
            with self.subTest(options=options), self.assertRaises(ValueError):
                arguments(self.base+["--qlora"]+options)
        for options in (["--qlora-gpu-mib","1024"], ["--qlora-recompute","on"]):
            with self.assertRaises(ValueError):
                arguments(self.base+options)
        self.dest.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            arguments(self.base+["--qlora"])
        self.assertEqual(self.dest.read_bytes(),b"existing")


if __name__=="__main__":
    unittest.main()
