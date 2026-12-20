import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from efficiency.measure import conv2d_macs,linear_macs,count_macs,summarize_times,measure_block
from efficiency.reference import load_benchmark_reference
from efficiency.report import paired_deltas,plot_report

def toy():
    import torch
    from torch import nn
    class Shared(nn.Module):
        def __init__(self):
            super().__init__();self.shared=nn.Conv2d(2,2,1,bias=False)
        def forward(self,x):return self.shared(x)+self.shared(x)
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=nn.Conv2d(2,2,3,padding=1,groups=2,bias=False)
            self.attention=Shared()
            self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(2,7))
        def forward(self,x):return self.classifier(self.attention(self.backbone(x)))
    return Toy().eval()

class Phase7Tests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(conv2d_macs(32,2,2,(3,3)),288)
        self.assertEqual(conv2d_macs(32,2,1,(1,1)),64)
        self.assertEqual(linear_macs(7,2),14)
        with self.assertRaises(ValueError):conv2d_macs(32,3,2,(3,3))
    def test_timing_stats(self):
        r=summarize_times([1,2,3,4,5],16)
        self.assertEqual(r["median_ms"],3.)
        self.assertAlmostEqual(r["p95_ms"],4.8)
        self.assertAlmostEqual(r["images_per_second"],16000/3)
        for bad in ([],[0],[float("nan")],[-2]):
            with self.assertRaises(ValueError):summarize_times(bad,1)
    def test_reference_lock(self):
        ref=load_benchmark_reference()
        self.assertEqual(ref["test_n"],3068)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";ref["models"]["M01"]["test_accuracy"]=.99
            p.write_text(json.dumps(ref))
            with self.assertRaises(ValueError):load_benchmark_reference(p)
    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch not installed")
    def test_hooks_shared_and_grouped(self):
        import torch
        m=toy()
        r=count_macs(m,torch.ones(1,2,4,4))
        self.assertEqual(r["backbone"],288)
        self.assertEqual(r["attention"],128)
        self.assertEqual(r["classifier"],14)
        self.assertEqual(r["total"],430)
        self.assertEqual(r["calls"],4)
        self.assertEqual(count_macs(m,torch.ones(1,2,4,4)),r)
        self.assertFalse(any(x._forward_hooks for x in m.modules()))
    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch not installed")
    def test_gpu_timing(self):
        import torch
        if not torch.cuda.is_available():self.skipTest("CUDA not available")
        m=toy().cuda()
        x=torch.ones(16,2,4,4,device="cuda")
        times,mem=measure_block(m,x,2,3)
        self.assertEqual(len(times),3)
        self.assertTrue(all(t>0 for t in times))
        self.assertGreaterEqual(mem["peak_allocated_bytes"],mem["resident_allocated_bytes"])
    def test_report_fixture(self):
        lock=load_benchmark_reference()
        rows=[]
        for i,(mid,r) in enumerate(lock["models"].items(),1):
            rows.append({"model":mid,**r,"macs":10000*i,"checkpoint_bytes":r["parameters"]*4,
                         "state_tensor_bytes":r["parameters"]*4,"b1_median_ms":i,"b1_p95_ms":i*1.2,
                         "b16_images_per_second":200/i,"b1_peak_mib":i+1,"b16_peak_mib":i+2})
        d=paired_deltas(rows)
        self.assertEqual(len(d),3)
        self.assertAlmostEqual(d[0]["accuracy_delta_pp"],100*(rows[1]["test_accuracy"]-rows[0]["test_accuracy"]))
        with tempfile.TemporaryDirectory() as directory:
            plot_report(directory,rows)
            self.assertEqual(len(list(Path(directory).glob("*.png"))),3)
            self.assertEqual(len(list(Path(directory).glob("*.svg"))),3)

if __name__=="__main__":unittest.main()
