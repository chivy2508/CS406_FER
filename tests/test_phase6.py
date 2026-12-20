import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from explain.cam import positive_cam, compute_cam
from explain.plan import PAIRS, OUTCOMES, choose_cases, load_plan
from explain.render import overlay, render_sheet

class Phase6Tests(unittest.TestCase):
    def test_cam_formula(self):
        f=np.array([[[1,2],[3,4]],[[4,3],[2,1]]],dtype=np.float32)
        g=np.array([[[1,1],[3,3]],[[-1,-1],[-1,-1]]],dtype=np.float32)
        raw,cam,zero=positive_cam(f,g)
        np.testing.assert_array_equal(raw,[[0,1],[4,7]])
        np.testing.assert_allclose(cam,raw/7)
        self.assertFalse(zero)
    def test_zero_and_invalid(self):
        raw,cam,zero=positive_cam(np.ones((1,2,2)),-np.ones((1,2,2)))
        self.assertTrue(zero)
        self.assertFalse(cam.any())
        with self.assertRaises(FloatingPointError):positive_cam(np.array([[[np.nan]]]),np.ones((1,1,1)))
        with self.assertRaises(ValueError):positive_cam(np.ones((1,2,2)),np.ones((2,2,2)))
    def test_strata_selection(self):
        preds={}
        for a,b in PAIRS:
            preds[a]={str(i):{"true":0,"pred":x} for i,x in enumerate([0,1,0,1,0])}
            preds[b]={str(i):{"true":0,"pred":x} for i,x in enumerate([0,0,1,1,0])}
        cases,strata=choose_cases(preds)
        self.assertEqual(len(cases),12)
        self.assertEqual(len(strata),84)
        self.assertEqual(sum(s["candidate_count"] for s in strata),15)
        reversed_preds={mid:dict(reversed(list(p.items()))) for mid,p in preds.items()}
        self.assertEqual(choose_cases(reversed_preds),(cases,strata))
    def test_frozen_plan(self):
        p=load_plan()
        self.assertEqual(len(p["cases"]),83)
        self.assertEqual(len(p["strata"]),84)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"tampered.json"
            p["target"]="predicted_class"
            path.write_text(json.dumps(p))
            with self.assertRaises(ValueError):load_plan(path)
    def test_overlay_render(self):
        rgb=np.full((32,32,3),100,np.uint8)
        with tempfile.TemporaryDirectory() as d:
            np.testing.assert_array_equal(overlay(rgb,np.zeros((7,7))),rgb)
            c={"case_id":"fixture","emotion":"Fear","candidate_count":2}
            results={("fixture",m):{"cam":np.ones((7,7),np.float32),"replay_pred":2,"replay_target_probability":.8,
                         "prediction_match":True,"zero_cam":False} for m in PAIRS[0]}
            path=Path(d)/"sheet"
            render_sheet(path,PAIRS[0],{"both_correct":c},{"fixture":rgb},results,"Synthetic smoke check")
            self.assertTrue(path.with_suffix(".png").stat().st_size>0)
            self.assertTrue(path.with_suffix(".svg").stat().st_size>0)
    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch not installed")
    def test_torch_gradient(self):
        import torch
        from torch import nn
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention=nn.Identity()
                self.gap=nn.AdaptiveAvgPool2d(1)
                self.classifier=nn.Sequential(nn.Flatten(1),nn.Linear(2,7,bias=False))
                with torch.no_grad():
                    self.classifier[1].weight.zero_()
                    self.classifier[1].weight[2]=torch.tensor([4.,-4.])
            def extract_features(self,x):return x
            def forward(self,x):return self.classifier(self.gap(self.attention(self.extract_features(x))))
        model=Toy().eval().requires_grad_(False)
        x=torch.tensor([[[[1.,2.],[3.,4.]],[[4.,3.],[2.,1.]]]])
        raw,cam,zero,prob=compute_cam(model,x,2)
        np.testing.assert_allclose(raw,[[0,0],[1,3]])
        np.testing.assert_allclose(prob,model(x).softmax(1).numpy()[0])
        self.assertFalse(zero)

if __name__=="__main__":unittest.main()
