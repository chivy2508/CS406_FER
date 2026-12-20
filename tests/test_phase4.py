import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn import functional as F

from models.fer_model import FERModel
from training.engine import FocalLoss, train_epoch, make_scaler
from training.metrics import classification_metrics
from training.runner import execute_run, strictly_better
from training.checkpoints import atomic_json, load_torch
from training.protocol import digest, sha_file, read_selection, PIPELINES
from tools.select_preprocessing import create_selection


class DummyDataset(Dataset):
    def __init__(self, n, size=16):
        self.x = torch.randn(n,3,size,size,generator=torch.Generator().manual_seed(17))
        self.y = torch.arange(n) % 7
        self.epoch = 0
    def set_epoch(self, epoch): self.epoch = epoch
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.x[i],self.y[i]


def small_loaders(n=10, batch=4, size=16):
    return {split: DataLoader(DummyDataset(count,size),batch_size=batch,shuffle=(split=="train"),
                              generator=torch.Generator().manual_seed(42)) for split,count in (("train", n), ("val",7))}


def dummy_model(new):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        settings = {"channels":8,"stage2_unfreeze_last":1,
                    "head":{"hidden":8,"norm":"layer","activation":"gelu","dropout":.1},
                    "learning_rates":{"1":{"head":.02},"2":{"backbone":.01,"head":.02},
                                      "3":{"backbone":.01,"head":.02}}}
        return FERModel(nn.Sequential(nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.BatchNorm2d(8),nn.ReLU()),
                                      nn.Sequential(nn.Conv2d(8,8,3,padding=1),nn.BatchNorm2d(8),nn.ReLU())),
                        model_id="dummy", backbone_name="dummy", settings=settings, with_cbam=True,
                        cbam_config={"reduction":2,"spatial_kernel":3}, num_classes=7, weights_source="fixture")


def fixture_spec(epochs=(2,2,2)):
    return {"seed":42,"amp":False,"accumulation_steps":2,"training_settings":{
            "epochs_per_stage":list(epochs),"patience":5,"focal_gamma":1.5,"label_smoothing":.05,
            "weight_decay":.0001,"grad_clip_norm":1.0,"mixup_alpha":.2,"mixup_stages":[2,3]}}


class TrainingTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(2)

    def test_focal_gamma_zero(self):
        logits = torch.randn(5,7,requires_grad=True)
        targets = torch.tensor([0,1,2,3,4])
        torch.testing.assert_close(FocalLoss(0,.05)(logits,targets),F.cross_entropy(logits,targets,label_smoothing=.05,reduction="none"))

    def test_metrics_all_classes(self):
        m = classification_metrics([0,0],[0,0])
        self.assertAlmostEqual(m["macro_f1"],1/7)
        self.assertEqual(len(m["confusion_matrix"]),7)

    def test_accumulation_weighted_by_sample(self):
        states = []
        for batch, accum in ((2,2),(4,1)):
            torch.manual_seed(42)
            model = nn.Sequential(nn.Flatten(), nn.Linear(3*16*16,7))
            opt = torch.optim.SGD(model.parameters(),lr=.01)
            loader = DataLoader(DummyDataset(5),batch_size=batch,shuffle=True,generator=torch.Generator())
            train_epoch(model,loader,opt,make_scaler(False),FocalLoss(0,0),torch.device("cpu"),
                        seed=42,epoch=1,mixup_alpha=0,accumulation_steps=accum,grad_clip=1000,log_every=0)
            states.append(model.state_dict())
        for key,val in states[0].items():
            torch.testing.assert_close(val,states[1][key],rtol=1e-5,atol=1e-6)

    def test_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            spec = fixture_spec()
            a = execute_run(dummy_model,small_loaders(),spec,t/"a",torch.device("cpu"),log_every=0)
            self.assertIsNone(execute_run(dummy_model,small_loaders(),spec,t/"b",torch.device("cpu"),
                                          stop_after_epochs=3,log_every=0))
            b = execute_run(dummy_model,small_loaders(),spec,t/"b",torch.device("cpu"),resume=True,log_every=0)
            self.assertEqual(a["best_validation"],b["best_validation"])
            wa, wb = (load_torch(t/x/"latest.pt")["model"] for x in ("a","b"))
            for name in wa:
                torch.testing.assert_close(wa[name],wb[name],rtol=0,atol=0)
            self.assertEqual(b["epochs_completed"],6)

    def test_global_best_not_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            val = lambda score: {"accuracy":score,"macro_f1":score,"macro_precision":score,
                                 "macro_recall":score,"loss":1.0,"n":7,"per_class":[],"confusion_matrix":[]}
            with patch("training.runner.validate",side_effect=[val(.8),val(.5),val(.4)]):
                result = execute_run(dummy_model,small_loaders(),fixture_spec((1,1,1)),Path(t)/"x",
                                     torch.device("cpu"),log_every=0)
            self.assertEqual(result["best_validation"]["stage"],1)
            self.assertEqual(load_torch(Path(t)/"x"/"best.pt")["val"]["macro_f1"],.8)

    def test_selection_requires_four_completed_runs(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for i,pipeline in enumerate(PIPELINES):
                folder=root/"pilot"/f"{pipeline}_s42"
                folder.mkdir(parents=True)
                file=folder/"best.pt"; file.write_bytes(b"fixture")
                spec={"profile":"pilot","model":"M01","seed":42,"pipeline":pipeline,"pretrained":True,
                      "manifest_sha256":"fixture","experiment_fingerprint":"fixture"}
                val={"macro_f1":.5+i*.05,"accuracy":.7,"macro_precision":.5,"macro_recall":.5,"epoch":1}
                atomic_json(folder/"summary.json",{"status":"complete","spec":spec,"spec_sha256":digest(spec),
                            "best_checkpoint":"best.pt","best_checkpoint_sha256":sha_file(file),
                            "initial":{"sha":"same"},"best_validation":val,"epochs_completed":1})
            selection = create_selection(root,require_current_code=False)
            self.assertEqual(selection["selected_pipeline"],"P04")
            self.assertEqual(read_selection(root/"pilot_selection.json",manifest_hash="fixture",fingerprint="fixture"),selection)
            with self.assertRaises(FileExistsError): create_selection(root,require_current_code=False)

    def test_selection_rejects_incomplete(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileNotFoundError): create_selection(Path(t),require_current_code=False)

if __name__ == "__main__": unittest.main()
