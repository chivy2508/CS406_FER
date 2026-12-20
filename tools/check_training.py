"""Synthetic M01 integration check: 3 stages, checkpoint + resume; no RAF-DB or ImageNet download."""
import tempfile
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

from models import build_model
from training.runner import execute_run


class SyntheticImages(Dataset):
    def __init__(self,n):
        self.x = torch.randn(n,3,64,64,generator=torch.Generator().manual_seed(77))
        self.y = torch.arange(n) % 7
        self.epoch = 0
    def set_epoch(self,epoch): self.epoch = epoch
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.x[i],self.y[i]


def main():
    torch.set_num_threads(2)
    # Small CPU regression test; validation scores here are meaningless synthetic labels.
    def loaders():
        return {s:DataLoader(SyntheticImages(n),batch_size=4,shuffle=(s=="train"),
                             generator=torch.Generator().manual_seed(42)) for s,n in [("train",8),("val",7)]}
    spec={"seed":42,"amp":False,"accumulation_steps":2,"training_settings":{
          "epochs_per_stage":[1,1,1],"patience":7,"focal_gamma":1.5,"label_smoothing":.05,
          "weight_decay":.0001,"grad_clip_norm":1.0,"mixup_alpha":.2,"mixup_stages":[2,3]}}
    def factory(new): return build_model("M01",pretrained=False,seed=42)
    with tempfile.TemporaryDirectory(prefix="fer_training_smoke_") as tmp:
        tmp=Path(tmp)/"M01_fixture"
        assert execute_run(factory,loaders(),spec,tmp,torch.device("cpu"),stop_after_epochs=1,log_every=0) is None
        summary=execute_run(factory,loaders(),spec,tmp,torch.device("cpu"),resume=True,log_every=0)
        assert summary["epochs_completed"]==3
    print("PASS: M01 synthetic 3-stage training and resume; no real-data accuracy produced.")

if __name__=="__main__": main()
