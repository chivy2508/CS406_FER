"""Training and validation loops with reproducible Mixup, AMP and sample-weighted accumulation."""
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .metrics import classification_metrics


class FocalLoss(nn.Module):
    """Per-example focal factor uses hard target probability; CE uses label smoothing."""
    def __init__(self, gamma=1.5, smoothing=.05):
        super().__init__()
        if gamma < 0 or not 0 <= smoothing < 1:
            raise ValueError("Invalid focal or smoothing parameter.")
        self.gamma, self.smoothing = gamma, smoothing

    def forward(self, logits, targets):
        logits = logits.float()
        log_prob = F.log_softmax(logits, dim=1)
        log_true = log_prob.gather(1, targets[:, None]).squeeze(1)
        ce = -(1 - self.smoothing) * log_true - self.smoothing * log_prob.mean(dim=1)
        return (1 - log_true.exp()).clamp_min(0).pow(self.gamma) * ce


def set_epoch_seed(seed, epoch, loader):
    value = seed + epoch * 1_000_003
    random.seed(value)
    np.random.seed(value % (2**32))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    loader.dataset.set_epoch(epoch)
    loader.generator.manual_seed(value + 733)


def make_scaler(enabled):
    return torch.amp.GradScaler("cuda", enabled=enabled)


def train_epoch(model, loader, optimizer, scaler, criterion, device, *, seed, epoch,
                mixup_alpha, accumulation_steps, grad_clip, amp=False, log_every=100):
    set_epoch_seed(seed, epoch, loader)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 991]))
    perm_generator = torch.Generator().manual_seed(seed + epoch * 97_409 + 313)
    total_loss = total_correct = total_n = pending_n = updates = 0
    start = time.perf_counter()
    for i, (images, labels) in enumerate(loader, 1):
        x, y = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        n = y.numel()
        if mixup_alpha > 0:
            lam = float(rng.beta(mixup_alpha, mixup_alpha))
            order = torch.randperm(n, generator=perm_generator).to(device)
            inp = x * lam + x[order] * (1 - lam)
            y2 = y[order]
        else:
            lam, inp, y2 = 1.0, x, y
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(inp)
            loss_sum = (lam * criterion(logits, y) + (1 - lam) * criterion(logits, y2)).sum()
        if not torch.isfinite(loss_sum):
            raise FloatingPointError("Nonfinite loss. Inspect data, precision and learning rate.")
        scaler.scale(loss_sum).backward()
        pending_n += n
        total_loss += loss_sum.detach().item()
        predicted = logits.detach().argmax(dim=1)
        total_correct += (lam * (predicted == y).sum().item() +
                          (1-lam) * (predicted == y2).sum().item())
        total_n += n
        if i % accumulation_steps == 0 or i == len(loader):
            scaler.unscale_(optimizer)
            params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            for p in params:
                p.grad.div_(pending_n)
            norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
            if not amp and not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient norm.")
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not amp or scaler.get_scale() >= previous_scale:
                updates += 1
            optimizer.zero_grad(set_to_none=True)
            pending_n = 0
        if log_every and i % log_every == 0:
            print(f"  batch {i}/{len(loader)}: loss={total_loss/total_n:.4f}", flush=True)
    if not total_n or not updates:
        raise RuntimeError("No successful optimizer update.")
    return {"train_loss": total_loss / total_n, "train_soft_accuracy": total_correct / total_n,
            "optimizer_updates": updates, "train_seconds": time.perf_counter()-start}


@torch.no_grad()
def validate(model, loader, criterion, device, amp=False):
    model.eval()
    y_true, y_pred = [], []
    total_loss = 0.0
    for images, labels in loader:
        x, y = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = criterion(logits, y).sum()
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite validation output.")
        total_loss += loss.item()
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    if not y_true:
        raise RuntimeError("Empty validation loader.")
    return {**classification_metrics(y_true, y_pred), "loss": total_loss / len(y_true)}
