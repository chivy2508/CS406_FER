"""Grad-CAM from a common pre-attention feature tensor."""
import numpy as np

def positive_cam(features, gradients):
    features,gradients=np.asarray(features,dtype=np.float32),np.asarray(gradients,dtype=np.float32)
    if features.ndim!=3 or features.shape!=gradients.shape or min(features.shape)<1:
        raise ValueError("Expected matching CHW features and gradients.")
    if not np.isfinite(features).all() or not np.isfinite(gradients).all():raise FloatingPointError("Nonfinite Grad-CAM input.")
    weights=gradients.mean(axis=(1,2),dtype=np.float32)
    raw=np.maximum((features*weights[:,None,None]).sum(axis=0,dtype=np.float32),0)
    if not np.isfinite(raw).all():raise FloatingPointError("Nonfinite Grad-CAM output.")
    maximum=float(raw.max());zero=maximum<=0
    normalized=np.zeros_like(raw) if zero else raw/maximum
    return raw,normalized,zero

def compute_cam(model, x, target):
    """Extract last backbone features without storing its graph. Differentiate the
    ground-truth class logit through all downstream modules (including CBAM).
    This is equivalent to differentiating the logit w.r.t. that layer activation.
    """
    import torch
    if model.training:raise ValueError("Grad-CAM requires eval mode.")
    with torch.no_grad():
        features=model.extract_features(x)
    with torch.enable_grad():
        features=features.detach().requires_grad_(True)
        logits=model.classifier(model.gap(model.attention(features)))
        if logits.shape!=(1,7) or not torch.isfinite(logits).all():raise ValueError("Invalid logits.")
        gradient=torch.autograd.grad(logits[0,target],features,retain_graph=False,create_graph=False)[0]
    feat=features.detach().cpu().numpy()[0];grad=gradient.detach().cpu().numpy()[0]
    raw,normalized,zero=positive_cam(feat,grad)
    prob=logits.detach().float().softmax(1).cpu().numpy()[0]
    if not np.isfinite(prob).all():raise FloatingPointError("Invalid Grad-CAM probabilities.")
    return raw,normalized,zero,prob
