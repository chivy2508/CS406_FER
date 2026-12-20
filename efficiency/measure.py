"""Count actual Conv2d/Linear multiply-accumulates; time only GPU forward."""
from collections import Counter
import math
import numpy as np

def conv2d_macs(output_elements,in_channels,groups,kernel_size):
    if min(output_elements,in_channels,groups,*kernel_size)<1 or in_channels%groups:
        raise ValueError("Invalid convolution dimensions.")
    return int(output_elements*(in_channels//groups)*math.prod(kernel_size))

def linear_macs(output_elements,in_features):
    if min(output_elements,in_features)<1:raise ValueError("Invalid linear dimensions.")
    return int(output_elements*in_features)

def count_macs(model,x):
    """Only Conv2d/Linear; shared layers count on every execution.
    Bias additions, normalization, pooling, activations, attention gates and
    elementwise ops are excluded. 2*MACs is a scoped FLOP approximation.
    """
    import torch
    from torch import nn
    if model.training or x.shape[0]!=1:raise ValueError("MAC counting requires eval and batch=1.")
    by_module=Counter();calls=Counter();handles=[]
    def hook(name):
        def calculate(m,inp,out):
            if isinstance(m,nn.Conv2d):
                n=conv2d_macs(out.numel(),m.in_channels,m.groups,m.kernel_size)
            else:n=linear_macs(out.numel(),m.in_features)
            by_module[name]+=n;calls[name]+=1
        return calculate
    for name,m in model.named_modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):
            handles.append(m.register_forward_hook(hook(name)))
    try:
        with torch.inference_mode():out=model(x)
        if out.shape!=(1,7) or not torch.isfinite(out).all():raise ValueError("Unexpected logits.")
    finally:
        for h in handles:h.remove()
    if not by_module:raise ValueError("No Conv2d/Linear work counted.")
    parts={k:sum(v for n,v in by_module.items() if n==k or n.startswith(k+".")) for k in ("backbone","attention","classifier")}
    if sum(parts.values())!=sum(by_module.values()):raise ValueError("Unrecognized MAC module.")
    return {"total":sum(by_module.values()),**parts,"calls":sum(calls.values()),
            "modules":[{"module":n,"calls":calls[n],"macs":by_module[n]} for n in sorted(by_module)]}

def summarize_times(times,batch):
    a=np.asarray(times,dtype=np.float64)
    if a.ndim!=1 or len(a)==0 or batch<1 or not np.isfinite(a).all() or (a<=0).any():
        raise ValueError("Invalid timing sample.")
    return {"n":int(len(a)),"mean_ms":float(a.mean()),"median_ms":float(np.median(a)),
            "p95_ms":float(np.percentile(a,95)),"std_ms":float(a.std(ddof=1)) if len(a)>1 else 0.,
            "images_per_second":float(1000*batch/a.mean())}

def measure_block(model,x,warmup,repetitions):
    """Preload every input on device; no preprocessing or transfers in timing.
    Use pair of CUDA events on same stream + synchronization per forward.
    """
    import torch
    if x.device.type!="cuda" or model.training or warmup<1 or repetitions<1:
        raise ValueError("Requires CUDA eval model, positive warmup/repetitions.")
    device=x.device
    with torch.inference_mode():
        for _ in range(warmup):out=model(x)
        torch.cuda.synchronize(device)
        if out.shape!=(len(x),7) or not torch.isfinite(out).all():
            raise ValueError("Invalid logits in warmup.")
        del out
        torch.cuda.synchronize(device)
        baseline=torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        times=[]
        # Prime event objects; exclude their initial setup.
        start.record();end.record();end.synchronize()
        for _ in range(repetitions):
            start.record()
            out=model(x)
            end.record()
            end.synchronize()
            times.append(float(start.elapsed_time(end)))
            del out
        peak=torch.cuda.max_memory_allocated(device)
    if peak<baseline:raise ValueError("Unexpected memory measurement.")
    summarize_times(times,len(x))
    return times,{"resident_allocated_bytes":int(baseline),"peak_allocated_bytes":int(peak),
                  "additional_peak_allocated_bytes":int(peak-baseline)}
