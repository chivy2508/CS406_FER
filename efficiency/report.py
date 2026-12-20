"""Render measured cost/quality results and matched CBAM deltas."""
from pathlib import Path
import csv
import numpy as np
from .reference import PAIRS

def save_csv(path,rows):
    if not rows:raise ValueError("Empty output.")
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paired_deltas(rows):
    by={r["model"]:r for r in rows}
    if set(by)!={m for p in PAIRS for m in p} or len(rows)!=6:raise ValueError("Expected six models.")
    cols=("parameters","macs","checkpoint_bytes","b1_median_ms","b1_p95_ms","b16_images_per_second","b1_peak_mib","b16_peak_mib")
    out=[]
    for a,b in PAIRS:
        x,y=by[a],by[b]
        d={"pair":a+"_"+b,"architecture":x["architecture"],
           "accuracy_delta_pp":100*(y["test_accuracy"]-x["test_accuracy"]),
           "macro_f1_delta_pp":100*(y["test_macro_f1"]-x["test_macro_f1"])}
        for k in cols:
            if x[k]<=0:raise ValueError("Invalid baseline metric.")
            d[k+"_delta"]=y[k]-x[k];d[k+"_delta_pct"]=100*(y[k]-x[k])/x[k]
        out.append(d)
    return out

def plot_report(root,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    order=[m for pair in PAIRS for m in pair]
    by={r["model"]:r for r in rows};rows=[by[m] for m in order]
    colors=["#264F73","#48A39C"]*3
    labels=["M01","M02","M03","M04","M05","M06"]
    x=np.arange(6)
    def save(fig,name):
        for ext in ("png","svg"):fig.savefig(root/(name+"."+ext),dpi=180,bbox_inches="tight",facecolor="white")
        plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
    plots=[("parameters",1e6,"Parameters (M)"),("macs",1e9,"Conv/Linear MACs (G/image)"),("checkpoint_bytes",2**20,"Checkpoint size (MiB)"),("state_tensor_bytes",2**20,"Model state tensor storage (MiB)")]
    for ax,(key,factor,title) in zip(axs.flat,plots):
        vals=[r[key]/factor for r in rows]
        bars=ax.bar(x,vals,color=colors,width=.68)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
        ax.set_xticks(x,labels);ax.set_ylim(0,max(vals)*1.18);ax.set_ylabel(title);ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Architecture cost — batch 1, input 224×224",fontweight="bold")
    save(fig,"01_architecture_cost")
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    vals=[r["b1_median_ms"] for r in rows];tail=[r["b1_p95_ms"] for r in rows]
    ax=axs[0];bars=ax.bar(x,vals,color=colors,width=.68,label="Median")
    ax.scatter(x,tail,color="#202B38",s=25,label="P95",zorder=3)
    ax.bar_label(bars,fmt="%.2f",padding=2,fontsize=9)
    ax.set_ylim(0,max(max(tail),max(vals))*1.20);ax.set_ylabel("GPU forward (ms/image)");ax.legend(frameon=False)
    ax=axs[1];vals=[r["b16_images_per_second"] for r in rows]
    bars=ax.bar(x,vals,color=colors,width=.68);ax.bar_label(bars,fmt="%.1f",padding=2,fontsize=9)
    ax.set_ylim(0,max(vals)*1.16);ax.set_ylabel("Images/s (batch 16)")
    for ax in axs:
        ax.set_xticks(x,labels);ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("FP32 GPU-only timing — warmed up, on-device inputs",fontweight="bold")
    save(fig,"02_gpu_timing")
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    for ax,key,lbl in zip(axs,["test_accuracy","test_macro_f1"],["Official test Accuracy (%)","Official test Macro F1 (%)"]):
        for a,b in PAIRS:
            A,B=by[a],by[b]
            ax.annotate("",xy=(B["b1_median_ms"],100*B[key]),xytext=(A["b1_median_ms"],100*A[key]),
                        arrowprops={"arrowstyle":"->","color":"#A3ADB8","linewidth":1.3})
        for r,col in zip(rows,colors):
            xx=r["b1_median_ms"];yy=100*r[key]
            ax.scatter(xx,yy,s=70,color=col,marker="o" if not r["cbam"] else "s",zorder=3)
            ax.annotate(r["model"],(xx,yy),xytext=(4,5),textcoords="offset points",fontsize=9)
        ax.set_xlabel("Median GPU forward latency (ms, batch 1)")
        ax.set_ylabel(lbl);ax.grid(alpha=.2);ax.margins(x=.16,y=.16)
    fig.suptitle("Quality–latency trade-off (Phase 5 test metrics, Phase 7 measured timing)",fontweight="bold")
    save(fig,"03_quality_latency")
