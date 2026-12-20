"""Generate tables and plots from actual held-out predictions/metrics."""
import csv
import json
from pathlib import Path
import numpy as np
from .guard import LABELS

METRICS=("accuracy","macro_f1","macro_precision","macro_recall")
IDS=[f"M{i:02}" for i in range(1,7)]
ARCH=("EfficientNet-B2","ConvNeXt-Tiny","ConvNeXt-Small")

def save_csv(path, rows):
    if not rows: raise ValueError("Empty report.")
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plot_and_tables(root, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root)
    rows=[]; per=[]; comparisons=[]
    for mid in IDS:
        r=records[mid]; t=r["test"];v=r["validation"]
        rows.append({"model":mid, "architecture":r["architecture"],"cbam":r["cbam"],"parameters":r["parameters"],"best_epoch":v["epoch"],
                     **{f"validation_{k}":v[k] for k in METRICS},**{f"test_{k}":t[k] for k in METRICS},
                     "test_samples":t["n"],"checkpoint_sha256":r["checkpoint_sha256"],"evaluation_seconds":r["evaluation_seconds"]})
        per.extend({"model":mid,"class":LABELS[x["label"]],**{k:x[k] for k in ("precision","recall","f1","support")}} for x in t["per_class"])
        cm=np.asarray(t["confusion_matrix"],dtype=int)
        save_csv(root/mid/"confusion_matrix_counts.csv",[
            {"true_class":label,**{p:int(cm[i,j]) for j,p in enumerate(LABELS)}} for i,label in enumerate(LABELS)])
    for arch,base,cb in zip(ARCH,IDS[::2],IDS[1::2]):
        a,b=records[base],records[cb]
        comparisons.append({"architecture":arch,"baseline":base,"cbam":cb,
            **{f"test_{m}_delta_pp":100*(b["test"][m]-a["test"][m]) for m in METRICS},
            **{f"validation_{m}_delta_pp":100*(b["validation"][m]-a["validation"][m]) for m in METRICS}})
    save_csv(root/"test_summary.csv",rows);save_csv(root/"test_per_class.csv",per);save_csv(root/"test_ablation.csv",comparisons)
    plt.rcParams.update({"font.size":10,"svg.fonttype":"none","axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False})
    def save(fig, path):
        for ext in ("png","svg"):fig.savefig(path.with_suffix("."+ext),dpi=210,bbox_inches="tight",facecolor="white")
        plt.close(fig)
    for mid in IDS:
        t=records[mid]["test"];cm=np.asarray(t["confusion_matrix"],dtype=float)
        norm=np.divide(cm,cm.sum(axis=1,keepdims=True),out=np.zeros_like(cm),where=cm.sum(axis=1,keepdims=True)!=0)*100
        fig,ax=plt.subplots(figsize=(7.6,6.4))
        im=ax.imshow(norm,cmap="Blues",vmin=0,vmax=100)
        ax.set_xticks(range(7),LABELS,rotation=35,ha="right");ax.set_yticks(range(7),LABELS)
        for i in range(7):
            for j in range(7):
                ax.text(j,i,f"{int(cm[i,j])}\n{norm[i,j]:.1f}%",ha="center",va="center",fontsize=8,color="white" if norm[i,j]>60 else "#15263B")
        ax.set_xlabel("Predicted class");ax.set_ylabel("True class");ax.set_title(f"{mid} | Test confusion matrix")
        fig.colorbar(im,ax=ax,label="Percentage of true class (%)",shrink=.83);fig.tight_layout()
        save(fig,root/mid/"confusion_matrix")
    # Baseline / CBAM grouped comparisons.
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.1))
    x=np.arange(3);w=.35
    for ax,metric,title in zip(axes,("accuracy","macro_f1"),("Test Accuracy","Test Macro F1")):
        for offset,items,color,label in [(-w/2,IDS[::2],"#6C9EC5","Baseline"),(w/2,IDS[1::2],"#1A507F","+ CBAM")]:
            bars=ax.bar(x+offset,[records[m]["test"][metric]*100 for m in items],width=w,color=color,label=label)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
        ax.set_xticks(x,ARCH,fontsize=9);ax.set_ylim(0,100);ax.set_ylabel("Percent (%)");ax.set_title(title);ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc="upper center",bbox_to_anchor=(.5,.92),frameon=False)
    fig.suptitle("RAF-DB | Held-out test set (3,068 images)",fontweight="bold");fig.tight_layout(rect=(0,0,1,.82));save(fig,root/"test_comparison")
    fig,ax=plt.subplots(figsize=(9,4.4))
    x=np.arange(6)
    for off,key,col,label in [(-.18,"validation","#91B6D5","Validation"),(.18,"test","#195480","Test")]:
        bars=ax.bar(x+off,[100*records[m][key]["macro_f1"] for m in IDS],width=.36,color=col,label=label)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
    ax.set_xticks(x,IDS);ax.set_ylim(0,100);ax.set_ylabel("Macro F1 (%)");ax.set_title("Validation and held-out test");ax.legend(frameon=False,loc="upper right");fig.tight_layout();save(fig,root/"validation_vs_test")
    a=np.array([[records[m]["test"]["per_class"][i]["f1"]*100 for m in IDS] for i in range(7)])
    fig,ax=plt.subplots(figsize=(8.4,5.1));im=ax.imshow(a,cmap="Blues",vmin=0,vmax=100,aspect="auto")
    ax.set_xticks(range(6),IDS);ax.set_yticks(range(7),LABELS)
    for i in range(7):
        for j in range(6):ax.text(j,i,f"{a[i,j]:.2f}",ha="center",va="center",fontsize=10,color="white" if a[i,j]>62 else "#14263B")
    ax.set_title("Test F1 by expression class (%)");fig.colorbar(im,ax=ax,label="F1 (%)");fig.tight_layout();save(fig,root/"test_per_class")
    d=a[:,1::2]-a[:,::2];lim=max(1,float(np.abs(d).max()))
    fig,ax=plt.subplots(figsize=(7.8,5.0));im=ax.imshow(d,cmap="RdBu",vmin=-lim,vmax=lim,aspect="auto")
    ax.set_xticks(range(3),ARCH,fontsize=9);ax.set_yticks(range(7),LABELS)
    for i in range(7):
        for j in range(3):ax.text(j,i,f"{d[i,j]:+.2f}",ha="center",va="center",color="white" if abs(d[i,j])>.6*lim else "#14263B")
    ax.set_title("Test F1 change after adding CBAM");fig.colorbar(im,ax=ax,label="Percentage points");fig.tight_layout();save(fig,root/"test_cbam_delta")
