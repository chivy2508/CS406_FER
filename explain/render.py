"""Render paired attribution plots with fixed visual conventions."""
from pathlib import Path
import numpy as np
from PIL import Image
from .plan import PAIRS,OUTCOMES,ranking
from evaluation.guard import LABELS

GROUP_TITLES={"both_correct":"Both correct","cbam_improves":"CBAM corrects baseline",
              "cbam_regresses":"CBAM introduces error","both_wrong":"Both wrong"}

def overlay(rgb,cam):
    import matplotlib
    rgb=np.asarray(rgb,dtype=np.uint8)
    cam=np.asarray(cam,dtype=np.float32)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or cam.ndim!=2 or not np.isfinite(cam).all() or np.any((cam<0)|(cam>1.000001)):
        raise ValueError("Invalid image or CAM.")
    resized=np.asarray(Image.fromarray(cam).resize((rgb.shape[1],rgb.shape[0]),Image.Resampling.BILINEAR))
    resized=np.clip(resized,0,1)
    color=matplotlib.colormaps["turbo"](resized)[...,:3]
    alpha=.55*resized[...,None]
    final=np.rint(255*((1-alpha)*rgb.astype(np.float32)/255+alpha*color))
    return np.clip(final,0,255).astype(np.uint8)

def render_sheet(path,pair,cases,images,results, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    a,b=pair
    fig,axes=plt.subplots(4,3,figsize=(8.9,11.7),squeeze=False)
    for col,name in enumerate(("Input RGB",f"{a} — Baseline",f"{b} — CBAM")):axes[0,col].set_title(name,fontweight="bold",fontsize=12,pad=12)
    for i,group in enumerate(OUTCOMES):
        for ax in axes[i]:ax.set_xticks([]);ax.set_yticks([]);ax.spines[:].set_visible(False)
        axes[i,0].set_ylabel(GROUP_TITLES[group],fontsize=10,fontweight="medium",labelpad=10)
        c=cases.get(group)
        if c is None:
            axes[i,0].text(.5,.5,"No test sample\nin this stratum",ha="center",va="center",fontsize=10,transform=axes[i,0].transAxes)
            continue
        case_id=c["case_id"];rgb=images[case_id]
        axes[i,0].imshow(rgb)
        axes[i,0].set_xlabel(f"True: {c['emotion']} | n={c['candidate_count']}",fontsize=9)
        for j,mid in enumerate((a,b),1):
            r=results[(case_id,mid)]
            axes[i,j].imshow(overlay(rgb,r["cam"]))
            pred=LABELS[r["replay_pred"]];prob=r["replay_target_probability"]*100
            mark=" | REPLAY DIFF" if not r["prediction_match"] else ""
            note=" | zero CAM" if r["zero_cam"] else ""
            axes[i,j].set_xlabel(f"Pred: {pred}{mark}\nP(true): {prob:.1f}%{note}",fontsize=9)
    fig.suptitle(title,fontsize=15,fontweight="bold",y=.98)
    fig.text(.5,.947,"Ground-truth logit • last backbone map before attention • same input within row",ha="center",fontsize=9)
    fig.subplots_adjust(left=.11,right=.96,top=.89,bottom=.095,wspace=.12,hspace=.38)
    cax=fig.add_axes([.28,.042,.44,.012])
    colorbar=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap="turbo"),cax=cax,orientation="horizontal")
    colorbar.set_label("Within-map normalized positive attribution (not comparable in absolute magnitude)",fontsize=9)
    for ext in ("png","svg"):fig.savefig(Path(path).with_suffix("."+ext),dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def render_all(root,plan,images,results):
    root=Path(root)
    for a,b in PAIRS:
        pair=a+"_"+b
        folder=root/pair;folder.mkdir(parents=True,exist_ok=True)
        candidates=[c for c in plan["cases"] if c["pair"]==pair]
        for label in LABELS:
            selected={c["outcome"]:c for c in candidates if c["emotion"]==label}
            render_sheet(folder/label,(a,b),selected,images,results,f"{pair} — {label}")
        overview={g:min((c for c in candidates if c["outcome"]==g),key=lambda c:ranking("overview",c["case_id"])) for g in OUTCOMES if any(c["outcome"]==g for c in candidates)}
        render_sheet(folder/"overview",(a,b),overview,images,results,f"{pair} — Paired comparison")
