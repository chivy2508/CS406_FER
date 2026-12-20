"""Plot actual train/validation history; no synthetic results embedded."""
import argparse
import csv
import json
from pathlib import Path

def plot_run(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run=Path(run)
    with (run/"history.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError("History is empty.")
    spec=json.loads((run/"run_spec.json").read_text())
    x=[int(r["epoch"]) for r in rows]
    stages=[int(r["stage"]) for r in rows]
    best=max(rows,key=lambda r:float(r["val_macro_f1"]))
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.3))
    for key,label,color in [("train_loss","Training focal loss","#7a9cc2"),("val_loss","Validation focal loss","#214e78")]:
        axes[0].plot(x,[float(r[key]) for r in rows],label=label,color=color)
    axes[0].set_ylabel("Loss"); axes[0].set_title("Learning curve")
    for key,label,color in [("val_accuracy","Accuracy","#477ba6"),("val_macro_f1","Macro F1","#3b866b")]:
        axes[1].plot(x,[100*float(r[key]) for r in rows],label=label,color=color)
    axes[1].scatter([int(best["epoch"])],[100*float(best["val_macro_f1"])],color="#b95149",zorder=5,label="Best Macro F1")
    axes[1].set_ylabel("Validation (%)"); axes[1].set_ylim(0,105); axes[1].set_title("Validation classification")
    for ax in axes:
        for i in range(1,len(stages)):
            if stages[i]!=stages[i-1]: ax.axvline(x[i]-.5,color="#888888",ls="--",lw=.8)
        ax.set_xlabel("Global epoch"); ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"{spec.get('model','Fixture')} / {spec.get('pipeline','Fixture')} / seed {spec['seed']}",
                 fontweight="bold")
    fig.tight_layout()
    for ext in ("png","svg"): fig.savefig(run/f"learning_curves.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--run",type=Path,required=True)
    args=p.parse_args(); plot_run(args.run); print(f"PASS: {args.run}/learning_curves.png and .svg")

if __name__=="__main__": main()
