"""Analyze actual RAF-DB training images, without fitting a model or touching the test images."""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
import platform

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.manifest import EMOTIONS, SPLITS, read_manifest, read_rgb
from src.preprocessing import PIPELINES, ImageProcessor, augment, load_config

COLORS = ("#24476B", "#74A3CB", "#C88051", "#3C866D")
TITLES = ("P01 RGB", "P02 Grayscale", "P03 Gray + CLAHE", "P04 LAB + CLAHE")


def save_figure(fig, path):
    for suffix in ("png", "svg"):
        fig.savefig(path.with_suffix("." + suffix), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(manifest, out, samples_per_class=20, seed=42):
    if samples_per_class < 1 or seed < 0:
        raise ValueError("Invalid sample count/seed.")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty. Choose --out results/preprocessing_v2.")
    out.mkdir(parents=True, exist_ok=True)
    settings = load_config()
    rng = np.random.default_rng(seed)
    train = manifest.split("train")
    selected = []
    for i in range(7):
        items = [s for s in train if s.label == i]
        # Use unique decoded images for visual/quality analysis (no train duplicate bias).
        items = list({s.pixel_sha256: s for s in items}.values())
        n = min(samples_per_class, len(items))
        selected.extend(items[j] for j in rng.choice(len(items), n, replace=False))
    write_csv(out / "analysis_samples.csv", [{"path": s.path, "emotion": s.emotion,
              "sha256": s.sha256, "pixel_sha256": s.pixel_sha256} for s in selected])
    counts = Counter((s.split, s.emotion) for s in manifest.samples)
    dist = [{"emotion": e, **{s: counts[s, e] for s in SPLITS}} for e in EMOTIONS]
    write_csv(out / "distribution.csv", dist)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    for ax, split, color in zip(axes, SPLITS, COLORS):
        vals = [counts[split, e] for e in EMOTIONS]
        bars = ax.barh(EMOTIONS, vals, color=color)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.24)
        ax.set_title(f"{split.capitalize()} (n={sum(vals):,})")
        ax.set_xlabel("Images")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("RAF-DB class distribution — frozen manifest", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out / "01_class_distribution")

    processors = {p: ImageProcessor(p, settings) for p in PIPELINES}
    # Warm up same paths; timings exclude disk decoding, plots and metrics.
    first = read_rgb(manifest, selected[0], verify=True)
    for proc in processors.values():
        proc(first)
    by_class = {}
    histograms = {p: np.zeros(256, dtype=np.int64) for p in PIPELINES}
    records = []
    for sample in selected:
        original = read_rgb(manifest, sample, verify=True)
        # Rotate execution order to reduce position-related timing bias.
        order = rng.permutation(PIPELINES)
        processed = {}
        for pipeline in order:
            p = str(pipeline)
            start = time.perf_counter_ns()
            rgb = processors[p](original)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            hist = np.bincount(gray.ravel(), minlength=256)
            histograms[p] += hist
            probabilities = hist[hist > 0] / gray.size
            records.append({"path": sample.path, "emotion": sample.emotion, "pipeline": p,
                            "mean_intensity": float(gray.mean()), "std_intensity": float(gray.std()),
                            "entropy_bits": float(-np.sum(probabilities * np.log2(probabilities))),
                            "preprocess_ms": elapsed})
            processed[p] = rgb
        if sample.emotion not in by_class:
            by_class[sample.emotion] = (original.copy(), processed)
    write_csv(out / "image_metrics.csv", records)
    summary = []
    for p in PIPELINES:
        rows = [r for r in records if r["pipeline"] == p]
        summary.append({"pipeline": p, "n": len(rows),
                        **{f"avg_{metric}": float(np.mean([r[metric] for r in rows]))
                           for metric in ("mean_intensity", "std_intensity", "entropy_bits", "preprocess_ms")},
                        "median_preprocess_ms": float(np.median([r["preprocess_ms"] for r in rows]))})
    write_csv(out / "pipeline_summary.csv", summary)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(7, 5, figsize=(10.4, 13.6))
    for row, e in enumerate(EMOTIONS):
        original, images = by_class[e]
        for col, image in enumerate([original] + [images[p] for p in PIPELINES]):
            axes[row, col].imshow(image)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for sp in axes[row, col].spines.values():
                sp.set_visible(False)
            if row == 0:
                axes[row, col].set_title((("Original",) + TITLES)[col],
                                         fontweight="bold", fontsize=10)
        axes[row, 0].set_ylabel(e, rotation=0, labelpad=22, va="center", fontsize=10)
    fig.suptitle("Same RAF-DB images — four preprocessing pipelines (train only)", fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.02, top=0.94, wspace=0.08, hspace=0.12)
    save_figure(fig, out / "02_preprocessing_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, p, title, color in zip(axes.ravel(), PIPELINES, TITLES, COLORS):
        hist = histograms[p]
        ax.plot(np.arange(256), hist / hist.sum(), color=color, lw=1.4)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(0, 255)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Grayscale intensity after preprocessing (0–255)")
    fig.supylabel("Pixel fraction per intensity")
    fig.suptitle("Intensity histograms — identical sampled training images", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out / "03_intensity_histograms")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, title in zip(axes,
        ("avg_mean_intensity", "avg_std_intensity", "avg_entropy_bits"),
        ("Mean intensity (0–255)", "Intensity std (0–255)", "Entropy (bits)")):
        vals = [s[metric] for s in summary]
        bars = ax.bar(PIPELINES, vals, color=COLORS)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_ylim(0, max(vals) * 1.18 + 1e-6)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Image statistics — descriptive, not recognition accuracy", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out / "04_image_statistics")

    # Show identical augmentation parameters across pipelines on one image per emotion.
    fig, axes = plt.subplots(7, 4, figsize=(8.5, 13.4))
    for row, e in enumerate(EMOTIONS):
        _, images = by_class[e]
        for col, p in enumerate(PIPELINES):
            rgb = augment(images[p], np.random.default_rng(np.random.SeedSequence([seed, row])),
                          settings["augmentation"])
            ax = axes[row, col]
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(TITLES[col], fontweight="bold", fontsize=10)
        axes[row, 0].set_ylabel(e, rotation=0, labelpad=26, va="center", fontsize=10)
    fig.suptitle("Train-only augmentation — matched random seeds", fontweight="bold")
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.02, top=0.94, wspace=0.08, hspace=0.12)
    save_figure(fig, out / "05_augmentation_examples")

    metadata = {"manifest_sha256": manifest.sha256, "source_split": "train",
                "sample_seed": seed, "sample_count": len(selected), "samples_per_class_requested": samples_per_class,
                "sample_counts": dict(Counter(s.emotion for s in selected)), "config": settings,
                "opencv": cv2.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "timing_note": "single-run CPU preprocess latency; excludes image decoding, augmentation and normalization; not model inference latency",
                "interpretation": "Image statistics cannot determine the winning pipeline. Select using validation Macro F1."}
    (out / "analysis.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/RAF-DB"))
    parser.add_argument("--manifest", type=Path, default=Path("results/data/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/preprocessing"))
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = read_manifest(args.root, args.manifest)
    meta = analyze(manifest, args.out, args.samples_per_class, args.seed)
    print(json.dumps(meta, indent=2))
    print(f"PASS: actual preprocessing analysis saved in {args.out}")


if __name__ == "__main__":
    main()
