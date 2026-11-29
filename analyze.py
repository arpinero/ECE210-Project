#!/usr/bin/env python3
"""
Aggregate results/*.json into tables and paper-ready figures.

  python analyze.py --results results --out figures

Outputs: summary.csv, markdown tables on stdout, and PNG/PDF figures
  fig_scaling.pdf      test PPL vs parameters (T=512), log-log with fitted slope
  fig_context.pdf      test PPL vs context length (Small)
  fig_pareto.pdf       energy per token vs PPL
  fig_sparsity.pdf     firing rate per spiking model (Small, T=512)
  fig_systems.pdf      step time and peak memory vs context length
  fig_ablation.pdf     second-order readout and complex frequency-init ablations
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_VARIANT = {"complex": "log", "secondorder": "dual"}
LABEL = {"transformer": "Transformer", "gru": "GRU", "stateleaky": "StateLeaky",
         "complex": "ComplexStateLeaky", "secondorder": "SecondOrderStateLeaky"}
ORDER = list(LABEL)
STYLE = {"transformer": ("tab:gray", "s"), "gru": ("tab:brown", "^"), "stateleaky": ("navy", "o"),
         "complex": ("teal", "D"), "secondorder": ("darkorange", "P")}


def load(results):
    rows = []
    for f in glob.glob(os.path.join(results, "*.json")):
        r = json.load(open(f))
        r.pop("history", None), r.pop("cfg", None)
        rows.append(r)
    df = pd.DataFrame(rows)
    df["variant"] = df["variant"].fillna("")
    df["is_default"] = df.apply(lambda r: r["variant"] in ("", DEFAULT_VARIANT.get(r["model"], "")), axis=1)
    return df


def agg(df, by):
    cols = ["test_ppl", "val_ppl", "params", "sparsity", "firing_rate", "energy_nJ_per_token", "step_ms", "peak_mem_MB"]
    g = df.groupby(by)[cols].agg(["mean", "std", "count"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def pm(m, s):
    return f"{m:.2f}" if pd.isna(s) else f"{m:.2f} ± {s:.2f}"


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.results)
    if df.empty:
        raise SystemExit("No results found.")
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    main_df = df[df.is_default]

    # ---- Table 1: scale sweep ----------------------------------------------
    sc = agg(main_df[main_df.seq_len == 512], ["model", "size"])
    print("\n## Model scale sweep (T=512), test PPL, mean ± std\n")
    sizes = [s for s in ("tiny", "small", "medium") if s in set(sc["size"])]
    print("| Model | " + " | ".join(sizes) + " |\n|---|" + "---|" * len(sizes))
    for m in ORDER:
        cells = []
        for s in sizes:
            r = sc[(sc.model == m) & (sc["size"] == s)]
            cells.append(pm(r.test_ppl_mean.iloc[0], r.test_ppl_std.iloc[0]) if len(r) else "-")
        print(f"| {LABEL[m]} | " + " | ".join(cells) + " |")

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    print("\nScaling slope d log(PPL) / d log(N):")
    for m in ORDER:
        r = sc[sc.model == m].sort_values("params_mean")
        if len(r) < 2:
            continue
        c, mk = STYLE[m]
        ax.errorbar(r.params_mean, r.test_ppl_mean, yerr=r.test_ppl_std.fillna(0), color=c, marker=mk, label=LABEL[m], capsize=2)
        slope = np.polyfit(np.log(r.params_mean), np.log(r.test_ppl_mean), 1)[0]
        print(f"  {LABEL[m]:24s} {slope:+.3f}")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("Parameters"), ax.set_ylabel("Test perplexity"), ax.legend(fontsize=6)
    save(fig, a.out, "fig_scaling")

    # ---- Table 2: context sweep (Small) ------------------------------------
    cx = agg(main_df[main_df["size"] == "small"], ["model", "seq_len"])
    Ts = sorted(cx.seq_len.unique())
    print("\n## Context sweep (Small), test PPL\n")
    print("| Model | " + " | ".join(f"T={t}" for t in Ts) + " |\n|---|" + "---|" * len(Ts))
    for m in ORDER:
        cells = []
        for t in Ts:
            r = cx[(cx.model == m) & (cx.seq_len == t)]
            cells.append(pm(r.test_ppl_mean.iloc[0], r.test_ppl_std.iloc[0]) if len(r) else "-")
        print(f"| {LABEL[m]} | " + " | ".join(cells) + " |")

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for m in ORDER:
        r = cx[cx.model == m].sort_values("seq_len")
        if len(r):
            c, mk = STYLE[m]
            ax.errorbar(r.seq_len, r.test_ppl_mean, yerr=r.test_ppl_std.fillna(0), color=c, marker=mk, label=LABEL[m], capsize=2)
    ax.set_xscale("log", base=2), ax.set_xlabel("Context length T"), ax.set_ylabel("Test perplexity"), ax.legend(fontsize=6)
    save(fig, a.out, "fig_context")

    # ---- Energy / sparsity ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for m in ORDER:
        r = sc[sc.model == m]
        if len(r):
            c, mk = STYLE[m]
            ax.scatter(r.energy_nJ_per_token_mean, r.test_ppl_mean, color=c, marker=mk, label=LABEL[m])
    ax.set_xlabel("Estimated energy per token (nJ)"), ax.set_ylabel("Test perplexity"), ax.legend(fontsize=6)
    ax.set_xscale("log"), ax.set_yscale("log")
    save(fig, a.out, "fig_pareto")

    sp = agg(main_df[(main_df["size"] == "small") & (main_df.seq_len == 512) & main_df.model.isin(
        ["stateleaky", "complex", "secondorder"])], ["model"])
    print("\n## Small, T=512: sparsity and energy\n")
    print("| Model | PPL | Firing rate r | Sparsity S | Energy nJ/token |\n|---|---|---|---|---|")
    for m in ORDER:
        r = agg(main_df[(main_df["size"] == "small") & (main_df.seq_len == 512) & (main_df.model == m)], ["model"])
        if len(r):
            r = r.iloc[0]
            fr = "-" if pd.isna(r.firing_rate_mean) else f"{r.firing_rate_mean:.3f}"
            sps = "-" if pd.isna(r.sparsity_mean) else f"{r.sparsity_mean:.3f}"
            print(f"| {LABEL[m]} | {r.test_ppl_mean:.2f} | {fr} | {sps} | {r.energy_nJ_per_token_mean:.0f} |")
    if len(sp):
        fig, ax = plt.subplots(figsize=(3.6, 3.0))
        ax.bar([LABEL[m][:12] for m in sp.model], sp.firing_rate_mean, color=[STYLE[m][0] for m in sp.model])
        ax.set_ylabel("Firing rate r"), plt.setp(ax.get_xticklabels(), rotation=20, fontsize=7)
        save(fig, a.out, "fig_sparsity")

    # ---- Systems profile -----------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for m in ORDER:
        r = cx[cx.model == m].sort_values("seq_len")
        if len(r):
            c, mk = STYLE[m]
            axs[0].plot(r.seq_len, r.step_ms_mean, color=c, marker=mk, label=LABEL[m])
            axs[1].plot(r.seq_len, r.peak_mem_MB_mean, color=c, marker=mk)
    for ax_, yl in zip(axs, ("Train step time (ms)", "Peak GPU memory (MB)")):
        ax_.set_xscale("log", base=2), ax_.set_xlabel("Context length T"), ax_.set_ylabel(yl)
    axs[0].legend(fontsize=6)
    save(fig, a.out, "fig_systems")

    # ---- Ablations -------------------------------------------------------------
    ab = agg(df[(df["size"] == "small") & df.model.isin(["secondorder", "complex"])], ["model", "variant", "seq_len"])
    if len(ab):
        print("\n## Ablations (Small), test PPL\n")
        print("| Model | Variant | T | Test PPL | Sparsity |\n|---|---|---|---|---|")
        for _, r in ab.sort_values(["model", "seq_len", "variant"]).iterrows():
            print(f"| {LABEL[r.model]} | {r.variant} | {r.seq_len} | {pm(r.test_ppl_mean, r.test_ppl_std)} | {r.sparsity_mean:.3f} |")
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        labels = [f"{r.model[:4]}-{r.variant}\nT={r.seq_len}" for _, r in ab.iterrows()]
        ax.bar(range(len(ab)), ab.test_ppl_mean, yerr=ab.test_ppl_std.fillna(0), capsize=2,
               color=[STYLE[m][0] for m in ab.model])
        ax.set_xticks(range(len(ab)), labels, rotation=60, fontsize=6), ax.set_ylabel("Test perplexity")
        save(fig, a.out, "fig_ablation")
    print(f"\nFigures and summary.csv written to {a.out}/")


if __name__ == "__main__":
    main()
