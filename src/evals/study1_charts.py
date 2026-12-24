"""Generate publication-quality figures for Study 1 under docs/studies/dense-retrieval/figures/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIG_DIR = Path("docs/studies/dense-retrieval/figures")
OUT_DIR = Path("outputs/study1")


def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })


def generate_all_figures(out_dir: Path = OUT_DIR, fig_dir: Path = FIG_DIR) -> list[Path]:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    p1 = json.loads((out_dir / "phase1_classical_results.json").read_text(encoding="utf-8"))
    nb1_p = out_dir / "nb1_dense_sparse_results.json"
    nb2_p = out_dir / "nb2_rerankers_hybrids_results.json"
    nb3_p = out_dir / "nb3_verifier_swap_results.json"
    ds_p = out_dir / "nb3_deepseek_verifier_swap_results.json"

    nb1 = json.loads(nb1_p.read_text(encoding="utf-8")) if nb1_p.exists() else None
    nb2 = json.loads(nb2_p.read_text(encoding="utf-8")) if nb2_p.exists() else None
    nb3 = json.loads(nb3_p.read_text(encoding="utf-8")) if nb3_p.exists() else None
    ds = json.loads(ds_p.read_text(encoding="utf-8")) if ds_p.exists() else None

    # Figure 1: Phase 1 Classical Decomposition Ladder (A0 -> B5) on Real D0, D1, D3 1C & Synthetic D4
    arms = [
        ("A0_incumbent", "A0 Incumbent"),
        ("A1_naive_tfidf", "A1 Naive TF-IDF"),
        ("A2_vanilla_bm25", "A2 Vanilla BM25"),
        ("A5_exact_only", "A5 Exact Only"),
        ("B1_repaired_incumbent_hw010", "B1 Repaired (hw=0.1)"),
        ("B2_bm25_plus", "B2 BM25+"),
        ("B3_word_char_tfidf", "B3 Word+Char TF-IDF"),
        ("B4_entity_figure", "B4 Entity/Figure"),
        ("B5_tuned_lexical_exact_cov", "B5 Tuned Lex+Exact"),
    ]
    labels = [lbl for _, lbl in arms]
    d0_ec = [p1["step_ladder_D0"][k]["ec_at_budget"] for k, _ in arms]
    d1_ec = [p1["step_ladder_D1"][k]["ec_at_budget"] for k, _ in arms]
    d3_ec = [p1["step_ladder_D3_mag7_1c"][k]["ec_at_budget"] for k, _ in arms]
    d4_ec = [p1["step_ladder_D4_synthetic"][k]["ec_at_budget"] for k, _ in arms]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(labels))
    w = 0.20
    ax.bar(x - 1.5 * w, d0_ec, w, label="D0 dev-v0 (Real, n=28 surv)", color="#1d4ed8")
    ax.bar(x - 0.5 * w, d1_ec, w, label="D1 pilot-24 (Real, n=21)", color="#0284c7")
    ax.bar(x + 0.5 * w, d3_ec, w, label="D3 MAG7 Item 1C (Real, n=12)", color="#059669")
    ax.bar(x + 1.5 * w, d4_ec, w, label="D4 Synthetic 12-Probe (n=120)", color="#d97706", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Evidence Containment @ 2,048 Tokens (EC@2,048)")
    ax.set_title("Phase 1 Classical Baseline Decomposition: A0 Incumbent to B5 Tuned Lexical")
    ax.axhline(0.95, color="#dc2626", linestyle="--", linewidth=1, label="Pre-registered 95% EC target")
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", frameon=True)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    f1 = fig_dir / "fig1_phase1_classical_ladder.png"
    plt.savefig(f1, bbox_inches="tight"); plt.close()
    generated.append(f1)

    # Figure 2: Tokenizer Truncation Audit across 2,315 Real Factors (MAG7 vs Multi-Sector S&P 500)
    if nb1 and nb1.get("truncation_audit"):
        ta = nb1["truncation_audit"]
        names = [r["model"].split("/")[-1] for r in ta]
        mag7_gt512 = [r["pct_gt_512_mag7"] for r in ta]
        sp500_gt512 = [r["pct_gt_512_sp500"] for r in ta]
        native_tr = [r["pct_truncated_at_native_ctx"] for r in ta]

        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        y = np.arange(len(names))
        h = 0.27
        ax.barh(y - h, mag7_gt512, h, label="MAG7 train >512 tok (%)", color="#2563eb")
        ax.barh(y, sp500_gt512, h, label="S&P 500 Multi-Sector >512 tok (%)", color="#0d9488")
        ax.barh(y + h, native_tr, h, label="Silent Truncation at Native Model Max Context (%)", color="#dc2626")
        ax.set_yticks(y); ax.set_yticklabels(names)
        ax.set_xlabel("Percentage of Extracted 10-K Risk Factors (%)")
        ax.set_title("DR-10 Exact Tokenizer Truncation Audit Across 2,315 Real 10-K Factors (MAG7 + 9 S&P 500 Firms)")
        ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        f2 = fig_dir / "fig2_tokenizer_truncation_audit.png"
        plt.savefig(f2, bbox_inches="tight"); plt.close()
        generated.append(f2)

    # Figure 3: Neural vs Tuned Lexical (B5) on Real D0, D3 MAG7 1C, D3 S&P 500 1C & Synthetic Paraphrase (H3, H4, H8, H12)
    if nb1 and nb1.get("models"):
        compare_rows = [
            ("B5 Tuned Lexical (CPU)", p1["step_ladder_D0"]["B5_tuned_lexical_exact_cov"]["ec_at_budget"],
             p1["step_ladder_D3_mag7_1c"]["B5_tuned_lexical_exact_cov"]["ec_at_budget"],
             p1["step_ladder_D3_sp500_1c"]["B5_tuned_lexical_exact_cov"]["ec_at_budget"],
             p1["step_ladder_D4_synthetic"]["B5_tuned_lexical_exact_cov"]["by_stratum"]["p09_full_paraphrase"]["ec_at_budget"]),
        ]
        for arm_key, mdata in nb1["models"].items():
            if "error" in mdata:
                continue
            compare_rows.append((
                arm_key,
                mdata["D0_dev_v0"]["ec_at_budget"],
                mdata["D3_cyber_1c"]["ec_at_budget"],
                mdata["D3_sp500_1c"]["ec_at_budget"],
                mdata["D4_synthetic"]["by_stratum"].get("p09_full_paraphrase", {}).get("ec_at_budget", 0.0),
            ))
        compare_rows.sort(key=lambda r: (r[1], r[3], r[4]))
        c_lbls = [r[0] for r in compare_rows]
        fig, axes = plt.subplots(1, 4, figsize=(17.5, 6.0), sharey=True)
        y = np.arange(len(c_lbls))
        axes[0].barh(y, [r[1] for r in compare_rows], color="#1d4ed8", alpha=0.85)
        axes[0].set_title("D0 dev-v0 Real (EC@2,048)"); axes[0].set_xlim(0, 1.05); axes[0].grid(axis="x", alpha=0.3)
        axes[1].barh(y, [r[2] for r in compare_rows], color="#059669", alpha=0.85)
        axes[1].set_title("D3 MAG7 1C Real (EC@2,048)"); axes[1].set_xlim(0, 1.05); axes[1].grid(axis="x", alpha=0.3)
        axes[2].barh(y, [r[3] for r in compare_rows], color="#0d9488", alpha=0.85)
        axes[2].set_title("D3 S&P 500 1C Real (n=28)"); axes[2].set_xlim(0, 1.05); axes[2].grid(axis="x", alpha=0.3)
        axes[3].barh(y, [r[4] for r in compare_rows], color="#d97706", alpha=0.85)
        axes[3].set_title("D4 Paraphrase p09 (H4)"); axes[3].set_xlim(0, 1.05); axes[3].grid(axis="x", alpha=0.3)
        axes[0].set_yticks(y); axes[0].set_yticklabels(c_lbls, fontsize=8.5)
        fig.suptitle("Phase 2 Neural Screening (19 Arms) vs. B5 Tuned Lexical Baseline", fontweight="bold", y=1.01)
        plt.tight_layout()
        f3 = fig_dir / "fig3_neural_vs_lexical_screening.png"
        plt.savefig(f3, bbox_inches="tight"); plt.close()
        generated.append(f3)

    # Figure 4: Granularity (H2) & Qwen3 Scale + MRL Dimension Curve (H12)
    if nb1 and nb1.get("granularity_sweep") and nb1.get("mrl_sweep"):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        budgets = [512, 1024, 2048, 4096]
        for gran, col in [("factor", "#dc2626"), ("paragraph", "#d97706"), ("sentence", "#2563eb"), ("sentence_context", "#059669")]:
            gkey = f"bge_m3_{gran}"
            if gkey in nb1["granularity_sweep"]:
                ys = [nb1["granularity_sweep"][gkey]["D4_synthetic"][f"B_{b}"]["ec_at_budget"] for b in budgets]
                axes[0].plot(budgets, ys, marker="o", linewidth=2, label=f"BGE-M3 {gran}", color=col)
        axes[0].set_xlabel("Evidence Token Budget (B)"); axes[0].set_ylabel("D4 Synthetic 12-Probe EC@B")
        axes[0].set_title("H2: Granularity Ablation Under Equal Token Budgets")
        axes[0].set_xticks(budgets); axes[0].set_ylim(0, 1.05); axes[0].legend(); axes[0].grid(alpha=0.3)

        for mk, col in [("C2_qwen3_0.6b", "#2563eb"), ("C3_qwen3_4b", "#7c3aed"), ("C4_qwen3_8b", "#059669")]:
            if mk in nb1["mrl_sweep"]:
                md = nb1["mrl_sweep"][mk]
                dims = sorted(int(d) for d in md)
                ys = [md[str(d)]["D0_ec"] for d in dims]
                axes[1].plot(dims, ys, marker="s", linewidth=2, label=mk, color=col)
        axes[1].set_xlabel("Embedding Dimension (Matryoshka MRL)"); axes[1].set_ylabel("D0 dev-v0 EC@2,048")
        axes[1].set_title("H12: Qwen3-Embedding 0.6B -> 4B -> 8B Scale & MRL Curve")
        axes[1].set_xscale("log", base=2); axes[1].set_ylim(0.5, 1.05); axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.tight_layout()
        f4 = fig_dir / "fig4_granularity_and_qwen3_scale_mrl.png"
        plt.savefig(f4, bbox_inches="tight"); plt.close()
        generated.append(f4)

    # Figure 5: Phase 3 Cross-Encoder Hybrids (G1-G5), Exhaustive F2/F3 Gate & Packing Ablation
    if nb2 and nb2.get("reranker_throughput"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        r_names = list(nb2["reranker_throughput"].keys())
        s2s = [nb2["reranker_throughput"][r]["sent_to_sent_short"]["pairs_per_sec"] for r in r_names]
        f2s = [nb2["reranker_throughput"][r]["factor_to_sent_med"]["pairs_per_sec"] for r in r_names]
        x = np.arange(len(r_names))
        axes[0].bar(x - 0.18, s2s, 0.35, label="Sentence -> Sentence", color="#2563eb")
        axes[0].bar(x + 0.18, f2s, 0.35, label="Factor -> Sentence (F2)", color="#059669")
        axes[0].axhline(87, color="#dc2626", linestyle="--", label="F2 viability threshold (87 p/s)")
        axes[0].set_xticks(x); axes[0].set_xticklabels([r.replace("F_", "") for r in r_names], rotation=18, ha="right")
        axes[0].set_ylabel("Warmed Pairs / Second"); axes[0].set_title("H9: Cross-Encoder Throughput & Exhaustive F2 Gate")
        axes[0].legend(fontsize=8.5); axes[0].grid(axis="y", alpha=0.3)

        if nb2.get("packing_ablation_g5"):
            strats = ["top_k", "mmr", "round_robin", "coverage"]
            d0_512 = [nb2["packing_ablation_g5"][f"{s}_B512"]["D0_ec"] for s in strats]
            s_512 = [nb2["packing_ablation_g5"][f"{s}_B512"]["D4_split_p02_ec"] for s in strats]
            s_1024 = [nb2["packing_ablation_g5"][f"{s}_B1024"]["D4_split_p02_ec"] for s in strats]
            x2 = np.arange(len(strats))
            w2 = 0.25
            axes[1].bar(x2 - w2, d0_512, w2, label="Real D0 dev-v0 @ B=512", color="#1d4ed8")
            axes[1].bar(x2, s_512, w2, label="D4 1:N Split p02 @ B=512", color="#d97706")
            axes[1].bar(x2 + w2, s_1024, w2, label="D4 1:N Split p02 @ B=1,024", color="#059669")
            axes[1].set_xticks(x2); axes[1].set_xticklabels(strats)
            axes[1].set_ylim(0, 1.24); axes[1].set_ylabel("Evidence Containment (EC@B)")
            axes[1].set_title("DR-12: Coverage-Aware Packing vs Top-k / MMR / Round-Robin (G5)")
            axes[1].legend(fontsize=8.2, loc="upper center", ncol=2, frameon=True); axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        f5 = fig_dir / "fig5_rerankers_f2_throughput_and_packing.png"
        plt.savefig(f5, bbox_inches="tight"); plt.close()
        generated.append(f5)

    # Figure 6: End-to-End Fixed-Verifier Swap (H10, H11, DR-02) — Open-Weight Colab GPU + DeepSeek API
    if nb3 or ds:
        conds = [
            "A0_incumbent", "B5_tuned_lexical", "G2_lex_rerank", "G4_hybrid_rerank",
            "G5_exact_hybrid_cov", "G5_plus_DR02_total_fallback", "A4_full_context", "gold_oracle", "incomplete_ablation",
        ]
        present = [c for c in conds if (nb3 and c in nb3["D0_dev_v0"]) or (ds and c in ds["D0_dev_v0"])]
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"wspace": 0.14})
        y = np.arange(len(present))
        if nb3 and ds:
            h = 0.36
            axes[0].barh(y - h/2, [nb3["D0_dev_v0"][c]["macro_f1"] for c in present], h, label=f"Open-Weight ({nb3['verifier_model'].split('/')[-1]})", color="#2563eb")
            axes[0].barh(y + h/2, [ds["D0_dev_v0"][c]["macro_f1"] for c in present], h, label=f"API ({ds['verifier_model']})", color="#059669")
        elif nb3:
            axes[0].barh(y, [nb3["D0_dev_v0"][c]["macro_f1"] for c in present], color="#2563eb", label=nb3["verifier_model"])
        else:
            axes[0].barh(y, [ds["D0_dev_v0"][c]["macro_f1"] for c in present], color="#059669", label=ds["verifier_model"])
        axes[0].set_yticks(y); axes[0].set_yticklabels(present, fontsize=8.5)
        axes[0].set_xlim(0, 1.05); axes[0].set_xlabel("D0 dev-v0 3-Class Macro-F1")
        axes[0].set_title("H10/H11: End-to-End Fixed-Verifier Macro-F1")
        axes[0].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True); axes[0].grid(axis="x", alpha=0.3)

        ref = ds or nb3
        tok_red = [(ref["D0_dev_v0"][c]["token_reduction_vs_a4"] or 0.0) * 100.0 for c in present]
        axes[1].barh(y, tok_red, color="#7c3aed", alpha=0.85)
        axes[1].axvline(50.0, color="#dc2626", linestyle="--", label="Pre-registered >=50% reduction gate (H11)")
        axes[1].set_yticks(y); axes[1].set_yticklabels(["" for _ in present])
        axes[1].set_xlabel("Actual Input Token Reduction vs. A4 Full Context (%)")
        axes[1].set_title("H11: Verifier Input Token Reduction vs. A4")
        axes[1].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=True); axes[1].grid(axis="x", alpha=0.3)
        plt.tight_layout()
        f6 = fig_dir / "fig6_end_to_end_verifier_swap.png"
        plt.savefig(f6, bbox_inches="tight"); plt.close()
        generated.append(f6)

    return generated


if __name__ == "__main__":
    figs = generate_all_figures()
    print("Generated figures:", [str(p) for p in figs])
