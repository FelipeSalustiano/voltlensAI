"""KS e PSI entre referência e produção (item 3 da Parte 2).

Uso:

    uv run --group monitoring python av2_parte2/drift_report.py
    uv run --group monitoring python av2_parte2/drift_report.py --input-var pixel_mean --output-var confidence \
        --extra-vars detected pixel_std --ks-threshold 0.10

Lê `results/drift/responses.csv` (gerado pelo submit_datasets.py) e, para
cada variável monitorada, aplica a regra do enunciado:

- contínua (reais, reais não negativos, inteiras com range > 100, como
  intensidade de pixel) → **distância de Kolmogorov–Smirnov** D;
- caso contrário → **Population Stability Index** (PSI).

Variáveis principais (escolhidas na Parte 1 a partir do log):

- entrada: `pixel_mean` — luminância média da imagem (0–255) → KS;
- saída: `confidence` — confiança da melhor caixa (0–1) → KS.

Complementos: `detected` (booleana → PSI), PSI por decis da referência
para as contínuas (como no painel da aula 008), o conjunto de **controle**
(mesma distribuição da referência, deve dar D baixo) e a quebra da produção
por condição de captura.

Saídas em results/drift/: drift_summary.json, drift_report.md e figuras.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (  # noqa: E402
    COLORS,
    DRIFT_DIR,
    KS_ALERT_D,
    PSI_BINS,
    PSI_SHIFT,
    PSI_STABLE,
    SET_LABELS,
    apply_plot_style,
    drift_for_variable,
    ecdf,
    ks_alert,
    ks_distance,
    to_jsonable,
)

VAR_LABELS = {
    "pixel_mean": "Luminância média da imagem (pixel_mean, 0–255)",
    "pixel_std": "Desvio-padrão da luminância (pixel_std)",
    "confidence": "Confiança da detecção (confidence, 0–1)",
    "detected": "Medidor detectado (detected)",
    "width": "Largura da imagem (px)",
    "height": "Altura da imagem (px)",
}
CONDITION_LABELS = {
    "normal": "normal",
    "pouca_luz": "pouca luz",
    "superexposicao": "superexposição",
    "desfoque_movimento": "desfoque de movimento",
    "compressao_whatsapp": "compressão (WhatsApp)",
    "inclinada": "inclinada",
}


def fmt(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def fmt_p(p: float) -> str:
    return "< 0,001" if p < 1e-3 else fmt(p)


def plot_continuous(df, var, ref_set, prod_set, ctrl_set, result, out: Path):
    ref = df.loc[df["set"] == ref_set, var].astype(float)
    prod = df.loc[df["set"] == prod_set, var].astype(float)
    ctrl = df.loc[df["set"] == ctrl_set, var].astype(float) if ctrl_set else None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    for values, key, lw, ls in [(ref, ref_set, 2, "-"), (prod, prod_set, 2, "-")] + (
        [(ctrl, ctrl_set, 1.2, "--")] if ctrl is not None and len(ctrl) else []
    ):
        x, y = ecdf(values)
        ax.step(np.r_[x[0], x], np.r_[0, y], where="post", color=COLORS[key], lw=lw, ls=ls,
                label=f"{SET_LABELS[key]} (n={len(values)})")
    ks = result["ks"]
    xm = ks["x_at_max"]
    ax.vlines(xm, ks["cdf_ref_at_max"], ks["cdf_prod_at_max"], color=COLORS["ink"], lw=2.5)
    ax.annotate(f"D = {fmt(ks['statistic'])}", (xm, (ks["cdf_ref_at_max"] + ks["cdf_prod_at_max"]) / 2),
                xytext=(10, 0), textcoords="offset points", fontsize=10, fontweight="bold", va="center")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("F(x) — fração ≤ x")
    ax.set_xlabel(VAR_LABELS.get(var, var))
    ax.set_title("CDFs empíricas e distância KS")
    ax.legend(loc="lower right" if var != "confidence" else "upper left")

    ax = axes[1]
    lo = min(ref.min(), prod.min())
    hi = max(ref.max(), prod.max())
    bins = np.linspace(lo, hi, 26)
    for values, key in [(ref, ref_set), (prod, prod_set)]:
        ax.hist(values, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=COLORS[key])
        ax.hist(values, bins=bins, density=True, histtype="step", lw=2, color=COLORS[key], label=SET_LABELS[key])
    ax.set_xlabel(VAR_LABELS.get(var, var))
    ax.set_ylabel("densidade")
    ax.set_title("Histogramas normalizados")
    ax.legend(loc="upper left" if var != "confidence" else "upper left")
    fig.suptitle(
        f"{VAR_LABELS.get(var, var)} — D = {fmt(ks['statistic'])}, valor-p {fmt_p(ks['p_value'])} → {result['alert']}",
        x=0.01, ha="left", fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_psi(result, ref_set, prod_set, out: Path):
    table = pd.DataFrame(result["psi_table"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(table))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, table["massa_ref"], w, color=COLORS[ref_set], label=SET_LABELS[ref_set])
    ax.bar(x + w / 2 + 0.01, table["massa_prod"], w, color=COLORS[prod_set], label=SET_LABELS[prod_set])
    for i, row in table.iterrows():
        ax.text(i - w / 2, row["massa_ref"] + 0.01, f"{row['massa_ref']:.1%}".replace(".", ","), ha="center", fontsize=8)
        ax.text(i + w / 2, row["massa_prod"] + 0.01, f"{row['massa_prod']:.1%}".replace(".", ","), ha="center", fontsize=8)
    names = {"True": "detectado", "False": "não detectado"}
    ax.set_xticks(x, [names.get(str(f), str(f)) for f in table["faixa"]])
    ax.set_ylabel("massa (fração)")
    ax.set_ylim(0, 1.12)
    ax.set_title(f"{VAR_LABELS.get(result['variable'], result['variable'])} — PSI = {fmt(result['psi'])} → {result['alert']}")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_by_condition(df, ref_set, prod_set, input_var, output_var, out: Path):
    prod = df[df["set"] == prod_set]
    ref = df[df["set"] == ref_set]
    order = [c for c in CONDITION_LABELS if c in set(prod["condition"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, var in zip(axes, (input_var, output_var)):
        groups = [ref[var].astype(float)] + [prod.loc[prod["condition"] == c, var].astype(float) for c in order]
        labels = [f"Referência (n={len(groups[0])})"] + [f"{CONDITION_LABELS[c]} (n={len(g)})" for c, g in zip(order, groups[1:])]
        pos = np.arange(len(groups))[::-1]
        bp = ax.boxplot(groups, positions=pos, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": COLORS["ink"], "lw": 2})
        for i, patch in enumerate(bp["boxes"]):
            color = COLORS[ref_set] if i == 0 else COLORS[prod_set]
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
            patch.set_edgecolor(color)
        for p, g, i in zip(pos, groups, range(len(groups))):
            ax.plot(g, p + rng.uniform(-0.18, 0.18, len(g)), "o", ms=3, alpha=0.6,
                    color=COLORS[ref_set] if i == 0 else COLORS[prod_set])
        ax.axvline(groups[0].median(), color=COLORS[ref_set], lw=1, ls="--")
        ax.set_yticks(pos, labels)
        ax.set_xlabel(VAR_LABELS.get(var, var))
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Entrada por condição de captura")
    axes[1].set_title("Saída por condição de captura")
    fig.text(0.01, -0.03, "Tracejado = mediana da referência. Caixas = Q1–Q3; pontos = imagens individuais.",
             fontsize=8, color=COLORS["ink_secondary"])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def by_condition_table(df, ref_set, prod_set, variables, threshold) -> pd.DataFrame:
    ref = df[df["set"] == ref_set]
    prod = df[df["set"] == prod_set]
    rows = []
    for c in [c for c in CONDITION_LABELS if c in set(prod["condition"])]:
        sub = prod[prod["condition"] == c]
        row = {"condição": CONDITION_LABELS[c], "n": len(sub)}
        for v in variables:
            ks = ks_distance(ref[v].astype(float), sub[v].astype(float))
            row[f"D {v}"] = ks["statistic"]
            row[f"D crítico {v}"] = ks["d_critical"]
            row[f"alerta {v}"] = ks_alert(ks["statistic"], ks["n_ref"], ks["n_prod"], threshold=threshold,
                                          d_crit=ks["d_critical"])
            row[f"mediana {v}"] = float(sub[v].astype(float).median())
        row["não detectados"] = int((~sub["detected"].astype(bool)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt(v) if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--responses", type=Path, default=DRIFT_DIR / "responses.csv")
    parser.add_argument("--reference", default="reference")
    parser.add_argument("--production", default="production")
    parser.add_argument("--control", default="control", help="conjunto de controle ('' para ignorar)")
    parser.add_argument("--input-var", default="pixel_mean")
    parser.add_argument("--output-var", default="confidence")
    parser.add_argument("--extra-vars", nargs="*", default=["detected", "pixel_std"])
    parser.add_argument("--ks-threshold", type=float, default=KS_ALERT_D)
    parser.add_argument("--psi-bins", type=int, default=PSI_BINS)
    parser.add_argument("--psi-stable", type=float, default=PSI_STABLE)
    parser.add_argument("--psi-shift", type=float, default=PSI_SHIFT)
    parser.add_argument("--out-dir", type=Path, default=DRIFT_DIR)
    args = parser.parse_args()

    df = pd.read_csv(args.responses)
    df = df[df["status_code"] == 200].copy()
    df["detected"] = df["detected"].astype(bool)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    apply_plot_style()

    ctrl = args.control if args.control and args.control in set(df["set"]) else None
    variables = [args.input_var, args.output_var] + [v for v in args.extra_vars if v not in (args.input_var, args.output_var)]
    kw = dict(psi_bins=args.psi_bins, ks_threshold=args.ks_threshold, psi_stable=args.psi_stable, psi_shift=args.psi_shift)

    comparisons = {"production": args.production}
    if ctrl:
        comparisons["control"] = ctrl
    summary = {
        "reference_set": args.reference,
        "roles": {args.input_var: "entrada (principal)", args.output_var: "saída (principal)"},
        "thresholds": {"ks_d": args.ks_threshold, "psi_stable": args.psi_stable, "psi_shift": args.psi_shift,
                       "psi_bins": args.psi_bins},
        "data_source": df.groupby("set")["source"].first().to_dict() if "source" in df else {},
        "comparisons": {},
    }
    ref_df = df[df["set"] == args.reference]
    for key, other in comparisons.items():
        oth = df[df["set"] == other]
        summary["comparisons"][key] = {
            v: drift_for_variable(v, ref_df[v], oth[v], **kw) for v in variables
        }

    cond = by_condition_table(df, args.reference, args.production, [args.input_var, args.output_var], args.ks_threshold)
    summary["by_condition"] = cond.to_dict(orient="records")
    lat = df.groupby("set")["client_latency_ms"].quantile([0.5, 0.95]).unstack()
    summary["latency_by_set"] = {s: {"p50": float(r[0.5]), "p95": float(r[0.95])} for s, r in lat.iterrows()}
    (args.out_dir / "drift_summary.json").write_text(json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    cond.to_csv(args.out_dir / "drift_by_condition.csv", index=False)

    # Figuras
    prod_res = summary["comparisons"]["production"]
    figs = []
    for v in variables:
        r = prod_res[v]
        path = args.out_dir / f"fig_drift_{v}.png"
        if r["kind"] == "continua":
            plot_continuous(df, v, args.reference, args.production, ctrl, r, path)
        else:
            plot_psi(r, args.reference, args.production, path)
        figs.append(path.name)
    plot_by_condition(df, args.reference, args.production, args.input_var, args.output_var,
                      args.out_dir / "fig_by_condition.png")
    figs.append("fig_by_condition.png")

    # Relatório
    L = ["# Relatório de drift — referência × produção", ""]
    n = df["set"].value_counts()
    L.append(f"Respostas HTTP 200: referência {n.get(args.reference, 0)}, produção {n.get(args.production, 0)}"
             + (f", controle {n.get(ctrl, 0)}" if ctrl else "") + ". "
             f"Fonte das variáveis: {', '.join(f'{SET_LABELS.get(k, k)} = {v}' for k, v in summary['data_source'].items())}.")
    L.append("")
    L.append(f"Limiares: KS alerta se D ≥ {fmt(args.ks_threshold, 2)}; PSI estável < {fmt(args.psi_stable, 2)}, "
             f"investigar até {fmt(args.psi_shift, 2)}, mudança forte acima. Mínimo de 8 observações por lado.")
    L.append("")
    notes = []
    for key, label in (("production", "Referência × Produção"), ("control", "Referência × Controle (sanidade)")):
        if key not in summary["comparisons"]:
            continue
        L.append(f"## {label}")
        L.append("")
        L.append("| Variável | Papel | Tipo (regra) | Métrica | Valor | valor-p | D crítico (α=5%) | Alerta | PSI por decis (compl.) | Mediana ref → outro |")
        L.append("|---|---|---|---|---:|---:|---:|---|---:|---|")
        for v in variables:
            r = summary["comparisons"][key][v]
            role = summary["roles"].get(v, "complementar")
            if r["primary_metric"] == "KS":
                ks = r["ks"]
                L.append(f"| `{v}` | {role} | contínua — {r['kind_reason']} | KS D | {fmt(ks['statistic'])} | "
                         f"{fmt_p(ks['p_value'])} | {fmt(ks['d_critical'])} | **{r['alert']}** | "
                         f"{fmt(r['psi'])} ({r['psi_alert']}) | {fmt(r['ref_median'], 2)} → {fmt(r['prod_median'], 2)} |")
            else:
                L.append(f"| `{v}` | {role} | discreta — {r['kind_reason']} | PSI | {fmt(r['psi'])} | — | — | "
                         f"**{r['alert']}** | — | {fmt(r['ref_median'], 2)} → {fmt(r['prod_median'], 2)} |")
                sens = r.get("psi_sensitivity", {})
                empty = any(row["n_ref"] == 0 or row["n_prod"] == 0 for row in r["psi_table"])
                if sens and empty and r["psi"] > 0:
                    notes.append(f"- `{v}` ({label.split(' (')[0]}): PSI com ε = 1e-6 = {fmt(r['psi'])}; "
                                 f"com ε = 1e-4 = {fmt(sens['eps_1e-4'])}; com Laplace (+0,5) = {fmt(sens['laplace_0.5'])}. "
                                 "Categoria ausente na referência faz o ε dominar o índice.")
        L.append("")
    L.append("Semáforo KS: ESTÁVEL se D < limiar; ATENÇÃO se D ≥ limiar mas D < D crítico (diferença compatível com "
             "ruído de amostragem para esse n); ALERTA se D ≥ limiar e D ≥ D crítico.")
    L.append("")
    if notes:
        L.append("Sensibilidade do PSI discreto à suavização:")
        L.append("")
        L += notes
        L.append("")
    L.append("## Produção quebrada por condição de captura (KS contra a referência inteira)")
    L.append("")
    L.append(md_table(cond))
    L.append("")
    L.append("## Latência por conjunto (cliente, ms)")
    L.append("")
    L.append("| Conjunto | p50 | p95 |")
    L.append("|---|---:|---:|")
    for s, r in summary["latency_by_set"].items():
        L.append(f"| {SET_LABELS.get(s, s)} | {fmt(r['p50'], 1)} | {fmt(r['p95'], 1)} |")
    L.append("")
    L.append("Figuras: " + ", ".join(f"`{f}`" for f in figs) + ".")
    (args.out_dir / "drift_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
