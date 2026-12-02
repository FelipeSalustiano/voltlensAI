"""Relatório não paramétrico do tempo de resposta (item 1 da Parte 2).

Uso:

    uv run --group monitoring python av2_parte2/latency_report.py
    uv run --group monitoring python av2_parte2/latency_report.py --sla-ms 400 --sla-percentile 95

Lê todos os `results/latency/latency_raw_*.csv` (ou os arquivos passados em
`--inputs`), descarta o aquecimento e as respostas com erro, e produz:

- `latency_summary.json` — estatísticas por cenário (n, mín., quartis,
  p50/p90/p95/p99 com IC 95% bootstrap, máx., IQR, MAD, outliers de Tukey);
- `latency_report.md` — tabela e leitura automática dos números;
- `fig_box_violin.png` — boxplot e violino da latência (cliente × servidor);
- `fig_scenarios.png` — boxplot e violino comparando cenários, com a linha do SLA;
- `fig_ecdf.png` — função de distribuição empírica com p50/p90/p95/p99;
- `fig_series.png` — latência pedido a pedido (estabilidade ao longo do teste).

Só estatística não paramétrica: nada supõe normalidade. A média aparece
apenas como referência, porque é sensível à cauda.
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

from common import COLORS, LATENCY_DIR, apply_plot_style, latency_summary, sla_check, to_jsonable  # noqa: E402

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
PCT_STYLE = {50: ":", 90: "-.", 95: "--", 99: (0, (1, 3))}


def load(inputs: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in inputs]
    df = pd.concat(frames, ignore_index=True)
    return df


def scenario_label(s: str) -> str:
    if s == "seq":
        return "Sequencial (1 cliente)"
    if s.startswith("conc"):
        return f"Concorrente ({s[4:]} clientes)"
    return s


def violin(ax, data, labels, colors, sla=None, pcts=(90, 95, 99)):
    parts = ax.violinplot(data, vert=False, showextrema=False, widths=0.8)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.35)
    for i, (values, color) in enumerate(zip(data, colors), start=1):
        q1, med, q3 = np.percentile(values, [25, 50, 75])
        ax.hlines(i, q1, q3, color=color, lw=5)
        ax.plot(med, i, "o", color="white", mec=color, mew=2, ms=7, zorder=3)
        for p in pcts:
            style = PCT_STYLE[p]
            v = np.percentile(values, p)
            ax.vlines(v, i - 0.32, i + 0.32, color=COLORS["ink"], lw=1.2, linestyles=style)
            ax.text(v, i + 0.36, f"p{p}", ha="center", va="bottom", fontsize=7, color=COLORS["ink_secondary"])
    ax.set_yticks(range(1, len(labels) + 1), labels)
    if sla:
        ax.axvline(sla, color=COLORS["critical"], lw=1.5)
        ax.text(sla, 0.55, f" SLA {sla:.0f} ms", color=COLORS["critical"], fontsize=8, va="center")


def boxplot(ax, data, labels, colors, sla=None):
    bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": COLORS["ink"], "markersize": 5},
                    flierprops={"marker": "o", "markersize": 3, "alpha": 0.6, "markeredgecolor": COLORS["ink_secondary"]},
                    medianprops={"color": COLORS["ink"], "lw": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)
        patch.set_edgecolor(color)
    ax.set_yticks(range(1, len(labels) + 1), labels)
    if sla:
        ax.axvline(sla, color=COLORS["critical"], lw=1.5)


def fmt(v: float) -> str:
    return f"{v:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="*", type=Path, default=None, help="CSVs do latency_benchmark.py")
    parser.add_argument("--sla-ms", type=float, default=400.0, help="limite do SLA em ms (padrão: %(default)s)")
    parser.add_argument("--sla-percentile", type=int, default=95, choices=[50, 90, 95, 99])
    parser.add_argument("--out-dir", type=Path, default=LATENCY_DIR)
    args = parser.parse_args()

    inputs = args.inputs or sorted(LATENCY_DIR.glob("latency_raw_*.csv"))
    if not inputs:
        raise SystemExit("Nenhum CSV encontrado. Rode antes o latency_benchmark.py.")
    df = load(inputs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    apply_plot_style()

    measured = df[~df["warmup"].astype(bool)]
    ok = measured[measured["status_code"] == 200]
    scenarios = [s for s in ["seq"] + sorted(set(ok["scenario"]) - {"seq"}) if s in set(ok["scenario"])]

    summary = {"sla": {"limit_ms": args.sla_ms, "percentile": args.sla_percentile}, "scenarios": {}}
    for s in scenarios:
        sub = ok[ok["scenario"] == s]
        tot = measured[measured["scenario"] == s]
        entry = {
            "label": scenario_label(s),
            "requests_measured": int(len(tot)),
            "http_200": int(len(sub)),
            "errors": int(len(tot) - len(sub)),
            "client": latency_summary(sub["latency_ms"]),
        }
        entry["sla_client"] = sla_check(entry["client"], args.sla_ms, args.sla_percentile)
        if "server_latency_ms" in sub and sub["server_latency_ms"].notna().all():
            entry["server"] = latency_summary(sub["server_latency_ms"])
            entry["overhead_ms_median"] = float((sub["latency_ms"] - sub["server_latency_ms"]).median())
        summary["scenarios"][s] = entry
    (args.out_dir / "latency_summary.json").write_text(
        json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---------------- Figura 1: boxplot + violino do cenário principal ----------------
    main_s = scenarios[0]
    sub = ok[ok["scenario"] == main_s]
    data, labels, colors = [sub["latency_ms"].to_numpy()], ["Cliente\n(ida e volta)"], [SERIES_COLORS[0]]
    if "server" in summary["scenarios"][main_s]:
        data.append(sub["server_latency_ms"].to_numpy())
        labels.append("Servidor\n(dentro do predict)")
        colors.append(SERIES_COLORS[2])
    data, labels, colors = data[::-1], labels[::-1], colors[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True)
    boxplot(axes[0], data, labels, colors)
    axes[0].set_title(f"Boxplot — {scenario_label(main_s)}, n = {len(sub)}")
    violin(axes[1], data, labels, colors)
    axes[1].set_title("Gráfico de violino com p90 / p95 / p99")
    for ax in axes:
        ax.set_xlabel("Tempo de resposta (ms)")
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    fig.text(0.01, -0.04, "Caixa = Q1–Q3; linha = mediana; losango = média; pontos = além de 1,5·IQR (Tukey). "
             "No violino, a barra grossa é o IQR e o círculo branco é a mediana.",
             fontsize=8, color=COLORS["ink_secondary"])
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_box_violin.png")
    plt.close(fig)

    # ---------------- Figura 2: cenários lado a lado, com SLA ----------------
    if len(scenarios) > 1:
        data = [ok.loc[ok["scenario"] == s, "latency_ms"].to_numpy() for s in scenarios][::-1]
        labels = [scenario_label(s).replace(" (", "\n(") for s in scenarios][::-1]
        colors = [SERIES_COLORS[i] for i in range(len(scenarios))][::-1]
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True)
        boxplot(axes[0], data, labels, colors, sla=args.sla_ms)
        axes[0].set_title("Boxplot por cenário de carga")
        violin(axes[1], data, labels, colors, sla=args.sla_ms, pcts=(args.sla_percentile,))
        axes[1].set_title(f"Violino por cenário (traço = p{args.sla_percentile}; vermelho = SLA)")
        axes[1].set_yticklabels([])
        for ax in axes:
            ax.set_xlabel("Tempo de resposta no cliente (ms)")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, max(args.sla_ms * 1.1, max(d.max() for d in data) * 1.05))
        fig.tight_layout()
        fig.savefig(args.out_dir / "fig_scenarios.png")
        plt.close(fig)

    # ---------------- Figura 3: ECDF ----------------
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, s in enumerate(scenarios):
        x = np.sort(ok.loc[ok["scenario"] == s, "latency_ms"].to_numpy())
        y = np.arange(1, x.size + 1) / x.size
        ax.step(x, y, where="post", color=SERIES_COLORS[i], label=scenario_label(s))
        for p in (50, 90, 95, 99):
            v = np.percentile(x, p)
            ax.plot(v, p / 100, "o", color=SERIES_COLORS[i], mec="white", mew=1.5, ms=7, zorder=3)
            ax.annotate(f"p{p} {v:.0f}", (v, p / 100), xytext=(6, -10 if p == 50 else -4),
                        textcoords="offset points", fontsize=8, color=COLORS["ink"])
    ax.axvline(args.sla_ms, color=COLORS["critical"], lw=1.5)
    ax.text(args.sla_ms, 0.03, f" SLA {args.sla_ms:.0f} ms", color=COLORS["critical"], fontsize=8)
    ax.axhline(args.sla_percentile / 100, color=COLORS["axis"], lw=1, ls="--")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=0)
    ax.set_xlabel("Tempo de resposta no cliente (ms)")
    ax.set_ylabel("Fração dos pedidos ≤ x")
    ax.set_title("Distribuição empírica acumulada (ECDF) do tempo de resposta")
    ax.legend(loc="upper center")
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_ecdf.png")
    plt.close(fig)

    # ---------------- Figura 4: série pedido a pedido ----------------
    seq_df = measured[measured["scenario"] == main_s].sort_values("seq")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(seq_df["seq"], seq_df["latency_ms"], color=SERIES_COLORS[0], lw=1, label="Cliente")
    if "server_latency_ms" in seq_df and seq_df["server_latency_ms"].notna().all():
        ax.plot(seq_df["seq"], seq_df["server_latency_ms"], color=SERIES_COLORS[2], lw=1, label="Servidor")
    p95 = summary["scenarios"][main_s]["client"]["p95"]
    ax.axhline(p95, color=COLORS["ink"], lw=1, ls="--")
    ax.text(seq_df["seq"].min(), p95 + 2, f"p95 = {p95:.0f} ms", va="bottom", ha="left", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xlabel("Número do pedido")
    ax.set_ylabel("ms")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Latência pedido a pedido — {scenario_label(main_s)}")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_series.png")
    plt.close(fig)

    # ---------------- Relatório markdown ----------------
    lines = ["# Relatório de latência — `POST /predict`", ""]
    lines.append(f"Fonte: {', '.join(p.name for p in inputs)}. Aquecimento e respostas com erro excluídos. "
                 "Percentis por interpolação linear (numpy, tipo 7 de Hyndman & Fan); IC 95% por bootstrap (2.000 reamostragens).")
    lines.append("")
    header = "| Estatística (ms) | " + " | ".join(summary["scenarios"][s]["label"] for s in scenarios) + " |"
    lines += [header, "|---|" + "---:|" * len(scenarios)]
    rows = [("n (HTTP 200)", "n"), ("mínimo", "min"), ("Q1 (p25)", "p25"), ("mediana (p50)", "p50"),
            ("Q3 (p75)", "p75"), ("p90", "p90"), ("p95", "p95"), ("p99", "p99"), ("máximo", "max"),
            ("IQR", "iqr"), ("MAD", "mad"), ("média (referência)", "mean"), ("outliers (Tukey)", "outliers_tukey")]
    for label, key in rows:
        vals = []
        for s in scenarios:
            v = summary["scenarios"][s]["client"][key]
            vals.append(str(v) if key in ("n", "outliers_tukey") else fmt(v))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    for p in (50, 95, 99):
        vals = []
        for s in scenarios:
            lo, hi = summary["scenarios"][s]["client"]["ci95"][f"p{p}"]
            vals.append(f"{fmt(lo)} – {fmt(hi)}")
        lines.append(f"| IC 95% do p{p} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append(f"## SLA: p{args.sla_percentile} < {args.sla_ms:.0f} ms")
    lines.append("")
    for s in scenarios:
        e = summary["scenarios"][s]
        sla = e["sla_client"]
        status = "CUMPRIDO" if sla["met"] else "VIOLADO"
        margin = " (mesmo no limite superior do IC 95%)" if sla["met_with_margin"] else ""
        lines.append(f"- **{e['label']}:** p{sla['percentile']} = {fmt(sla['observed_ms'])} ms → **{status}**{margin}; "
                     f"folga de {fmt(sla['headroom_ms'])} ms. Erros HTTP: {e['errors']} de {e['requests_measured']}.")
    lines.append("")
    lines.append("## Leitura automática")
    lines.append("")
    for s in scenarios:
        c = summary["scenarios"][s]["client"]
        tail = f"{c['tail_ratio_p99_p50']:.2f}".replace(".", ",")
        lines.append(f"- **{summary['scenarios'][s]['label']}:** metade dos pedidos respondeu em até {fmt(c['p50'])} ms e "
                     f"95% em até {fmt(c['p95'])} ms. A cauda (p99/p50) é {tail}×. "
                     f"O p99 se apoia em apenas {c['n_above_p99']} observações acima dele, por isso o IC do p99 é o mais largo.")
        if "server" in summary["scenarios"][s]:
            sv = summary["scenarios"][s]["server"]
            lines.append(f"  Dentro do `predict` a mediana é {fmt(sv['p50'])} ms; o restante "
                         f"(≈ {fmt(summary['scenarios'][s]['overhead_ms_median'])} ms na mediana) é HTTP, decodificação e serialização.")
    lines.append("")
    lines.append("Figuras: `fig_box_violin.png`, `fig_scenarios.png`, `fig_ecdf.png`, `fig_series.png`.")
    (args.out_dir / "latency_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
