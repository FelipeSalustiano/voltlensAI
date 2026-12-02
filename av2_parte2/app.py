"""Dashboard Streamlit da Parte 2 da AV2 — VoltLens AI.

Uso (da raiz do repositório):

    uv run --group monitoring streamlit run av2_parte2/app.py

Lê os resultados gerados pelos scripts (`results/latency/*.csv` e
`results/drift/responses.csv`) e recalcula tudo na hora, com os limiares
escolhidos na barra lateral. Com o servidor no ar, também mede a latência ao
vivo. Também aceita CSVs enviados pelo próprio usuário.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    COLORS,
    DATA_DIR,
    DEFAULT_URL,
    DRIFT_DIR,
    LATENCY_DIR,
    SET_LABELS,
    classify_variable,
    ecdf,
    ks_alert,
    ks_distance,
    latency_summary,
    post_image,
    psi_alert,
    psi_value,
    sla_check,
    wait_for_server,
)

st.set_page_config(page_title="VoltLens AI — Monitoramento (AV2 · Parte 2)", layout="wide")

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STATUS = {
    "ESTÁVEL": ("✅", COLORS["good"]),
    "CUMPRIDO": ("✅", COLORS["good"]),
    "ATENÇÃO": ("⚠️", COLORS["warning"]),
    "INVESTIGAR": ("⚠️", COLORS["warning"]),
    "ALERTA": ("🚨", COLORS["critical"]),
    "MUDANÇA FORTE": ("🚨", COLORS["critical"]),
    "VIOLADO": ("🚨", COLORS["critical"]),
    "INCONCLUSIVO": ("❔", COLORS["ink_secondary"]),
}
CONDITION_LABELS = {
    "original": "original", "ideal": "ideal", "normal": "normal", "pouca_luz": "pouca luz",
    "superexposicao": "superexposição", "desfoque_movimento": "desfoque de movimento",
    "compressao_whatsapp": "compressão (WhatsApp)", "inclinada": "inclinada",
}
VAR_LABELS = {
    "pixel_mean": "pixel_mean — luminância média (entrada)",
    "confidence": "confidence — confiança da detecção (saída)",
    "detected": "detected — medidor detectado (saída)",
    "pixel_std": "pixel_std — desvio da luminância (entrada)",
    "width": "width — largura em px (entrada)",
    "height": "height — altura em px (entrada)",
    "bbox_width": "bbox_width — largura da caixa (saída)",
    "bbox_height": "bbox_height — altura da caixa (saída)",
    "bbox_center_x": "bbox_center_x — centro x da caixa (saída)",
    "bbox_center_y": "bbox_center_y — centro y da caixa (saída)",
    "client_latency_ms": "client_latency_ms — tempo de resposta",
}


def badge(label: str, text: str | None = None) -> str:
    icon, color = STATUS.get(label, ("•", COLORS["ink_secondary"]))
    return (f"<span style='display:inline-block;padding:4px 12px;border-radius:999px;"
            f"background:{color}22;border:1px solid {color};font-weight:600'>{icon} {text or label}</span>")


def br(v: float, nd: int = 1) -> str:
    return f"{v:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def base_layout(fig: go.Figure, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), template="plotly_white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=COLORS["ink"]),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0), hovermode="closest",
        bargap=0.15, bargroupgap=0.04, **kw,
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], linecolor=COLORS["axis"])
    fig.update_yaxes(gridcolor=COLORS["grid"], linecolor=COLORS["axis"])
    return fig


@st.cache_data
def load_latency(files: tuple[str, ...]) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data
def load_responses(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for src, dst in (("resp_bbox_width", "bbox_width"), ("resp_bbox_height", "bbox_height"),
                     ("resp_bbox_center_x", "bbox_center_x"), ("resp_bbox_center_y", "bbox_center_y")):
        if src in df and dst not in df:
            df[dst] = df[src]
    return df


def scenario_label(s: str) -> str:
    if s == "seq":
        return "Sequencial (1 cliente)"
    if str(s).startswith("conc"):
        return f"Concorrente ({s[4:]} clientes)"
    return str(s)


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------

st.sidebar.title("⚡ VoltLens AI")
st.sidebar.caption("AV2 · Parte 2 — latência e drift do `POST /predict`")
url = st.sidebar.text_input("Endpoint do servidor", DEFAULT_URL)

st.sidebar.subheader("SLA de latência")
sla_ms = st.sidebar.number_input("Limite (ms)", 10.0, 10000.0, 400.0, 10.0)
sla_pct = st.sidebar.selectbox("Percentil contratado", [95, 90, 99, 50], index=0)

st.sidebar.subheader("Drift")
ks_thr = st.sidebar.slider("KS: limiar operacional de D", 0.02, 0.5, 0.10, 0.01)
use_crit = st.sidebar.checkbox("Exigir também D ≥ D crítico (α = 5%)", value=True,
                               help="Sem isso, a regra é a da aula 003: ALERTA se D ≥ limiar.")
psi_bins = st.sidebar.slider("PSI: nº de faixas (quantis da referência)", 4, 20, 10)
psi_stable = st.sidebar.number_input("PSI: estável abaixo de", 0.0, 2.0, 0.10, 0.01)
psi_shift = st.sidebar.number_input("PSI: mudança forte acima de", 0.0, 5.0, 0.25, 0.05)
psi_eps = st.sidebar.select_slider("PSI: ε para massas zero", [1e-6, 1e-5, 1e-4, 1e-3], value=1e-6)

st.sidebar.subheader("Dados")
up_lat = st.sidebar.file_uploader("CSV de latência (opcional)", type="csv", accept_multiple_files=True)
up_resp = st.sidebar.file_uploader("CSV de respostas (opcional)", type="csv")

tab_lat, tab_data, tab_drift, tab_about = st.tabs(
    ["⏱️ 1 · Latência", "🖼️ 2 · Conjuntos de dados", "📈 3 · Drift (KS / PSI)", "📚 Método e referências"]
)

# ---------------------------------------------------------------------------
# Aba 1 — Latência
# ---------------------------------------------------------------------------

with tab_lat:
    st.header("Tempo de resposta do `POST /predict`")
    if up_lat:
        lat = pd.concat([pd.read_csv(io.BytesIO(f.getvalue())) for f in up_lat], ignore_index=True)
    else:
        lat = load_latency(tuple(str(p) for p in sorted(LATENCY_DIR.glob("latency_raw_*.csv"))))
    if "live" in st.session_state:
        lat = pd.concat([lat, st.session_state["live"]], ignore_index=True)

    with st.expander("▶️ Medir agora contra o servidor (opcional)"):
        c1, c2, c3 = st.columns(3)
        n_live = c1.number_input("Pedidos", 100, 2000, 100, 50)
        warm_live = c2.number_input("Aquecimento", 0, 50, 5)
        set_live = c3.selectbox("Imagens", ["reference", "production", "control"],
                                format_func=lambda s: SET_LABELS[s])
        if st.button("Rodar benchmark"):
            if not wait_for_server(url, attempts=3):
                st.error("O servidor não respondeu no `/readyz`. Suba o BentoML e tente de novo.")
            else:
                files = sorted((DATA_DIR / set_live).glob("*.jpg"))
                rng = np.random.default_rng()
                bar = st.progress(0.0)
                rows = []
                total = int(n_live + warm_live)
                for i in range(total):
                    f = files[int(rng.integers(0, len(files)))]
                    r = post_image(url, f.read_bytes())
                    rows.append({"seq": i, "scenario": f"ao vivo ({SET_LABELS[set_live]})", "warmup": i < warm_live,
                                 "image": f.name, "status_code": r.status_code, "latency_ms": r.latency_ms})
                    bar.progress((i + 1) / total)
                st.session_state["live"] = pd.DataFrame(rows)
                st.rerun()

    if lat.empty:
        st.info("Nenhum CSV de latência encontrado. Rode `latency_benchmark.py` ou envie um CSV na barra lateral.")
    else:
        lat = lat[~lat["warmup"].astype(bool)]
        ok = lat[lat["status_code"] == 200]
        scenarios = sorted(dict.fromkeys(ok["scenario"]), key=lambda s: (s != "seq", str(s)))
        sel = st.multiselect("Cenários", scenarios, default=scenarios, format_func=scenario_label)
        if not sel:
            sel = scenarios[:1]
        main = sel[0]
        s_main = latency_summary(ok.loc[ok["scenario"] == main, "latency_ms"])
        chk = sla_check(s_main, sla_ms, sla_pct)
        st.markdown(f"**{scenario_label(main)}** — n = {s_main['n']} respostas HTTP 200 · "
                    f"{int((lat['scenario'] == main).sum() - s_main['n'])} erros")
        cols = st.columns(6)
        for col, p in zip(cols[:4], (50, 90, 95, 99)):
            lo, hi = s_main["ci95"][f"p{p}"]
            col.metric(f"p{p}", f"{br(s_main[f'p{p}'])} ms", help=f"IC 95% bootstrap: {br(lo)} – {br(hi)} ms")
        cols[4].metric("IQR", f"{br(s_main['iqr'])} ms")
        with cols[5]:
            st.caption(f"SLA p{sla_pct} < {sla_ms:.0f} ms")
            st.markdown(badge("CUMPRIDO" if chk["met"] else "VIOLADO",
                              f"{'cumprido' if chk['met'] else 'violado'} · folga {br(chk['headroom_ms'])} ms"),
                        unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        fig = go.Figure()
        for i, s in enumerate(sel):
            v = ok.loc[ok["scenario"] == s, "latency_ms"]
            fig.add_trace(go.Box(x=v, name=scenario_label(s), marker_color=SERIES[i % 4], boxmean=True,
                                 boxpoints="outliers", orientation="h"))
        fig.add_vline(sla_ms, line_color=COLORS["critical"], annotation_text=f"SLA {sla_ms:.0f} ms")
        c1.plotly_chart(base_layout(fig, title="Boxplot", xaxis_title="ms", showlegend=False), width="stretch")
        fig = go.Figure()
        for i, s in enumerate(sel):
            v = ok.loc[ok["scenario"] == s, "latency_ms"]
            fig.add_trace(go.Violin(x=v, name=scenario_label(s), line_color=SERIES[i % 4], box_visible=True,
                                    meanline_visible=True, points=False, orientation="h"))
        fig.add_vline(sla_ms, line_color=COLORS["critical"])
        c2.plotly_chart(base_layout(fig, title="Gráfico de violino", xaxis_title="ms", showlegend=False),
                        width="stretch")

        fig = go.Figure()
        for i, s in enumerate(sel):
            x, y = ecdf(ok.loc[ok["scenario"] == s, "latency_ms"])
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line_shape="hv", name=scenario_label(s),
                                     line=dict(color=SERIES[i % 4], width=2),
                                     hovertemplate="%{x:.1f} ms → %{y:.1%} dos pedidos<extra></extra>"))
            pv = [np.percentile(x, p) for p in (50, 90, 95, 99)]
            fig.add_trace(go.Scatter(x=pv, y=[.5, .9, .95, .99], mode="markers+text", showlegend=False,
                                     text=[f"p{p}" for p in (50, 90, 95, 99)], textposition="middle right",
                                     marker=dict(size=9, color=SERIES[i % 4], line=dict(color="white", width=2))))
        fig.add_vline(sla_ms, line_color=COLORS["critical"])
        fig.add_hline(sla_pct / 100, line_dash="dash", line_color=COLORS["axis"])
        st.plotly_chart(base_layout(fig, 380, title="ECDF — fração dos pedidos respondidos até x ms",
                                    xaxis_title="ms", yaxis_title="fração ≤ x"), width="stretch")

        rows = []
        for s in sel:
            sm = latency_summary(ok.loc[ok["scenario"] == s, "latency_ms"])
            ck = sla_check(sm, sla_ms, sla_pct)
            rows.append({"cenário": scenario_label(s), "n": sm["n"], "mín": sm["min"], "Q1": sm["p25"],
                         "mediana": sm["p50"], "Q3": sm["p75"], "p90": sm["p90"], "p95": sm["p95"],
                         "p99": sm["p99"], "máx": sm["max"], "IQR": sm["iqr"], "MAD": sm["mad"],
                         f"SLA p{sla_pct}<{sla_ms:.0f}": "✅" if ck["met"] else "🚨"})
        st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, width="stretch")

        s_seq = ok[ok["scenario"] == main].sort_values("seq")
        fig = go.Figure(go.Scatter(x=s_seq["seq"], y=s_seq["latency_ms"], mode="lines", name="cliente",
                                   line=dict(color=SERIES[0], width=1)))
        if "server_latency_ms" in s_seq and s_seq["server_latency_ms"].notna().all():
            fig.add_trace(go.Scatter(x=s_seq["seq"], y=s_seq["server_latency_ms"], mode="lines", name="servidor",
                                     line=dict(color=SERIES[2], width=1)))
        fig.add_hline(s_main["p95"], line_dash="dash", annotation_text="p95")
        st.plotly_chart(base_layout(fig, 300, title=f"Pedido a pedido — {scenario_label(main)}",
                                    xaxis_title="pedido", yaxis_title="ms"), width="stretch")

# ---------------------------------------------------------------------------
# Aba 3 — Drift
# ---------------------------------------------------------------------------

with tab_drift:
    st.header("Drift entre referência e produção")
    resp_path = DRIFT_DIR / "responses.csv"
    if up_resp is not None:
        resp = pd.read_csv(io.BytesIO(up_resp.getvalue()))
    elif resp_path.exists():
        resp = load_responses(str(resp_path))
    else:
        resp = pd.DataFrame()
    if resp.empty:
        st.info("Rode `submit_datasets.py` para gerar `results/drift/responses.csv`.")
    else:
        resp = resp[resp["status_code"] == 200].copy()
        resp["detected"] = resp["detected"].astype(bool)
        sets = list(dict.fromkeys(resp["set"]))
        c1, c2, c3 = st.columns([1, 1, 2])
        ref_set = c1.selectbox("Referência", sets, index=sets.index("reference") if "reference" in sets else 0,
                               format_func=lambda s: SET_LABELS.get(s, s))
        others = [s for s in sets if s != ref_set]
        oth_set = c2.selectbox("Comparar com", others, format_func=lambda s: SET_LABELS.get(s, s))
        conds = sorted(resp.loc[resp["set"] == oth_set, "condition"].unique())
        chosen = c3.multiselect("Condições de captura incluídas (simule o mix de produção)", conds, default=conds,
                                format_func=lambda c: CONDITION_LABELS.get(c, c))
        ref = resp[resp["set"] == ref_set]
        oth = resp[(resp["set"] == oth_set) & resp["condition"].isin(chosen)]

        candidates = [v for v in VAR_LABELS if v in resp.columns]
        defaults = [v for v in ("pixel_mean", "confidence") if v in candidates]
        st.markdown("**Variáveis monitoradas** (escolhidas na Parte 1): entrada `pixel_mean` e saída `confidence`. "
                    "Outras podem ser exploradas abaixo.")

        def card(var: str):
            kind, why = classify_variable(var, pd.concat([ref[var], oth[var]]))
            st.subheader(VAR_LABELS.get(var, var))
            st.caption(f"Regra do enunciado → **{kind}** ({why}) → métrica **{'KS' if kind == 'continua' else 'PSI'}**")
            if len(oth) == 0:
                st.warning("Nenhuma observação no conjunto comparado.")
                return
            if kind == "continua":
                ks = ks_distance(ref[var].astype(float), oth[var].astype(float))
                state = ks_alert(ks["statistic"], ks["n_ref"], ks["n_prod"], threshold=ks_thr,
                                 d_crit=ks["d_critical"] if use_crit else None)
                psi, table = psi_value(ref[var].astype(float), oth[var].astype(float), kind="continua",
                                       bins=psi_bins, eps=psi_eps)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("D (KS)", br(ks["statistic"], 3))
                m2.metric("valor-p", "< 0,001" if ks["p_value"] < 1e-3 else br(ks["p_value"], 3))
                m3.metric("D crítico α=5%", br(ks["d_critical"], 3))
                with m4:
                    st.caption("Estado")
                    st.markdown(badge(state), unsafe_allow_html=True)
                st.caption(f"Complementar: PSI por {psi_bins} quantis da referência = {br(psi, 3)} "
                           f"({psi_alert(psi, len(ref), len(oth), stable=psi_stable, shift=psi_shift)})")
                a, b = st.columns(2)
                fig = go.Figure()
                for s, data in ((ref_set, ref), (oth_set, oth)):
                    x, y = ecdf(data[var].astype(float))
                    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line_shape="hv", name=SET_LABELS.get(s, s),
                                             line=dict(color=COLORS.get(s, SERIES[1]), width=2),
                                             hovertemplate="x = %{x:.3f}<br>F = %{y:.1%}<extra></extra>"))
                fig.add_trace(go.Scatter(x=[ks["x_at_max"]] * 2, y=[ks["cdf_ref_at_max"], ks["cdf_prod_at_max"]],
                                         mode="lines+text", line=dict(color=COLORS["ink"], width=4), showlegend=False,
                                         text=["", f"  D = {br(ks['statistic'], 3)}"], textposition="middle right"))
                a.plotly_chart(base_layout(fig, title="CDFs empíricas", yaxis_title="F(x)"), width="stretch")
                fig = go.Figure()
                lo = float(min(ref[var].min(), oth[var].min()))
                hi = float(max(ref[var].max(), oth[var].max()))
                xbins = dict(start=lo, end=hi + 1e-9, size=max((hi - lo) / 30, 1e-9))
                for s, data in ((ref_set, ref), (oth_set, oth)):
                    fig.add_trace(go.Histogram(x=data[var].astype(float), histnorm="probability density", xbins=xbins,
                                               name=SET_LABELS.get(s, s), marker_color=COLORS.get(s, SERIES[1]),
                                               opacity=0.55))
                fig.update_layout(barmode="overlay")
                b.plotly_chart(base_layout(fig, title="Histogramas normalizados"), width="stretch")
                with st.expander("Tabela do PSI complementar por faixa"):
                    st.dataframe(table.round(4), hide_index=True, width="stretch")
            else:
                psi, table = psi_value(ref[var], oth[var], kind="discreta", eps=psi_eps)
                state = psi_alert(psi, len(ref), len(oth), stable=psi_stable, shift=psi_shift)
                m1, m2 = st.columns([1, 3])
                m1.metric("PSI", br(psi, 3))
                with m2:
                    st.caption("Estado")
                    st.markdown(badge(state), unsafe_allow_html=True)
                fig = go.Figure()
                fig.add_trace(go.Bar(x=table["faixa"], y=table["massa_ref"], name=SET_LABELS.get(ref_set, ref_set),
                                     marker_color=COLORS.get(ref_set, SERIES[0])))
                fig.add_trace(go.Bar(x=table["faixa"], y=table["massa_prod"], name=SET_LABELS.get(oth_set, oth_set),
                                     marker_color=COLORS.get(oth_set, SERIES[1])))
                st.plotly_chart(base_layout(fig, 320, title="Massas por categoria", yaxis_tickformat=".0%"),
                                width="stretch")
                st.dataframe(table.round(4), hide_index=True, width="stretch")
                if (table["n_ref"] == 0).any() or (table["n_prod"] == 0).any():
                    st.info("Há categoria ausente em um dos lados: o PSI passa a depender do ε escolhido "
                            "na barra lateral. Experimente mudar o ε para ver a sensibilidade.")

        for v in defaults:
            card(v)
            st.divider()
        extra = st.selectbox("Explorar outra variável", [v for v in candidates if v not in defaults],
                             format_func=lambda v: VAR_LABELS.get(v, v))
        card(extra)

        st.divider()
        st.subheader("Quebra por condição de captura")
        rows = []
        for c in sorted(resp.loc[resp["set"] == oth_set, "condition"].unique()):
            sub = resp[(resp["set"] == oth_set) & (resp["condition"] == c)]
            row = {"condição": CONDITION_LABELS.get(c, c), "n": len(sub)}
            for v in defaults:
                ks = ks_distance(ref[v].astype(float), sub[v].astype(float))
                row[f"D {v}"] = round(ks["statistic"], 3)
                row[f"estado {v}"] = ks_alert(ks["statistic"], ks["n_ref"], ks["n_prod"], threshold=ks_thr,
                                              d_crit=ks["d_critical"] if use_crit else None)
            row["não detectados"] = int((~sub["detected"]).sum())
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Aba 2 — Conjuntos
# ---------------------------------------------------------------------------

with tab_data:
    st.header("Conjuntos de referência, produção e controle")
    manifests = {s: pd.read_csv(DATA_DIR / s / "manifest.csv") for s in ("reference", "production", "control")
                 if (DATA_DIR / s / "manifest.csv").exists()}
    if not manifests:
        st.info("Rode `build_datasets.py` para gerar os conjuntos.")
    else:
        cols = st.columns(len(manifests))
        for col, (s, m) in zip(cols, manifests.items()):
            col.metric(SET_LABELS[s], f"{len(m)} imagens", f"{m['base_id'].nunique()} fotos-base", delta_color="off")
        mix = pd.concat(manifests.values()).groupby(["set", "condition"]).size().reset_index(name="n")
        fig = go.Figure()
        for i, c in enumerate(dict.fromkeys(mix["condition"])):
            sub = mix[mix["condition"] == c]
            fig.add_trace(go.Bar(y=[SET_LABELS[s] for s in sub["set"]], x=sub["n"], name=CONDITION_LABELS.get(c, c),
                                 orientation="h"))
        fig.update_layout(barmode="stack")
        st.plotly_chart(base_layout(fig, 260, title="Condições de captura por conjunto", xaxis_title="imagens"),
                        width="stretch")
        s = st.selectbox("Galeria", list(manifests), format_func=lambda s: SET_LABELS[s])
        m = manifests[s]
        cond = st.multiselect("Condição", sorted(m["condition"].unique()), default=sorted(m["condition"].unique()),
                              format_func=lambda c: CONDITION_LABELS.get(c, c))
        sample = m[m["condition"].isin(cond)].head(24)
        grid = st.columns(6)
        for i, row in enumerate(sample.itertuples()):
            grid[i % 6].image(str(DATA_DIR / s / row.file),
                              caption=f"{row.base_id} · {CONDITION_LABELS.get(row.condition, row.condition)}",
                              width="stretch")

# ---------------------------------------------------------------------------
# Aba 4 — Método
# ---------------------------------------------------------------------------

with tab_about:
    st.header("Método")
    st.markdown(
        """
**Latência.** O cliente cronometra a ida e volta de cada `POST /predict` (o que um SLA mede). O
aquecimento é descartado. Resumo só com estatística de ordem: mediana, quartis, IQR, MAD e os
percentis p90/p95/p99 do jargão de DevOps, com IC 95% por bootstrap. O SLA é avaliado sobre o
percentil escolhido na barra lateral (padrão p95 < 400 ms).

**Regra do enunciado.** Variável contínua (real, real não negativa ou inteira com range > 100,
como intensidade de pixel) → **Kolmogorov–Smirnov**: D = máx |F_ref(x) − F_prod(x)|. Caso contrário →
**PSI** = Σ (q − p)·ln(q / p), a forma simetrizada da divergência de Kullback–Leibler.

**Semáforo KS.** ESTÁVEL se D < limiar; ATENÇÃO se D ≥ limiar mas abaixo do D crítico do teste
(α = 5%), isto é, ainda compatível com ruído de amostragem; ALERTA se passar dos dois.
**Semáforo PSI.** < 0,10 estável; 0,10–0,25 investigar; > 0,25 mudança forte (cortes clássicos).

**Referências principais.** Massey (1951); Smirnov (1948); Kullback & Leibler (1951); Siddiqi (2006);
Yurdakul (2018); Hyndman & Fan (1996); Hintze & Nelson (1998); Dean & Barroso (2013); Beyer et al. (2016);
material da disciplina (lgallindo/bentoML-processamento-imagens). Lista completa em `REFERENCIAS.md`.
"""
    )
