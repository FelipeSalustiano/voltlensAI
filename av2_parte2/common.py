"""Funções compartilhadas da Parte 2 da AV2 (monitoramento do VoltLens AI).

Reúne, num só lugar, o que os scripts e o dashboard usam:

- caminhos padrão e paleta dos gráficos;
- extração das mesmas estatísticas de entrada que o serviço registra
  (`pixel_mean`, `pixel_std`, largura, altura);
- cliente HTTP mínimo para o endpoint `POST /predict`;
- estatísticas não paramétricas de latência (percentis, IQR, MAD, IC bootstrap);
- regra do enunciado para decidir entre KS (contínua) e PSI (discreta);
- distância de Kolmogorov–Smirnov e Population Stability Index.

Nenhuma dependência além de numpy, pandas, scipy e Pillow.
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from PIL import Image, ImageStat
from scipy import stats

# ---------------------------------------------------------------------------
# Saída em UTF-8
# ---------------------------------------------------------------------------
# Os textos dos scripts usam →, ≥, α, ε. No Windows, quando a saída é redirecionada
# (`> arquivo`, `| tee`), o Python usa a codificação local (cp1252), que não tem esses
# caracteres, e o print falha com UnicodeEncodeError. Todos os scripts importam este
# módulo, então a saída é fixada em UTF-8 aqui, num ponto só.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------

AV2_DIR = Path(__file__).resolve().parent
REPO_DIR = AV2_DIR.parent
DATA_DIR = AV2_DIR / "data"
BASE_DIR = DATA_DIR / "base"
RESULTS_DIR = AV2_DIR / "results"
LATENCY_DIR = RESULTS_DIR / "latency"
DRIFT_DIR = RESULTS_DIR / "drift"
# 127.0.0.1 em vez de localhost: no Windows, localhost tenta IPv6 (::1) primeiro e o
# BentoML escuta só em IPv4, o que acrescenta ~2 s de espera a cada conexão.
DEFAULT_URL = "http://127.0.0.1:3000/predict"
DEFAULT_SERVER_LOG = REPO_DIR / "logs" / "inference.log"

SET_LABELS = {
    "reference": "Referência",
    "production": "Produção",
    "control": "Controle",
}

# ---------------------------------------------------------------------------
# Paleta (categórica em ordem fixa: referência, produção, controle)
# ---------------------------------------------------------------------------

COLORS = {
    "reference": "#257de0",  # azul
    "production": "#f47230",  # laranja
    "control": "#00b894",  # verde-água
    "ink": "#191919",
    "ink_secondary": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "good": "#0aac23",
    "warning": "#fbb315",
    "critical": "#dc3c3d",
}


def apply_plot_style() -> None:
    """Estilo comum dos gráficos matplotlib (grade discreta, tinta neutra)."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": COLORS["ink"],
            "axes.labelcolor": COLORS["ink_secondary"],
            "axes.edgecolor": COLORS["axis"],
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "xtick.color": COLORS["ink_secondary"],
            "ytick.color": COLORS["ink_secondary"],
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


# ---------------------------------------------------------------------------
# Imagens
# ---------------------------------------------------------------------------


def image_features(source: Path | bytes) -> dict:
    """Mesmas estatísticas que `service.py` registra em `input`.

    O serviço faz `image.convert("L")` e `ImageStat.Stat(...)`; repetimos o
    cálculo aqui para poder conferir o log do servidor.
    """
    if isinstance(source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(source))
    else:
        image = Image.open(source)
    with image:
        width, height = image.size
        fmt = image.format
        stat = ImageStat.Stat(image.convert("L"))
    return {
        "width": width,
        "height": height,
        "format": fmt,
        "pixel_mean": stat.mean[0],
        "pixel_std": stat.stddev[0],
    }


# ---------------------------------------------------------------------------
# Cliente HTTP
# ---------------------------------------------------------------------------


@dataclass
class Response:
    status_code: int | None
    latency_ms: float
    body: dict | None
    error: str | None


def post_image(url: str, payload: bytes, timeout: float = 60.0) -> Response:
    """Envia uma imagem JPEG no corpo e mede o tempo de ida e volta (cliente).

    O cronômetro cobre envio, processamento no servidor e leitura completa da
    resposta: é o tempo que um cliente percebe, e é sobre ele que um SLA é
    escrito.
    """
    request = Request(
        url,
        data=payload,
        headers={"Content-Type": "image/jpeg"},
        method="POST",
    )
    start = time.perf_counter()
    status, body, error = None, None, None
    try:
        with urlopen(request, timeout=timeout) as response:
            status = response.status
            raw = response.read()
        body = json.loads(raw) if raw else None
    except HTTPError as exc:
        status = exc.code
        error = exc.read().decode("utf-8", "replace")[:300]
    except (URLError, TimeoutError, ConnectionError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - start) * 1000
    return Response(status, latency_ms, body, error)


def wait_for_server(url: str, attempts: int = 30, delay: float = 1.0) -> bool:
    """Espera o `/readyz` do BentoML responder 200."""
    base = url.rsplit("/", 1)[0]
    for _ in range(attempts):
        try:
            with urlopen(f"{base}/readyz", timeout=3) as response:
                if response.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - qualquer falha = ainda não pronto
            pass
        time.sleep(delay)
    return False


class ServerLogTail:
    """Lê apenas as linhas novas do `logs/inference.log` (JSONL) do servidor.

    Útil quando cliente e servidor rodam na mesma máquina: guardamos o
    tamanho do arquivo antes do experimento e, ao final, lemos só o que foi
    acrescentado. Os registros aparecem na mesma ordem das requisições quando
    o envio é sequencial.
    """

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        if self.path is not None and self.path.exists() and not self.path.is_file():
            self.path = None
        self.offset = 0
        if self.path and self.path.exists():
            self.offset = self.path.stat().st_size

    def read_new(self) -> list[dict]:
        if not self.path or not self.path.is_file():
            return []
        with self.path.open("r", encoding="utf-8") as handle:
            handle.seek(self.offset)
            lines = handle.read().splitlines()
            self.offset = handle.tell()
        events = []
        for line in lines:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return events


# ---------------------------------------------------------------------------
# Estatísticas não paramétricas de latência
# ---------------------------------------------------------------------------

PERCENTILES = (50, 90, 95, 99)


def latency_summary(values, *, n_boot: int = 2000, seed: int = 42) -> dict:
    """Resumo não paramétrico: ordem, quartis, percentis, IQR, MAD e ICs.

    Percentis usam a interpolação linear padrão do numpy (tipo 7 de
    Hyndman & Fan). Os intervalos de confiança de 95% dos percentis vêm de
    bootstrap por reamostragem simples (método dos percentis).
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("nenhuma latência válida para resumir")
    q = {p: float(np.percentile(x, p)) for p in (25, 50, 75, 90, 95, 99)}
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(n_boot, x.size), replace=True)
    ci = {}
    for p in PERCENTILES:
        dist = np.percentile(boot, p, axis=1)
        ci[p] = (float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5)))
    iqr = q[75] - q[25]
    return {
        "n": int(x.size),
        "min": float(x.min()),
        "p25": q[25],
        "p50": q[50],
        "p75": q[75],
        "p90": q[90],
        "p95": q[95],
        "p99": q[99],
        "max": float(x.max()),
        "iqr": float(iqr),
        "mad": float(np.median(np.abs(x - q[50]))),
        "whisker_high": float(x[x <= q[75] + 1.5 * iqr].max()),
        "outliers_tukey": int((x > q[75] + 1.5 * iqr).sum() + (x < q[25] - 1.5 * iqr).sum()),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "tail_ratio_p99_p50": float(q[99] / q[50]) if q[50] > 0 else math.nan,
        "ci95": {f"p{p}": list(v) for p, v in ci.items()},
        "n_above_p99": int((x > q[99]).sum()),
    }


def sla_check(summary: dict, sla_ms: float, percentile: int = 95) -> dict:
    """Compara o percentil contratado com o limite do SLA."""
    value = summary[f"p{percentile}"]
    low, high = summary["ci95"].get(f"p{percentile}", (value, value))
    return {
        "percentile": percentile,
        "limit_ms": sla_ms,
        "observed_ms": value,
        "ci95_ms": [low, high],
        "met": bool(value < sla_ms),
        "met_with_margin": bool(high < sla_ms),
        "headroom_ms": sla_ms - value,
    }


# ---------------------------------------------------------------------------
# Regra do enunciado: contínua (KS) ou discreta (PSI)
# ---------------------------------------------------------------------------

# Domínio conhecido das variáveis registradas pelo serviço. A regra do
# enunciado fala do *range possível* da variável, não só do observado:
# intensidade de pixel (0..255) é contínua; largura/altura em pixels são
# inteiras sem teto prático (range > 100), logo contínuas.
KNOWN_VARIABLES = {
    "pixel_mean": ("continua", "real em [0, 255] (média de intensidades de pixel)"),
    "pixel_std": ("continua", "real ≥ 0 (desvio-padrão de intensidades)"),
    "width": ("continua", "inteira com range > 100 (pixels)"),
    "height": ("continua", "inteira com range > 100 (pixels)"),
    "confidence": ("continua", "real em [0, 1] (sigmoide do objectness)"),
    "bbox_center_x": ("continua", "real em [0, 1]"),
    "bbox_center_y": ("continua", "real em [0, 1]"),
    "bbox_width": ("continua", "real em [0, 1]"),
    "bbox_height": ("continua", "real em [0, 1]"),
    "detected": ("discreta", "booleana (True/False)"),
    "format": ("discreta", "categórica (formato do arquivo)"),
}


def classify_variable(name: str, values) -> tuple[str, str]:
    """Devolve ("continua" | "discreta", justificativa)."""
    if name in KNOWN_VARIABLES:
        return KNOWN_VARIABLES[name]
    s = pd.Series(values).dropna()
    if s.empty:
        return "discreta", "sem valores"
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "discreta", "não numérica"
    integral = np.allclose(s.astype(float), np.round(s.astype(float)))
    if not integral:
        return "continua", "real (valores não inteiros)"
    span = float(s.max() - s.min())
    if span > 100:
        return "continua", f"inteira com range observado {span:.0f} > 100"
    return "discreta", f"inteira com range observado {span:.0f} ≤ 100"


# ---------------------------------------------------------------------------
# Kolmogorov–Smirnov
# ---------------------------------------------------------------------------

KS_ALERT_D = 0.10  # limiar operacional da aula 003
KS_MIN_N = 8


def ecdf(values) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, x.size + 1) / x.size


def ks_distance(reference, production, *, alpha: float = 0.05) -> dict:
    """D = sup_x |F_ref(x) − F_prod(x)| sobre as amostras completas.

    Calculado à mão (para mostrar onde ocorre o máximo) e conferido com
    `scipy.stats.ks_2samp`, que também dá o valor-p.
    """
    a = np.sort(np.asarray(reference, dtype=float))
    b = np.sort(np.asarray(production, dtype=float))
    n, m = a.size, b.size
    grid = np.concatenate([a, b])
    f_a = np.searchsorted(a, grid, side="right") / n
    f_b = np.searchsorted(b, grid, side="right") / m
    diff = np.abs(f_a - f_b)
    idx = int(np.argmax(diff))
    d_manual = float(diff[idx])
    result = stats.ks_2samp(a, b, alternative="two-sided", method="auto")
    if not math.isclose(d_manual, float(result.statistic), abs_tol=1e-12):
        raise RuntimeError("D manual difere do scipy — verifique os dados")
    c_alpha = math.sqrt(-0.5 * math.log(alpha / 2))
    d_crit = c_alpha * math.sqrt((n + m) / (n * m))
    return {
        "statistic": d_manual,
        "p_value": float(result.pvalue),
        "x_at_max": float(grid[idx]),
        "cdf_ref_at_max": float(f_a[idx]),
        "cdf_prod_at_max": float(f_b[idx]),
        "n_ref": int(n),
        "n_prod": int(m),
        "d_critical": float(d_crit),
        "alpha": alpha,
    }


def ks_alert(d: float, n_ref: int, n_prod: int, *, threshold: float = KS_ALERT_D,
             d_crit: float | None = None, min_n: int = KS_MIN_N) -> str:
    """Semáforo sobre D.

    - INCONCLUSIVO: menos de `min_n` observações em algum lado;
    - ESTÁVEL: D abaixo do limiar operacional (0,10, como na aula 003);
    - ATENÇÃO: D passou do limiar, mas não do D crítico do teste (α = 5%),
      ou seja, a diferença ainda cabe no ruído de amostragem para esse n;
    - ALERTA: D passou do limiar operacional **e** do D crítico.

    Sem `d_crit`, a regra se reduz à da aula (ALERTA se D ≥ limiar).
    """
    if n_ref < min_n or n_prod < min_n:
        return "INCONCLUSIVO"
    if d < threshold:
        return "ESTÁVEL"
    if d_crit is None or d >= d_crit:
        return "ALERTA"
    return "ATENÇÃO"


# ---------------------------------------------------------------------------
# Population Stability Index
# ---------------------------------------------------------------------------

PSI_EPS = 1e-6
PSI_STABLE = 0.10
PSI_SHIFT = 0.25  # cortes clássicos de scorecard (Siddiqi)
PSI_BINS = 10


def psi_table(reference, production, *, kind: str, bins: int = PSI_BINS,
              eps: float = PSI_EPS) -> pd.DataFrame:
    """Tabela faixa a faixa: contagens, massas e termo (q − p)·ln(q/p).

    - Discreta: uma faixa por categoria observada (união dos dois lados).
    - Contínua (uso complementar): faixas pelos quantis da referência, com as
      faixas extremas abertas (−∞, +∞) para não perder valores de produção
      fora do intervalo visto na referência.
    """
    ref = pd.Series(reference).dropna()
    prod = pd.Series(production).dropna()
    if kind == "discreta":
        cats = sorted(set(ref.astype(str)) | set(prod.astype(str)))
        c_ref = ref.astype(str).value_counts().reindex(cats, fill_value=0)
        c_prod = prod.astype(str).value_counts().reindex(cats, fill_value=0)
        labels = cats
    else:
        qs = np.quantile(ref.astype(float), np.linspace(0, 1, bins + 1))
        inner = np.unique(qs[1:-1])
        edges = np.concatenate([[-np.inf], inner, [np.inf]])
        c_ref = pd.Series(np.histogram(ref.astype(float), edges)[0])
        c_prod = pd.Series(np.histogram(prod.astype(float), edges)[0])
        labels = [
            f"{'−∞' if np.isinf(lo) else f'{lo:.3g}'} – {'+∞' if np.isinf(hi) else f'{hi:.3g}'}"
            for lo, hi in zip(edges[:-1], edges[1:])
        ]
    p = c_ref.to_numpy() / max(c_ref.sum(), 1)
    q = c_prod.to_numpy() / max(c_prod.sum(), 1)
    pe, qe = np.maximum(p, eps), np.maximum(q, eps)
    term = (qe - pe) * np.log(qe / pe)
    return pd.DataFrame(
        {
            "faixa": labels,
            "n_ref": c_ref.to_numpy(),
            "n_prod": c_prod.to_numpy(),
            "massa_ref": p,
            "massa_prod": q,
            "termo_psi": term,
        }
    )


def psi_value(reference, production, *, kind: str, bins: int = PSI_BINS,
              eps: float = PSI_EPS) -> tuple[float, pd.DataFrame]:
    table = psi_table(reference, production, kind=kind, bins=bins, eps=eps)
    return float(table["termo_psi"].sum()), table


def psi_laplace(reference, production, alpha: float = 0.5) -> float:
    """PSI discreto com suavização de Laplace (soma `alpha` a cada contagem).

    Usado só como análise de sensibilidade: quando uma categoria não aparece
    na referência, o PSI com ε = 1e-6 é dominado pelo próprio ε.
    """
    ref = pd.Series(reference).dropna().astype(str)
    prod = pd.Series(production).dropna().astype(str)
    cats = sorted(set(ref) | set(prod))
    c_ref = ref.value_counts().reindex(cats, fill_value=0).to_numpy() + alpha
    c_prod = prod.value_counts().reindex(cats, fill_value=0).to_numpy() + alpha
    p, q = c_ref / c_ref.sum(), c_prod / c_prod.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def psi_alert(psi: float, n_ref: int, n_prod: int, *, stable: float = PSI_STABLE,
              shift: float = PSI_SHIFT, min_n: int = KS_MIN_N) -> str:
    if n_ref < min_n or n_prod < min_n:
        return "INCONCLUSIVO"
    if psi > shift:
        return "MUDANÇA FORTE"
    if psi >= stable:
        return "INVESTIGAR"
    return "ESTÁVEL"


def drift_for_variable(name: str, reference, production, *, psi_bins: int = PSI_BINS,
                       ks_threshold: float = KS_ALERT_D, psi_stable: float = PSI_STABLE,
                       psi_shift: float = PSI_SHIFT) -> dict:
    """Aplica a regra do enunciado e devolve métrica principal + complementar."""
    ref = pd.Series(reference).dropna()
    prod = pd.Series(production).dropna()
    kind, why = classify_variable(name, pd.concat([ref, prod], ignore_index=True))
    out = {"variable": name, "kind": kind, "kind_reason": why,
           "n_ref": int(ref.size), "n_prod": int(prod.size)}
    if kind == "continua":
        ks = ks_distance(ref.astype(float), prod.astype(float))
        out["primary_metric"] = "KS"
        out["ks"] = ks
        out["alert"] = ks_alert(ks["statistic"], ks["n_ref"], ks["n_prod"], threshold=ks_threshold,
                                d_crit=ks["d_critical"])
        psi, table = psi_value(ref.astype(float), prod.astype(float), kind="continua", bins=psi_bins)
    else:
        out["primary_metric"] = "PSI"
        psi, table = psi_value(ref, prod, kind="discreta")
        out["psi_sensitivity"] = {
            "eps_1e-4": psi_value(ref, prod, kind="discreta", eps=1e-4)[0],
            "laplace_0.5": psi_laplace(ref, prod),
        }
        out["alert"] = psi_alert(psi, out["n_ref"], out["n_prod"], stable=psi_stable, shift=psi_shift)
    out["psi"] = psi
    out["psi_alert"] = psi_alert(psi, out["n_ref"], out["n_prod"], stable=psi_stable, shift=psi_shift)
    out["psi_table"] = table.to_dict(orient="records")
    out["ref_median"] = float(ref.astype(float).median())
    out["prod_median"] = float(prod.astype(float).median())
    return out


def to_jsonable(obj):
    """Converte numpy/pandas em tipos JSON puros."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
