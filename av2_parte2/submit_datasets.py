"""Submete os conjuntos ao servidor e registra as respostas (item 3 da Parte 2).

Uso (servidor rodando em outro terminal):

    uv run --group monitoring python av2_parte2/submit_datasets.py
    uv run --group monitoring python av2_parte2/submit_datasets.py --sets reference production

Para cada imagem listada em `data/<conjunto>/manifest.csv`, envia um
`POST /predict`, guarda a resposta (detected, confidence, bounding box) e as
variáveis de entrada monitoradas na Parte 1 (`pixel_mean`, `pixel_std`,
largura, altura).

**Fonte das variáveis.** Quando cliente e servidor estão na mesma máquina,
o script lê as linhas novas de `logs/inference.log` — o log JSONL criado na
Parte 1 — e usa os valores que o próprio serviço registrou. Ele confere, linha
a linha, que o `pixel_mean` do log bate com o calculado no cliente e que a
confiança do log bate com a do corpo da resposta. Se o log não estiver
acessível (servidor remoto), usa os valores do cliente, que seguem a mesma
fórmula do `service.py`.

Os conjuntos são enviados em blocos separados e em sequência (um pedido por
vez), para que a ordem do log seja a ordem dos pedidos.

Saída: `results/drift/responses.csv` (uma linha por imagem).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA_DIR, DEFAULT_SERVER_LOG, DEFAULT_URL, DRIFT_DIR, ServerLogTail, image_features, post_image, wait_for_server


def submit_set(name: str, url: str, log_path: Path | None) -> pd.DataFrame:
    folder = DATA_DIR / name
    if (folder / "manifest.csv").exists():
        manifest = pd.read_csv(folder / "manifest.csv")
    else:
        # pasta montada à mão (ex.: fotos reais): cada JPEG vira uma linha
        files = sorted(p.name for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg"})
        if not files:
            raise SystemExit(f"Nenhum manifest.csv nem JPEG em {folder}")
        manifest = pd.DataFrame({"file": files, "base_id": [Path(f).stem for f in files],
                                 "condition": "nao_informada"})
        print(f"  {name}: sem manifest.csv; usando os {len(files)} JPEGs da pasta.")
    tail = ServerLogTail(log_path)
    rows = []
    for i, item in enumerate(manifest.itertuples(index=False), start=1):
        payload = (folder / item.file).read_bytes()
        feats = image_features(payload)
        r = post_image(url, payload)
        body = r.body or {}
        bbox = body.get("bounding_box") or {}
        rows.append(
            {
                "set": name,
                "file": item.file,
                "base_id": item.base_id,
                "condition": item.condition,
                "payload_bytes": len(payload),
                "status_code": r.status_code,
                "client_latency_ms": r.latency_ms,
                "error": r.error,
                "client_width": feats["width"],
                "client_height": feats["height"],
                "client_pixel_mean": feats["pixel_mean"],
                "client_pixel_std": feats["pixel_std"],
                "resp_detected": body.get("detected"),
                "resp_confidence": body.get("confidence"),
                "resp_bbox_center_x": bbox.get("center_x"),
                "resp_bbox_center_y": bbox.get("center_y"),
                "resp_bbox_width": bbox.get("width"),
                "resp_bbox_height": bbox.get("height"),
            }
        )
        if i % 25 == 0 or i == len(manifest):
            print(f"  {name:<11} {i:>4}/{len(manifest)}")
    df = pd.DataFrame(rows)

    events = [e for e in tail.read_new() if e.get("endpoint") == "/predict"]
    df["source"] = "cliente"
    if events and len(events) == len(df):
        inp = pd.json_normalize([e.get("input") or {} for e in events])
        out = pd.json_normalize([e.get("output") or {} for e in events])
        df["server_request_id"] = [e.get("request_id") for e in events]
        df["server_status_code"] = [e.get("status_code") for e in events]
        df["server_latency_ms"] = [e.get("latency_ms") for e in events]
        df["log_pixel_mean"] = inp.get("pixel_mean")
        df["log_pixel_std"] = inp.get("pixel_std")
        df["log_width"] = inp.get("width")
        df["log_height"] = inp.get("height")
        df["log_confidence"] = out.get("confidence")
        df["log_detected"] = out.get("detected")
        same_in = np.allclose(df["log_pixel_mean"], df["client_pixel_mean"], atol=1e-6)
        same_out = np.allclose(df["log_confidence"].astype(float), df["resp_confidence"].astype(float), atol=1e-9)
        print(f"  {name}: {len(events)} eventos lidos do log | pixel_mean confere: {same_in} | confidence confere: {same_out}")
        if same_in and same_out:
            df["source"] = "log do servidor"
        else:
            print("  Aviso: log e cliente divergem; mantendo os valores do cliente.")
    elif log_path:
        print(f"  {name}: log com {len(events)} eventos novos para {len(df)} pedidos; usando valores do cliente.")

    use_log = df["source"].eq("log do servidor")
    df["pixel_mean"] = np.where(use_log, df.get("log_pixel_mean", df["client_pixel_mean"]), df["client_pixel_mean"])
    df["pixel_std"] = np.where(use_log, df.get("log_pixel_std", df["client_pixel_std"]), df["client_pixel_std"])
    df["width"] = df["client_width"]
    df["height"] = df["client_height"]
    df["confidence"] = df["resp_confidence"]
    df["detected"] = df["resp_detected"]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--sets", nargs="+", default=["reference", "production", "control"],
                        help="conjuntos em data/ a enviar (padrão: %(default)s)")
    parser.add_argument("--server-log", type=str, default=str(DEFAULT_SERVER_LOG),
                        help="JSONL do servidor; passe '' se o servidor for remoto")
    parser.add_argument("--out", type=Path, default=DRIFT_DIR / "responses.csv")
    args = parser.parse_args()

    if not wait_for_server(args.url):
        sys.exit(f"Servidor não respondeu em {args.url.rsplit('/', 1)[0]}/readyz. Ele está rodando?")
    log_path = Path(args.server_log) if args.server_log.strip() else None

    frames = []
    for name in args.sets:
        print(f"Enviando conjunto '{name}'...")
        frames.append(submit_set(name, args.url, log_path))
    df = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\nResumo por conjunto:")
    summary = df.groupby("set").agg(
        n=("file", "size"),
        http_200=("status_code", lambda s: int((s == 200).sum())),
        detectados=("detected", lambda s: int(s.fillna(False).astype(bool).sum())),
        pixel_mean_mediana=("pixel_mean", "median"),
        confianca_mediana=("confidence", "median"),
        latencia_p95_ms=("client_latency_ms", lambda s: float(np.percentile(s, 95))),
    )
    print(summary.round(3).to_string())
    print(f"\nCSV: {args.out}")


if __name__ == "__main__":
    main()
