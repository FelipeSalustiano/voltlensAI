"""Mede o tempo de resposta do endpoint POST /predict (item 1 da Parte 2).

Uso típico (servidor rodando em outro terminal):

    uv run --group monitoring python av2_parte2/latency_benchmark.py -n 500

Cada pedido envia uma imagem do conjunto escolhido (padrão: referência,
todas 360×480, para que o tamanho do payload não vire uma segunda variável)
e cronometra a ida e volta no cliente. As primeiras `--warmup` respostas são
descartadas da análise (marcadas com `warmup=True` no CSV), porque o primeiro
pedido paga custos únicos de inicialização.

Com `--server-log` (padrão: logs/inference.log) o script também anexa a
latência que o próprio serviço registrou (`latency_ms` no JSONL), o que
permite separar "tempo dentro do predict" de "tempo total visto pelo cliente".
Essa junção só é feita no modo sequencial (`--concurrency 1`), em que a ordem
do log coincide com a ordem dos pedidos.

Saída: CSV com uma linha por pedido em results/latency/.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA_DIR, DEFAULT_SERVER_LOG, DEFAULT_URL, LATENCY_DIR, ServerLogTail, post_image, wait_for_server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL, help="endpoint a medir (padrão: %(default)s)")
    parser.add_argument("-n", "--requests", type=int, default=500, help="pedidos medidos, sem contar o aquecimento (mín. 100)")
    parser.add_argument("--warmup", type=int, default=10, help="pedidos de aquecimento descartados")
    parser.add_argument("--images-dir", type=Path, default=DATA_DIR / "reference", help="pasta com as imagens JPEG")
    parser.add_argument("--concurrency", type=int, default=1, help="clientes simultâneos (1 = sequencial)")
    parser.add_argument("--server-log", type=str, default=str(DEFAULT_SERVER_LOG), help="JSONL do servidor (vazio para ignorar)")
    parser.add_argument("--scenario", default=None, help="rótulo do cenário no CSV (padrão: seq ou concN)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None, help="CSV de saída")
    args = parser.parse_args()

    if args.requests < 100:
        print("Aviso: o enunciado pede pelo menos 100 pedidos.")
    scenario = args.scenario or ("seq" if args.concurrency == 1 else f"conc{args.concurrency}")
    out = args.out or LATENCY_DIR / f"latency_raw_{scenario}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg"})
    if not files:
        sys.exit(f"Nenhuma imagem em {args.images_dir}")
    payloads = {p.name: p.read_bytes() for p in files}
    rng = np.random.default_rng(args.seed)
    total = args.warmup + args.requests
    order = [files[int(i)].name for i in rng.integers(0, len(files), total)]

    if not wait_for_server(args.url):
        sys.exit(f"Servidor não respondeu em {args.url.rsplit('/', 1)[0]}/readyz. Ele está rodando?")

    log_path = Path(args.server_log) if args.server_log.strip() and args.concurrency == 1 else None
    tail = ServerLogTail(log_path)
    print(f"Medindo {args.requests} pedidos (+{args.warmup} de aquecimento) em {args.url} | cenário {scenario}")

    def one(seq_name):
        seq, name = seq_name
        sent_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        r = post_image(args.url, payloads[name])
        return {
            "seq": seq,
            "scenario": scenario,
            "concurrency": args.concurrency,
            "warmup": seq < args.warmup,
            "image": name,
            "payload_bytes": len(payloads[name]),
            "sent_at_utc": sent_at,
            "status_code": r.status_code,
            "latency_ms": r.latency_ms,
            "error": r.error,
        }

    started = time.perf_counter()
    rows = []
    jobs = list(enumerate(order))
    if args.concurrency == 1:
        for job in jobs:
            rows.append(one(job))
            if (job[0] + 1) % 50 == 0:
                print(f"  {job[0] + 1:>4}/{total}  último: {rows[-1]['latency_ms']:.1f} ms")
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            rows = list(pool.map(one, jobs))
    elapsed = time.perf_counter() - started

    df = pd.DataFrame(rows).sort_values("seq").reset_index(drop=True)
    events = [e for e in tail.read_new() if e.get("endpoint") == "/predict"]
    if events and len(events) == len(df):
        df["server_latency_ms"] = [e.get("latency_ms") for e in events]
        df["server_request_id"] = [e.get("request_id") for e in events]
        print(f"Latência do servidor anexada a partir de {args.server_log} ({len(events)} eventos).")
    elif events:
        print(f"Aviso: {len(events)} eventos no log para {len(df)} pedidos; latência do servidor não anexada.")
    df.to_csv(out, index=False)

    measured = df[~df["warmup"]]
    ok = measured[measured["status_code"] == 200]
    print(f"\nConcluído em {elapsed:.1f} s ({len(df) / elapsed:.1f} pedidos/s).")
    print(f"Medidos: {len(measured)} | HTTP 200: {len(ok)} | falhas: {len(measured) - len(ok)}")
    if len(ok):
        p = np.percentile(ok["latency_ms"], [50, 90, 95, 99])
        print(f"p50 {p[0]:.1f} ms | p90 {p[1]:.1f} ms | p95 {p[2]:.1f} ms | p99 {p[3]:.1f} ms")
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()
