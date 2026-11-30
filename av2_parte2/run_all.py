"""Roda a Parte 2 inteira de uma vez (servidor precisa estar no ar).

    uv run --group monitoring python av2_parte2/run_all.py
    uv run --group monitoring python av2_parte2/run_all.py --skip-concurrent --n 200

Ordem: monta os conjuntos → mede latência (sequencial e com 4 clientes)
→ relatório de latência → submete os conjuntos → relatório de drift.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import DEFAULT_URL

HERE = Path(__file__).resolve().parent


def run(*args: str) -> None:
    cmd = [sys.executable, str(HERE / args[0]), *args[1:]]
    print(f"\n$ {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--n", type=int, default=500, help="pedidos medidos por cenário de latência")
    parser.add_argument("--sla-ms", default="400")
    parser.add_argument("--skip-build", action="store_true", help="reaproveita os conjuntos já gerados")
    parser.add_argument("--skip-concurrent", action="store_true", help="não roda o cenário com 4 clientes")
    args = parser.parse_args()

    if not args.skip_build:
        run("build_datasets.py")
    run("latency_benchmark.py", "--url", args.url, "-n", str(args.n))
    if not args.skip_concurrent:
        run("latency_benchmark.py", "--url", args.url, "-n", str(args.n), "--concurrency", "4")
    run("latency_report.py", "--sla-ms", args.sla_ms)
    run("submit_datasets.py", "--url", args.url)
    run("drift_report.py")
    print("\nPronto. Resultados em av2_parte2/results/. Dashboard: "
          "uv run --group monitoring streamlit run av2_parte2/app.py")


if __name__ == "__main__":
    main()
