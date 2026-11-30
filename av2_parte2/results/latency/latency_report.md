# Relatório de latência — `POST /predict`

Fonte: latency_raw_conc4.csv, latency_raw_seq.csv. Aquecimento e respostas com erro excluídos. Percentis por interpolação linear (numpy, tipo 7 de Hyndman & Fan); IC 95% por bootstrap (2.000 reamostragens).

| Estatística (ms) | Sequencial (1 cliente) | Concorrente (4 clientes) |
|---|---:|---:|
| n (HTTP 200) | 500 | 500 |
| mínimo | 88,4 | 413,5 |
| Q1 (p25) | 134,9 | 538,5 |
| mediana (p50) | 139,6 | 555,2 |
| Q3 (p75) | 143,8 | 602,2 |
| p90 | 153,5 | 636,8 |
| p95 | 163,6 | 650,9 |
| p99 | 196,8 | 691,3 |
| máximo | 391,1 | 698,2 |
| IQR | 9,0 | 63,7 |
| MAD | 4,5 | 20,4 |
| média (referência) | 140,3 | 567,8 |
| outliers (Tukey) | 72 | 4 |
| IC 95% do p50 | 139,1 – 140,1 | 553,0 – 559,1 |
| IC 95% do p95 | 158,3 – 168,7 | 643,9 – 655,7 |
| IC 95% do p99 | 181,2 – 219,0 | 659,3 – 692,8 |

## SLA: p95 < 400 ms

- **Sequencial (1 cliente):** p95 = 163,6 ms → **CUMPRIDO** (mesmo no limite superior do IC 95%); folga de 236,4 ms. Erros HTTP: 0 de 500.
- **Concorrente (4 clientes):** p95 = 650,9 ms → **VIOLADO**; folga de -250,9 ms. Erros HTTP: 0 de 500.

## Leitura automática

- **Sequencial (1 cliente):** metade dos pedidos respondeu em até 139,6 ms e 95% em até 163,6 ms. A cauda (p99/p50) é 1,41×. O p99 se apoia em apenas 5 observações acima dele, por isso o IC do p99 é o mais largo.
  Dentro do `predict` a mediana é 130,4 ms; o restante (≈ 8,8 ms na mediana) é HTTP, decodificação e serialização.
- **Concorrente (4 clientes):** metade dos pedidos respondeu em até 555,2 ms e 95% em até 650,9 ms. A cauda (p99/p50) é 1,25×. O p99 se apoia em apenas 5 observações acima dele, por isso o IC do p99 é o mais largo.

Figuras: `fig_box_violin.png`, `fig_scenarios.png`, `fig_ecdf.png`, `fig_series.png`.
