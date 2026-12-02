# AV2 · Parte 2 — Monitoramento estatístico do VoltLens AI

Scripts e dashboard que medem o **tempo de resposta** do `POST /predict` (percentis p50/p90/p95/p99, boxplot e violino) e o **drift** entre um conjunto de referência e um de produção (Kolmogorov–Smirnov para variáveis contínuas, PSI para as demais).

- O que foi feito e os resultados: [`RELATORIO.md`](RELATORIO.md)
- Referências bibliográficas: [`REFERENCIAS.md`](REFERENCIAS.md)
- Este arquivo: **manual de uso**

## Sumário

1. [Estrutura da pasta](#1-estrutura-da-pasta)
2. [Pré-requisitos e instalação](#2-pré-requisitos-e-instalação)
3. [Execução rápida (tudo de uma vez)](#3-execução-rápida-tudo-de-uma-vez)
4. [Passo a passo, script por script](#4-passo-a-passo-script-por-script)
5. [Dashboard Streamlit](#5-dashboard-streamlit)
6. [Usando outros dados (fotos reais, servidor remoto)](#6-usando-outros-dados-fotos-reais-servidor-remoto)
7. [Formato dos arquivos gerados](#7-formato-dos-arquivos-gerados)
8. [Como as métricas são calculadas](#8-como-as-métricas-são-calculadas)
9. [Problemas comuns](#9-problemas-comuns)

---

## 1. Estrutura da pasta

```text
monitoring_statistics/
├── README.md                 # este manual
├── RELATORIO.md              # relatório breve com os resultados
├── REFERENCIAS.md            # bibliografia
├── common.py                 # funções compartilhadas (KS, PSI, percentis, cliente HTTP)
├── build_datasets.py         # item 2: monta referência, produção e controle
├── latency_benchmark.py      # item 1: envia ≥100 pedidos e mede o tempo de resposta
├── latency_report.py         # item 1: percentis, boxplot, violino e SLA
├── submit_datasets.py        # item 3: envia os conjuntos e registra as respostas
├── drift_report.py           # item 3: KS / PSI entre referência e produção
├── run_all.py                # roda os itens 1–3 em sequência
├── app.py                    # dashboard Streamlit (entregável extra)
├── data/
│   ├── base/                 # 18 fotos reais + curadoria.csv
│   ├── reference/            # 120 imagens + manifest.csv
│   ├── production/           # 150 imagens + manifest.csv
│   └── control/              # 100 imagens + manifest.csv
└── results/
    ├── latency/              # CSVs brutos, latency_summary.json, latency_report.md, figuras
    ├── drift/                # responses.csv, drift_summary.json, drift_report.md, figuras
    └── server_inference_log.jsonl   # trecho do logs/inference.log desta execução
```

Os scripts devem ser chamados **a partir da raiz do repositório** (`voltlensAI/`). Os caminhos padrão já apontam para as pastas acima.

## 2. Pré-requisitos e instalação

Os mesmos da Parte 1: Git, [`uv`](https://docs.astral.sh/uv/) e o Python de `.python-version`. As bibliotecas da Parte 2 (numpy, pandas, scipy, matplotlib, streamlit, plotly) ficam num grupo de dependências separado, `monitoring`, no `pyproject.toml`. Assim, o serviço continua leve.

```bash
uv sync --group monitoring
```

Todos os comandos abaixo usam `uv run --group monitoring ...`, então não é preciso ativar ambiente nenhum.

## 3. Execução rápida (tudo de uma vez)

São dois terminais, como na Parte 1.

**Terminal 1 — servidor** (deixe aberto):

```bash
uv run bentoml serve src/voltlensai/service.py:MeterDetectionService
```

Espere a linha `Service MeterDetectionService initialized`.

**Terminal 2 — Parte 2 completa:**

```bash
uv run --group monitoring python monitoring_statistics/run_all.py
```

Leva alguns minutos (cerca de 5 num notebook com 4 núcleos, só CPU): monta os conjuntos, mede 500 pedidos sequenciais e 500 com 4 clientes, gera o relatório de latência, envia os três conjuntos e gera o relatório de drift. Opções:

| Opção | Efeito |
|---|---|
| `--n 200` | Pedidos medidos por cenário de latência (mín. 100) |
| `--sla-ms 400` | Limite do SLA usado no relatório |
| `--skip-build` | Reaproveita os conjuntos de `data/` |
| `--skip-concurrent` | Não roda o cenário com 4 clientes |
| `--url http://host:3000/predict` | Outro endereço do servidor |

Depois, abra o dashboard (seção 5) ou leia `results/latency/latency_report.md` e `results/drift/drift_report.md`.

## 4. Passo a passo, script por script

Todos os scripts aceitam `--help`.

### 4.1 `build_datasets.py` — item 2 (não precisa do servidor)

```bash
uv run --group monitoring python monitoring_statistics/build_datasets.py
```

Lê `data/base/*.jpeg` e `data/base/curadoria.csv` e gera:

| Conjunto | Padrão | Conteúdo |
|---|---:|---|
| `data/reference/` | 120 | Só as fotos marcadas `referencia = sim` na curadoria, com variações leves, em 360×480 (formato do treino) |
| `data/production/` | 150 | As 18 fotos, na resolução nativa, com mistura de condições de campo (normal, pouca luz, superexposição, desfoque, compressão, inclinada) |
| `data/control/` | 100 | Mesma receita da referência, outra semente (prova de sanidade) |

| Opção | Padrão | Descrição |
|---|---|---|
| `--n-reference` | 120 | Tamanho da referência (aviso se < 100) |
| `--n-production` | 150 | Tamanho da produção |
| `--n-control` | 100 | Tamanho do controle |
| `--seed` | 2026 | Semente base; mesma semente = mesmos arquivos |

Para mudar o que conta como "ideal", edite a coluna `referencia` de `curadoria.csv`. Para mudar a mistura de produção, edite `PRODUCTION_MIX` no topo do script.

### 4.2 `latency_benchmark.py` — item 1 (precisa do servidor)

```bash
uv run --group monitoring python monitoring_statistics/latency_benchmark.py -n 500
uv run --group monitoring python monitoring_statistics/latency_benchmark.py -n 500 --concurrency 4
```

Envia `--warmup` pedidos de aquecimento (descartados da análise) e mais `-n` pedidos medidos. Cada pedido é cronometrado no cliente, da abertura da conexão até a leitura completa da resposta.

| Opção | Padrão | Descrição |
|---|---|---|
| `--url` | `http://127.0.0.1:3000/predict` | Endpoint medido |
| `-n`, `--requests` | 500 | Pedidos medidos (o enunciado pede ≥ 100) |
| `--warmup` | 10 | Pedidos iniciais descartados |
| `--images-dir` | `monitoring_statistics/data/reference` | Imagens enviadas, sorteadas com reposição |
| `--concurrency` | 1 | Clientes simultâneos |
| `--server-log` | `logs/inference.log` | Log do servidor para anexar a latência interna (só no modo sequencial) |
| `--scenario` | `seq` / `concN` | Rótulo do cenário no CSV |
| `--out` | `results/latency/latency_raw_<cenário>.csv` | Arquivo de saída |

### 4.3 `latency_report.py` — item 1

```bash
uv run --group monitoring python monitoring_statistics/latency_report.py --sla-ms 400 --sla-percentile 95
```

Lê todos os `results/latency/latency_raw_*.csv` e gera:

- `latency_report.md`: tabela com mínimo, quartis, p50/p90/p95/p99, máximo, IQR, MAD e IC 95% dos percentis, verificação do SLA e leitura automática;
- `latency_summary.json`: os mesmos números, para outros programas;
- `fig_box_violin.png`: boxplot e violino (cliente × tempo interno do servidor);
- `fig_scenarios.png`: boxplot e violino por cenário, com a linha do SLA;
- `fig_ecdf.png`: função de distribuição empírica com os percentis marcados;
- `fig_series.png`: latência pedido a pedido.

| Opção | Padrão | Descrição |
|---|---|---|
| `--inputs` | todos os `latency_raw_*.csv` | CSVs a analisar |
| `--sla-ms` | 400 | Limite do SLA (ms) |
| `--sla-percentile` | 95 | Percentil do contrato (50, 90, 95 ou 99) |
| `--out-dir` | `results/latency` | Pasta de saída |

### 4.4 `submit_datasets.py` — item 3 (precisa do servidor)

```bash
uv run --group monitoring python monitoring_statistics/submit_datasets.py
uv run --group monitoring python monitoring_statistics/submit_datasets.py --sets reference production
```

Envia cada conjunto separadamente, um pedido por vez, e grava `results/drift/responses.csv`. Se o servidor roda na mesma máquina, o script lê as linhas novas de `logs/inference.log` (o log da Parte 1). Ele confere que o `pixel_mean` do log é igual ao calculado no cliente e que a `confidence` do log é igual à da resposta, e então usa os valores do log. Se o log não estiver acessível, usa os do cliente, calculados com a mesma fórmula do `service.py`.

| Opção | Padrão | Descrição |
|---|---|---|
| `--url` | `http://127.0.0.1:3000/predict` | Endpoint |
| `--sets` | `reference production control` | Pastas de `data/` a enviar |
| `--server-log` | `logs/inference.log` | Passe `--server-log ""` se o servidor for remoto |
| `--out` | `results/drift/responses.csv` | Saída |

### 4.5 `drift_report.py` — item 3

```bash
uv run --group monitoring python monitoring_statistics/drift_report.py
uv run --group monitoring python monitoring_statistics/drift_report.py --input-var pixel_mean --output-var confidence --extra-vars detected pixel_std width
```

Para cada variável, aplica a regra do enunciado (contínua → KS; caso contrário → PSI) e gera `drift_report.md`, `drift_summary.json`, `drift_by_condition.csv` e as figuras `fig_drift_<variável>.png` e `fig_by_condition.png`.

| Opção | Padrão | Descrição |
|---|---|---|
| `--responses` | `results/drift/responses.csv` | Respostas registradas |
| `--reference` / `--production` | `reference` / `production` | Nomes dos conjuntos comparados |
| `--control` | `control` | Conjunto de sanidade (`""` para ignorar) |
| `--input-var` | `pixel_mean` | Variável de entrada principal |
| `--output-var` | `confidence` | Variável de saída principal |
| `--extra-vars` | `detected pixel_std` | Variáveis complementares |
| `--ks-threshold` | 0,10 | Limiar operacional de D (aula 003) |
| `--psi-bins` | 10 | Faixas por quantis da referência (PSI complementar) |
| `--psi-stable` / `--psi-shift` | 0,10 / 0,25 | Cortes do PSI |

Variáveis disponíveis: `pixel_mean`, `pixel_std`, `width`, `height` (entrada) e `confidence`, `detected` (saída).

## 5. Dashboard Streamlit

```bash
uv run --group monitoring streamlit run monitoring_statistics/app.py
```

O navegador abre em `http://localhost:8501`. São quatro abas:

1. **Latência:** p50/p90/p95/p99 com IC, selo do SLA, boxplot, violino, ECDF, tabela e série pedido a pedido. O botão "Rodar benchmark" mede ao vivo contra o servidor (≥ 100 pedidos).
2. **Conjuntos de dados:** tamanho de cada conjunto, mistura de condições e galeria de imagens.
3. **Drift (KS / PSI):** para `pixel_mean` e `confidence`, mostra D, valor-p, D crítico, estado, CDFs com o D desenhado e histogramas. Também dá para explorar qualquer outra variável. O filtro de **condições incluídas** simula outros mixes de produção: tire "pouca luz" e veja o D cair.
4. **Método e referências.**

Na barra lateral ficam os limiares (SLA, percentil, limiar de D, exigência do D crítico, faixas e cortes do PSI, ε) e o upload de CSVs próprios. Tudo é recalculado na hora.

## 6. Usando outros dados (fotos reais, servidor remoto)

- **Fotos reais de produção.** Crie uma pasta, por exemplo `monitoring_statistics/data/campo_real/`, e coloque os JPEGs nela. Sem `manifest.csv`, o `submit_datasets.py` monta um automaticamente (condição `nao_informada`). Depois rode:
  ```bash
  uv run --group monitoring python monitoring_statistics/submit_datasets.py --sets reference campo_real
  uv run --group monitoring python monitoring_statistics/drift_report.py --production campo_real --control ""
  ```
- **Imagens de treino como referência.** Se tiver acesso ao conjunto de treino, coloque uma amostra (≥ 100) em `data/treino/` e use `--sets treino ...` e `--reference treino`.
- **Servidor em outra máquina.** Passe `--url http://<host>:3000/predict` e `--server-log ""`. Os valores de entrada passam a ser calculados no cliente, com a mesma fórmula do serviço.
- **Windows / PowerShell.** Os comandos são iguais. Para quebrar linhas no PowerShell use crase (`` ` ``) em vez de `\`.

## 7. Formato dos arquivos gerados

**`results/latency/latency_raw_<cenário>.csv`:** uma linha por pedido.

| Coluna | Descrição |
|---|---|
| `seq` | Ordem do pedido |
| `scenario`, `concurrency` | Cenário e número de clientes |
| `warmup` | `True` para os pedidos de aquecimento |
| `image`, `payload_bytes` | Imagem enviada e tamanho |
| `sent_at_utc` | Horário de envio |
| `status_code`, `error` | Resposta HTTP |
| `latency_ms` | Ida e volta no cliente |
| `server_latency_ms`, `server_request_id` | Latência registrada pelo serviço (modo sequencial) |

**`results/drift/responses.csv`:** uma linha por imagem enviada.

| Coluna | Descrição |
|---|---|
| `set`, `file`, `base_id`, `condition` | Conjunto, arquivo, foto de origem e condição de captura |
| `status_code`, `client_latency_ms` | Resposta HTTP e tempo no cliente |
| `pixel_mean`, `pixel_std`, `width`, `height` | Variáveis de entrada monitoradas |
| `confidence`, `detected` | Variáveis de saída monitoradas |
| `resp_bbox_*` | Bounding box devolvida |
| `client_*`, `log_*`, `server_*` | Valores do cliente e do log do servidor, para auditoria |
| `source` | De onde vieram as variáveis (`log do servidor` ou `cliente`) |

**`data/<conjunto>/manifest.csv`:** `file`, `set`, `base_id`, `condition`, `bytes`, `width`, `height`, `pixel_mean`, `pixel_std`, `params` (JSON com os parâmetros da transformação).

## 8. Como as métricas são calculadas

- **Percentis:** `numpy.percentile` com interpolação linear (tipo 7 de Hyndman & Fan). IC 95% por bootstrap com 2.000 reamostragens. O IQR é Q3 − Q1, a MAD é a mediana de |x − mediana| e os outliers seguem a regra de Tukey (1,5·IQR).
- **Regra contínua × discreta** (`common.classify_variable`): reais, reais não negativos e inteiras com range > 100 são contínuas, como manda o enunciado. Intensidade de pixel (0–255) entra como contínua. Booleanas e categorias usam PSI.
- **KS:** D = máx |F_ref(x) − F_prod(x)| sobre as amostras completas, calculado à mão e conferido com `scipy.stats.ks_2samp` (que dá o valor-p). D crítico a α = 5%: 1,358·√((n+m)/(n·m)).
- **Semáforo KS:** ESTÁVEL se D < 0,10. ATENÇÃO se D ≥ 0,10 mas D < D crítico, ou seja, compatível com ruído de amostragem. ALERTA se D ≥ 0,10 e D ≥ D crítico. Abaixo de 8 observações por lado, INCONCLUSIVO.
- **PSI:** Σ (q_b − p_b)·ln(q_b / p_b), com ε = 10⁻⁶ nas massas nulas, como na aula 008. Faixas: categorias, para variáveis discretas, ou decis da referência com extremos abertos, no complemento das contínuas. Cortes: < 0,10 estável, 0,10–0,25 investigar, > 0,25 mudança forte. Para variáveis discretas com categoria vazia, o relatório mostra também a sensibilidade a ε = 10⁻⁴ e à suavização de Laplace.

## 9. Problemas comuns

| Sintoma | Causa e solução |
|---|---|
| `Servidor não respondeu em .../readyz` | O BentoML não está no ar ou está em outra porta. Suba o terminal 1 ou ajuste `--url`. |
| `ModuleNotFoundError: pandas` (ou scipy, streamlit) | Faltou o grupo: `uv sync --group monitoring` e `uv run --group monitoring ...`. |
| `log com N eventos novos para M pedidos; usando valores do cliente` | Outro processo também mandou pedidos durante a coleta, ou o log está em outro caminho. O resultado continua válido (valores do cliente). |
| Latência de ~2 s por pedido no Windows | `localhost` resolve primeiro para IPv6 (`::1`) e o BentoML escuta só em IPv4; o cliente espera ~2 s até cair para o IPv4. Já resolvido no endereço padrão dos scripts (`http://127.0.0.1:3000/predict`). Se passar `--url`, use `127.0.0.1`, não `localhost`. |
| Latências muito maiores que no relatório | É outra máquina, ou há outro programa usando a CPU. Rode de novo com a máquina ociosa e compare percentis, não valores isolados. |
| `logs/inference.log` cresceu muito | Cada execução completa acrescenta cerca de 1.400 linhas. O log não tem rotação (veja a Parte 1). |
