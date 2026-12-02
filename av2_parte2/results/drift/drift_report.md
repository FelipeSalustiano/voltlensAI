# Relatório de drift — referência × produção

Respostas HTTP 200: referência 120, produção 150, controle 100. Fonte das variáveis: Controle = log do servidor, Produção = log do servidor, Referência = log do servidor.

Limiares: KS alerta se D ≥ 0,10; PSI estável < 0,10, investigar até 0,25, mudança forte acima. Mínimo de 8 observações por lado.

## Referência × Produção

| Variável | Papel | Tipo (regra) | Métrica | Valor | valor-p | D crítico (α=5%) | Alerta | PSI por decis (compl.) | Mediana ref → outro |
|---|---|---|---|---:|---:|---:|---|---:|---|
| `pixel_mean` | entrada (principal) | contínua — real em [0, 255] (média de intensidades de pixel) | KS D | 0,303 | < 0,001 | 0,166 | **ALERTA** | 0,763 (MUDANÇA FORTE) | 125,03 → 108,38 |
| `confidence` | saída (principal) | contínua — real em [0, 1] (sigmoide do objectness) | KS D | 0,355 | < 0,001 | 0,166 | **ALERTA** | 0,923 (MUDANÇA FORTE) | 0,67 → 0,65 |
| `detected` | complementar | discreta — booleana (True/False) | PSI | 0,348 | — | — | **MUDANÇA FORTE** | — | 1,00 → 1,00 |
| `pixel_std` | complementar | contínua — real ≥ 0 (desvio-padrão de intensidades) | KS D | 0,432 | < 0,001 | 0,166 | **ALERTA** | 1,115 (MUDANÇA FORTE) | 62,55 → 47,62 |

## Referência × Controle (sanidade)

| Variável | Papel | Tipo (regra) | Métrica | Valor | valor-p | D crítico (α=5%) | Alerta | PSI por decis (compl.) | Mediana ref → outro |
|---|---|---|---|---:|---:|---:|---|---:|---|
| `pixel_mean` | entrada (principal) | contínua — real em [0, 255] (média de intensidades de pixel) | KS D | 0,107 | 0,528 | 0,184 | **ATENÇÃO** | 0,085 (ESTÁVEL) | 125,03 → 126,32 |
| `confidence` | saída (principal) | contínua — real em [0, 1] (sigmoide do objectness) | KS D | 0,080 | 0,847 | 0,184 | **ESTÁVEL** | 0,103 (INVESTIGAR) | 0,67 → 0,67 |
| `detected` | complementar | discreta — booleana (True/False) | PSI | 0,000 | — | — | **ESTÁVEL** | — | 1,00 → 1,00 |
| `pixel_std` | complementar | contínua — real ≥ 0 (desvio-padrão de intensidades) | KS D | 0,148 | 0,164 | 0,184 | **ATENÇÃO** | 0,210 (INVESTIGAR) | 62,55 → 60,43 |

Semáforo KS: ESTÁVEL se D < limiar; ATENÇÃO se D ≥ limiar mas D < D crítico (diferença compatível com ruído de amostragem para esse n); ALERTA se D ≥ limiar e D ≥ D crítico.

Sensibilidade do PSI discreto à suavização:

- `detected` (Referência × Produção): PSI com ε = 1e-6 = 0,348; com ε = 1e-4 = 0,194; com Laplace (+0,5) = 0,071. Categoria ausente na referência faz o ε dominar o índice.

## Produção quebrada por condição de captura (KS contra a referência inteira)

| condição | n | D pixel_mean | D crítico pixel_mean | alerta pixel_mean | mediana pixel_mean | D confidence | D crítico confidence | alerta confidence | mediana confidence | não detectados |
|---|---|---|---|---|---|---|---|---|---|---|
| normal | 46 | 0,150 | 0,236 | ATENÇÃO | 117,412 | 0,192 | 0,236 | ATENÇÃO | 0,670 | 0 |
| pouca luz | 30 | 0,950 | 0,277 | ALERTA | 37,047 | 1,000 | 0,277 | ALERTA | 0,214 | 5 |
| superexposição | 15 | 0,700 | 0,372 | ALERTA | 188,703 | 0,217 | 0,372 | ATENÇÃO | 0,676 | 0 |
| desfoque de movimento | 22 | 0,289 | 0,315 | ATENÇÃO | 113,435 | 0,533 | 0,315 | ALERTA | 0,653 | 0 |
| compressão (WhatsApp) | 22 | 0,149 | 0,315 | ATENÇÃO | 127,819 | 0,418 | 0,315 | ALERTA | 0,643 | 0 |
| inclinada | 15 | 0,183 | 0,372 | ATENÇÃO | 128,090 | 0,233 | 0,372 | ATENÇÃO | 0,673 | 0 |

## Latência por conjunto (cliente, ms)

| Conjunto | p50 | p95 |
|---|---:|---:|
| Controle | 136,1 | 144,8 |
| Produção | 163,2 | 204,7 |
| Referência | 135,2 | 151,3 |

Figuras: `fig_drift_pixel_mean.png`, `fig_drift_confidence.png`, `fig_drift_detected.png`, `fig_drift_pixel_std.png`, `fig_by_condition.png`.
