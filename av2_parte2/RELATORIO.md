# VoltLens AI — AV2, Parte 2: latência e drift do `POST /predict`

**Integrantes:** Felipe Salustiano, Helder Barros, Kevin Sales, Lucas Jerônimo Mendes e Lucas Rafael.

Relatório breve do que foi feito e do que os números mostram. O manual de uso dos scripts está em [`README.md`](README.md) e as referências em [`REFERENCIAS.md`](REFERENCIAS.md).

**Serviço medido:** API BentoML da Parte 1 (`MeterDetectionService`, endpoint `POST /predict`), sem nenhuma alteração no código do serviço.
**Ambiente da medição:** Windows 11 Home (build 26200), Intel Core i5-10300H (4 núcleos, 8 threads, 2,5 GHz), 7,9 GB de RAM, só CPU (PyTorch na versão CPU, com 4 threads), Python 3.10.11, BentoML 1.4.39, PyTorch 2.14.1. Cliente e servidor na mesma máquina. Os números absolutos mudam de máquina para máquina; o método, não. As medições usaram o endereço `127.0.0.1`, e não `localhost`: no Windows, `localhost` tenta primeiro o IPv6 (`::1`), o BentoML escuta só em IPv4, e cada conexão ganharia cerca de 2 s de espera sem relação com o serviço.

---

## 1. Percentis do tempo de resposta

### O que foi feito

`latency_benchmark.py` enviou **500 pedidos medidos** (mais 10 de aquecimento, descartados) ao `POST /predict`, com imagens do conjunto de referência (todas 360×480, ~41 kB), e cronometrou no cliente a ida e volta de cada um. Esse é o tempo que um SLA mede. O script também leu o `logs/inference.log` da Parte 1 e anexou a latência que o próprio serviço registrou dentro do `predict`, para separar "tempo de inferência" de "tempo de HTTP".

Foram dois cenários:

- **Sequencial:** um cliente, um pedido por vez. É o cenário principal.
- **Concorrente:** quatro clientes simultâneos, para ver como a cauda se comporta com fila.

`latency_report.py` resume tudo só com estatística de ordem (não paramétrica): mínimo, quartis, mediana, p90, p95, p99, máximo, IQR e MAD. Para cada percentil, o intervalo de confiança de 95% vem de bootstrap com 2.000 reamostragens.

### Resultados

| Estatística (ms) | Sequencial (1 cliente) | Concorrente (4 clientes) |
|---|---:|---:|
| n (HTTP 200, 0 erros) | 500 | 500 |
| mínimo | 88,4 | 413,5 |
| Q1 | 134,9 | 538,5 |
| **mediana (p50)** | **139,6** | **555,2** |
| Q3 | 143,8 | 602,2 |
| **p90** | **153,5** | **636,8** |
| **p95** | **163,6** (IC 95%: 158,3–168,7) | **650,9** (IC 95%: 643,9–655,7) |
| **p99** | **196,8** (IC 95%: 181,2–219,0) | **691,3** (IC 95%: 659,3–692,8) |
| máximo | 391,1 | 698,2 |
| IQR / MAD | 9,0 / 4,5 | 63,7 / 20,4 |

![Boxplot e violino da latência sequencial, cliente e servidor](results/latency/fig_box_violin.png)

![Boxplot e violino por cenário, com a linha do SLA](results/latency/fig_scenarios.png)

![ECDF da latência com os percentis marcados](results/latency/fig_ecdf.png)

### Explicação

- **Como ler os percentis.** No cenário sequencial, metade dos pedidos respondeu em até 139,6 ms (p50), 90% em até 153,5 ms (p90), 95% em até 163,6 ms (p95) e 99% em até 196,8 ms (p99). A distribuição é estreita (IQR de 9 ms), com a massa concentrada entre 135 e 144 ms, e tem uma cauda fina à direita: só 4 pedidos passaram de 200 ms, e o máximo (391 ms) é um pico isolado. Como a caixa é muito estreita, a regra de 1,5·IQR marca 72 pontos fora dos bigodes (34 abaixo e 38 acima), mas o violino mostra um único modo: são oscilações em torno da mediana, não um segundo comportamento. O gráfico pedido a pedido (`fig_series.png`) confirma que não há tendência de piora ao longo do teste, e que os picos aparecem também na latência do servidor, ou seja, vêm da inferência e não do HTTP.
- **Onde o tempo é gasto.** Dentro do `predict`, a mediana é 130,4 ms (p95 de 147,9 ms). Sobram cerca de 8,8 ms na mediana para HTTP, decodificação do JPEG pelo BentoML e serialização do JSON. Ou seja, quase todo o tempo é da própria rede neural.
- **Por que mediana e percentis, e não média ± desvio.** Latência é assimétrica e limitada à esquerda. A média (140,3 ms) já fica acima da mediana por causa da cauda. Um SLA escrito sobre a média esconderia justamente os pedidos lentos, que são os que o usuário percebe.
- **Confiabilidade de cada percentil.** Com n = 500, o p95 é bem estimado (IC de 158,3 a 168,7 ms, cerca de ±5 ms). O p99 se apoia em só 5 observações acima dele, por isso o IC é bem mais largo (181,2–219,0 ms). Para acompanhar p99 com segurança, são precisos milhares de pedidos.
- **SLA de exemplo (p95 < 400 ms).** No cenário sequencial, o SLA é cumprido com folga de 236,4 ms, mesmo no limite superior do IC. Com 4 clientes simultâneos, é **violado**: o p95 vai a 650,9 ms, 250,9 ms acima do limite. Nenhum dos 500 pedidos desse cenário respondeu em menos de 400 ms (o mínimo foi 413,5 ms).
- **Achado operacional: o servidor atende um pedido por vez.** A vazão quase não muda entre os cenários (~7,1 pedidos/s sequencial e ~7,0 pedidos/s com 4 clientes). Com 4 clientes, cada pedido passa a esperar na fila e a latência sobe cerca de 4× (p50 de 140 → 555 ms). Pela mesma proporção (p95 ≈ k × 164 ms para k clientes), o p95 fica perto de 330 ms com 2 clientes e passa dos 400 ms a partir de 3. É uma extrapolação, não uma medida, mas ela bate com o cenário medido: 4 × 164 ≈ 655 ms, contra 650,9 ms observados. Se o serviço precisar de mais concorrência, o caminho é configurar mais workers no BentoML ou fazer inferência em lote, não otimizar o modelo.

---

## 2. Conjuntos de referência e de produção

O modelo da Parte 1 foi treinado em imagens da Neoenergia que não estão no repositório. Por isso, seguimos o caminho do enunciado para quem não tem o conjunto de treino à mão: a **referência é um conjunto curado de entradas consideradas ideais**. `build_datasets.py` monta tudo a partir de 18 fotos reais de medidores (`data/base/`), de forma determinística (sementes fixas):

- 5 fotos de exemplo do grupo (360×480), as mesmas de `images/` da Parte 1;
- 13 fotos de campo tiradas com celular (1200×1600 e 900×1600), do repositório do grupo (`braintech/data/imgs_raw_test`).

A planilha [`data/base/curadoria.csv`](data/base/curadoria.csv) registra a avaliação de cada foto. 10 delas foram marcadas como ideais: o medidor está visível e há luz suficiente. Imperfeições comuns em campo, como reflexo no vidro ou um papel cobrindo parte do medidor (`dataset_03`), não excluem a foto. As 8 excluídas têm tampa fechada, pouca luz ou mão na frente, ou não mostram um medidor.

| Conjunto | Imagens | Como foi feito |
|---|---:|---|
| **Referência** | 120 | As 10 fotos ideais e variações leves de cada uma (recorte de até 12%, rotação de ±3°, brilho e contraste ±10%, JPEG de qualidade 85–95), sempre no formato do treino (360×480). Simula novas capturas boas. |
| **Produção** | 150 | As 18 fotos, na resolução do celular, com uma mistura de condições de campo: 30% normal, 20% pouca luz, 10% superexposição, 15% desfoque de movimento, 15% recompressão tipo WhatsApp e 10% foto inclinada. As próprias fotos já trazem casos difíceis reais: tampa fechada, caixa escura, uma tomada no lugar do medidor e mão na frente. |
| **Controle** (extra) | 100 | Nova amostra da mesma distribuição da referência, com outra semente. Serve de prova de sanidade: comparar a referência com ela deve dar drift baixo. |

Todos os 370 inputs são válidos: as respostas foram 100% HTTP 200. Cada conjunto tem um `manifest.csv` com a foto de origem, a condição e os parâmetros de cada imagem.

---

## 3. KS e PSI entre referência e produção

### Variáveis monitoradas e métrica escolhida

O log da Parte 1 registra, por pedido, `input.pixel_mean` (média das intensidades de pixel da imagem em tons de cinza) e `output.confidence` (confiança da melhor caixa). Essas são as duas variáveis principais:

| Variável | Papel | Tipo pela regra do enunciado | Métrica |
|---|---|---|---|
| `pixel_mean` | entrada | contínua: intensidade de pixel em [0, 255], tratada como real | **KS** |
| `confidence` | saída | contínua: real em [0, 1] | **KS** |
| `detected` | saída (complementar) | booleana, logo não contínua | **PSI** |

`submit_datasets.py` enviou cada conjunto separadamente, um pedido por vez, e leu as variáveis do próprio `logs/inference.log` do servidor. Para os 370 pedidos, os valores do log bateram com os calculados no cliente (`pixel_mean`) e com o corpo da resposta (`confidence`). `drift_report.py` calcula:

- **KS:** D = máx |F_ref(x) − F_prod(x)| entre as funções de distribuição empíricas. O cálculo é feito à mão e conferido com `scipy.stats.ks_2samp`, que também dá o valor-p.
- **PSI:** Σ (q − p)·ln(q/p) sobre as massas de cada categoria, com ε = 10⁻⁶ para massas nulas, como na aula 008.

Como complemento, o relatório também calcula o PSI por decis da referência para as variáveis contínuas.

**Semáforo.** Para o KS, o ponto de partida é o limiar da aula 003: D ≥ 0,10 → alerta. O conjunto de controle mostrou que, com n ≈ 100, só o ruído de amostragem já produz D ≈ 0,10 (veja abaixo). Por isso, o alerta passou a exigir também que D supere o **D crítico** do teste a 5%, dado por 1,358·√((n+m)/(n·m)) e igual a 0,166 para 120 × 150. Entre o limiar e o D crítico, o estado é **ATENÇÃO**. Para o PSI, os cortes são os clássicos: < 0,10 estável, 0,10–0,25 investigar, > 0,25 mudança forte.

### Resultados

| Comparação | Variável | Métrica | Valor | valor-p | D crítico | Estado |
|---|---|---|---:|---:|---:|---|
| Referência × **Produção** | `pixel_mean` (entrada) | KS D | **0,303** | < 0,001 | 0,166 | 🚨 **ALERTA** |
| Referência × **Produção** | `confidence` (saída) | KS D | **0,355** | < 0,001 | 0,166 | 🚨 **ALERTA** |
| Referência × **Produção** | `detected` (saída, compl.) | PSI | 0,348 | — | — | 🚨 MUDANÇA FORTE* |
| Referência × Controle | `pixel_mean` | KS D | 0,107 | 0,53 | 0,184 | ⚠️ ATENÇÃO |
| Referência × Controle | `confidence` | KS D | 0,080 | 0,85 | 0,184 | ✅ ESTÁVEL |
| Referência × Controle | `detected` | PSI | 0,000 | — | — | ✅ ESTÁVEL |

\* Veja a ressalva sobre o PSI de `detected` mais abaixo.

![KS da luminância média: CDFs e histogramas](results/drift/fig_drift_pixel_mean.png)

![KS da confiança: CDFs e histogramas](results/drift/fig_drift_confidence.png)

![Entrada e saída por condição de captura](results/drift/fig_by_condition.png)

### Explicação

- **Entrada (`pixel_mean`, D = 0,303).** A maior distância entre as CDFs fica em torno de luminância 65. Ali, só 2% das imagens de referência são mais escuras, contra 32% das de produção. Em outras palavras, quase um terço da produção é mais escura do que qualquer imagem "ideal". A produção também tem uma cauda clara (superexposição, mediana 189) que a referência nunca mostra. O valor-p < 0,001 e D muito acima do crítico descartam o acaso: o modelo está recebendo fotos que não se parecem com aquelas para as quais está preparado.
- **Saída (`confidence`, D = 0,355).** A mediana quase não se move (0,674 → 0,652), mas a CDF mostra o que a mediana esconde. Na referência, a confiança mínima é 0,59. Na produção, 29% das respostas ficam abaixo de 0,5, num segundo modo entre 0,1 e 0,4. É o modelo reagindo a entradas fora do padrão. O KS pega essa mudança de forma, que a média e a mediana não pegam.
- **De onde vem o drift.** Quebrando a produção por condição (figura acima e `drift_by_condition.csv`), as fotos com **pouca luz** respondem quase sozinhas pelo deslocamento: D = 0,95 na entrada e D = 1,00 na saída, com confiança mediana de 0,21. Todos os 5 "não detectados" estão aí. **Superexposição** altera muito a entrada (D = 0,70), mas quase não afeta a saída (D = 0,22, abaixo do crítico): o modelo tolera foto clara. **Desfoque** e **compressão tipo WhatsApp** são o caso contrário: mexem pouco na luminância (D = 0,29 e 0,15, abaixo do crítico), mas derrubam a confiança (D = 0,53 e 0,42, alerta). Por isso vale monitorar entrada **e** saída: cada uma enxerga um tipo de problema. Mesmo a condição **normal** já fica em ATENÇÃO (D = 0,15 na entrada e 0,19 na saída, abaixo do crítico): a produção inclui as 8 fotos que a curadoria deixou fora da referência e está na resolução do celular. Parte do deslocamento vem dessa diferença de população, não só das condições simuladas.
- **Prova de sanidade (controle).** Contra uma nova amostra da mesma distribuição, `confidence` fica estável (D = 0,08, p = 0,85). `pixel_mean` dá D = 0,107, logo acima do limiar 0,10 da aula, mas com p = 0,53. Isso é ruído de amostragem. Com o limiar puro, o painel daria um alarme falso. Por isso o semáforo combina o limiar com o D crítico, que depende de n. O limiar de 0,10 da aula foi pensado para histogramas de pixels, com milhões de observações. Com cerca de 100 imagens, a flutuação natural de D é dessa ordem.
- **Limitação: imagens derivadas da mesma foto.** As 120 imagens de referência vêm de 10 fotos, e as 150 de produção vêm de 18. Imagens geradas da mesma foto não são independentes, mas o valor-p e o D crítico do KS supõem que são. Por isso, os valores-p acima são otimistas, e o controle mede o ruído das variações, não o de fotos novas. No caso extremo, contando só as fotos (10 × 18), o D crítico sobe para 0,54, e o D geral da produção (0,303 e 0,355) não passaria dele. O drift das fotos com **pouca luz** (D = 0,95 e 1,00, vindo de 16 fotos diferentes) passa mesmo nesse caso extremo. Para um valor-p confiável no conjunto todo, seriam precisas mais fotos-base, e não mais variações das mesmas.
- **Ressalva sobre o PSI de `detected`.** A referência não tem nenhum "não detectado" e a produção tem 5 em 150 (3,3%). Uma categoria vazia num dos lados faz o ε dominar o índice: o PSI é 0,348 com ε = 10⁻⁶, 0,194 com ε = 10⁻⁴ e 0,071 com suavização de Laplace (+0,5 por categoria). O sinal é real (surgiu um tipo de resposta que nunca apareceu), mas a magnitude depende da suavização. Por isso `detected` fica como variável complementar, e a decisão se apoia no KS de `confidence`.
- **O que o monitoramento não pega.** A foto de uma tomada (campo_11) recebe confiança mediana de 0,60, e uma caixa fechada (campo_04) recebe 0,62, perto dos medidores reais. Essas entradas não se destacam em `pixel_mean` nem em `confidence`. KS e PSI dizem se os dados mudaram, não se o modelo acertou. Para medir acerto, é preciso comparar com rótulos (ground truth), como já ressalvado na Parte 1.
- **Latência por conjunto.** A produção também é mais lenta (p95 de 204,7 ms contra 151,3 ms na referência): as fotos de celular são maiores (~60 kB, 780 px de largura na mediana) e custam mais para decodificar e redimensionar. Drift de dados também afeta o SLA.

### Conclusão

O serviço cumpre com folga um SLA de p95 < 400 ms com um cliente, mas atende um pedido por vez: com 4 clientes simultâneos o SLA já é violado (p95 de 650,9 ms), e pela extrapolação o limite fica entre 2 e 3 clientes. Nos dados, a produção simulada se afasta da referência de forma estatisticamente clara, tanto na entrada (D = 0,303) quanto na saída (D = 0,355), e o controle mostra que o alerta não é ruído das variações. Como as imagens vêm de poucas fotos-base, a evidência mais firme é a da foto com pouca luz, que também é a principal causa do drift. Em produção, isso pede duas ações: orientar a captura (flash, enquadramento) e, depois, retreinar com imagens escuras, desfocadas e comprimidas. O próprio KS por janela pode servir de gatilho para esse retreino.

---

## Entregáveis

| Item | Onde |
|---|---|
| Relatório (este arquivo) | `av2_parte2/RELATORIO.md` |
| Manual de uso | `av2_parte2/README.md` |
| Scripts | `build_datasets.py`, `latency_benchmark.py`, `latency_report.py`, `submit_datasets.py`, `drift_report.py`, `run_all.py`, `common.py` |
| Dashboard Streamlit (extra) | `av2_parte2/app.py` |
| Dados | `av2_parte2/data/` (fotos-base, curadoria e os três conjuntos com `manifest.csv`) |
| Resultados | `av2_parte2/results/` (CSVs brutos, JSON, relatórios gerados e figuras, além do trecho do log do servidor desta execução) |
| Referências | `av2_parte2/REFERENCIAS.md` |

## Uso de Inteligência Artificial

Ferramentas de IA generativa foram usadas como apoio na escrita dos scripts, do dashboard e deste texto. O código foi executado contra o serviço real e os números deste relatório vêm dos arquivos em `results/`.
