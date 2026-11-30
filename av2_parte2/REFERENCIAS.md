# Referências bibliográficas — AV2, Parte 2

Formato ABNT (NBR 6023). Entre colchetes, onde cada referência foi usada.

## Testes de distribuição e drift

1. MASSEY JR., F. J. The Kolmogorov-Smirnov test for goodness of fit. **Journal of the American Statistical Association**, v. 46, n. 253, p. 68–78, 1951. DOI: 10.1080/01621459.1951.10500769. [estatística D e teste KS]
2. SMIRNOV, N. Table for estimating the goodness of fit of empirical distributions. **The Annals of Mathematical Statistics**, v. 19, n. 2, p. 279–281, 1948. DOI: 10.1214/aoms/1177730256. [KS para duas amostras e valor crítico]
3. WIKIPÉDIA. **Teste Kolmogorov-Smirnov — Teste Kolmogorov-Smirnov biamostral**. Disponível em: https://pt.wikipedia.org/wiki/Teste_Kolmogorov-Smirnov#Teste_Kolmogorov-Smirnov_biamostral. Acesso em: 28 nov. 2026. [fórmula de D e de c(α)·√((n+m)/(n·m))]
4. KULLBACK, S.; LEIBLER, R. A. On information and sufficiency. **The Annals of Mathematical Statistics**, v. 22, n. 1, p. 79–86, 1951. DOI: 10.1214/aoms/1177729694. [divergência KL]
5. WIKIPEDIA. **Kullback–Leibler divergence — Symmetrised divergence**. Disponível em: https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence#Symmetrised_divergence. Acesso em: 28 nov. 2026. [PSI como KL simetrizada]
6. SIDDIQI, N. **Credit risk scorecards**: developing and implementing intelligent credit scoring. Hoboken: Wiley, 2006. [PSI e faixas 0,10 / 0,25]
7. YURDAKUL, B. **Statistical properties of population stability index**. 2018. Tese (Doutorado em Estatística) – Western Michigan University, Kalamazoo, 2018. [comportamento do PSI com amostras finitas e faixas]
8. TAPLIN, R.; HUNT, C. The population accuracy index: a new measure of population stability for model monitoring. **Risks**, v. 7, n. 2, art. 53, 2019. DOI: 10.3390/risks7020053. [limitações do PSI]
9. GAMA, J. et al. A survey on concept drift adaptation. **ACM Computing Surveys**, v. 46, n. 4, art. 44, 2014. DOI: 10.1145/2523813. [conceito de drift]
10. RABANSER, S.; GÜNNEMANN, S.; LIPTON, Z. C. Failing loudly: an empirical study of methods for detecting dataset shift. In: **Advances in Neural Information Processing Systems 32 (NeurIPS 2019)**. 2019. [KS por variável como detector de mudança de dados]

## Estatística descritiva não paramétrica e gráficos

11. HYNDMAN, R. J.; FAN, Y. Sample quantiles in statistical packages. **The American Statistician**, v. 50, n. 4, p. 361–365, 1996. DOI: 10.1080/00031305.1996.10473566. [definição dos percentis (tipo 7, padrão do numpy)]
12. TUKEY, J. W. **Exploratory data analysis**. Reading: Addison-Wesley, 1977. [boxplot e regra de 1,5·IQR]
13. HINTZE, J. L.; NELSON, R. D. Violin plots: a box plot–density trace synergism. **The American Statistician**, v. 52, n. 2, p. 181–184, 1998. DOI: 10.1080/00031305.1998.10480559. [gráfico de violino]
14. EFRON, B.; TIBSHIRANI, R. J. **An introduction to the bootstrap**. New York: Chapman & Hall, 1993. [intervalos de confiança dos percentis]

## Latência, percentis e SLA

15. BEYER, B. et al. (org.). **Site reliability engineering**: how Google runs production systems. Sebastopol: O'Reilly, 2016. Cap. 4: Service Level Objectives. [SLI/SLO/SLA e uso de percentis]
16. DEAN, J.; BARROSO, L. A. The tail at scale. **Communications of the ACM**, v. 56, n. 2, p. 74–80, 2013. DOI: 10.1145/2408776.2408794. [importância da cauda p95/p99]

## Material da disciplina e software

17. GALLINDO, L. **bentoML-processamento-imagens**: `service.py`. GitHub. Disponível em: https://github.com/lgallindo/bentoML-processamento-imagens/blob/main/service.py. Acesso em: 28 nov. 2026.
18. GALLINDO, L. **Aula 003 — Alerta KS de drift (BentoML + Streamlit)**. GitHub. Disponível em: https://github.com/lgallindo/bentoML-processamento-imagens/tree/main/003_ks_drift_alert_streamlit. Painel: https://ks-drift-alert.streamlit.app/. Acesso em: 28 nov. 2026. [limiar D ≥ 0,10 e mínimo de 8 observações]
19. GALLINDO, L. **Aula 008 — Alerta PSI de drift (BentoML + Streamlit)**. GitHub. Disponível em: https://github.com/lgallindo/bentoML-processamento-imagens/tree/main/008_psi_drift_alert_streamlit. Painel: https://psi-drift-alert.streamlit.app/. Acesso em: 28 nov. 2026. [PSI com ε = 10⁻⁶ e faixas por quantis da referência]
20. VIRTANEN, P. et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. **Nature Methods**, v. 17, p. 261–272, 2020. DOI: 10.1038/s41592-019-0686-2. [`scipy.stats.ks_2samp`]
21. BENTOML. **BentoML documentation**. Disponível em: https://docs.bentoml.com/. Acesso em: 28 nov. 2026.
22. STREAMLIT. **Streamlit documentation**. Disponível em: https://docs.streamlit.io/. Acesso em: 28 nov. 2026.
