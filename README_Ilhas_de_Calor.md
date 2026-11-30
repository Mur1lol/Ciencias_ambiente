# Análise e mitigação de ilhas de calor urbanas na região central de Curitiba

**Disciplina:** Ciências do Ambiente — UTFPR  
**Área:** Engenharia de Computação  
**Status:** concluído e unificado na malha de alta resolução (`100 × 100 m`, `2.870 quadras`), incluindo site-apresentação interativo com comparador *Antes | Depois* e referências recentes verificadas (2016–2026).

## 1. Contexto e objetivo

O projeto aplica a metodologia de engenharia CDIO (*Conceber, Desenhar, Implementar e Operar*) para diagnosticar ilhas de calor superficiais urbanas na região central de Curitiba e simular intervenções de arborização (*To-Be*) e cenários contrafactuais de supressão vegetal (*Hipótese A*).

**Pergunta de pesquisa:** Qual é a relação entre a cobertura vegetal (`NDVI`), a predominância de superfícies construídas (`NDBI`) e a temperatura superficial terrestre (`LST`) na região central de Curitiba, e qual é o potencial térmico de intervenções de aumento (ou redução) da vegetação?

**Hipótese:** quadras com menor cobertura vegetal e maior fração impermeabilizada tendem a registrar maiores temperaturas superficiais diurnas de verão.

> **Nota física importante (Zhou et al., 2019; USGS, 2024):** o estudo analisa **temperatura radiométrica superficial (`LST`)** medida pelos sensores infravermelhos `TIRS / TIRS-2` por volta das 10h15 locais em manhãs de céu limpo — não a temperatura do ar medida a 2 m do solo nem ondas de calor meteorológicas.

## 2. Região de estudo e coleta orbital (GEE)

- **Recorte espacial:** círculo de raio de **3,0 km** centrado na Praça Tiradentes (`longitude -49,2733°`, `latitude -25,4284°`), dividido em **2.870 quadras de `100 × 100 m`** (1 ha cada; **2.655 internas completas** e **215 recortadas na borda**, somando **27,92 km²** em `SIRGAS 2000 / UTM 22S — EPSG:31982`) ao longo de **24 bairros**.
- **Imagens:** `LANDSAT/LC08/C02/T1_L2` e `LANDSAT/LC09/C02/T1_L2` (nível `L2SP`), verão de `01/12/2025` a `20/03/2026` inclusive (`< 50%` de nuvens na cena), com remoção de nuvens, sombras, cirrus e saturação radiométrica (`QA_PIXEL` e `QA_RADSAT`), escala de agregação óptica de **30 m** e térmica nativa de **100 m** ([gee/coleta_landsat_100m.js](file:///d:/0_%20UTFPR/Periodo%2010/Ciencias_ambiente/gee/coleta_landsat_100m.js)).
- **Conversões oficiais USGS Collection 2:**
  - $\text{Reflectância} = \text{DN} \times 0,0000275 - 0,2$
  - $\text{LST (°C)} = \text{DN} \times 0,00341802 + 149,0 - 273,15$

## 3. Diagnóstico estatístico e espacial (*As-Is* — Grade 100 × 100 m)

Base principal: [data/Ilhas_de_Calor_Curitiba_100m.csv](file:///d:/0_%20UTFPR/Periodo%2010/Ciencias_ambiente/data/Ilhas_de_Calor_Curitiba_100m.csv) (**2.870 quadras**, zero valores nulos).

| Estatística | LST (°C) | NDVI | NDBI |
|---|---:|---:|---:|
| Média simples | 36,137 | 0,331 | −0,020 |
| Mediana | 36,136 | 0,315 | −0,010 |
| Mínimo | 29,363 | 0,059 | −0,503 |
| Percentil 10 ($P_{10}$) | 34,027 | 0,176 | −0,124 |
| Percentil 90 ($P_{90}$) | **38,244** | 0,493 | +0,080 |
| Máximo | 45,168 | 0,872 | +0,212 |
| Desvio padrão | 1,693 | 0,130 | 0,091 |
| Autocorrelação espacial ($I$ de Moran) | +0,732 | +0,597 | +0,553 |

- **Coerência urbana:** o miolo arborizado do **Passeio Público** registra mínimas de **32,16 °C**, enquanto o calçadão impermeável da **Praça Tiradentes** atinge **38,63 °C** (`NDVI = 0,143`).
- **Correlações ($n = 2.870$):**
  - `LST × NDVI`: Pearson $r = -0,412$ ($p = 4,1 \times 10^{-118}$), Spearman $\rho = -0,335$.
  - `LST × NDBI`: Pearson $r = +0,495$ ($p = 1,4 \times 10^{-177}$), Spearman $\rho = +0,438$.
  - `NDVI × NDBI`: Pearson $r = -0,913$ ($\text{VIF} = 5,98$).
- **Pontos críticos prioritários (`P1`):** **82 quadras** (`0,82 km²`, `2,86%` dos registros) apresentam simultaneamente $\text{LST} \ge P_{90}$ (`38,244 °C`) e $\text{NDVI} < 0,20$, com temperatura média de **39,25 °C**. Dessas 82 quadras, **80,5%** concentram-se nos bairros **Centro (46 ha)** e **Rebouças (20 ha)**.

## 4. Modelagem espacial e não linearidade

Com `GroupKFold` ($k = 5$) em blocos espaciais de ~1 km (Roberts et al., 2017):
- **Modelo de referência (média):** $\text{MAE} = 1,30\text{ °C}$, $\text{RMSE} = 1,69\text{ °C}$, $R^2 = -0,069$.
- **Regressão Linear Simples (`LST ~ NDVI`):** $\widehat{\text{LST}} = 37,916 - 5,373 \cdot \text{NDVI}$ ($\text{MAE} = 1,17\text{ °C}$, $\text{RMSE} = 1,55\text{ °C}$, $R^2_{\text{espacial}} = +0,115$; $R^2_{\text{amostra}} = 0,170$). IC 95% via *bootstrap* espacial por blocos de 1 km: inclinação entre **−6,94 e −3,67 °C / NDVI**.
- **Curva Não Linear (Spline Cúbica Natural):** $R^2_{\text{amostra}} = 0,190$. A resposta da `LST` ao `NDVI` não é uniforme (Schwaab et al., 2021): na faixa urbana intermediária (`NDVI 0,20–0,35`, $n = 1.356$) a inclinação local cai para **−1,87 °C / NDVI**, enquanto em dossel fechado (`NDVI > 0,45`, $n = 450$) atinge **−9,80 °C / NDVI**.
- **Nota metodológica sobre multicolinearidade:** acoplar $\Delta\text{NDBI} = \gamma_1 \Delta\text{NDVI}$ em um modelo múltiplo (`OLS` ou `Ridge`) evita extrapolações irreais (*ceteris paribus*), mas reproduz a inclinação univariada por identidade algébrica ($\alpha_1 \equiv \beta_1 + \beta_2 \gamma_1$), não devendo ser interpretado como validação independente do modelo simples.
- **Fração de cobertura vegetal ($F_v$):** estimada como ordem de grandeza pelo modelo quadrático de `NDVI` escalonado revisado por Gao et al. (2020): $F_v = [(\text{NDVI} - \text{NDVI}_{\min})/(\text{NDVI}_{\max} - \text{NDVI}_{\min})]^2$.

## 5. Resultados das simulações (*To-Be* e *Hipótese A*)

Ancorados nos valores observados ($\text{LST}_{\text{cenário}} = \text{LST}_{\text{obs}} + \Delta\widehat{\text{LST}}$):

| Cenário | Alvo Espacial | ΔLST Médio na Área Alvo (Linear OLS) | IC 95% Bootstrap Espacial | Pontos Críticos Restantes |
|---|---|---:|---:|---:|
| **As-Is (Observado)** | — | 0,00 °C (média P1: 39,25 °C) | — | 82 quadras |
| **To-Be 1 (`+0,05 NDVI`)** | 82 ha críticos | **−0,27 °C** | `[−0,35 ; −0,18] °C` | 39 (−43) |
| **To-Be 2 (`+0,10 NDVI`)** | 82 ha críticos | **−0,54 °C** | `[−0,69 ; −0,37] °C` | 4 (−78) |
| **To-Be 3 (`+0,20 NDVI`)** | 82 ha críticos | **−1,08 °C** | `[−1,39 ; −0,73] °C` | **0 (−82)** |
| **Hipótese A1 (`−0,05 NDVI`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+0,27 °C** | `[+0,18 ; +0,35] °C` | 82 (303 ≥ P90) |
| **Hipótese A2 (`−0,10 NDVI`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+0,54 °C** | `[+0,37 ; +0,69] °C` | 82 (322 ≥ P90) |
| **Hipótese A3 (`−0,20 NDVI`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+1,08 °C** | `[+0,73 ; +1,39] °C` | **162 (+97,6%)** |
| **Hipótese A4 (`até NDVI 0,20`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+1,39 °C** | `[+0,95 ; +1,79] °C` | 415 quadras ≥ P90 |

## 6. Como abrir a apresentação interativa

Execute [Abrir_Apresentacao_Interativa.bat](file:///d:/0_%20UTFPR/Periodo%2010/Ciencias_ambiente/Abrir_Apresentacao_Interativa.bat) (ou `python -m http.server 8765`) e acesse `http://localhost:8765/Apresentacao_Ilhas_de_Calor_Curitiba.html` para navegar pelas seções, inspecionar o gráfico interativo de correlação e comparar cenários com a barra móvel **ATUAL | CENÁRIO** sobre o OpenStreetMap.

## 7. Referências bibliográficas recentes (2016–2026)

1. **Mehl, C. H., Andrade, R. V., Sastre, R. M., & Hedlund, A. N. (2025).** Ilhas de calor urbanas em Curitiba-PR: Influência do uso e cobertura do solo. *Revista Verde Grande: Geografia e Interdisciplinaridade*, 7(1), 525–558. https://doi.org/10.46551/rvg2675239520251525558
2. **USGS (2024).** *Landsat Collection 2 Surface Temperature*. https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature
3. **Iungman, T., et al. (2023).** Cooling cities through urban green infrastructure: a health impact assessment of European cities. *The Lancet*, 401(10376), 577–589. https://doi.org/10.1016/S0140-6736(22)02585-5
4. **Schwaab, J., et al. (2021).** The role of urban trees in reducing land surface temperatures in European cities. *Nature Communications*, 12, 6763. https://doi.org/10.1038/s41467-021-26768-w
5. **Masek, J. G., et al. (2020).** Landsat 9: Empowering open science and applications through continuity. *Remote Sensing of Environment*, 248, 111968. https://doi.org/10.1016/j.rse.2020.111968
6. **Gao, L., et al. (2020).** Remote sensing algorithms for estimation of fractional vegetation cover using pure vegetation index values: A review. *ISPRS Journal of Photogrammetry and Remote Sensing*, 159, 364–377. https://doi.org/10.1016/j.isprsjprs.2019.11.018
7. **Zhou, D., et al. (2019).** Satellite Remote Sensing of Surface Urban Heat Islands: Progress, Challenges, and Perspectives. *Remote Sensing*, 11(1), 48. https://doi.org/10.3390/rs11010048
8. **Chakraborty, T., & Lee, X. (2019).** A simplified urban-extent algorithm to characterize surface urban heat islands on a global scale and examine vegetation control on their spatiotemporal variability. *Int. J. Appl. Earth Obs. Geoinf.*, 74, 269–280. https://doi.org/10.1016/j.jag.2018.09.015
9. **Malakar, N. K., Hulley, G. C., Hook, S. J., Laraby, K., Cook, M., & Schott, J. R. (2018).** An Operational Land Surface Temperature Product for Landsat Thermal Data: Methodology and Validation. *IEEE Trans. Geosci. Remote Sens.*, 56(10), 5717–5735. https://doi.org/10.1109/TGRS.2018.2824828
10. **Gorelick, N., et al. (2017).** Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031
11. **Roberts, D. R., et al. (2017).** Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. https://doi.org/10.1111/ecog.02881
12. **Krüger, E. L. (2016).** Efeitos da ilha de calor nos níveis de conforto em ambientes externos e internos para as condições climáticas de Curitiba. *Engenharia Sanitária e Ambiental*, 21(3), 459–467. https://doi.org/10.1590/S1413-41522016126270
