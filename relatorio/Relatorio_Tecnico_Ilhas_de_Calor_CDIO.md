# Relatório Técnico CDIO: Análise e Mitigação de Ilhas de Calor Superficiais na Região Central de Curitiba

**Disciplina:** Ciências do Ambiente — UTFPR  
**Curso:** Engenharia de Computação  
**Recorte Espacial Unificado:** Círculo de raio de $3,0\text{ km}$ centrado na Praça Tiradentes (`-49,2733°`, `-25,4284°`), estruturado em **2.870 quadras de $100 \times 100\text{ m}$** ($1\text{ ha}$ por quadra interna; área total integrada de $27,92\text{ km}^2$ em `SIRGAS 2000 / UTM 22S — EPSG:31982`).  
**Período e Sensores:** Verão 2025–2026 (`01/12/2025` a `20/03/2026`), satélites **Landsat 8 e 9** Collection 2 Level-2 (`L2SP`).

---

## 1. Conceber (*Conceive* — Marco M1)

A impermeabilização intensiva na malha central de Curitiba substitui superfícies vegetadas — que convertem energia solar em calor latente por evapotranspiração e oferecem sombreamento direto — por materiais de baixo albedo e elevada efusividade térmica (asfalto, concreto e coberturas metálicas), intensificando as ilhas de calor superficiais diurnas (Krüger, 2016; Mehl et al., 2025).

- **Pergunta de pesquisa:** Qual é a associação empírica entre cobertura vegetal (`NDVI`), superfícies construídas (`NDBI`) e temperatura superficial terrestre (`LST`) no centro de Curitiba em escala de 1 hectare, e qual é a variação térmica estimada frente a cenários de arborização nos pontos críticos (*To-Be*) e de supressão vegetal nas áreas hoje arborizadas (*Hipótese A*)?
- **Distinção física fundamental (Zhou et al., 2019; Malakar et al., 2018):** A `LST` mede a temperatura radiométrica da superfície no instante da passagem orbital matutina (~10h15 locais em dias sem nuvens), distinta da temperatura do ar a 2 m do solo.

---

## 2. Desenhar (*Design* — Marco M2): Diagnóstico *As-Is* na Grade de $100 \times 100\text{ m}$

A base consolidada ([data/Ilhas_de_Calor_Curitiba_100m.csv](file:///d:/0_%20UTFPR/Periodo%2010/Ciencias_ambiente/data/Ilhas_de_Calor_Curitiba_100m.csv)) contém **2.870 quadras** válidas (2.655 quadras internas completas de $10.000\text{ m}^2$ e 215 quadras recortadas na borda circular), sem dados faltantes:

| Estatística | LST (°C) | NDVI | NDBI |
|---|---:|---:|---:|
| **Média** | 36,137 | 0,331 | −0,020 |
| **Desvio padrão** | 1,693 | 0,130 | 0,091 |
| **Mínimo** | 29,363 | 0,059 | −0,503 |
| **Percentil 10 ($P_{10}$)** | 34,027 | 0,176 | −0,124 |
| **Mediana ($Q_2$)** | 36,136 | 0,315 | −0,010 |
| **Percentil 90 ($P_{90}$)** | **38,244** | 0,493 | +0,080 |
| **Máximo** | 45,168 | 0,872 | +0,212 |
| **Amplitude espacial** | **15,805** | 0,813 | 0,716 |
| **Índice $I$ de Moran (Queen)** | +0,732 | +0,597 | +0,553 |

### 2.1 Verificação Urbana Local e Pontos Críticos (`P1`)
- **Reconhecimento da morfologia real de Curitiba:** o interior do **Passeio Público** apresenta `LST` mínima de **32,16 °C**, enquanto o entorno pavimentado da **Praça Tiradentes** registra **38,63 °C** (`NDVI = 0,143`). Na resolução de $100\text{ m}$, a área arborizada da **Praça Eufrásio Correia** (`NDVI = 0,327`) separa-se nitidamente das quadras adjacentes de cobertura metálica e concreto (`NDVI = 0,104–0,193`).
- **82 Pontos Críticos (`P1`):** adotando $\text{LST} \ge P_{90}$ (`38,244 °C`) e $\text{NDVI} < 0,20$, identificam-se **82 quadras de 1 ha** (`0,82 km²`, `2,86%` dos registros), com média de **39,25 °C** (`NDVI` médio de `0,143`). Apenas dois bairros concentram **80,5%** desses pontos críticos: **Centro (`46 ha`)** e **Rebouças (`20 ha`)**, seguidos por **Jardim Botânico (`6 ha`)**, **Alto da Rua XV (`3 ha`)**, **São Francisco (`3 ha`)**, **Centro Cívico (`2 ha`)**, **Batel (`1 ha`)** e **Bom Retiro (`1 ha`)**.

---

## 3. Implementar (*Implement* — Marco M3): Modelagem Espacial e Não Linearidade

### 3.1 Correlações, Colinearidade e Identidade Algébrica
- `LST × NDVI`: Pearson $r = -0,412$ ($p = 4,1 \times 10^{-118}$); Spearman $\rho = -0,335$.
- `LST × NDBI`: Pearson $r = +0,495$ ($p = 1,4 \times 10^{-177}$); Spearman $\rho = +0,438$.
- `NDVI × NDBI`: Pearson $r = -0,913$ ($\text{VIF} = 5,98$), com relação auxiliar $\widehat{\text{NDBI}} = 0,1923 - 0,6415 \cdot \text{NDVI}$ ($R^2 = 0,833$).
- **Esclarecimento algébrico importante:** em mínimos quadrados ordinários, pela propriedade de projeções iteradas (Frisch-Waugh-Lovell), se ajustamos $\text{LST} = \beta_0 + \beta_1 \text{NDVI} + \beta_2 \text{NDBI} + \varepsilon$ e acoplamos $\Delta\text{NDBI} = \gamma_1 \Delta\text{NDVI}$, a inclinação combinada $\beta_1 + \beta_2 \gamma_1$ é **algebricamente idêntica** à inclinação simples $\alpha_1$ de `LST ~ NDVI` (e numericamente quase idêntica no `Ridge` quando $\alpha \ll n$). Portanto, o acoplamento evita extrapolações irreais (*ceteris paribus*), mas **não constitui validação independente** do modelo univariado.

### 3.2 Modelo Linear vs. Curva Não Linear (Spline Cúbica)
1. **Regressão Linear (`LST ~ NDVI`):**
   $$\widehat{\text{LST}} = 37,916 - 5,373 \cdot \text{NDVI} \quad (R^2_{\text{amostra}} = 0,170;\ R^2_{\text{GroupKFold 1 km}} = 0,115;\ \text{MAE} = 1,17\text{ °C})$$
   IC 95% via *bootstrap* espacial em blocos de $1\text{ km}$: inclinação entre **−6,94 e −3,67 °C / NDVI**.
2. **Não Linearidade por Faixas de Cobertura Vegetal (Schwaab et al., 2021):**
   - `NDVI < 0,20` ($n = 400$): inclinação local de **−7,98 °C / NDVI** (transição entre grandes coberturas metálicas puras e quadras com arborização esparsa);
   - `NDVI 0,20 a 0,35` ($n = 1.356$): inclinação quase nula de **−1,87 °C / NDVI** (platô da malha urbana mista);
   - `NDVI > 0,45` ($n = 450$): inclinação acentuada de **−9,80 °C / NDVI** (fechamento de dossel arbóreo em parques e bosques).
   A **Spline Cúbica Natural** ($R^2 = 0,190$) captura essa transição, sendo disponibilizada lado a lado com o modelo linear na plataforma interativa.
3. **Ordem de grandeza de cobertura vegetal equivalente ($F_v$):** calculada pela formulação quadrática de `NDVI` escalonado revisada por Gao et al. (2020), $F_v = [(\text{NDVI} - \text{NDVI}_{\min})/(\text{NDVI}_{\max} - \text{NDVI}_{\min})]^2$, usando os extremos empíricos da amostra (`0,06` e `0,85`).

---

## 4. Operar (*Operate* — Marco M4): Simulação *To-Be* e *Hipótese A*

| Cenário | Alvo Espacial | ΔLST Médio na Área Alvo (OLS) | IC 95% Bootstrap Espacial | Pontos Críticos Restantes |
|---|---|---:|---:|---:|
| **As-Is (Observado)** | — | 0,00 °C (39,25 °C nos 82 P1) | — | 82 quadras |
| **To-Be 1 (`+0,05 NDVI`)** | 82 ha críticos | **−0,27 °C** | `[−0,35 ; −0,18] °C` | 39 (−43) |
| **To-Be 2 (`+0,10 NDVI`)** | 82 ha críticos | **−0,54 °C** | `[−0,69 ; −0,37] °C` | 4 (−78) |
| **To-Be 3 (`+0,20 NDVI`)** | 82 ha críticos | **−1,08 °C** | `[−1,39 ; −0,73] °C` | **0 (−82 / −100%)** |
| **Hipótese A1 (`−0,05 NDVI`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+0,27 °C** | `[+0,18 ; +0,35] °C` | 82 (303 quadras ≥ P90) |
| **Hipótese A2 (`−0,10 NDVI`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+0,54 °C** | `[+0,37 ; +0,69] °C` | 82 (322 quadras ≥ P90) |
| **Hipótese A3 (`−0,20 NDVI`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+1,08 °C** | `[+0,73 ; +1,39] °C` | **162 (+97,6%)** |
| **Hipótese A4 (`até NDVI 0,20`)** | 1.061 ha verdes (`NDVI ≥ 0,35`) | **+1,39 °C** | `[+0,95 ; +1,79] °C` | 415 quadras ≥ P90 |

---

## 5. Limitações Metodológicas Permanentes
1. **Poder explicativo parcial ($R^2 \approx 11\text{–}19\%$ apenas com `NDVI`):** Cerca de 80% da variância espacial de `LST` deve-se ao albedo específico das coberturas, sombreamento projetado por edifícios altos às 10h15, inércia térmica, ventilação e lâminas d'água. Os cenários expressam associações observacionais, não prova causal isolada.
2. **Temperatura radiométrica de superfície (~10h15) vs. conforto térmico do pedestre:** A redução de `LST` no topo do dossel/telhado não equivale numericamente à redução da temperatura do ar ao nível da calçada.

---

## 6. Referências Bibliográficas (2016–2026)

- **Chakraborty, T., & Lee, X. (2019).** A simplified urban-extent algorithm to characterize surface urban heat islands on a global scale and examine vegetation control on their spatiotemporal variability. *International Journal of Applied Earth Observation and Geoinformation*, 74, 269–280. https://doi.org/10.1016/j.jag.2018.09.015
- **Gao, L., Wang, X., Johnson, B. A., Tian, Q., Wang, Y., Verrelst, J., Mu, X., & Gu, X. (2020).** Remote sensing algorithms for estimation of fractional vegetation cover using pure vegetation index values: A review. *ISPRS Journal of Photogrammetry and Remote Sensing*, 159, 364–377. https://doi.org/10.1016/j.isprsjprs.2019.11.018
- **Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017).** Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031
- **Iungman, T., Cirach, M., Marando, F., Barboza, E. P., Khomenko, S., et al. (2023).** Cooling cities through urban green infrastructure: a health impact assessment of European cities. *The Lancet*, 401(10376), 577–589. https://doi.org/10.1016/S0140-6736(22)02585-5
- **Krüger, E. L. (2016).** Efeitos da ilha de calor nos níveis de conforto em ambientes externos e internos para as condições climáticas de Curitiba. *Engenharia Sanitária e Ambiental*, 21(3), 459–467. https://doi.org/10.1590/S1413-41522016126270
- **Malakar, N. K., Hulley, G. C., Hook, S. J., Laraby, K., Cook, M., & Schott, J. R. (2018).** An Operational Land Surface Temperature Product for Landsat Thermal Data: Methodology and Validation. *IEEE Transactions on Geoscience and Remote Sensing*, 56(10), 5717–5735. https://doi.org/10.1109/TGRS.2018.2824828
- **Masek, J. G., Wulder, M. A., Markham, B. L., McCorkel, J., Crawford, C. J., Storey, J. C., & Jenstrom, D. T. (2020).** Landsat 9: Empowering open science and applications through continuity. *Remote Sensing of Environment*, 248, 111968. https://doi.org/10.1016/j.rse.2020.111968
- **Mehl, C. H., Andrade, R. V., Sastre, R. M., & Hedlund, A. N. (2025).** Ilhas de calor urbanas em Curitiba-PR: Influência do uso e cobertura do solo. *Revista Verde Grande: Geografia e Interdisciplinaridade*, 7(1), 525–558. https://doi.org/10.46551/rvg2675239520251525558
- **OpenStreetMap Contributors (2026).** Base viária e limites administrativos de bairros de Curitiba (ODbL). https://www.openstreetmap.org/copyright
- **Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., et al. (2017).** Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. https://doi.org/10.1111/ecog.02881
- **Schwaab, J., Meier, R., Mussetti, G., Seneviratne, S. I., Bürgi, C., & Davin, E. L. (2021).** The role of urban trees in reducing land surface temperatures in European cities. *Nature Communications*, 12, 6763. https://doi.org/10.1038/s41467-021-26768-w
- **U.S. Geological Survey — USGS (2024).** *Landsat Collection 2 Surface Temperature*. https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature
- **Zhou, D., Xiao, J., Bonafoni, S., Berger, C., Deilami, K., et al. (2019).** Satellite Remote Sensing of Surface Urban Heat Islands: Progress, Challenges, and Perspectives. *Remote Sensing*, 11(1), 48. https://doi.org/10.3390/rs11010048
