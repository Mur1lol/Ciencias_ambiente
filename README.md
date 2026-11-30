# Ilhas de Calor Superficiais e Simulação de Arborização em Curitiba

**Instituição:** Universidade Tecnológica Federal do Paraná (UTFPR)  
**Disciplina:** Ciências do Ambiente — Engenharia de Computação  
**Dados Orbitais:** USGS/NASA **Landsat 8** (`LC08`) e **Landsat 9** (`LC09`) Collection 2 Level-2 processados via **Google Earth Engine (GEE)** — Verão `2025/12 – 2026/02` (`2.870` quadras de `100 × 100 m` / `27,92 km²` em `24` bairros centrais).

---

## 1. Execução Rápida — Como Abrir o Dashboard Interativo

O simulador principal está pronto para uso em `index.html` (espelhado também em `Simulador_Interativo_Arborizacao_Curitiba.html`), com todos os dados das `2.870` quadras já embutidos.

### Acesso Online (GitHub Pages)
Após publicar a branch `main` com o **GitHub Pages** ativo na raiz (`/ (root)`), o dashboard abre diretamente em qualquer navegador ou celular sem instalar nada:
- **URL pública:** https://mur1lol.github.io/Ciencias_ambiente/

### Execução Local
> **Importante:** Localmente, abra o dashboard por um servidor HTTP (`localhost`) e **não** clicando duas vezes direto no `.html` (`file://`), pois os servidores públicos do OpenStreetMap bloqueiam requisições sem cabeçalho HTTP (`Erro 403`).

#### Opção A — Atalho Automático no Windows (Recomendado)
Dê dois cliques no arquivo na raiz do projeto:
```bat
Abrir_Simulador_OpenStreetMap.bat
```
Isso iniciará automaticamente o servidor local na porta `8765` e abrirá o navegador em `http://localhost:8765/`.

#### Opção B — Via Terminal (Windows, Linux ou macOS)
No diretório raiz do projeto, execute:
```bash
python -m http.server 8765
```
Em seguida, acesse no navegador:
- **Dashboard de Simulação:** http://localhost:8765/

### Recursos do Dashboard
- **Barra móvel `ATUAL | CENÁRIO`:** Arraste a divisória vertical sobre o mapa para comparar o estado observado com qualquer cenário simulado.
- **Modo Escuro / Modo Claro:** Botão no canto superior direito para alternar entre o tema escuro e o tema claro de alto contraste (ideal para projetores em sala de aula).
- **3 Blocos de Simulação (Curva Não Linear *Spline Cúbica*):**
  1. **Cenários Pré-Definidos:** Mitigação nos 82 pontos críticos (*To-Be 1, 2 e 3*) e supressão nas áreas verdes (*Hipótese A1 a A4*).
  2. **Simulação por Bairro:** Aplica ganho (verde) ou remoção (vermelho) de `NDVI` a qualquer um dos 24 bairros do recorte.
  3. **Simulação Livre (Pincel):** Clique e arraste sobre o mapa para plantar ou cortar árvores com raio ajustável (`100 m` a `600 m`), respeitando a trava física urbana (`NDVI ≤ 0,20` já não possui cobertura arbórea para remoção).

---

## 2. Pré-requisitos (Para Reexecutar os Scripts Python)

Caso deseje regerar os modelos estatísticos, as figuras de alta resolução ou reconstruir o código do dashboard:

1. Tenha o **Python 3.10+** instalado.
2. Instale as bibliotecas necessárias:
   ```bash
   pip install -r requirements.txt
   ```

---

## 3. Passo a Passo para Reproduzir Todo o Pipeline

Todos os dados processados já estão salvos na pasta `data/` e `relatorio/`, mas você pode reproduzir cada etapa do zero na ordem abaixo:

### Etapa 1 — Coleta de Satélite no Google Earth Engine *(Opcional)*
O arquivo `data/Ilhas_de_Calor_Curitiba_100m.csv` já está incluído no projeto. Para reexportá-lo no GEE:
1. Acesse https://code.earthengine.google.com/
2. Copie e cole o código de `gee/coleta_landsat_100m.js`
3. Clique em **Run** e, na aba **Tasks**, execute a tarefa `Ilhas_de_Calor_Curitiba_100m` para exportar o CSV das coleções `LANDSAT/LC08/C02/T1_L2` e `LANDSAT/LC09/C02/T1_L2` (`scale: 30`, grade `100 × 100 m` em `EPSG:31982`).

### Etapa 2 — Processamento Estatístico, Validação Espacial e Curva Não Linear
Recalcula todas as métricas descritivas, correlações, índice $I$ de Moran, validação cruzada espacial em blocos de `1 km` (`GroupKFold`), *bootstrap* espacial (`IC 95%`) e estatísticas por bairro:
```bash
python processar_grade_100m.py
python ajustar_modelos_apresentacao.py
```
- **Saídas geradas:** `relatorio/resumo_resultados_100m.json`, `relatorio/modelos_curva_100m.json`, `relatorio/resultados_validacao_espacial.csv` e `relatorio/estatisticas_por_bairro_curitiba.csv`.

### Etapa 3 — Reconstruir o Dashboard Interativo HTML
Lê o CSV de `100 m`, o GeoJSON dos bairros (`data/bairros_curitiba_centro.geojson`) e as curvas ajustadas para compilar o dashboard autocontido:
```bash
python construir_site_apresentacao.py
```
- **Saída gerada:** `Simulador_Interativo_Arborizacao_Curitiba.html` (e espelho em `Apresentacao_Ilhas_de_Calor_Curitiba.html`).

### Etapa 4 — Gerar Mapas com Satélite e Gráficos da Apresentação
Para regerar o mosaico de satélite de Curitiba e todas as figuras claras de alta resolução usadas nos slides:
```bash
python baixar_satelite_curitiba.py
python gerar_figuras_canva_claro_100m.py
```
- **Saídas geradas:** PNGs em `resultados/canva_slides_claro_100m/`.

### Etapa 5 — Explorar os Jupyter Notebooks *(Opcional)*
Para abrir os cadernos interativos de análise exploratória e modelagem:
```bash
jupyter notebook notebooks/
```
- `notebooks/01_analise_exploratoria.ipynb` — Estatísticas descritivas, distribuições e diagnóstico dos 82 pontos críticos.
- `notebooks/02_modelagem_simulacao.ipynb` — Regressão espacial, curva *Spline*, cenários *To-Be* e *Hipótese A*.

---

## 4. Estrutura Principal de Arquivos

```text
├── Abrir_Simulador_OpenStreetMap.bat          # Atalho Windows para iniciar servidor e abrir o dashboard
├── Simulador_Interativo_Arborizacao_Curitiba.html # Dashboard interativo em tela cheia (Modo Claro/Escuro)
├── construir_site_apresentacao.py             # Gerador Python do dashboard HTML
├── processar_grade_100m.py                    # Pipeline estatístico e validação espacial (100 x 100 m)
├── ajustar_modelos_apresentacao.py            # Ajuste OLS + Spline Cúbica + Bootstrap Espacial (IC 95%)
├── baixar_satelite_curitiba.py                # Download do mosaico de satélite da região central
├── gerar_figuras_canva_claro_100m.py          # Geração dos mapas com satélite e gráficos para slides
├── requirements.txt                           # Dependências Python do projeto
├── gee/
│   └── coleta_landsat_100m.js                 # Script Google Earth Engine (Landsat 8 e 9 · 100 m)
├── data/
│   ├── Ilhas_de_Calor_Curitiba_100m.csv       # Base principal (2.870 quadras de 1 ha, zero nulos)
│   └── bairros_curitiba_centro.geojson        # Limites oficiais/OSM dos 24 bairros analisados
├── notebooks/
│   ├── 01_analise_exploratoria.ipynb          # Análise exploratoria (EDA)
│   └── 02_modelagem_simulacao.ipynb           # Modelagem espacial e simulação de cenários
├── relatorio/
│   ├── Relatorio_Tecnico_Ilhas_de_Calor_CDIO.md # Relatório técnico detalhado (metodologia CDIO)
│   ├── estatisticas_por_bairro_curitiba.csv   # Ranking térmico e pontos críticos por bairro
│   ├── modelos_curva_100m.json                # Parâmetros e LUT da curva não linear e IC 95%
│   └── resumo_resultados_100m.json            # Síntese quantitativa consolidada
└── resultados/
    ├── canva_slides_claro_100m/               # Mapas sobre satélite e gráficos em alta resolução
    └── qgis/                                  # Camadas GeoJSON e projeto QGIS (EPSG:31982 / 3857)
```

---

## 5. Principais Resultados e Referências (2016–2026)

- **Contraste térmico observado (`n = 2.870`):** Média regional de **36,14 °C** (`P90 = 38,24 °C`), variando de **32,16 °C** no miolo arborizado do Passeio Público a **38,63 °C** na Praça Tiradentes (e picos de **45,17 °C** em grandes coberturas metálicas).
- **82 Pontos Críticos (`LST ≥ 38,24 °C` e `NDVI < 0,20`):** Concentrados majoritariamente nos bairros **Centro (`46 ha`)** e **Rebouças (`20 ha`)**, que juntos detêm **80,5%** da área crítica.
- **Documentação científica completa:** Consulte a lista integral das 12 referências recentes verificadas (`2016–2026`) e a metodologia detalhada em `relatorio/Relatorio_Tecnico_Ilhas_de_Calor_CDIO.md` e `README_Ilhas_de_Calor.md`.
