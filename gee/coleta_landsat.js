/**
 * Projeto: Análise e Mitigação de Ilhas de Calor Urbanas na Região Central de Curitiba
 * Disciplina: Ciências do Ambiente — UTFPR (Engenharia de Computação)
 * Plataforma: Google Earth Engine (GEE)
 *
 * Descrição:
 * 1. Define a região de estudo (círculo de raio 3 km centrado em -49.2733, -25.4284).
 * 2. Filtra imagens Landsat 8 e 9 (Collection 2, Level 2, L2SP) no verão 2025-2026 (01/12/2025 a 20/03/2026).
 * 3. Aplica máscara de qualidade e saturação radiométrica (QA_PIXEL e QA_RADSAT).
 * 4. Calcula LST (°C), NDVI e NDBI por cena e gera o composto mediano temporal.
 * 5. Conta o número de observações válidas (cenas sem nuvem) por pixel para auditoria de qualidade.
 * 6. Agrega espacialmente pela média em uma grade UTM 300 x 300 m (EPSG:31982).
 * 7. Exporta a tabela principal e metadados/GeoJSON para o Google Drive.
 */

var roi = ee.Geometry.Point([-49.2733, -25.4284]).buffer(3000);
Map.centerObject(roi, 13);

var colecao = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
  .filterBounds(roi)
  .filterDate('2025-12-01', '2026-03-21')
  .filter(ee.Filter.eq('PROCESSING_LEVEL', 'L2SP'))
  .filter(ee.Filter.lt('CLOUD_COVER', 50));

print('Quantidade de cenas:', colecao.size());
print('IDs das cenas:', colecao.aggregate_array('LANDSAT_PRODUCT_ID'));
print('Datas:', colecao.aggregate_array('system:time_start').map(function(t) {
  return ee.Date(t).format('YYYY-MM-dd');
}));
print('Cobertura de nuvens (%):', colecao.aggregate_array('CLOUD_COVER'));

var processadas = colecao.map(function(img) {
  var mask = img.select('QA_PIXEL').bitwiseAnd(63).eq(0)
    .and(img.select('QA_RADSAT').eq(0));
  var sr = img.select('SR_B.*').multiply(0.0000275).subtract(0.2);
  var lst = img.select('ST_B10').multiply(0.00341802)
    .add(149).subtract(273.15).rename('LST');
  var ndvi = sr.expression('(n-r)/(n+r)', {
    n: sr.select('SR_B5'), r: sr.select('SR_B4')
  }).rename('NDVI');
  var ndbi = sr.expression('(s-n)/(s+n)', {
    s: sr.select('SR_B6'), n: sr.select('SR_B5')
  }).rename('NDBI');
  return img.addBands([lst, ndvi, ndbi]).updateMask(mask);
});

var indicadores = processadas.select(['LST', 'NDVI', 'NDBI']).median().clip(roi);
var contagem = processadas.select('LST').count().rename('N_OBS').clip(roi);

Map.addLayer(indicadores.select('LST'), {min: 20, max: 45, palette: ['blue', 'yellow', 'red']}, 'LST (°C)');
Map.addLayer(indicadores.select('NDVI'), {min: -0.2, max: 0.8, palette: ['brown', 'white', 'green']}, 'NDVI');
Map.addLayer(indicadores.select('NDBI'), {min: -0.5, max: 0.5, palette: ['green', 'white', 'brown']}, 'NDBI');
Map.addLayer(contagem, {min: 1, max: 10, palette: ['red', 'yellow', 'green']}, 'Observações Válidas (N_OBS)', false);

var grade = roi.coveringGrid(ee.Projection('EPSG:31982'), 300).map(function(f) {
  var geom = f.geometry().intersection(roi, 1);
  return f.setGeometry(geom).set('area_m2', geom.area(1));
});

var dados = indicadores.addBands(contagem).reduceRegions({
  collection: grade,
  reducer: ee.Reducer.mean(),
  scale: 100,
  crs: 'EPSG:31982'
}).map(function(f) {
  var c = f.geometry().centroid(1).coordinates();
  return f.set({
    id: f.id(),
    longitude: c.get(0),
    latitude: c.get(1)
  });
}).filter(ee.Filter.notNull(['LST', 'NDVI', 'NDBI']));

// Exportação original (compatível com Ilhas_de_Calor_Curitiba.csv)
Export.table.toDrive({
  collection: dados,
  description: 'Ilhas_de_Calor_Curitiba',
  folder: 'Projeto_Ciencias_Ambiente',
  fileFormat: 'CSV',
  selectors: ['id', 'longitude', 'latitude', 'LST', 'NDVI', 'NDBI']
});

// Exportação estendida com contagem de observações válidas, área da célula e geometria GeoJSON
Export.table.toDrive({
  collection: dados,
  description: 'Ilhas_de_Calor_Curitiba_Poligonos',
  folder: 'Projeto_Ciencias_Ambiente',
  fileFormat: 'GeoJSON'
});
