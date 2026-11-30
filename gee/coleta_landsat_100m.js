/**
 * Projeto: Análise e Mitigação de Ilhas de Calor Urbanas na Região Central de Curitiba
 * Disciplina: Ciências do Ambiente — UTFPR (Engenharia de Computação)
 * Plataforma: Google Earth Engine (GEE)
 *
 * Versão de Alta Resolução Espacial (Grade 100 x 100 m e escala de redução de 30 m):
 * - Em vez de células de 300 x 300 m (90.000 m²), utiliza células de 100 x 100 m (10.000 m² = 1 hectare),
 *   que correspondem exatamente à resolução térmica nativa do sensor TIRS (Landsat 8/9) e ao tamanho médio
 *   de um quarteirão / praça urbana (separando, por exemplo, a Praça Eufrásio Correia do teto do Shopping Estação).
 * - Utiliza scale: 30 no reduceRegions para aproveitar a resolução nativa de 30 m das bandas ópticas (NDVI e NDBI).
 */

var roi = ee.Geometry.Point([-49.2733, -25.4284]).buffer(3000);
Map.centerObject(roi, 14);

var colecao = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
  .filterBounds(roi)
  .filterDate('2025-12-01', '2026-03-21')
  .filter(ee.Filter.eq('PROCESSING_LEVEL', 'L2SP'))
  .filter(ee.Filter.lt('CLOUD_COVER', 50));

print('Quantidade de cenas:', colecao.size());
print('Datas:', colecao.aggregate_array('system:time_start').map(function(t) {
  return ee.Date(t).format('YYYY-MM-dd');
}));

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

Map.addLayer(indicadores.select('LST'), {min: 20, max: 45, palette: ['blue', 'yellow', 'red']}, 'LST (°C)');
Map.addLayer(indicadores.select('NDVI'), {min: -0.2, max: 0.8, palette: ['brown', 'white', 'green']}, 'NDVI');
Map.addLayer(indicadores.select('NDBI'), {min: -0.5, max: 0.5, palette: ['green', 'white', 'brown']}, 'NDBI');

// Grade refinada de 100 x 100 m (1 hectare por célula, ~2.890 células no raio de 3 km)
var grade100m = roi.coveringGrid(ee.Projection('EPSG:31982'), 100).map(function(f) {
  return f.setGeometry(f.geometry().intersection(roi, 1));
});

var dados100m = indicadores.reduceRegions({
  collection: grade100m,
  reducer: ee.Reducer.mean(),
  scale: 30,
  crs: 'EPSG:31982'
}).map(function(f) {
  var c = f.geometry().centroid(1).coordinates();
  return f.set({
    id: f.id(),
    longitude: c.get(0),
    latitude: c.get(1)
  });
}).filter(ee.Filter.notNull(['LST', 'NDVI', 'NDBI']));

print('Total de células 100x100m:', dados100m.size());
Map.addLayer(grade100m.style({color: '00000044', fillColor: '00000000', width: 1}), {}, 'Grade 100x100m', false);

Export.table.toDrive({
  collection: dados100m,
  description: 'Ilhas_de_Calor_Curitiba_100m',
  folder: 'Projeto_Ciencias_Ambiente',
  fileFormat: 'CSV',
  selectors: ['id', 'longitude', 'latitude', 'LST', 'NDVI', 'NDBI']
});
