# Dataset internacional — Counterfeit Drugs 2.0

## Fuente consultada
- Nombre: Counterfeit Drugs 2.0
- Autor: DACNDATN
- Plataforma: Roboflow Universe
- URL de la versión: https://universe.roboflow.com/dacndatn/counterfeit-drugs-2.0-rros5-5nddv/dataset/1
- Tarea declarada por la fuente: Object Detection
- Versión: 1
- Fecha de generación mostrada por Roboflow: 19 de diciembre de 2025
- Total mostrado: 5,743 imágenes
- Clases: `authentic` y `counterfeit`
- Licencia indicada: CC BY 4.0
- División publicada: train 3,983 (69%), valid 902 (16%), test 858 (15%)
- Preprocesamiento y aumento indicados por la ficha: ninguno.

## Adaptación metodológica para FarmaCheck IA
El profesor ha indicado conservar el modelo definido en el proyecto: MobileNetV2 para clasificación binaria y OCR como módulo complementario. Por ello, **no se sustituye MobileNetV2 por YOLO ni por otro detector**.

La fuente Roboflow clasifica este dataset como Object Detection y ofrece, entre otros, COCO JSON. El pipeline de entrenamiento:
1. Descarga la versión 1 en formato COCO mediante el SDK oficial de Roboflow.
2. Lee las anotaciones `bbox` y la categoría asociada a cada anotación.
3. Extrae cada región anotada y la utiliza como recorte de entrada para la tarea de clasificación.
4. Conserva las particiones train/valid/test proporcionadas por la fuente.
5. Entrena MobileNetV2 con entrada 224 × 224, transferencia de aprendizaje en dos fases, aumento de datos y ponderación de clases.
6. Evalúa sobre el split test y guarda las métricas y el modelo.

## Limitación de interpretación
La clasificación se realiza sobre recortes generados desde las cajas COCO, no necesariamente sobre una fotografía completa del empaque. Por ello:
- Las métricas del test describen la clasificación de recortes de este dataset.
- No son una estimación directa del desempeño con cualquier foto tomada por un celular.
- No demuestran generalización a presentaciones comercializadas en Perú.
- Se requiere validación externa con fotografías locales y fuentes oficiales peruanas.
- Hay que revisar manualmente las anotaciones y posibles duplicados o imágenes relacionadas antes de redactar resultados definitivos.

## Atribución
DACNDATN. (2025). *Counterfeit Drugs 2.0* (versión 1) [Conjunto de datos]. Roboflow Universe. https://universe.roboflow.com/dacndatn/counterfeit-drugs-2.0-rros5-5nddv/dataset/1

La página de Roboflow consultada indica licencia CC BY 4.0. Mantén esta atribución al reutilizar el dataset y revisa las condiciones de la ficha antes de redistribuir datos o derivados.

## Acceso y credenciales
El cuaderno solicita una Roboflow API Key mediante entrada oculta en Google Colab. No guardes esta clave en GitHub, en el notebook ni en el informe. El conjunto no se sube al repositorio de FarmaCheck: se descarga durante la ejecución a Google Drive.
