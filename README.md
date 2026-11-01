# Hybrid Music Recommender

Sistema de recomendación musical híbrido desarrollado como Trabajo de Fin de Grado del Grado en Inteligencia Artificial (Universidad de Vigo, ESEI).

**TFG:** *Descubrimiento musical personalizado mediante sistemas de recomendación*

## Descripción

Dada una playlist, el sistema recomienda canciones combinando tres enfoques:

| Módulo | Enfoque | Fuente |
|---|---|---|
| CBF | Filtrado basado en contenido (audio features, clustering K-means) | Kaggle Spotify audio features |
| CF | Filtrado colaborativo (ALS implícito) sobre las playlists | Spotify Million Playlist Dataset |
| NLP | Similitud semántica de letras en cualquier idioma (embeddings multilingües y temas) | Genius |

Las puntuaciones de los tres módulos se pasan a z-score y se combinan en un módulo híbrido ponderado. Si un módulo no conoce una canción, su peso se reparte entre los otros, lo que permite trabajar con canciones que el filtrado colaborativo no conoce.

## Estructura

```
configs/        Configuración de experimentos (YAML)
notebooks/      Pipeline completo, en orden
  00.1  Creación de datasets
  00.2  Creación del conjunto de canciones nuevas
  01    Exploración
  02    Splits train/val/test
  03    CBF
  04    CF
  05    NLP
  06    Híbrido (ajuste de pesos)
  07    Evaluación cuantitativa
  08    Evaluación cualitativa
  09    Evaluación con canciones nuevas (cold-start)
src/
  modules/      Lógica de cada recomendador y evaluación
  utils/        Carga, splits y normalización de datos
data/
  figures/      Figuras generadas por los notebooks
  results/      Métricas de evaluación (CSV)
```

## Datos

Los datasets y modelos entrenados **no se incluyen** en el repositorio, por licencia y por tamaño. Para reproducir los resultados:

1. Descarga los datasets originales:
   - [Spotify Million Playlist Dataset](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge)
   - Spotify audio features (Kaggle)
   - Letras de Genius
2. Ajusta las rutas a los datasets originales al inicio de `00.1-create-datasets.ipynb`.
3. Ejecuta `00.1-create-datasets.ipynb` y deja su salida en `data/mini-datasets/`.
4. Ejecuta `01` y `02`. El notebook `02` crea `data/models/split_ids.pkl`.
5. Ejecuta `00.2-create-new-test.ipynb`, que necesita ese split, y deja su salida en `data/mini-datasets/new-test/`.
6. Ejecuta el resto de notebooks en orden. Los modelos se guardan en `data/models/`. Cuando un notebook imprima `ACTUALIZA configs/config.yaml`, cambia esos valores antes de seguir.

Las letras se cruzan con Genius por título y artista, o solo por título si ese título aparece una única vez en Genius, y se descartan los textos con etiqueta `misc`. Así, el 35,7 % del catálogo tiene letra.

Si cambias las letras, borra `data/models/nlp_embeddings.*` y `data/models/nlp_temas.pkl`, porque los embeddings guardados se cargan sin comprobar el texto. Si cambias cualquier dataset, reinicia el kernel: los datos se quedan en memoria durante la sesión.

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Probado con Python 3.10. Los notebooks deben ejecutarse con el kernel de este entorno.

## Autora

Sara Porto · Grado en Inteligencia Artificial, Universidad de Vigo
