# Hybrid Music Recommender

Sistema de recomendación musical híbrido desarrollado como Trabajo de Fin de Grado del Grado en Inteligencia Artificial (Universidad de Vigo, ESEI).

**TFG:** *Descubrimiento musical personalizado mediante sistemas de recomendación*

## Descripción

Dada una playlist, el sistema recomienda canciones para continuarla combinando tres enfoques:

| Módulo | Enfoque | Fuente |
|---|---|---|
| CBF | Filtrado basado en contenido (9 audio features, similitud coseno, clustering K-Means) | Kaggle 2M Songs (audio features de Spotify) |
| CF | Filtrado colaborativo (ALS implícito) sobre las playlists | Spotify Million Playlist Dataset |
| NLP | Similitud semántica de letras en cualquier idioma (embeddings multilingües y temas) | Genius |

Las puntuaciones de los tres módulos se pasan a z-score y se combinan con una suma ponderada (`α·CF + β·CBF + γ·NLP`). Si un módulo no puede puntuar una canción, su peso se reparte entre los demás. La misma regla se aplica cuando el filtrado colaborativo no conoce ninguna canción de la playlist, lo que permite recomendar canciones que CF no conoce.

## Resultados

Evaluación sobre TEST con el protocolo de continuación de playlists: la primera mitad de cada playlist es visible y hay que acertar la otra mitad. Se usan 2.000 playlists por tramo de longitud.

| R@10 | 2–4 canciones | 5–9 canciones | 10+ canciones |
|---|---:|---:|---:|
| CF | **0,240** | **0,244** | **0,204** |
| Híbrido | 0,225 | 0,238 | 0,197 |
| MostPopular | 0,068 | 0,057 | 0,049 |
| CBF / NLP solos | ≤ 0,004 | ≤ 0,002 | ≤ 0,002 |

- **El filtrado colaborativo es la señal dominante.** El híbrido queda ligeramente por debajo de CF en uso normal: −3 % de R@10 en playlists largas y −6 % en cortas.
- **La aportación del contenido es poder recomendar canciones que CF no conoce.** Con 500 canciones nunca vistas, el híbrido propone alguna dentro de su top 200 en el 2,4 % de las playlists; CF y MostPopular, en ninguna (`09-new-songs-eval.ipynb`).
- Cuando una playlist empieza solo con canciones nuevas, recomendar lo más popular funciona mucho mejor que cualquier sistema de contenido.

Las tablas completas están en `data/results/` y las figuras en `data/figures/`.

## Estructura

```
configs/        Configuración de experimentos (YAML)
notebooks/      Pipeline completo, en orden
  00.1  Creación de datasets (Kaggle)
  00.2  Creación del conjunto de canciones nuevas (Kaggle)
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

1. **En Kaggle** (hacen falta unos 24 GB de RAM), añade estos datasets a un notebook:
   - [2 Million Songs from MPD with audio features](https://www.kaggle.com/datasets/krishsharma0413/2-million-songs-from-mpd-with-audio-features)
   - [Spotify Million Playlist Dataset](https://www.kaggle.com/datasets/himanshuwagh/spotify-million) (original en [AIcrowd](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge))
   - [Genius Song Lyrics with language information](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information)
2. Ejecuta `00.1-create-datasets.ipynb` en Kaggle y descarga su salida en `data/mini-datasets/`.
3. En local, ejecuta `01` y `02`. El notebook `02` crea `data/models/split_ids.pkl`.
4. Sube `songs_100k.parquet` y `split_ids.pkl` a un dataset propio de Kaggle y pon su ruta en `TFG_DIR`, al inicio de `00.2-create-new-test.ipynb`. Ejecútalo en Kaggle y descarga su salida en `data/mini-datasets/new-test/`.
5. En local, ejecuta el resto de notebooks en orden (`03` a `09`). Los modelos se guardan en `data/models/`. Cuando un notebook imprima `ACTUALIZA configs/config.yaml`, cambia esos valores antes de seguir.

Las letras se cruzan con Genius por título y artista, o solo por título si ese título aparece una única vez en Genius, y se descartan los textos con etiqueta `misc`. Así, el 35,7 % del catálogo tiene letra.

Si cambias las letras, borra `data/models/nlp_embeddings.*` y `data/models/nlp_temas.pkl`, porque los embeddings guardados se cargan sin comprobar el texto. Si cambias cualquier dataset, reinicia el kernel: los datos se quedan en memoria durante la sesión.

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Probado con Python 3.10.18, scikit-learn 1.7.2, implicit 0.7.3, transformers 4.57.3, PyTorch 2.2.1, NLTK 3.9.2, pandas 2.3.2 y NumPy 1.26.4. Los notebooks deben ejecutarse con el kernel de este entorno.

`05-nlp.ipynb` usa las stopwords de NLTK para describir los temas. Si no están descargadas, el notebook las descarga la primera vez (`nltk.download('stopwords')`).

Los notebooks `01`–`09` funcionan en un portátil con 8 GB de RAM si se ejecuta **un solo notebook cada vez**: con varios kernels abiertos, el sistema usa swap y se vuelve muchísimo más lento. Los más largos son `03` (unos 70 minutos, porque entrena K-Means con varias semillas), `06` (unos 30) y `07` (unos 25).

## Autora

Sara Porto · Grado en Inteligencia Artificial, Universidad de Vigo
