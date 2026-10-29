"""
src_new/modules/mod02_cf.py
-----------------------
MODULO 2 — Collaborative Filtering (CF).

Idea central
------------
Cada playlist es un "usuario implicito" y cada cancion es un "item".
Una cancion es relevante para una playlist si aparece frecuentemente en playlists similares.
El modelo aprende patrones de co-ocurrencia entre canciones en las playlists.

Tecnica elegida: SVD (factorizacion de matrices implicita, ALS)
------------------------------------------------------------------
Se evaluaron 3 alternativas en la revision de literatura y la decision entre ellas se tomo
de forma teorica, no empirica (no se implementan dos tecnicas en paralelo para elegir "la
que gane"):

- KNN basado en usuarios: DESCARTADO. No escala a un catalogo de ~100k canciones calculando
  similitud en crudo sobre la matriz de interacciones.
- Song2Vec (Word2Vec sobre playlists): DESCARTADO. Su limitacion principal (requiere
  suficiente historial de playlists por cancion) es mas severa que la de SVD: solo cubriria
  una fraccion menor del catalogo, igual que KNN, por un motivo distinto.
- **SVD (ALS implicito, libreria `implicit`): ELEGIDA.** Alta precision, escalable (tabla de
  la revision de literatura). Cada cancion queda representada por un vector latente de
  `cf.svd_factors` dimensiones (`model.item_factors`); similitud = coseno entre vectores.

Flujo
-----
1. [initialize()]       Construir la matriz playlist x cancion (solo TRAIN) y entrenar (o cargar) ALS.
2. [recommend_multi()]  Vector latente medio de las semillas -> similitud coseno contra todas las
                         canciones del vocabulario entrenado.

A diferencia de CBF, aqui no hace falta un prefiltro tipo K-Means: con pocas decenas/cientos
de dimensiones latentes, comparar contra las ~100k canciones es un escaneo denso barato
(un producto matriz-vector).

Funciones disponibles
----------------------
initialize()      -> None
    Entrena (ALS) o carga el modelo de disco. Llamar una vez al inicio.

recommend_multi() -> pd.DataFrame
    Recomendaciones para una playlist (lista de canciones semilla). Punto de entrada del CF.

score_playlist()  -> np.ndarray
    Score CF de una playlist contra TODO el catalogo (NaN si la cancion no esta en el vocabulario). Lo usa el hibrido.

save_models()     -> None
    Guarda los vectores de item entrenados en disco (cf_model, en config.yaml).
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # evita el warning/overhead de implicit con BLAS multihilo

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src_new.utils.data_loader import load_songs, load_config
from src_new.utils.data_split import load_split
from src_new.modules.track_data import TrackData

# raiz del proyecto (src/modules/mod02_cf.py -> ../../), para que las rutas de
# config.yaml ("data/models/...") no dependan del directorio desde el que se ejecute
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str) -> Path:
    """Resuelve una ruta relativa de config.yaml contra la raiz del proyecto."""
    p = Path(path)
    return p if p.is_absolute() else _PROJECT_ROOT / p


##################################################################
# ESTADO INTERNO DEL MÓDULO
##################################################################

_item_vectors = None      # np.ndarray (n_tracks, dim), L2-normalizado por fila (coseno = producto escalar)
_track_order = None       # lista de track_uri, mismo orden que las filas de _item_vectors
_track_to_idx = None      # dict track_uri -> fila en _item_vectors
_pos_catalogo = None      # posicion en el catalogo (load_songs()) de cada fila de _item_vectors
_df_songs = None          # catalogo completo (para nombre/artista en el resultado)


##################################################################
# ENTRENAMIENTO: SVD (ALS implicito)
##################################################################
def _entrenar_svd(df_playlists: pd.DataFrame, factors: int, iterations: int) -> tuple[np.ndarray, list[str]]:
    """
    Entrena ALS (implicit) sobre la matriz playlist x cancion.

    Returns
    -------
    item_vectors : np.ndarray (n_tracks, factors)
    track_order  : lista de track_uri, mismo orden que las filas de item_vectors
    """
    import scipy.sparse as sp
    from implicit.als import AlternatingLeastSquares

    track_order = sorted(df_playlists["track_uri"].unique())
    track_to_idx = {uri: i for i, uri in enumerate(track_order)}
    playlist_ids = df_playlists["playlist_id"].unique()
    playlist_to_idx = {pid: i for i, pid in enumerate(playlist_ids)}

    filas = df_playlists["playlist_id"].map(playlist_to_idx).values
    cols = df_playlists["track_uri"].map(track_to_idx).values
    datos = np.ones(len(df_playlists), dtype=np.float32)  # feedback implicito binario (aparece / no aparece)

    user_items = sp.csr_matrix(
        (datos, (filas, cols)),
        shape=(len(playlist_ids), len(track_order)),
    )
    user_items.data[:] = 1.0 # canciones repetidas en una playlist se suman al construir la matriz: se deja en 1

    model = AlternatingLeastSquares(
        factors=factors,
        iterations=iterations,
        random_state=42,
    )
    model.fit(user_items)

    return model.item_factors, track_order


##################################################################
# INICIALIZACIÓN
##################################################################
def initialize(config_path: str = "configs/config.yaml",
               svd_factors: int | None = None # si se da, entrena un modelo nuevo con ese nº de factores (para probar en nb04)
               ) -> None:
    """
    Prepara el modulo CF: entrena (ALS) o carga el modelo de disco.

    Entrena SOLO con las playlists de TRAIN (split guardado en nb02, ver load_split())
    para que las metricas de evaluacion no esten contaminadas por playlists que el
    modelo ya habria visto en entrenamiento.

    Llamar una vez al comienzo de cada sesion. Si el modelo ya esta guardado
    en disco, lo carga en lugar de reentrenar (salvo que se pase svd_factors: entonces siempre entrena).
    """
    global _item_vectors, _track_order, _track_to_idx, _pos_catalogo, _df_songs

    cfg = load_config(config_path)
    model_path = _resolve(cfg["paths"].get("cf_model", "data/models/cf_model.pkl"))
    factors = svd_factors or cfg["cf"]["svd_factors"]

    _df_songs = load_songs(config_path)

    try:
        if svd_factors is not None:
            raise FileNotFoundError # factores pedidos explicitamente -> entrenar
        with open(model_path, "rb") as f:
            saved = pickle.load(f)
        _item_vectors = saved["item_vectors"]
        _track_order = saved["track_order"]
        print(f"[CF] Modelo cargado desde disco.")

    except FileNotFoundError:
        print(f"[CF] Entrenando modelo SVD con {factors} factores (solo con playlists de TRAIN)...")
        df_train, _, _ = load_split(config_path)
        _item_vectors, _track_order = _entrenar_svd(df_train, factors, cfg["cf"]["svd_iterations"])
        print(f"[CF] Entrenamiento completado.")

    # normalizar L2 una vez -> similitud coseno = producto escalar directo
    normas = np.linalg.norm(_item_vectors, axis=1, keepdims=True)
    normas[normas == 0] = 1.0
    _item_vectors = _item_vectors / normas

    _track_to_idx = {uri: i for i, uri in enumerate(_track_order)}
    _pos_catalogo = _df_songs.index.get_indexer(_track_order) # fila del vocabulario -> fila del catalogo

    print(f"[CF] Listo: {len(_track_order):,} canciones en el vocabulario "
          f"(de {len(_df_songs):,} en el catalogo).")


##################################################################
# RECOMENDACIÓN PARA UNA PLAYLIST
##################################################################
def score_playlist(seeds: list[TrackData], config_path: str = "configs/config.yaml") -> np.ndarray:
    """
    Score CF (similitud coseno) del vector latente medio de las semillas contra TODO el
    vocabulario entrenado. Las semillas que no aparecen en ninguna playlist de TRAIN se ignoran.

    Returns
    -------
    np.ndarray con un score por cancion, en el mismo orden que load_songs().
    NaN para las canciones fuera del vocabulario (o todo NaN si ninguna semilla esta en el
    vocabulario), para que el hibrido redistribuya el peso de CF.
    """
    if _item_vectors is None:
        initialize(config_path)

    scores = np.full(len(_df_songs), np.nan)

    idx = [_track_to_idx[s.track_uri] for s in seeds if s.track_uri in _track_to_idx]
    if not idx:
        return scores # ninguna semilla en el vocabulario

    vec_medio = _item_vectors[idx].mean(axis=0)
    vec_medio = vec_medio / (np.linalg.norm(vec_medio) or 1.0)

    scores[_pos_catalogo] = _item_vectors @ vec_medio # coseno, ya normalizado
    return scores


def recommend_multi(seeds: list[TrackData], # canciones visibles de la playlist
                    top_k: int = 10, # recomendaciones a devolver
                    config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Devuelve las top_k canciones mas similares (segun CF) a un conjunto de semillas.

    Lanza ValueError si ninguna semilla aparece en playlists de TRAIN (CF no tiene
    informacion de co-ocurrencia para ellas).

    Returns
    -------
    pd.DataFrame con columnas: track_uri, track_name, artist_name, score_cf
    ordenado por score_cf descendente, sin incluir las semillas.
    """
    if not seeds:
        raise ValueError("La lista de semillas no puede estar vacia.")

    scores = score_playlist(seeds, config_path)
    if np.isnan(scores).all():
        raise ValueError("Ninguna semilla aparece en playlists de entrenamiento; CF no puede recomendar.")

    scores[_df_songs.index.get_indexer([s.track_uri for s in seeds])] = np.nan # excluir las semillas
    scores = np.nan_to_num(scores, nan=-np.inf)

    top_idx = np.argsort(-scores)[:top_k]
    top_idx = top_idx[np.isfinite(scores[top_idx])] # por si hay menos de top_k canciones con score

    resultado = _df_songs.iloc[top_idx][["track_uri", "track_name", "artist_name"]].copy()
    resultado["score_cf"] = scores[top_idx]
    return resultado.reset_index(drop=True)


##################################################################
# GUARDADO DE MODELOS
##################################################################
def save_models(config_path: str = "configs/config.yaml") -> None:
    """
    Guarda los vectores de item entrenados en disco.

    Llamar una vez que initialize() haya entrenado (o cargado) el modelo,
    para que la siguiente sesion los cargue en vez de reentrenar.
    """
    if _item_vectors is None:
        raise RuntimeError("Llama a initialize() antes de save_models().")

    cfg = load_config(config_path)
    model_path = _resolve(cfg["paths"].get("cf_model", "data/models/cf_model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump({"item_vectors": _item_vectors, "track_order": _track_order}, f)

    print(f"[CF] Modelo guardado: {model_path}")
