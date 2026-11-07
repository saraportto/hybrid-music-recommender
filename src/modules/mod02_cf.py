"""
src/modules/mod02_cf.py
-----------------------
MODULO 2 — Collaborative Filtering (CF).

Idea central
------------
Cada playlist es un "usuario implicito" y cada cancion es un "item".
Una cancion es relevante para una playlist si aparece frecuentemente en playlists similares.
El modelo aprende patrones de co-ocurrencia entre canciones en las playlists.

Tecnica elegida: ALS implicito (factorizacion de matrices)
-----------------------------------------------------------
De las alternativas de la revision de literatura se adopto una sola:

- KNN basado en usuarios: NO ADOPTADO. Comparar cada playlist con las ~430k de TRAIN es costoso
  y no aporta la representacion compacta que ofrece la factorizacion.
- Song2Vec (Word2Vec sobre playlists): NO ADOPTADO. Requiere suficiente historial de playlists por
  cancion, y en esta muestra las playlists son muy cortas (media de 4.6 canciones, nb01).
- **ALS implicito (libreria `implicit`): ELEGIDA.** Formulado para feedback implicito y escalable.
  Cada cancion queda representada por un vector latente de `cf.als_factors` dimensiones
  (`model.item_factors`).

Puntuacion de una playlist: fold-in
-----------------------------------
Las playlists de evaluacion no estan en TRAIN, asi que no tienen vector propio. Se calcula con
la misma ecuacion que usa ALS para actualizar un usuario, dejando fijos los vectores de cancion:

    u = (Y'Y + reg*I + (alpha-1)*Ys'Ys)^-1 * alpha * suma(Ys)     (Ys = vectores de las semillas)

y el score de cada cancion es el producto escalar con u. No se usa el coseno entre vectores:
la norma de los vectores de ALS guarda informacion de popularidad, y al normalizarlos se pierde
(en VALIDATION, R@10 = 0.056 con coseno frente a 0.20 con fold-in; prueba hecha fuera de los notebooks).

Flujo
-----
1. [initialize()]       Construir la matriz playlist x cancion (solo TRAIN) y entrenar (o cargar) ALS.
2. [recommend_multi()]  Vector de la playlist (fold-in de las semillas) -> producto escalar contra
                         todas las canciones del vocabulario entrenado.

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

import numpy as np
import pandas as pd

from src.utils.data_loader import load_songs, load_config, resolve_path
from src.utils.data_split import load_split
from src.modules.track_data import TrackData

##################################################################
# ESTADO INTERNO DEL MÓDULO
##################################################################

_item_vectors = None      # np.ndarray (n_tracks, dim), vectores latentes de ALS sin normalizar
_track_order = None       # lista de track_uri, mismo orden que las filas de _item_vectors
_track_to_idx = None      # dict track_uri -> fila en _item_vectors
_pos_catalogo = None      # posicion en el catalogo (load_songs()) de cada fila de _item_vectors
_df_songs = None          # catalogo completo (para nombre/artista en el resultado)
_als_alpha = None         # confianza de ALS con la que se entreno el modelo
_als_regularization = None # regularizacion de ALS con la que se entreno el modelo
_gramian = None           # Y'Y + reg*I, parte del fold-in comun a todas las playlists


##################################################################
# ENTRENAMIENTO: ALS implicito
##################################################################
def _entrenar_als(df_playlists: pd.DataFrame, factors: int, iterations: int,
                  alpha: float, regularization: float) -> tuple[np.ndarray, list[str]]:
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
        alpha=alpha,
        regularization=regularization,
        random_state=42,
    )
    model.fit(user_items)

    return model.item_factors, track_order


##################################################################
# INICIALIZACIÓN
##################################################################
def initialize(config_path: str = "configs/config.yaml",
               als_factors: int | None = None, # si se da alguno de estos 3, entrena un modelo nuevo con esos parametros (para probar en nb04)
               als_alpha: float | None = None,
               als_regularization: float | None = None,
               excluir: set[str] | None = None # si se da, entrena sin estas canciones (simulacion de canciones nuevas en nb06)
               ) -> None:
    """
    Prepara el modulo CF: entrena (ALS) o carga el modelo de disco.

    Entrena SOLO con las playlists de TRAIN (split guardado en nb02, ver load_split())
    para que las metricas de evaluacion no esten contaminadas por playlists que el
    modelo ya habria visto en entrenamiento.

    Llamar una vez al comienzo de cada sesion. Si el modelo ya esta guardado
    en disco con los mismos parametros que el config, lo carga en lugar de reentrenar
    (salvo que se pase als_factors, als_alpha, als_regularization o excluir: entonces siempre entrena).
    """
    global _item_vectors, _track_order, _track_to_idx, _pos_catalogo, _df_songs
    global _als_alpha, _als_regularization, _gramian

    cfg = load_config(config_path)
    model_path = resolve_path(cfg["paths"]["cf_model"])
    factors = als_factors or cfg["cf"]["als_factors"]
    alpha = als_alpha or cfg["cf"]["als_alpha"]
    regularization = als_regularization or cfg["cf"]["als_regularization"]
    parametros_dados = als_factors or als_alpha or als_regularization or excluir

    _df_songs = load_songs(config_path)

    try:
        if parametros_dados:
            raise FileNotFoundError # parametros pedidos explicitamente -> entrenar
        with open(model_path, "rb") as f:
            saved = pickle.load(f)
        if (saved["item_vectors"].shape[1], saved.get("als_alpha"), saved.get("als_regularization")) != (factors, alpha, regularization):
            print("[CF] El modelo guardado no coincide con el config.")
            raise FileNotFoundError
        _item_vectors = saved["item_vectors"]
        _track_order = saved["track_order"]
        print(f"[CF] Modelo cargado desde disco.")

    except FileNotFoundError:
        print(f"[CF] Entrenando modelo ALS con {factors} factores (solo con playlists de TRAIN)...")
        df_train, _, _ = load_split(config_path)
        if excluir:
            df_train = df_train[~df_train["track_uri"].isin(excluir)]
        _item_vectors, _track_order = _entrenar_als(df_train, factors, cfg["cf"]["als_iterations"], alpha, regularization)
        print(f"[CF] Entrenamiento completado.")

    _als_alpha, _als_regularization = alpha, regularization
    _gramian = _item_vectors.T @ _item_vectors + regularization * np.eye(_item_vectors.shape[1])

    _track_to_idx = {uri: i for i, uri in enumerate(_track_order)}
    _pos_catalogo = _df_songs.index.get_indexer(_track_order) # fila del vocabulario -> fila del catalogo

    print(f"[CF] Listo: {len(_track_order):,} canciones en el vocabulario "
          f"(de {len(_df_songs):,} en el catalogo).")


##################################################################
# RECOMENDACIÓN PARA UNA PLAYLIST
##################################################################
def score_playlist(seeds: list[TrackData], config_path: str = "configs/config.yaml") -> np.ndarray:
    """
    Score CF (producto escalar) del vector de la playlist, calculado por fold-in, contra TODO el
    vocabulario entrenado. Las semillas que no aparecen en ninguna playlist de TRAIN se ignoran.

    Returns
    -------
    np.ndarray con un score por cancion, en el mismo orden que load_songs().
    NaN para las canciones fuera del vocabulario (o todo NaN si ninguna semilla esta en el
    vocabulario), y el hibrido reparte su peso entre los otros modulos.
    """
    if _item_vectors is None:
        initialize(config_path)

    scores = np.full(len(_df_songs), np.nan)

    idx = [_track_to_idx[s.track_uri] for s in seeds if s.track_uri in _track_to_idx]
    if not idx:
        return scores # ninguna semilla en el vocabulario

    semillas = _item_vectors[idx]
    vec_playlist = np.linalg.solve(_gramian + (_als_alpha - 1) * semillas.T @ semillas,
                                   _als_alpha * semillas.sum(axis=0))

    scores[_pos_catalogo] = _item_vectors @ vec_playlist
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
    model_path = resolve_path(cfg["paths"]["cf_model"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump({"item_vectors": _item_vectors, "track_order": _track_order,
                     "als_alpha": _als_alpha, "als_regularization": _als_regularization}, f)

    print(f"[CF] Modelo guardado: {model_path}")
