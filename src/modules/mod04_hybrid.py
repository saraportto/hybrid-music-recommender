"""
src_new/modules/mod04_hybrid.py
----------------------------
MODULO 4 — Combinacion hibrida.

Idea central
------------
El score final de cada cancion candidata es una suma ponderada de los scores
individuales de los tres modulos:

    score_final = alpha * score_cf + beta * score_cbf + gamma * score_nlp

con alpha + beta + gamma = 1 (pesos en `hybrid.alpha/beta/gamma`, config.yaml).

Pesos ajustables experimentalmente: nb06 barre combinaciones de alpha/beta/gamma
y mide P@K y R@K sobre playlists de VALIDATION (test solo se usa en nb07),
para fijar los valores finales con datos en vez de solo la intuicion inicial.

Normalizacion de scores
-----------------------
Cada modulo puntua en una escala distinta (CBF euclidea en (0, 1], CF y NLP coseno),
asi que antes de sumar se reescala cada uno a [0, 1] (min-max sobre las canciones que
puntua para esa playlist). Sin esto, el modulo con scores mas altos o mas dispersos
dominaria la suma independientemente de su peso.

Redistribucion de pesos cuando un modulo no cubre una cancion
-----------------------------------------------------------------
CBF cubre el 100% del catalogo, pero CF (solo canciones de las playlists de train)
y NLP (solo canciones con letra en ingles) no. Para una cancion candidata que CF o
NLP no puntuan (no esta en su vocabulario/corpus), su peso se redistribuye
proporcionalmente entre los modulos que SI la puntuan, en vez de tratar la ausencia
como score=0 (que penalizaria canciones fuera del alcance de CF/NLP por motivos
ajenos a su calidad real).

Funciones disponibles
----------------------
initialize()        -> None
    Inicializa los 3 submodulos (CBF, CF, NLP). Llamar una vez al inicio.

scores_modulos()    -> (np.ndarray, np.ndarray, np.ndarray)
    Scores de CBF, CF y NLP de una playlist contra todo el catalogo (sin las semillas).

combinar_scores()   -> np.ndarray
    Suma ponderada (con normalizacion y redistribucion) de los scores de los 3 modulos.

recommend_multi()    -> pd.DataFrame
    Recomendaciones hibridas para una playlist (lista de canciones semilla).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src_new.utils.data_loader import load_songs, load_config
from src_new.modules.track_data import TrackData

import src_new.modules.mod01_cbf as cbf
import src_new.modules.mod02_cf as cf
import src_new.modules.mod03_nlp as nlp


##################################################################
# ESTADO INTERNO DEL MÓDULO
##################################################################

_df_songs = None  # catalogo completo (para nombre/artista en el resultado)


##################################################################
# INICIALIZACIÓN
##################################################################
def initialize(config_path: str = "configs/config.yaml") -> None:
    """Inicializa los 3 submodulos (CBF, CF, NLP). Llamar una vez al inicio de cada sesion."""
    global _df_songs
    cbf.initialize(config_path)
    cf.initialize(config_path)
    nlp.initialize(config_path)
    _df_songs = load_songs(config_path)
    print("[HIBRIDO] Listo: CBF + CF + NLP inicializados.")


##################################################################
# COMBINACIÓN DE SCORES
##################################################################
def scores_modulos(seeds: list[TrackData],
                   config_path: str = "configs/config.yaml"
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Scores de CBF, CF y NLP de una playlist contra todo el catalogo (mismo orden que load_songs()).
    Las semillas se ponen a NaN para que no cuenten en la normalizacion ni se recomienden.

    Se separa de combinar_scores() para que nb06 calcule los scores una vez por playlist
    y pruebe todas las combinaciones de pesos sin recalcularlos.
    """
    if _df_songs is None:
        initialize(config_path)

    pos_semillas = _df_songs.index.get_indexer([s.track_uri for s in seeds])
    resultado = []
    for modulo in (cbf, cf, nlp):
        s = modulo.score_playlist(seeds, config_path)
        s[pos_semillas] = np.nan # excluir las semillas
        resultado.append(s)
    return tuple(resultado)


def _minmax(s: np.ndarray) -> np.ndarray:
    """Reescala a [0, 1] las canciones con score (las NaN se quedan NaN)."""
    if np.isnan(s).all():
        return s
    lo, hi = np.nanmin(s), np.nanmax(s)
    return (s - lo) / (hi - lo) if hi > lo else np.where(np.isnan(s), np.nan, 0.0)


def combinar_scores(scores_cbf: np.ndarray,
                    scores_cf: np.ndarray,
                    scores_nlp: np.ndarray,
                    alpha: float,
                    beta: float,
                    gamma: float) -> np.ndarray:
    """
    Combina los scores de los 3 modulos en uno solo (score_final por cancion del catalogo).

    1. Reescala cada modulo a [0, 1] (min-max).
    2. Suma ponderada, redistribuyendo el peso de los modulos que no cubren una cancion
       (NaN) entre los que si la cubren.

    Returns
    -------
    np.ndarray con el score_final de cada cancion (NaN si ningun modulo la puntua, p.ej. las semillas).
    """
    S = np.vstack([_minmax(scores_cf), _minmax(scores_cbf), _minmax(scores_nlp)]) # 3 x n_canciones
    W = np.array([alpha, beta, gamma])[:, None] * ~np.isnan(S) # peso de cada modulo solo donde puntua
    total = W.sum(axis=0) # peso total disponible por cancion

    with np.errstate(invalid="ignore", divide="ignore"):
        return (W * np.nan_to_num(S)).sum(axis=0) / total # division por el total = redistribucion


##################################################################
# RECOMENDACIÓN PARA UNA PLAYLIST
##################################################################
def recommend_multi(seeds: list[TrackData], # canciones visibles de la playlist
                    top_k: int = 10, # recomendaciones a devolver
                    config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Recomendaciones hibridas para una playlist: combina CBF + CF + NLP con los
    pesos de hybrid.alpha/beta/gamma.

    Returns
    -------
    pd.DataFrame con columnas: track_uri, track_name, artist_name, score_hybrid
    ordenado por score_hybrid descendente, sin incluir las semillas.
    """
    if not seeds:
        raise ValueError("La lista de semillas no puede estar vacia.")

    cfg = load_config(config_path)
    alpha, beta, gamma = cfg["hybrid"]["alpha"], cfg["hybrid"]["beta"], cfg["hybrid"]["gamma"]

    scores = combinar_scores(*scores_modulos(seeds, config_path), alpha, beta, gamma)
    scores = np.nan_to_num(scores, nan=-np.inf)

    top_idx = np.argsort(-scores)[:top_k]

    resultado = _df_songs.iloc[top_idx][["track_uri", "track_name", "artist_name"]].copy()
    resultado["score_hybrid"] = scores[top_idx]
    return resultado.reset_index(drop=True)
