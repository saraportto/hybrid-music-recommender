"""
src/modules/mod04_hybrid.py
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

Normalizacion de scores (z-score)
---------------------------------
Cada modulo puntua en una escala distinta, asi que antes de sumar se pasa cada uno a z-score
(cuanto destaca cada cancion respecto a la media de ese modulo en esa playlist). A diferencia de
min-max, respeta lo selectivo que es cada modulo: CF puntua muy alto a pocas canciones, mientras
que CBF y NLP encuentran a muchas bastante parecidas. Con min-max, la mejor cancion de CBF valia
lo mismo que la mejor de CF, y al repartir pesos R@10 caia de 0.21 a 0.07 en VALIDATION.

CBF y NLP entran con score_hibrido(): similitud + peso del cluster de K-Means / tema de la
cancion en la playlist.

Redistribucion de pesos cuando un modulo no cubre una cancion
-----------------------------------------------------------------
CBF cubre el 100% del catalogo, pero CF (solo canciones de las playlists de train)
y NLP (solo canciones con letra) no. Para una cancion candidata que CF o NLP no puntuan
(no esta en su vocabulario/corpus), su peso se redistribuye proporcionalmente entre los
modulos que SI la puntuan. Esto permite recomendar canciones que CF no conoce.

Si CF no conoce ninguna semilla, no puntua ninguna cancion y la recomendacion sale solo de CBF
y NLP: la parte de NLP es `hybrid.peso_nlp_sin_cf` (elegido en nb06), no la de beta y gamma.

Funciones disponibles
----------------------
initialize()        -> None
    Inicializa los 3 submodulos (CBF, CF, NLP). Llamar una vez al inicio.

scores_modulos()    -> (np.ndarray, np.ndarray, np.ndarray)
    Scores de CBF, CF y NLP de una playlist contra todo el catalogo (sin las semillas).

combinar_scores()   -> np.ndarray
    Suma ponderada (con z-score y redistribucion) de los scores de los 3 modulos.

recommend_multi()    -> pd.DataFrame
    Recomendaciones hibridas para una playlist (lista de canciones semilla).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.data_loader import load_songs, load_config
from src.modules.track_data import TrackData

import src.modules.mod01_cbf as cbf
import src.modules.mod02_cf as cf
import src.modules.mod03_nlp as nlp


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
    for puntuar in (cbf.score_hibrido, cf.score_playlist, nlp.score_hibrido):
        s = puntuar(seeds, config_path)
        s[pos_semillas] = np.nan # excluir las semillas
        resultado.append(s)
    return tuple(resultado)


def _zscore(s: np.ndarray) -> np.ndarray:
    """Pasa a z-score las canciones con score (las NaN se quedan NaN)."""
    if np.isnan(s).all():
        return s
    desviacion = np.nanstd(s)
    return (s - np.nanmean(s)) / desviacion if desviacion > 0 else np.where(np.isnan(s), np.nan, 0.0)


def combinar_scores(scores_cbf: np.ndarray,
                    scores_cf: np.ndarray,
                    scores_nlp: np.ndarray,
                    alpha: float,
                    beta: float,
                    gamma: float) -> np.ndarray:
    """
    Combina los scores de los 3 modulos en uno solo (score_final por cancion del catalogo).

    1. Pasa cada modulo a z-score.
    2. Suma ponderada, redistribuyendo el peso de los modulos que no cubren una cancion
       (NaN) entre los que si la cubren.

    Returns
    -------
    np.ndarray con el score_final de cada cancion (NaN si ningun modulo la puntua, p.ej. las semillas).
    """
    S = np.vstack([_zscore(scores_cf), _zscore(scores_cbf), _zscore(scores_nlp)]) # 3 x n_canciones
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

    s_cbf, s_cf, s_nlp = scores_modulos(seeds, config_path)
    if np.isnan(s_cf).all(): # CF no conoce ninguna semilla: la recomendacion sale de CBF y NLP
        gamma = cfg["hybrid"]["peso_nlp_sin_cf"]
        beta = 1 - gamma

    scores = combinar_scores(s_cbf, s_cf, s_nlp, alpha, beta, gamma)
    scores = np.nan_to_num(scores, nan=-np.inf)

    top_idx = np.argsort(-scores)[:top_k]

    resultado = _df_songs.iloc[top_idx][["track_uri", "track_name", "artist_name"]].copy()
    resultado["score_hybrid"] = scores[top_idx]
    return resultado.reset_index(drop=True)
