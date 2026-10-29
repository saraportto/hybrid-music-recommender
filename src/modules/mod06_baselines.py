"""
src_new/modules/mod06_baselines.py
------------------------------
MODULO 6 — Baselines de referencia.

Sistemas triviales con los que comparar los 4 modulos en la evaluacion (nb07):
si un modulo no supera a estos, no aporta nada.

- Random      : canciones al azar del catalogo.
- MostPopular : las canciones mas populares, IGUAL para todas las playlists.
                La popularidad se calcula SOLO con las playlists de TRAIN (no con la
                columna n_playlists del dataset, que incluye las playlists de test y
                seria fuga de informacion).

Funciones disponibles
---------------------
initialize()                -> None
    Carga el catalogo y calcula la popularidad en TRAIN. Llamar una vez al inicio.

recommend_random()          -> pd.DataFrame
recommend_most_popular()    -> pd.DataFrame
    Misma firma que recommend_multi() de los modulos, para usarlas en evaluate().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src_new.utils.data_loader import load_songs
from src_new.utils.data_split import load_split
from src_new.modules.track_data import TrackData


##################################################################
# ESTADO INTERNO DEL MÓDULO
##################################################################

_df_songs = None # catalogo completo
_popularidad = None # nº de playlists de TRAIN en las que aparece cada cancion (mismo orden que _df_songs)
_rng = None # generador aleatorio para Random (semilla fija)


##################################################################
# INICIALIZACIÓN
##################################################################
def initialize(config_path: str = "configs/config.yaml", seed: int = 42) -> None:
    """Carga el catalogo y calcula la popularidad de cada cancion en las playlists de TRAIN."""
    global _df_songs, _popularidad, _rng

    _df_songs = load_songs(config_path)
    df_train, _, _ = load_split(config_path)

    # popularidad en TRAIN (0 para las canciones que no aparecen en ninguna playlist de train)
    conteo = df_train.groupby("track_uri")["playlist_id"].nunique()
    _popularidad = conteo.reindex(_df_songs.index).fillna(0).values

    _rng = np.random.default_rng(seed)
    print(f"[BASELINES] Listo: {len(_df_songs):,} canciones en el catalogo.")


def _resultado(top_idx: np.ndarray) -> pd.DataFrame:
    """DataFrame con las canciones de top_idx (mismas columnas que los modulos)."""
    return _df_songs.iloc[top_idx][["track_uri", "track_name", "artist_name"]].reset_index(drop=True)


##################################################################
# RECOMENDACIÓN
##################################################################
def recommend_random(seeds: list[TrackData], # canciones visibles de la playlist
                     top_k: int = 10,
                     config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """top_k canciones al azar del catalogo, sin las semillas."""
    if _df_songs is None:
        initialize(config_path)

    candidatos = np.setdiff1d(np.arange(len(_df_songs)), _df_songs.index.get_indexer([s.track_uri for s in seeds]))
    return _resultado(_rng.choice(candidatos, size=top_k, replace=False))


def recommend_most_popular(seeds: list[TrackData], # canciones visibles de la playlist
                           top_k: int = 10,
                           config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """Las top_k canciones mas populares en TRAIN, sin las semillas."""
    if _df_songs is None:
        initialize(config_path)

    scores = _popularidad.astype(float).copy()
    scores[_df_songs.index.get_indexer([s.track_uri for s in seeds])] = -np.inf # excluir las semillas
    return _resultado(np.argsort(-scores, kind="stable")[:top_k])
