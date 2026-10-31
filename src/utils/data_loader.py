"""
src/utils/data_loader.py
------------------------
Carga centralizada de datos.

Todos los módulos importan datos desde aquí. 

Funciones disponibles
---------------------
resolve_path()      -> Path
load_config()       -> dict
load_songs()        -> pd.DataFrame
load_playlists()    -> pd.DataFrame
lookup_track()      -> dict | None
"""

import yaml
import pandas as pd
from functools import lru_cache
from pathlib import Path

# raiz del proyecto (src/utils/data_loader.py -> ../../), para que las rutas de config.yaml
# ("data/models/...") no dependan del directorio desde el que se ejecute
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str) -> Path:
    """Resuelve una ruta relativa de config.yaml contra la raiz del proyecto."""
    p = Path(path)
    return p if p.is_absolute() else _PROJECT_ROOT / p


##################################################################
# CARGA CONFIGURACION
##################################################################

def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Lee el YAML de configuracion y lo devuelve como diccionario."""
    with open(config_path) as f:
        return yaml.safe_load(f)


##################################################################
# CARGA DE DATASETS
##################################################################

@lru_cache(maxsize=1) # en una sesión, solo se lee el fichero una vez aunque se llame varias veces a la función
def load_songs(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Carga songs_100k desde Parquet.

    El DataFrame resultante tiene track_uri como índice para lookup por songs,
    y las columnas principales para el sistema de recomendacion.
    """
    cfg = load_config(config_path)
    path = resolve_path(cfg["paths"]["songs_parquet"]) # config con ruta al parquet de canciones

    df = pd.read_parquet(path)
    df.set_index("track_uri", drop=False, inplace=True) # índice = trak_uri
    return df


@lru_cache(maxsize=1)
def load_playlists(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Carga playlists_100k desde Parquet.

    Columnas: playlist_id, track_uri, position
    Cada fila es una interaccion (una cancion dentro de una playlist).
    """
    cfg = load_config(config_path)
    path = resolve_path(cfg["paths"]["playlists_parquet"]) # config con ruta al parquet de playlists

    return pd.read_parquet(path)


##################################################################
# LOOKUP DE CANCIONES INDIVIDUALES
##################################################################

def lookup_track(track_uri: str,
                 config_path: str = "configs/config.yaml"
                 ) -> dict | None:
    """
    Busca una canción por su URI de Spotify.

    Devuelve un dict con todos los campos de la canción,
    o None si la URI no esta en el dataset.
    """
    df = load_songs(config_path) # carga canciones
    if track_uri in df.index:
        return df.loc[track_uri].to_dict()
    return None
