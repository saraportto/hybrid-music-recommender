"""
src_new/utils/data_loader.py
------------------------
Carga centralizada de datos.

Todos los módulos importan datos desde aquí. 

Funciones disponibles
---------------------
load_config()       -> dict
load_songs()        -> pd.DataFrame
load_playlists()    -> pd.DataFrame
lookup_track()      -> dict | None
search_track()      -> dict | None
"""

import os
import yaml
import pandas as pd
from functools import lru_cache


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
    path = cfg["paths"]["songs_parquet"] # config con ruta al parquet de canciones
    # Resolver rutas relativas respecto al fichero de configuracion
    if not os.path.isabs(path): 
        config_dir = os.path.dirname(os.path.abspath(config_path))
        project_root = os.path.dirname(config_dir) or os.getcwd()
        path = os.path.normpath(os.path.join(project_root, path))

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
    path = cfg["paths"]["playlists_parquet"] # config con ruta al parquet de playlists
    # Resolver rutas relativas respecto al fichero de configuracion
    if not os.path.isabs(path):
        config_dir = os.path.dirname(os.path.abspath(config_path))
        project_root = os.path.dirname(config_dir) or os.getcwd()
        path = os.path.normpath(os.path.join(project_root, path))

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


def search_track(title: str,
                 artist: str,
                 config_path: str = "configs/config.yaml"
                 ) -> dict | None:
    """
    Busca una canción por título y artista (búsqueda exacta, sin mayúsculas).

    Útil cuando el usuario escribe el nombre en lugar de pegar la URI.
    
    Para matching aproximado (tolerante a typos) usar normalizer.py.

    Devuelve el primer match o None si no hay ninguno.
    """
    df = load_songs(config_path) # carga canciones
    mask = ( # comparación case-insensitive y sin espacios al inicio/final
        df["track_name"].str.lower().str.strip() == title.lower().strip()
    ) & (
        df["artist_name"].str.lower().str.strip() == artist.lower().strip()
    )
    hits = df[mask]
    return hits.iloc[0].to_dict() if len(hits) > 0 else None
