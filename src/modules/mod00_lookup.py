"""
src_new/modules/mod00_lookup.py
---------------------------
MODULO 0 — Lookup de canciones en el dataset.

Puerta de entrada del sistema.
Recibe la identificacion de la cancion semilla (URI o titulo+artista) 
y devuelve un TrackData listo para los motores de recomendacion.

Funciones disponibles
---------------------
get_track_data() -> TrackData
    Busca la cancion semilla y devuelve sus datos como TrackData.
"""

from __future__ import annotations

from src_new.utils.data_loader import lookup_track, search_track
from src_new.utils.normalizer import FEATURES_CONTINUAS
from src_new.modules.track_data import TrackData


##################################################################
# EXCEPCIÓN PERSONALIZADA
##################################################################
class TrackNotFoundError(Exception):
    """
    La cancion semilla no esta en el dataset.
    El sistema no puede continuar sin features.
    """
    pass


##################################################################
# FUNCIÓN PRINCIPAL
##################################################################
def get_track_data(track_uri: str | None = None, # uri de spotify, ej. 'spotify:track:4uLU6hMCjMI75M1A2tKUQC'
                   title: str | None = None, # titulo de la cancion
                   artist: str | None = None, # nombre del artista
                   config_path: str = "configs/config.yaml" # ruta al config.yaml
                   ) -> TrackData:
    """
    Busca la cancion semilla y devuelve sus datos como TrackData.

    Prioridad de busqueda
    ---------------------
    1. Si se proporciona track_uri, busca por URI (exacto).
    2. Si se proporciona title + artist, busca por nombre (case-insensitive).
    3. Si no se encuentra, lanza TrackNotFoundError.

    Returns
    -------
    TrackData con audio features, letra, idioma y anyo.

    Raises
    ------
    ValueError si no se proporciona ni track_uri ni title+artist
    TrackNotFoundError si la cancion no esta en el dataset
    """
    if not track_uri and not (title and artist):
        raise ValueError("Proporciona track_uri o (title + artist).")

    # Busqueda en el dataset
    row = None
    if track_uri:
        row = lookup_track(track_uri, config_path)
    elif title and artist:
        row = search_track(title, artist, config_path)
        if row:
            track_uri = row["track_uri"]

    # Cancion encontrada
    if row is not None:
        features = {
            f: row[f]
            for f in FEATURES_CONTINUAS
            if f in row and row[f] is not None
        }
        return TrackData(
            track_uri = row["track_uri"],
            track_name = row.get("track_name", ""),
            artist_name = row.get("artist_name", ""),
            features = features,
            lyrics = row.get("lyrics"),
            language = row.get("language"),
        )

    # Cancion no encontrada
    raise TrackNotFoundError(
        f"Cancion no encontrada en el dataset.\n"
        f"  track_uri = {track_uri}\n"
        f"  title     = {title}\n"
        f"  artist    = {artist}"
    )
