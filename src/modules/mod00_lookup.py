"""
src/modules/mod00_lookup.py
---------------------------
MODULO 0 — Lookup de canciones en el dataset.

Puerta de entrada del sistema.
Recibe la URI de la cancion semilla y devuelve un TrackData listo para los motores de recomendacion.

Funciones disponibles
---------------------
get_track_data() -> TrackData
    Busca la cancion semilla y devuelve sus datos como TrackData.
"""

from __future__ import annotations

from src.utils.data_loader import load_config, lookup_track
from src.modules.track_data import TrackData


##################################################################
# FUNCIÓN PRINCIPAL
##################################################################
def get_track_data(track_uri: str, # uri de spotify, ej. 'spotify:track:4uLU6hMCjMI75M1A2tKUQC'
                   config_path: str = "configs/config.yaml" # ruta al config.yaml
                   ) -> TrackData:
    """
    Busca la cancion semilla por URI y devuelve sus audio features como TrackData.

    Raises
    ------
    LookupError si la cancion no esta en el dataset
    """
    row = lookup_track(track_uri, config_path)
    if row is None:
        raise LookupError(f"Cancion no encontrada en el dataset: {track_uri}")

    features = load_config(config_path)["cbf"]["features"]
    return TrackData(track_uri=track_uri, features={f: row[f] for f in features})
