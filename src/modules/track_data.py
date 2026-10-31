"""
src/modules/track_data.py
-------------------------
Estructura de datos compartida por todos los modulos.
Contiene lo que los modulos necesitan de una cancion semilla.
"""

from __future__ import annotations # permite sintaxis de tipos con forward references
from dataclasses import dataclass


@dataclass
class TrackData:
    """
    Contenedor con los datos de una cancion semilla.
    """
    track_uri: str # uri de spotify, formato 'spotify:track:XXXX'
    features: dict # audio features numericos (danceability, energy, loudness, etc.)
