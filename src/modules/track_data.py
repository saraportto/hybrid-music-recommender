"""
src_new/modules/track_data.py
-------------------------
Estructura de datos compartida por todos los modulos.
Contiene toda la informacion relevante de una cancion semilla.
"""

from __future__ import annotations # permite sintaxis de tipos con forward references
from dataclasses import dataclass, field


@dataclass
class TrackData:
    """
    Contenedor con los datos de una cancion semilla.
    """
    track_uri: str # uri de spotify, formato 'spotify:track:XXXX'
    track_name: str # nombre de la cancion
    artist_name: str # nombre del artista
    features: dict = field(default_factory=dict) # dict con los audio features numericos (danceability, energy, loudness, etc.)
    lyrics: str | None = None # letra de la cancion o None si no esta disponible
    language: str | None = None # codigo del idioma de la letra o None

    def __repr__(self) -> str: # for debugging
        tiene_letra = self.lyrics is not None and len(self.lyrics.strip()) > 0
        return (f"TrackData('{self.track_name}' — '{self.artist_name}', "
                f"features={len(self.features)}, "
                f"lyrics={'si' if tiene_letra else 'no'})")
