"""
src_new/utils/normalizer.py
-----------------------
Normalización de texto y de audio features.

Se centraliza aquí para que todos los módulos apliquen la misma normalización (SIN INCONSISTENCIAS).

Funciones disponibles
---------------------
normalizar_texto()      -> str
fit_scaler()            -> Pipeline (recorte + MinMaxScaler)
normalize_dataframe()   -> pd.DataFrame
"""

import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler



##################################################################
# FEATURES DE AUDIO CONTINUAS
##################################################################
# Se excluyen 'key' y 'mode': son variables categóricas codificadas como enteros
# (key: 0-11, mode: 0-1). Tratarlas como numéricas distorsionaría la distancia
# (key es además circular: 11 está al lado de 0), y codificarlas bien (one-hot)
# añadiría 13 dimensiones a un vector de 9, dominando la similitud.
# Se excluye también 'duration_ms': la duración no describe el carácter musical de la canción.
FEATURES_CONTINUAS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]



##################################################################
# NORMALIZACIÓN DE TEXTO PARA MATCHING ENTRE DATASETS
##################################################################
def normalizar_texto(s: str) -> str:
    """
    Normaliza texto para matching entre datasets.

    Ejemplos
    --------
    "Toxic (Radio Edit)"        ->  "toxic"
    "Beyoncé"                   ->  "beyonce"
    "Jay-Z feat. Alicia Keys"   ->  "jay z feat  alicia keys"
    """
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFD", s) # descomponer caracteres acentuados
    s = "".join(c for c in s if unicodedata.category(c) != "Mn") # eliminar marcas diacríticas
    s = s.lower() # minúsculas
    s = re.sub(r"[\(\[].*?[\)\]]", "", s) # limpiar paréntesis/corchetes
    s = re.sub(r"[^a-z0-9 ]", " ", s) # eliminar puntuación y caracteres especiales
    s = re.sub(r"\s+", " ", s).strip() # colapsar espacios y eliminar espacios al inicio/final
    return s


##################################################################
# NORMALIZACIÓN DE AUDIO FEATURES
##################################################################
# Límites para recortar valores extremos antes del MinMax (aprox. percentiles 1-99).
# Sin recorte, unos pocos outliers (p.ej. pistas a −51 dB) comprimen al resto de canciones en una franja diminuta de [0, 1].
LIMITES_RECORTE = {
    "loudness": (-30.0, 0.0),         # dB
}


def _recortar_extremos(X, columnas: list) -> pd.DataFrame:
    """
    Recorta loudness a LIMITES_RECORTE. El resto de columnas no se modifican.

    Acepta DataFrame o array de numpy (en ese caso las columnas siguen el orden de `columnas`).
    """
    X = pd.DataFrame(X, columns=columnas) if not isinstance(X, pd.DataFrame) else X.copy()
    for col, (lo, hi) in LIMITES_RECORTE.items():
        if col in X.columns:
            X[col] = X[col].clip(lo, hi)
    return X



def fit_scaler(df: pd.DataFrame,
               features: list = FEATURES_CONTINUAS
               ):
    """
    Ajusta el scaler (recorte de extremos + MinMaxScaler al rango [0, 1]) sobre el dataset completo.

    Se llama UNA sola vez y el scaler se guarda en disco para reutilizarlo sin reentrenar.

    Devuelve un Pipeline de sklearn ajustado con fit(); se usa igual que un scaler (scaler.transform(df)).
    transform() acepta un DataFrame o un array con las columnas en el mismo orden que `features`.
    """
    cols_disponibles = [f for f in features if f in df.columns]
    scaler = make_pipeline(
        FunctionTransformer(_recortar_extremos, kw_args={"columnas": cols_disponibles}),
        MinMaxScaler(),
    )
    scaler.fit(df[cols_disponibles].dropna()) # fit
    return scaler


def normalize_dataframe(df: pd.DataFrame,
                         scaler, # scaler ya ajustado con fit_scaler()
                         features: list = FEATURES_CONTINUAS
                         ) -> pd.DataFrame:
    """
    Aplica el scaler a las columnas de audio features de un DataFrame.

    Devuelve una copia del DataFrame con las columnas de audio features normalizadas al rango [0, 1].

    """
    df_norm = df.copy() # copia de las columnas normalizadas
    cols = [f for f in features if f in df_norm.columns] 
    df_norm[cols] = scaler.transform(df_norm[cols].fillna(0)) # nan rellenados con 0 antes de hacer el transform
    return df_norm
