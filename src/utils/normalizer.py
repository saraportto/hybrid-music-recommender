"""
src/utils/normalizer.py
-----------------------
Normalización de audio features y reescalado de scores.

Se centraliza aquí para que todos los módulos apliquen la misma normalización (SIN INCONSISTENCIAS).

Funciones disponibles
---------------------
fit_scaler()            -> Pipeline (recorte + MinMaxScaler)
minmax()                -> np.ndarray
normalize_dataframe()   -> pd.DataFrame
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler



##################################################################
# REESCALADO DE SCORES
##################################################################
def minmax(s: np.ndarray) -> np.ndarray:
    """Reescala a [0, 1] los valores con score (los NaN se quedan NaN)."""
    if np.isnan(s).all():
        return s
    lo, hi = np.nanmin(s), np.nanmax(s)
    return (s - lo) / (hi - lo) if hi > lo else np.where(np.isnan(s), np.nan, 0.0)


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
               features: list
               ):
    """
    Ajusta el scaler (recorte de extremos + MinMaxScaler al rango [0, 1]) sobre el dataset completo.

    Se llama UNA sola vez y el scaler se guarda en disco para reutilizarlo sin reentrenar.

    Devuelve un Pipeline de sklearn ajustado con fit(); se usa igual que un scaler (scaler.transform(df)).
    transform() acepta un DataFrame o un array con las columnas en el mismo orden que `features`.
    """
    scaler = make_pipeline(
        FunctionTransformer(_recortar_extremos, kw_args={"columnas": features}),
        MinMaxScaler(),
    )
    scaler.fit(df[features]) # fit
    return scaler


def normalize_dataframe(df: pd.DataFrame,
                         scaler, # scaler ya ajustado con fit_scaler()
                         features: list
                         ) -> pd.DataFrame:
    """
    Aplica el scaler a las columnas de audio features de un DataFrame.

    Devuelve una copia del DataFrame con las columnas de audio features normalizadas al rango [0, 1].

    """
    df_norm = df.copy() # copia de las columnas normalizadas
    df_norm[features] = scaler.transform(df_norm[features])
    return df_norm
