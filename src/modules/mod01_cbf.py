"""
src_new/modules/mod01_cbf.py
------------------------
MODULO 1 — Content-Based Filtering (CBF).

Idea central
------------
Cada cancion se representa como un vector de audio features normalizadas.
Dos canciones son similares si sus vectores son cercanos en ese espacio.

Para no comparar contra las 100k canciones a la vez,
se agrupa primero en clusters con K-Means.

Flujo
-----
1. [initialize()]       Normalizar features (recorte de extremos + MinMaxScaler, ver utils/normalizer.py)
2. [initialize()]       Agrupar canciones con K-Means
3. [recommend_multi()]  Vector medio de las semillas (canciones visibles de la playlist)
4. [recommend_multi()]  Asignar el vector medio a su cluster
5. [recommend_multi()]  Score vector medio vs todas las canciones del cluster, segun cbf.metric:
                        'euclidean' -> score = 1/(1+d)  |  'cosine' -> similitud coseno
6. [recommend_multi()]  Devolver Top-K ordenado por score

Funciones disponibles
---------------------
initialize()      -> None
    Carga o entrena el scaler y el K-Means. Llamar una vez al inicio.

set_metric()      -> None
    Cambia la métrica de similitud ('euclidean' o 'cosine') sin reentrenar.

recommend_multi() -> pd.DataFrame
    Recomendaciones para una playlist (lista de canciones semilla). Punto de entrada del CBF.

score_playlist()  -> np.ndarray
    Score CBF de una playlist contra TODO el catalogo (sin prefiltro de cluster). Lo usa el hibrido.

save_models()     -> None
    Guarda el scaler y el K-Means en disco. Llamar al final del nb03
    para no reentrenar en sesiones futuras.

Estado
------
Implementado. El K de K-Means y la metrica se fijan en configs/config.yaml
(cbf.n_clusters, cbf.metric), elegidos en nb03 con P@K/R@K sobre VALIDATION.
"""

from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

from src_new.utils.data_loader import load_songs, load_config
from src_new.utils.normalizer import FEATURES_CONTINUAS, fit_scaler, normalize_dataframe
from src_new.modules.track_data import TrackData

# raiz del proyecto (src/modules/mod01_cbf.py -> ../../), para que las rutas de
# config.yaml ("data/models/...") no dependan del directorio desde el que se ejecute
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str) -> Path:
    """Resuelve una ruta relativa de config.yaml contra la raiz del proyecto."""
    p = Path(path)
    return p if p.is_absolute() else _PROJECT_ROOT / p


##################################################################
# ESTADO INTERNO DEL MÓDULO
##################################################################

# inicializado una vez con initialize() y reutilizado en cada llamada a recommend_multi()
_scaler = None # MinMaxScaler ajustado sobre el dataset completo
_kmeans = None # K-Means entrenado
_df_norm = None # DataFrame normalizado con columna cluster (mismo orden que load_songs())
_X = None # matriz de features normalizadas (100k x n_features), mismo orden que _df_norm
_metric = None # métrica de similitud (euclidean o cosine)
_features = None # features usadas (del config)


##################################################################
# INICIALIACIÓN
##################################################################
def initialize(config_path: str = "configs/config.yaml",
               n_clusters: int | None = None # si se da, entrena un K-Means nuevo con ese K (para probar K en nb03)
               ) -> None:
    """
    Prepara el modulo CBF: normaliza el dataset y entrena K-Means.

    Llamar una vez al comienzo de cada sesión.
    Pero si los modelos ya están guardados en disco, los carga en lugar de reentrenar,
    lo cual es más rápido (salvo que se pase n_clusters: entonces siempre entrena).
    """
    global _scaler, _kmeans, _df_norm, _X, _features

    # carga configuración
    cfg = load_config(config_path)
    _features = cfg["cbf"].get("features", FEATURES_CONTINUAS)
    n_clust = n_clusters or cfg["cbf"].get("n_clusters")
    set_metric(cfg["cbf"].get("metric", "euclidean"))

    scaler_path = _resolve(cfg["paths"].get("cbf_scaler", "data/models/cbf_scaler.pkl"))
    kmeans_path = _resolve(cfg["paths"].get("cbf_kmeans", "data/models/cbf_kmeans.pkl"))

    df = load_songs(config_path).copy()

    # intenta cargar modelos desde disco (evita reentrenar de cada vez)
    try:
        if n_clusters is not None:
            raise FileNotFoundError # K pedido explicitamente -> entrenar
        with open(scaler_path, "rb") as f:
            _scaler = pickle.load(f)
        with open(kmeans_path, "rb") as f:
            _kmeans = pickle.load(f)
        print(f"[CBF] Modelos cargados desde disco.")

    except FileNotFoundError: # si NO existen, entrenar desde 0
        print(f"[CBF] Entrenando scaler y K-Means (K={n_clust})...")
        _scaler = fit_scaler(df, _features) # ajusta MinMaxScaler sobre el dataset completo (funcion de utils/normalizer.py)
        cols = [f for f in _features if f in df.columns]
        X = normalize_dataframe(df, _scaler, _features)[cols].values # matriz de features NORMALIZADAS (100k filas x n_features columnas)

        # MINIBATCHKMEANS
        _kmeans = MiniBatchKMeans(
            n_clusters=n_clust,
            random_state=42,
            n_init=3,
            batch_size=5000
        )
        _kmeans.fit(X) # entrena
        print(f"[CBF] Entrenamiento completado.")

    # normalizar el dataset completo y asignar cada cancion a su cluster
    _df_norm = normalize_dataframe(df, _scaler, _features) # normaliza features con el scaler ajustado
    cols = [f for f in _features if f in _df_norm.columns] # columnas que se usan como features
    _X = _df_norm[cols].fillna(0).values
    _df_norm["cluster"] = _kmeans.predict(_X) # cluster asignado a cada cancion

    print(f"[CBF] Listo: {len(_df_norm):,} canciones, {_kmeans.n_clusters} clusters, métrica '{_metric}'.")


##################################################################
# MÉTRICA DE SIMILITUD
##################################################################
def set_metric(metric: str) -> None:
    """
    Cambia la métrica de similitud sin reentrenar (para comparar euclídea y coseno en nb03).
    El K-Means no cambia: siempre agrupa por distancia euclídea.
    """
    global _metric
    if metric not in ("euclidean", "cosine"):
        raise ValueError("metric debe ser 'euclidean' o 'cosine'.")
    _metric = metric


def _scores(seed_vec: np.ndarray, matriz: np.ndarray) -> np.ndarray:
    """
    Score CBF entre la semilla (1 x n_features) y cada fila de la matriz, según _metric:
      - 'euclidean': score = 1 / (1 + distancia euclídea), en (0, 1]
      - 'cosine':    similitud coseno, en [0, 1] (las features normalizadas son >= 0)
    """
    if _metric == "cosine":
        return cosine_similarity(seed_vec, matriz).flatten()
    return 1 / (1 + euclidean_distances(seed_vec, matriz).flatten())


def _vector_medio(seeds: list[TrackData]) -> np.ndarray:
    """Vector medio (1 x n_features) de las features normalizadas de las semillas."""
    cols = [f for f in _features if f in _df_norm.columns]
    raw = np.array([[s.features.get(f, 0.0) for f in cols] for s in seeds]) # semillas x features (sin normalizar)
    return _scaler.transform(raw).mean(axis=0).reshape(1, -1)


##################################################################
# RECOMENDACIÓN PARA UNA PLAYLIST
##################################################################
def recommend_multi(seeds:       list[TrackData], # canciones visibles de la playlist
                    top_k:       int = 10, # recomendaciones a devolver
                    config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Devuelve las top_k canciones mas similares a un conjunto de semillas.

    Calcula el vector medio de las semillas, lo asigna a su cluster y compara contra
    TODAS las canciones de ese cluster (sin muestreo).

    Returns
    -------
    pd.DataFrame con columnas:
        track_uri, track_name, artist_name, score_cbf
    ordenado por score_cbf descendente, sin incluir las semillas.
    """
    if _scaler is None:
        initialize(config_path)

    if not seeds:
        raise ValueError("La lista de semillas no puede estar vacia.")

    uris_semillas = {s.track_uri for s in seeds}
    seed_vec_medio = _vector_medio(seeds) # media vectores normalizados de las semillas

    # asignar vector medio a su cluster y quedarse con sus canciones (sin las semillas)
    cluster_id = _kmeans.predict(seed_vec_medio)[0]
    mascara = (_df_norm["cluster"].values == cluster_id) & ~_df_norm["track_uri"].isin(uris_semillas).values

    # score según cbf.metric entre el vector medio y cada candidato
    scores = _scores(seed_vec_medio, _X[mascara])

    # resultado ordenado por score
    resultado = _df_norm.loc[mascara, ["track_uri", "track_name", "artist_name"]].copy()
    resultado["score_cbf"] = scores
    return resultado.sort_values("score_cbf", ascending=False).head(top_k).reset_index(drop=True)


def score_playlist(seeds: list[TrackData], config_path: str = "configs/config.yaml") -> np.ndarray:
    """
    Score CBF (según cbf.metric) del vector medio de las semillas contra TODO el catalogo,
    sin el prefiltro de cluster que usa recommend_multi(). La usa mod04_hybrid.py para
    combinar CBF con CF/NLP sobre el catalogo completo.

    Returns
    -------
    np.ndarray con un score por cancion, en el mismo orden que load_songs() (CBF cubre todo el catalogo).
    """
    if _scaler is None:
        initialize(config_path)

    return _scores(_vector_medio(seeds), _X)


##################################################################
# GUARDADO DE MODELOS
##################################################################
def save_models(config_path: str = "configs/config.yaml") -> None:
    """
    Guarda el scaler y el K-Means entrenados en disco.

    Llamar una vez que initialize() haya entrenado (o cargado) los modelos,
    para que la siguiente sesion los cargue en vez de reentrenar.
    """
    if _scaler is None or _kmeans is None:
        raise RuntimeError("Llama a initialize() antes de save_models().")

    cfg = load_config(config_path)
    scaler_path = _resolve(cfg["paths"].get("cbf_scaler", "data/models/cbf_scaler.pkl"))
    kmeans_path = _resolve(cfg["paths"].get("cbf_kmeans", "data/models/cbf_kmeans.pkl"))

    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    kmeans_path.parent.mkdir(parents=True, exist_ok=True)

    with open(scaler_path, "wb") as f:
        pickle.dump(_scaler, f)
    with open(kmeans_path, "wb") as f:
        pickle.dump(_kmeans, f)

    print(f"[CBF] Modelos guardados: {scaler_path}, {kmeans_path}")
