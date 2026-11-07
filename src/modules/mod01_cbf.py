"""
src/modules/mod01_cbf.py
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
    Score CBF de una playlist contra TODO el catalogo (sin prefiltro de cluster).

score_hibrido()   -> np.ndarray
    score_playlist() + peso del cluster de cada cancion en la playlist. Lo usa el hibrido.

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
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

from src.utils.data_loader import load_songs, load_config, resolve_path
from src.utils.normalizer import fit_scaler, minmax, normalize_dataframe
from src.modules.track_data import TrackData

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
_peso_cluster = None # peso del reparto de la playlist entre clusters en score_hibrido()


##################################################################
# INICIALIZACIÓN
##################################################################
def initialize(config_path: str = "configs/config.yaml",
               n_clusters: int | None = None, # si se da, entrena un K-Means nuevo con ese K (para probar K en nb03)
               semilla: int = 42 # semilla del K-Means (nb03 prueba varias)
               ) -> None:
    """
    Prepara el modulo CBF: normaliza el dataset y entrena K-Means.

    Llamar una vez al comienzo de cada sesión.
    Pero si los modelos ya están guardados en disco, los carga en lugar de reentrenar,
    lo cual es más rápido (salvo que se pase n_clusters: entonces siempre entrena).
    """
    global _scaler, _kmeans, _df_norm, _X, _features, _peso_cluster

    # carga configuración
    cfg = load_config(config_path)
    _features = cfg["cbf"]["features"]
    n_clust = n_clusters or cfg["cbf"]["n_clusters"]
    set_metric(cfg["cbf"]["metric"])
    _peso_cluster = cfg["cbf"]["peso_cluster"]

    scaler_path = resolve_path(cfg["paths"]["cbf_scaler"])
    kmeans_path = resolve_path(cfg["paths"]["cbf_kmeans"])

    df = load_songs(config_path).copy()

    # intenta cargar modelos desde disco (evita reentrenar de cada vez)
    try:
        if n_clusters is not None:
            raise FileNotFoundError # K pedido explicitamente -> entrenar
        with open(scaler_path, "rb") as f:
            _scaler = pickle.load(f)
        with open(kmeans_path, "rb") as f:
            _kmeans = pickle.load(f)
        if (not isinstance(_kmeans, KMeans) or _kmeans.n_clusters != n_clust
                or _kmeans.n_features_in_ != len(_features)):
            print("[CBF] El modelo guardado no coincide con el config.")
            raise FileNotFoundError
        print(f"[CBF] Modelos cargados desde disco.")

    except FileNotFoundError: # si NO existen, entrenar desde 0
        print(f"[CBF] Entrenando scaler y K-Means (K={n_clust})...")
        _scaler = fit_scaler(df, _features) # ajusta MinMaxScaler sobre el dataset completo (funcion de utils/normalizer.py)
        X = normalize_dataframe(df, _scaler, _features)[_features].values # matriz de features NORMALIZADAS (100k filas x n_features columnas)

        # KMEANS (no MiniBatchKMeans: tarda ~1 s mas, pero sus grupos apenas dependen del orden de las filas)
        _kmeans = KMeans(
            n_clusters=n_clust,
            random_state=semilla,
            n_init=3
        )
        _kmeans.fit(X) # entrena
        print(f"[CBF] Entrenamiento completado.")

    # normalizar el dataset completo y asignar cada cancion a su cluster
    _df_norm = normalize_dataframe(df, _scaler, _features) # normaliza features con el scaler ajustado
    _X = _df_norm[_features].values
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
    raw = np.array([[s.features[f] for f in _features] for s in seeds]) # semillas x features (sin normalizar)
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
    sin el prefiltro de cluster que usa recommend_multi().

    Returns
    -------
    np.ndarray con un score por cancion, en el mismo orden que load_songs() (CBF cubre todo el catalogo).
    """
    if _scaler is None:
        initialize(config_path)

    return _scores(_vector_medio(seeds), _X)


def score_hibrido(seeds: list[TrackData], config_path: str = "configs/config.yaml") -> np.ndarray:
    """
    Score CBF que usa mod04_hybrid.py: similitud (min-max) + cbf.peso_cluster * fraccion de semillas
    en el cluster de cada cancion. Asi una playlist variada no se reduce a un unico vector medio:
    si el 60% de sus semillas estan en un cluster y el 40% en otro, los dos suman.

    Returns
    -------
    np.ndarray con un score por cancion, en el mismo orden que load_songs() (NaN en las semillas).
    """
    scores = score_playlist(seeds, config_path)
    pos_semillas = _df_norm.index.get_indexer([s.track_uri for s in seeds])
    scores[pos_semillas] = np.nan

    clusters = _df_norm["cluster"].values
    reparto = np.bincount(clusters[pos_semillas], minlength=_kmeans.n_clusters) / len(pos_semillas)
    return minmax(scores) + _peso_cluster * reparto[clusters]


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
    scaler_path = resolve_path(cfg["paths"]["cbf_scaler"])
    kmeans_path = resolve_path(cfg["paths"]["cbf_kmeans"])

    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    kmeans_path.parent.mkdir(parents=True, exist_ok=True)

    with open(scaler_path, "wb") as f:
        pickle.dump(_scaler, f)
    with open(kmeans_path, "wb") as f:
        pickle.dump(_kmeans, f)

    print(f"[CBF] Modelos guardados: {scaler_path}, {kmeans_path}")
