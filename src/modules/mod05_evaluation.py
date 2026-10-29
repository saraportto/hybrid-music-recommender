"""
src_new/modules/mod05_evaluation.py
--------------------------------
MODULO 5 — Métricas de evaluacion.

Protocolo de continuación de playlists: cada playlist de evaluación se trunca, sus primeras
canciones (según position) son las semillas y el resto son las canciones a acertar.
Cada métrica toma como input la lista de recomendaciones (track_uris) y el ground truth
(track_uris ocultos), y devuelve un valor numérico que mide la calidad de la recomendación.

Ground truth
------------
truncate_playlist()      : divide una playlist en semillas visibles y canciones ocultas a acertar
build_eval_set()         : playlists de una particion (val o test) ya truncadas, listas para evaluar

Métricas implementadas
----------------------
precision_at_k         : fracción de aciertos entre los K primeros
recall_at_k            : fracción del ground truth recuperada
f1_at_k                : media armónica de precision y recall
precision_recall_at_ks : P@K, R@K y F1@K para varios K de una vez

Evaluación de un módulo
-----------------------
evaluate()               : P@K, R@K y F1@K de un módulo sobre un conjunto de evaluación
evaluate_new_songs()     : ¿propone el módulo la canción nueva (no vista) al rellenar la playlist? (nb09)
"""

from __future__ import annotations

import pandas as pd

from src_new.modules.mod00_lookup import get_track_data


##################################################################
# GROUND TRUTH (CONTINUACIÓN DE PLAYLIST)
##################################################################

def truncate_playlist(tracks: list[str],
                      visible_ratio: float = 0.5
                      ) -> tuple[list[str], set[str]]:
    """
    Protocolo de continuación: trunca una playlist en semillas visibles y canciones ocultas.

    tracks debe venir ordenada por position. Primero se quitan los duplicados (en el MPD
    una playlist puede repetir canción), para que una canción no quede a la vez visible y oculta.

    Ejemplo: 10 canciones con visible_ratio=0.5 -> 5 semillas + 5 canciones a acertar.

    Returns
    -------
    visibles : list de track_uri (semillas, en orden)
    ocultas  : set de track_uri (ground truth)
    """
    tracks = list(dict.fromkeys(tracks)) # quita duplicados manteniendo el orden
    n_vis = max(1, int(len(tracks) * visible_ratio))
    return tracks[:n_vis], set(tracks[n_vis:])


def build_eval_set(df_part: pd.DataFrame, # interacciones de una partición (df_val o df_test)
                   min_len: int = 10, # mín. canciones distintas por playlist
                   visible_ratio: float = 0.5, # fracción visible (semillas)
                   n: int | None = None, # nº de playlists a muestrear (None = todas)
                   seed: int = 42, # semilla de la muestra, para que todos los notebooks usen las mismas playlists
                   max_len: int | None = None # máx. canciones distintas por playlist (None = sin límite), para evaluar por tramos
                   ) -> list[tuple[int, list[str], set[str]]]:
    """
    Conjunto de evaluación: playlists de una partición, ordenadas por position y truncadas.

    1. canciones de cada playlist en orden de position, sin duplicados
    2. solo playlists con entre min_len y max_len canciones distintas
    3. muestra aleatoria de n playlists (semilla fija)
    4. truncate_playlist() en cada una

    Returns
    -------
    lista de (playlist_id, visibles, ocultas)
    """
    # canciones de cada playlist en orden, sin duplicados
    playlists = (
        df_part.sort_values(["playlist_id", "position"])
        .groupby("playlist_id")["track_uri"]
        .apply(lambda s: list(dict.fromkeys(s)))
    )
    playlists = playlists[playlists.str.len() >= min_len] # filtro de longitud
    if max_len is not None:
        playlists = playlists[playlists.str.len() <= max_len]

    # muestra aleatoria con semilla fija
    if n is not None and len(playlists) > n:
        playlists = playlists.sample(n=n, random_state=seed)

    return [(pid, *truncate_playlist(tracks, visible_ratio)) for pid, tracks in playlists.items()]


##################################################################
# MÉTRICAS DEL RÁNKING
##################################################################

# precision@k
def precision_at_k(recommended: list[str],
                   relevant: set[str],
                   k: int
                   ) -> float:
    """
    Precision@K = hits en Top-K / K

    Mide cuántas de las K recomendaciones son relevantes.
    """
    if k == 0 or not recommended:
        return 0.0 # si no hay recomendaciones o k=0, precision es 0
    hits = sum(1 for uri in recommended[:k] if uri in relevant)
    return hits / k # acciertos entre los k primeros


# recall@k
def recall_at_k(recommended: list[str],
                relevant: set[str],
                k: int
                ) -> float:
    """
    Recall@K = hits en Top-K / total relevantes

    Mide qué fracción del ground truth hemos recuperado.
    Complementario a precision: un sistema que recomienda todo
    tiene recall 1 pero precision baja.
    """
    if not relevant or not recommended:
        return 0.0 # si no hay relevantes o no hay recomendaciones, recall es 0
    hits = sum(1 for uri in recommended[:k] if uri in relevant)
    return hits / len(relevant) # aciertos entre los relevantes totales


# f1@k
def f1_at_k(recommended: list[str],
             relevant: set[str],
             k: int) -> float:
    """
    F1@K = 2 * P@K * R@K / (P@K + R@K)

    Media armónica de precision y recall.
    """
    p = precision_at_k(recommended, relevant, k) # precision
    r = recall_at_k(recommended, relevant, k) # recall
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0 # cálculo f1 score


# precision, recall y f1 para varios k
def precision_recall_at_ks(recommended: list[str],
                           relevant: set[str],
                           k_values: list[int]
                           ) -> dict[str, float]:
    """
    P@K, R@K y F1@K para cada K de k_values.
    Devuelve {'P@5': ..., 'R@5': ..., 'F1@5': ..., 'P@10': ...}.

    Nota: si K > nº de canciones ocultas, P@K tiene como máximo len(relevant)/K
    (p.ej. con 5 ocultas, P@20 <= 0.25), aunque el sistema acierte todas.
    """
    res = {}
    for k in k_values:
        res[f"P@{k}"] = precision_at_k(recommended, relevant, k)
        res[f"R@{k}"] = recall_at_k(recommended, relevant, k)
        res[f"F1@{k}"] = f1_at_k(recommended, relevant, k)
    return res


##################################################################
# EVALUACIÓN DE UN MÓDULO
##################################################################
def evaluate(recommend_fn, # recommend_multi de cualquier módulo (cbf, cf, nlp o hybrid)
             eval_set: list[tuple[int, list[str], set[str]]], # salida de build_eval_set()
             k_values: list[int],
             config_path: str = "configs/config.yaml"
             ) -> pd.DataFrame:
    """
    Evalúa un módulo sobre un conjunto de evaluación: para cada playlist, recomienda
    max(k_values) canciones a partir de las visibles y calcula P@K, R@K y F1@K contra las ocultas.

    Si el módulo no puede recomendar para una playlist (ValueError: p.ej. CF sin ninguna
    semilla en train, o NLP sin ninguna letra en inglés), cuenta como lista vacía
    (métricas 0) y cubierta=False.

    Returns
    -------
    pd.DataFrame con una fila por playlist: playlist_id, cubierta, P@K, R@K, F1@K...
    (la media por columna son los resultados del módulo).
    """
    top_k = max(k_values)
    filas = []
    for pid, visibles, ocultas in eval_set:
        seeds = [get_track_data(track_uri=uri, config_path=config_path) for uri in visibles]
        try:
            recs = recommend_fn(seeds, top_k=top_k, config_path=config_path)["track_uri"].tolist()
        except ValueError: # el módulo no cubre ninguna semilla de esta playlist
            recs = []
        filas.append({"playlist_id": pid, "cubierta": len(recs) > 0,
                      **precision_recall_at_ks(recs, ocultas, k_values)})
    return pd.DataFrame(filas)


##################################################################
# PRUEBA DE CANCIONES NUEVAS (NO VISTAS)
##################################################################
def evaluate_new_songs(recommend_fn, # recommend_multi de cualquier módulo (cbf, cf, nlp o hybrid)
                       eval_set: list[tuple[int, list[str], set[str]]], # playlists truncadas (build_eval_set())
                       uris_nuevas: set[str], # canciones nuevas (no están en songs_100k)
                       k_values: list[int],
                       config_path: str = "configs/config.yaml"
                       ) -> pd.DataFrame:
    """
    ¿Propone el módulo la canción nueva que está entre las ocultas de la playlist?

    Para cada playlist se mide si alguna canción nueva oculta está entre las:
      - n_ocultas primeras recomendaciones -> 'propone@rellenar' (rellenar lo que queda de playlist)
      - K primeras recomendaciones, para cada K de k_values -> 'propone@K'

    Returns
    -------
    pd.DataFrame con una fila por playlist: playlist_id, n_ocultas, propone@rellenar, propone@K...
    (la media por columna es la fracción de playlists en las que propone la canción nueva).
    """
    filas = []
    for pid, visibles, ocultas in eval_set:
        nuevas_ocultas = ocultas & uris_nuevas
        top_k = max(max(k_values), len(ocultas)) # suficientes recomendaciones para rellenar la playlist
        seeds = [get_track_data(track_uri=uri, config_path=config_path) for uri in visibles]
        try:
            recs = recommend_fn(seeds, top_k=top_k, config_path=config_path)["track_uri"].tolist()
        except ValueError: # el módulo no cubre ninguna semilla de esta playlist
            recs = []

        fila = {"playlist_id": pid, "n_ocultas": len(ocultas),
                "propone@rellenar": bool(nuevas_ocultas & set(recs[:len(ocultas)]))}
        for k in k_values:
            fila[f"propone@{k}"] = bool(nuevas_ocultas & set(recs[:k]))
        filas.append(fila)
    return pd.DataFrame(filas)
