"""
src_new/modules/mod03_nlp.py
-------------------------
MODULO 3 — NLP sobre letras de canciones.

Idea central
------------
Cada letra se representa como un vector de embedding contextual (DistilBERT, mean pooling
enmascarado sobre la ultima capa oculta). Dos canciones son similares si sus letras tienen
significados parecidos, independientemente de las palabras exactas.

Alcance: SOLO canciones en ingles con letra disponible
--------------------------------------------------------
`nlp.bert_model` ('distilbert-base-uncased') es un modelo solo-ingles. El dataset tiene
61,572 canciones con letra (61.6% del catalogo), pero solo 48,487 (48.5% del catalogo total,
78.7% de las que tienen letra) estan etiquetadas como ingles en la columna 'language'. El
resto (espanol, frances, ruso, etc.) queda fuera de este modulo: aplicarles un modelo
entrenado solo en ingles produciria embeddings sin significado real.

Solo se activa si alguna semilla tiene letra disponible EN INGLES. Si no, el modulo
hibrido redistribuye gamma entre CF y CBF (ver mod04_hybrid.py).

Funciones disponibles
----------------------
initialize()           -> None
    Calcula (o carga de disco) los embeddings BERT del corpus ingles con letra.

recommend_multi()       -> pd.DataFrame
    Recomendaciones para una playlist (lista de canciones semilla). Punto de entrada del NLP.

score_playlist()        -> np.ndarray
    Score NLP de una playlist contra TODO el catalogo (NaN si la cancion no tiene embedding). Lo usa el hibrido.

add_songs()             -> None
    Añade los embeddings de canciones nuevas, no vistas (prueba de nb09).

save_models()           -> None
    Guarda los embeddings BERT en disco (nlp_embeddings, en config.yaml).
"""

from __future__ import annotations

import os
# evita que `transformers` intente importar TensorFlow/Flax: en este entorno hay una
# version de protobuf incompatible con el TensorFlow instalado (AttributeError:
# 'MessageFactory' object has no attribute 'GetPrototype'). Solo usamos PyTorch.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src_new.utils.data_loader import load_songs, load_config
from src_new.modules.track_data import TrackData

# raiz del proyecto (src/modules/mod03_nlp.py -> ../../), para que las rutas de
# config.yaml ("data/models/...") no dependan del directorio desde el que se ejecute
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str) -> Path:
    """Resuelve una ruta relativa de config.yaml contra la raiz del proyecto."""
    p = Path(path)
    return p if p.is_absolute() else _PROJECT_ROOT / p


def _device() -> str:
    """GPU de Apple Silicon si esta disponible, si no CUDA, si no CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


##################################################################
# ESTADO INTERNO DEL MÓDULO
##################################################################

_embeddings = None     # np.ndarray (n_canciones_ingles, dim_bert), L2-normalizado por fila
_track_order = None    # lista de track_uri, mismo orden que las filas de _embeddings
_track_to_idx = None   # dict track_uri -> fila en _embeddings
_pos_catalogo = None   # posicion en el catalogo (load_songs()) de cada fila de _embeddings
_df_songs = None        # catalogo completo (para nombre/artista en el resultado)

MAX_LENGTH = 256          # tokens maximos por letra (trade-off velocidad/cobertura del texto)


##################################################################
# EMBEDDINGS BERT (mean pooling enmascarado)
##################################################################
def _mean_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Promedio de los embeddings de token, ignorando el padding.

    DistilBERT no tiene un pooler entrenado para similitud semantica (a diferencia de BERT
    con NSP), asi que el mean pooling sobre tokens reales es el estandar para obtener un
    vector de frase/documento a partir de el.
    """
    mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    suma = (hidden_states * mask).sum(dim=1)
    conteo = mask.sum(dim=1).clamp(min=1e-9)
    return suma / conteo


def _calcular_embeddings(textos: list[str], bert_model_name: str, batch_size: int) -> np.ndarray:
    """Calcula embeddings BERT para una lista de letras, por lotes."""
    from transformers import AutoTokenizer, AutoModel
    from tqdm import tqdm

    dev = _device()
    tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
    model = AutoModel.from_pretrained(bert_model_name).to(dev).eval()

    vectores = []
    for i in tqdm(range(0, len(textos), batch_size), desc="Embeddings BERT"):
        lote = textos[i:i + batch_size]
        with torch.no_grad():
            enc = tokenizer(
                lote, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt"
            ).to(dev)
            salida = model(**enc)
            vec = _mean_pooling(salida.last_hidden_state, enc["attention_mask"])
        vectores.append(vec.cpu().numpy())

    return np.concatenate(vectores, axis=0)


##################################################################
# INICIALIZACIÓN
##################################################################
def initialize(config_path: str = "configs/config.yaml") -> None:
    """
    Prepara el modulo NLP: calcula (o carga) los embeddings BERT del corpus ingles con letra.

    Llamar una vez al comienzo de cada sesion. Si los embeddings ya estan guardados en
    disco, los carga en lugar de recalcularlos (es la parte cara: ~15 min para 48k letras).
    """
    global _embeddings, _track_order, _track_to_idx, _pos_catalogo, _df_songs

    cfg = load_config(config_path)
    bert_model_name = cfg["nlp"]["bert_model"]
    batch_size = cfg["nlp"].get("bert_batch_size", 32)

    embeddings_path = _resolve(cfg["paths"].get("nlp_embeddings", "data/models/nlp_embeddings.npy"))
    track_order_path = embeddings_path.with_suffix(".pkl")

    _df_songs = load_songs(config_path)

    try:
        _embeddings = np.load(embeddings_path)
        with open(track_order_path, "rb") as f:
            _track_order = pickle.load(f)
        print(f"[NLP] Embeddings cargados desde disco.")

    except FileNotFoundError:
        corpus_ingles = (
            (_df_songs["language"] == "en")
            & _df_songs["lyrics"].notna()
            & (_df_songs["lyrics"].str.len() > 0)
        )
        df_nlp = _df_songs[corpus_ingles]

        print(f"[NLP] Calculando embeddings BERT ({bert_model_name}, device={_device()}) "
              f"para {len(df_nlp):,} letras en ingles...")
        _track_order = df_nlp["track_uri"].tolist()
        _embeddings = _calcular_embeddings(df_nlp["lyrics"].tolist(), bert_model_name, batch_size)
        print(f"[NLP] Embeddings calculados.")

    # normalizar L2 una vez -> similitud coseno = producto escalar directo
    normas = np.linalg.norm(_embeddings, axis=1, keepdims=True)
    normas[normas == 0] = 1.0
    _embeddings = _embeddings / normas

    _track_to_idx = {uri: i for i, uri in enumerate(_track_order)}
    _pos_catalogo = _df_songs.index.get_indexer(_track_order) # fila de _embeddings -> fila del catalogo

    print(f"[NLP] Listo: {len(_track_order):,} canciones con embedding "
          f"(de {len(_df_songs):,} en el catalogo).")


##################################################################
# RECOMENDACIÓN PARA UNA PLAYLIST
##################################################################
def score_playlist(seeds: list[TrackData], config_path: str = "configs/config.yaml") -> np.ndarray:
    """
    Score NLP (similitud coseno) del embedding medio de las semillas contra TODO el corpus
    en ingles con letra. Las semillas sin letra en ingles se ignoran.

    Returns
    -------
    np.ndarray con un score por cancion, en el mismo orden que load_songs().
    NaN para las canciones sin embedding (o todo NaN si ninguna semilla tiene letra en
    ingles), para que el hibrido redistribuya el peso de NLP.
    """
    if _embeddings is None:
        initialize(config_path)

    scores = np.full(len(_df_songs), np.nan)

    idx = [_track_to_idx[s.track_uri] for s in seeds if s.track_uri in _track_to_idx]
    if not idx:
        return scores # ninguna semilla con letra en ingles

    vec_medio = _embeddings[idx].mean(axis=0)
    vec_medio = vec_medio / (np.linalg.norm(vec_medio) or 1.0)

    scores[_pos_catalogo] = _embeddings @ vec_medio # coseno, ya normalizado
    return scores


def recommend_multi(seeds: list[TrackData], # canciones visibles de la playlist
                    top_k: int = 10, # recomendaciones a devolver
                    config_path: str = "configs/config.yaml") -> pd.DataFrame:
    """
    Devuelve las top_k canciones con letra mas similar (semanticamente) a un conjunto de semillas.

    Lanza ValueError si ninguna semilla tiene letra en ingles disponible.

    Returns
    -------
    pd.DataFrame con columnas: track_uri, track_name, artist_name, score_nlp
    ordenado por score_nlp descendente, sin incluir las semillas.
    """
    if not seeds:
        raise ValueError("La lista de semillas no puede estar vacia.")

    scores = score_playlist(seeds, config_path)
    if np.isnan(scores).all():
        raise ValueError("Ninguna semilla tiene letra en ingles disponible; NLP no puede recomendar.")

    scores[_df_songs.index.get_indexer([s.track_uri for s in seeds])] = np.nan # excluir las semillas
    scores = np.nan_to_num(scores, nan=-np.inf)

    top_idx = np.argsort(-scores)[:top_k]
    top_idx = top_idx[np.isfinite(scores[top_idx])] # por si hay menos de top_k canciones con score

    resultado = _df_songs.iloc[top_idx][["track_uri", "track_name", "artist_name"]].copy()
    resultado["score_nlp"] = scores[top_idx]
    return resultado.reset_index(drop=True)


##################################################################
# CANCIONES NUEVAS (prueba de canciones no vistas, nb09)
##################################################################
def add_songs(df_new: pd.DataFrame, config_path: str = "configs/config.yaml") -> None:
    """
    Calcula y añade los embeddings de canciones nuevas (las de df_new en ingles con letra),
    sin recalcular los del resto del corpus.

    Llamar despues de initialize() con un config cuyo catalogo ya incluya las canciones nuevas.
    No se guarda en disco: solo vale para la sesion actual.
    """
    global _embeddings, _track_order, _track_to_idx, _pos_catalogo

    if _embeddings is None:
        initialize(config_path)

    cfg = load_config(config_path)
    nuevas = df_new[
        (df_new["language"] == "en")
        & df_new["lyrics"].notna()
        & (df_new["lyrics"].str.len() > 0)
        & ~df_new["track_uri"].isin(set(_track_order)) # solo las que aun no tienen embedding
    ]
    if nuevas.empty:
        print("[NLP] Ninguna cancion nueva con letra en ingles.")
        return

    vecs = _calcular_embeddings(nuevas["lyrics"].tolist(), cfg["nlp"]["bert_model"], cfg["nlp"].get("bert_batch_size", 32))
    normas = np.linalg.norm(vecs, axis=1, keepdims=True)
    normas[normas == 0] = 1.0

    _embeddings = np.vstack([_embeddings, vecs / normas]) # normalizado L2, igual que el resto
    _track_order = _track_order + nuevas["track_uri"].tolist()
    _track_to_idx = {uri: i for i, uri in enumerate(_track_order)}
    _pos_catalogo = _df_songs.index.get_indexer(_track_order)

    print(f"[NLP] Añadidas {len(nuevas):,} canciones nuevas (total con embedding: {len(_track_order):,}).")


##################################################################
# GUARDADO DE MODELOS
##################################################################
def save_models(config_path: str = "configs/config.yaml") -> None:
    """
    Guarda los embeddings BERT (y el orden de canciones) en disco.

    Llamar una vez que initialize() haya calculado (o cargado) los embeddings, para que
    la siguiente sesion los cargue en vez de recalcularlos.
    """
    if _embeddings is None:
        raise RuntimeError("Llama a initialize() antes de save_models().")

    cfg = load_config(config_path)
    embeddings_path = _resolve(cfg["paths"].get("nlp_embeddings", "data/models/nlp_embeddings.npy"))
    track_order_path = embeddings_path.with_suffix(".pkl")

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, _embeddings)
    with open(track_order_path, "wb") as f:
        pickle.dump(_track_order, f)

    print(f"[NLP] Embeddings guardados: {embeddings_path}, {track_order_path}")
