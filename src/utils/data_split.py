"""
src_new/utils/data_split.py
-----------------------
Split de datos en train / validation / test.

Dividir por playlist_id garantiza que las playlists de evaluación sean completamente nuevas para el modelo.

Los 4 modulos de recomendacion (CBF, CF, NLP, hibrido) se evaluan sobre las mismas playlists
truncadas de VALIDATION/TEST, aunque solo CF entrena de verdad sobre TRAIN (CBF y NLP no
consumen estructura de playlist).

Quien usa cada split
--------------------
- TRAIN: entrenar el modelo CF (SVD, Song2Vec).
- VALIDATION: ajustar hiperparametros (K-Means K, metrica CBF, factores SVD, pesos alpha/beta/gamma del hibrido).
- TEST: evaluación final. Se ejecuta UNA SOLA VEZ al terminar de ajustar todo.

El split se crea UNA vez (make_split + save_split_ids, en nb02) y el resto de notebooks
(y el modulo CF) lo cargan con load_split(), para que todos usen exactamente las mismas particiones.

Funciones disponibles
---------------------
make_split()         -> (df_train, df_val, df_test)
save_split_ids()     -> guarda los playlist_id de cada particion
load_split_ids()     -> carga los playlist_id guardados
load_split()         -> (df_train, df_val, df_test) a partir del split guardado
"""

import pickle
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from src_new.utils.data_loader import load_playlists, load_config

# raiz del proyecto (src/utils/data_split.py -> ../../), para que las rutas por defecto
# ("data/models/...") no dependan del directorio desde el que se ejecute
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str) -> Path:
    """Resuelve una ruta relativa contra la raiz del proyecto."""
    p = Path(path)
    return p if p.is_absolute() else _PROJECT_ROOT / p


##################################################################
# HACER EL SPLIT
##################################################################
def make_split(config_path: str = "configs/config.yaml",
               min_tracks_per_playlist: int = 2 # min canciones para incluir una playlist en el split
               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide playlists_100k en train / validation / test.

    Solo se incluyen playlists con al menos `min_tracks_per_playlist` canciones.
    min_tracks_per_playlist=2 es el minimo logico: una playlist de 1 cancion no se puede
    truncar para evaluar la continuacion ni aporta co-ocurrencia al CF. playlists_100k ya
    viene filtrado con ese minimo desde nb00, asi que aqui es solo una salvaguarda.

    Returns
    -------
    df_train, df_val, df_test : DataFrames de interacciones
        Cada uno con columnas: playlist_id, track_uri, position
    """
    cfg = load_config(config_path)
    seed = cfg["split"]["random_seed"] # para reproducibilidad
    tr = cfg["split"]["train_ratio"] # para train
    va = cfg["split"]["val_ratio"] # para val

    df_pl = load_playlists(config_path)

    # FILTRAR playlists demasiado cortas
    tamanos = df_pl.groupby("playlist_id").size()
    playlists_validas = tamanos[tamanos >= min_tracks_per_playlist].index.tolist()
    df_pl = df_pl[df_pl["playlist_id"].isin(playlists_validas)]

    print(f"Playlists válidas (>= {min_tracks_per_playlist} canciones): "
          f"{len(playlists_validas):,}")

    # SPLIT POR PLAYLIST_ID
    #  PASO 1: separar train del resto
    train_pls, temp_pls = train_test_split(
        playlists_validas,
        test_size=1 - tr,
        random_state=seed
    )
    # PASO 2: dividir el resto en val y test en proporciones iguales
    val_pls, test_pls = train_test_split( 
        temp_pls,
        test_size=0.5,
        random_state=seed
    )

    # dataframes para cada partición, filtrando por playlist_id
    df_train = df_pl[df_pl["playlist_id"].isin(train_pls)].copy() 
    df_val = df_pl[df_pl["playlist_id"].isin(val_pls)].copy()
    df_test = df_pl[df_pl["playlist_id"].isin(test_pls)].copy()

    # RESUMEN
    for nombre, df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        print(f"  {nombre:5s}: {df['playlist_id'].nunique():,} playlists  |  "
              f"{len(df):,} interacciones")

    return df_train, df_val, df_test


##################################################################
# GUARDAR / CARGAR SPLIT POR PLAYLIST_ID
##################################################################
def save_split_ids(df_train: pd.DataFrame,
                   df_val: pd.DataFrame,
                   df_test: pd.DataFrame,
                   output_path: str = "data/models/split_ids.pkl") -> None:
    """
    Guarda los playlist_id de cada particion en disco.

    Para que los notebooks usen el mismo split
    """
    output_path = _resolve(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True) # crear carpeta si no existe para guardar el split
    ids = {
        "train": set(df_train["playlist_id"].unique()),
        "val":   set(df_val["playlist_id"].unique()),
        "test":  set(df_test["playlist_id"].unique()),
    }
    with open(output_path, "wb") as f:
        pickle.dump(ids, f)
    print(f"Split guardado en {output_path}")


def load_split_ids(path: str = "data/models/split_ids.pkl"
                   ) -> tuple[set, set, set]:
    """
    Carga los playlist_id guardados por save_split_ids().

    Returns
    -------
    train_ids, val_ids, test_ids : sets de playlist_id
    """
    with open(_resolve(path), "rb") as f:
        ids = pickle.load(f)
    return ids["train"], ids["val"], ids["test"]


def load_split(config_path: str = "configs/config.yaml",
               path: str = "data/models/split_ids.pkl"
               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Carga el split guardado por save_split_ids() y devuelve las interacciones de cada particion.

    Usar siempre esta funcion (no make_split()) una vez creado el split en nb02.

    Returns
    -------
    df_train, df_val, df_test : DataFrames de interacciones
        Cada uno con columnas: playlist_id, track_uri, position
    """
    train_ids, val_ids, test_ids = load_split_ids(path)
    df_pl = load_playlists(config_path)

    # dataframes para cada partición, filtrando por playlist_id
    df_train = df_pl[df_pl["playlist_id"].isin(train_ids)].copy()
    df_val = df_pl[df_pl["playlist_id"].isin(val_ids)].copy()
    df_test = df_pl[df_pl["playlist_id"].isin(test_ids)].copy()

    return df_train, df_val, df_test
