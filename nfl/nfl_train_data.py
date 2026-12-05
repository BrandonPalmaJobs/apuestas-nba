"""
Arma el dataset de entrenamiento de NFL (training_data_nfl.csv): una fila
por juego YA JUGADO desde 2007 con las features pre-juego de
nfl_features.build_features + el resultado real (etiquetas). Mismo papel
que apuestas-nba/nba_train_data.py.

La historia (2006-temporada pasada) ya esta resumida en data/*.csv, asi que
esto solo re-descarga la temporada en curso (--refresh) - tarda segundos.

Uso:
    python nfl_train_data.py --refresh
"""

import argparse
import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import nfl_data as d
import nfl_features as f

FIRST_TRAIN_SEASON = 2007  # 2006 solo sirve de "historia previa" para los promedios moviles


def build(refresh=True, out=os.path.join(APP_DIR, "training_data_nfl.csv")):
    if refresh:
        print("Actualizando la temporada en curso (play by play, lesionados, snaps)...", flush=True)
        d.refresh_current_season()
    games = d.load_games(refresh=refresh)
    hist = d.load_history()
    X = f.build_features(games, hist)
    train = X[X["completed"] & (X["season"] >= FIRST_TRAIN_SEASON)]
    train.to_csv(out, index=False, float_format="%.5g")
    print(f"Dataset guardado: {out} ({len(train)} juegos, ultimo {train['gameday'].max()})")
    return X


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Re-descarga la temporada en curso antes de armar")
    ap.add_argument("--out", default=os.path.join(APP_DIR, "training_data_nfl.csv"))
    a = ap.parse_args()
    build(a.refresh, a.out)
