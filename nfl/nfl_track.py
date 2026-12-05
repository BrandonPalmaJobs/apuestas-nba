"""
Guarda cada prediccion de NFL en predictions_log_nfl.csv y despues la
evalua contra el resultado REAL (de games.csv de nflverse, que se actualiza
solo) - para juzgar al modelo con muchos juegos y no con uno. Mismo patron
que apuestas-nba/nba_track.py.

Uso:
    python nfl_track.py --evaluate
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

LOG_PATH = os.path.join(APP_DIR, "predictions_log_nfl.csv")

LOG_COLUMNS = [
    "logged_date", "game_id", "season", "week", "gameday", "home_team", "away_team", "home_qb", "away_qb",
    "pred_total", "pred_margin", "pred_prob_home_win", "final_total", "final_margin",
    "line_spread_home", "line_total", "model_total", "model_margin",
    "actual_home_points", "actual_away_points", "actual_total", "actual_margin", "actual_home_win",
    "hit_winner", "hit_spread", "hit_total", "evaluated",
]


def log_prediction(row, log_path=LOG_PATH):
    """Agrega o ACTUALIZA (si el juego aun no se juega) la prediccion de un
    juego - asi la ultima prediccion antes de la patada (con el reporte de
    lesionados final) es la que se evalua."""
    full = {c: row.get(c) for c in LOG_COLUMNS}
    full["evaluated"] = False
    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        m = df["game_id"].astype(str) == str(row["game_id"])
        if m.any():
            if df.loc[m, "evaluated"].fillna(False).astype(bool).any():
                return
            df = df[~m]
    else:
        df = pd.DataFrame(columns=LOG_COLUMNS)
    df = pd.concat([df, pd.DataFrame([full])], ignore_index=True)
    df.to_csv(log_path, index=False)


def _sign(x):
    return 0 if x == 0 else (1 if x > 0 else -1)


def evaluate_log(log_path=LOG_PATH):
    import nfl_data as d
    if not os.path.exists(log_path):
        print("Todavia no hay predicciones guardadas.")
        return None
    df = pd.read_csv(log_path)
    games = d.load_games().set_index("game_id")
    updated = 0
    for idx, r in df.iterrows():
        if str(r.get("evaluated")) == "True":
            continue
        g = games.loc[r["game_id"]] if r["game_id"] in games.index else None
        if g is None or not g["completed"]:
            continue
        hp, ap = float(g["home_score"]), float(g["away_score"])
        margin, total = hp - ap, hp + ap
        df.loc[idx, ["actual_home_points", "actual_away_points", "actual_total", "actual_margin"]] = [hp, ap, total, margin]
        df.loc[idx, "actual_home_win"] = 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5)
        pm = r["final_margin"] if r["final_margin"] == r["final_margin"] else r["pred_margin"]
        df.loc[idx, "hit_winner"] = float(_sign(pm) == _sign(margin)) if margin != 0 else np.nan
        sp = r["line_spread_home"]
        if sp == sp:
            res = _sign(margin - sp)
            pick = _sign(r["pred_margin"] - sp)
            df.loc[idx, "hit_spread"] = float(pick == res) if res != 0 and pick != 0 else np.nan
        tl = r["line_total"]
        if tl == tl:
            res = _sign(total - tl)
            pick = _sign(r["pred_total"] - tl)
            df.loc[idx, "hit_total"] = float(pick == res) if res != 0 and pick != 0 else np.nan
        df.loc[idx, "evaluated"] = True
        updated += 1
    df.to_csv(log_path, index=False)
    print(f"Juegos recien evaluados: {updated}")
    done = df[df["evaluated"].astype(str) == "True"]
    if done.empty:
        print("Todavia no hay juegos terminados en el log.")
        return df
    print(f"\n--- Acumulado: {len(done)} juegos ---")
    print(f"Ganador acertado: {done['hit_winner'].mean():.1%}")
    print(f"Spread (pick del modelo vs linea): {done['hit_spread'].mean():.1%}  (punto de equilibrio a -110: 52.4%)")
    print(f"Over/Under: {done['hit_total'].mean():.1%}")
    print(f"Error promedio total: {(done['pred_total'] - done['actual_total']).abs().mean():.1f} pts | "
          f"margen: {(done['pred_margin'] - done['actual_margin']).abs().mean():.1f} pts")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    if a.evaluate:
        evaluate_log()
