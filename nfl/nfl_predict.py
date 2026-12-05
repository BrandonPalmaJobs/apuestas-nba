"""
Predice los juegos de NFL de una semana (o un juego) con los modelos
entrenados (nfl_train.py): marcador, total, margen (spread) y probabilidad
de ganar, y los compara contra la linea de la casa. Mismo papel que
apuestas-nba/nba_predict.py.

Antes de predecir:
  - re-descarga la temporada en curso (resultados del jueves, reporte de
    lesionados mas reciente, QB titular anunciado)
  - pide el pronostico del clima (Open-Meteo) para cada estadio abierto a la
    hora de la patada inicial

Uso:
    python nfl_predict.py                 # proxima semana con juegos pendientes
    python nfl_predict.py --week 13
    python nfl_predict.py --team BUF      # solo el juego de Buffalo
    python nfl_predict.py --sin-clima     # sin pronostico (sin internet a Open-Meteo)
"""

import argparse
import os
import sys
from datetime import date, datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import nfl_data as d
import nfl_features as f
import nfl_train  # noqa: F401  (necesario para cargar los .joblib)
import nfl_track as track

MODEL_TOTAL = os.path.join(APP_DIR, "model_nfl_total.joblib")
MODEL_MARGIN = os.path.join(APP_DIR, "model_nfl_margin.joblib")


def next_week(games):
    pend = games[~games["completed"]]
    if pend.empty:
        return None, None
    first = pend.iloc[0]
    return int(first["season"]), int(first["week"])


MANUAL_WEATHER = os.path.join(APP_DIR, "data", "weather_manual.json")


def get_weather(games_sel, online=True):
    """Pronostico por juego (estadios abiertos). Si Open-Meteo no responde,
    usa data/weather_manual.json como respaldo."""
    import json
    manual = {}
    if os.path.exists(MANUAL_WEATHER):
        with open(MANUAL_WEATHER) as fh:
            manual = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
    out = {}
    for g in games_sel.itertuples(index=False):
        if f._indoor(g.roof, g.stadium_id):
            continue
        w = None
        if online:
            try:
                w = d.forecast_weather(g.stadium_id, d.kickoff_utc(g.gameday, g.gametime))
            except Exception as e:
                print(f"(clima {g.game_id}: {e})", file=sys.stderr)
        out[g.game_id] = w or manual.get(g.game_id)
    return out


def ml_to_prob(ml):
    if ml is None or ml != ml:
        return np.nan
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def prob_to_ml(p):
    if p is None or p != p or p <= 0 or p >= 1:
        return None
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def predict_rows(X, bundle_total, bundle_margin):
    """Agrega columnas de prediccion a un DataFrame de features."""
    X = X.copy()
    pt = bundle_total["model"].predict(f.model_input(bundle_total, X))
    pm = bundle_margin["model"].predict(f.model_input(bundle_margin, X))
    X["pred_total"] = pt
    X["pred_margin"] = pm
    X["pred_home_points"] = (pt + pm) / 2
    X["pred_away_points"] = (pt - pm) / 2
    sigma = bundle_margin.get("sigma", 13.0)
    X["prob_home_win"] = norm.cdf(pm / sigma)

    # Mezcla modelo + linea (si hay linea publicada)
    bm, bt = bundle_margin.get("blend"), bundle_total.get("blend")
    has_sp = X["line_spread_home"].notna()
    has_tot = X["line_total"].notna()
    X["final_margin"] = pm
    X["final_total"] = pt
    if bm:
        X.loc[has_sp, "final_margin"] = (bm["w_model"] * pm[has_sp.values] + bm["w_line"] * X.loc[has_sp, "line_spread_home"]
                                         + bm["intercept"])
    if bt:
        X.loc[has_tot, "final_total"] = (bt["w_model"] * pt[has_tot.values] + bt["w_line"] * X.loc[has_tot, "line_total"]
                                         + bt["intercept"])
    X["final_prob_home_win"] = norm.cdf(X["final_margin"] / sigma)
    X["final_home_points"] = (X["final_total"] + X["final_margin"]) / 2
    X["final_away_points"] = (X["final_total"] - X["final_margin"]) / 2

    # Ventaja contra la casa
    X["edge_spread"] = X["pred_margin"] - X["line_spread_home"]   # + = el modelo ve mejor al local que la casa
    X["edge_total"] = X["pred_total"] - X["line_total"]           # + = el modelo ve mas puntos (over)
    X["house_prob_home"] = [
        (ml_to_prob(h) / (ml_to_prob(h) + ml_to_prob(a))) if (h == h and a == a) else np.nan
        for h, a in zip(X["line_home_ml"], X["line_away_ml"])]
    return X


MIN_EDGE = 3.0  # en juegos no vistos, con ventaja < 3 pts el modelo acierta ~49% contra la linea (no sirve)


def pick_texts(r, min_edge=MIN_EDGE):
    """Recomendaciones (spread y total) cuando el modelo difiere de la linea de
    la casa por min_edge+ puntos - misma logica para la app y la terminal.
    Money line NO se recomienda: en la prueba historica (2023-2026) apostar
    el money line por diferencias de probabilidad perdio dinero."""
    picks = []
    sp = r.get("line_spread_home")
    if sp == sp and sp is not None:
        e = r["edge_spread"]
        if abs(e) >= min_edge:
            txt = f"{r['home_team']} {(-sp):+.1f}" if e > 0 else f"{r['away_team']} {sp:+.1f}"
            picks.append(("Spread", txt, abs(e)))
    tl = r.get("line_total")
    if tl == tl and tl is not None:
        e = r["edge_total"]
        if abs(e) >= min_edge:
            picks.append(("Total", f"{'Over' if e > 0 else 'Under'} {tl}", abs(e)))
    return picks


def confidence_label(edge, kind="pts"):
    return "Alta" if edge >= 5 else ("Media" if edge >= 3 else "Baja")


def prepare_week(season=None, week=None, refresh=True, weather=True, qb_override=None, injury_override=None,
                 team=None):
    if refresh:
        try:
            d.refresh_current_season()
        except Exception as e:
            print(f"(no se pudo refrescar la temporada en curso: {e} - uso lo guardado)", file=sys.stderr)
    games = d.load_games(refresh=refresh)
    if season is None or week is None:
        s2, w2 = next_week(games)
        season = season or s2
        week = week or w2
    sel = games[(games["season"] == season) & (games["week"] == week)]
    if team:
        sel = sel[(sel["home_team"] == team) | (sel["away_team"] == team)]
    wx = get_weather(sel[~sel["completed"]], online=weather)
    hist = d.load_history()
    X = f.build_features(games, hist, weather_override=wx, qb_override=qb_override, injury_override=injury_override)
    X = X[X["game_id"].isin(sel["game_id"])]
    bt, bm = joblib.load(MODEL_TOTAL), joblib.load(MODEL_MARGIN)
    P = predict_rows(X, bt, bm)
    P["weather_forecast"] = P["game_id"].map(lambda g: wx.get(g))
    return P, season, week, bt, bm


def log_predictions(P, bt, bm):
    for r in P[~P["completed"]].to_dict("records"):
        track.log_prediction({
            "logged_date": date.today().isoformat(), "game_id": r["game_id"], "season": r["season"],
            "week": r["week"], "gameday": str(r["gameday"])[:10], "home_team": r["home_team"],
            "away_team": r["away_team"], "home_qb": r.get("home_qb_name"), "away_qb": r.get("away_qb_name"),
            "pred_total": r["pred_total"], "pred_margin": r["pred_margin"], "pred_prob_home_win": r["prob_home_win"],
            "final_total": r["final_total"], "final_margin": r["final_margin"],
            "line_spread_home": r["line_spread_home"], "line_total": r["line_total"],
            "model_total": bt["model_name"], "model_margin": bm["model_name"],
        })


def main():
    ap = argparse.ArgumentParser(description="Predicciones NFL de la semana")
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--team")
    ap.add_argument("--sin-clima", action="store_true")
    ap.add_argument("--sin-refrescar", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    team = d.resolve_team(a.team) if a.team else None
    P, season, week, bt, bm = prepare_week(a.season, a.week, refresh=not a.sin_refrescar,
                                           weather=not a.sin_clima, team=team)
    print(f"\nTemporada {season}, semana {week} - modelos: total={bt['model_name']}, margen={bm['model_name']}\n")
    for r in P.to_dict("records"):
        fav = r["home_team"] if r["final_prob_home_win"] >= 0.5 else r["away_team"]
        pf = max(r["final_prob_home_win"], 1 - r["final_prob_home_win"])
        print(f"{r['away_team']} @ {r['home_team']}  ({str(r['gameday'])[:10]} {r['gametime']} ET)  "
              f"QBs: {r['away_qb_name']} vs {r['home_qb_name']}")
        print(f"   Modelo: {r['away_team']} {r['pred_away_points']:.1f} - {r['home_team']} {r['pred_home_points']:.1f}"
              f" | total {r['pred_total']:.1f} | margen local {r['pred_margin']:+.1f}"
              f" | P(local) {r['prob_home_win']:.1%}")
        print(f"   Casa:   spread local {(-r['line_spread_home']):+.1f}  total {r['line_total']}  "
              f"| Final (modelo+linea): {fav} {pf:.1%}, {r['final_away_points']:.1f}-{r['final_home_points']:.1f}")
        clima = "domo/techo" if r["indoor"] else f"{r['temp']}F, viento {r['wind']} mph, lluvia/nieve={r['precip']}"
        print(f"   Clima: {clima} | lesionados (titulares fuera) {r['away_team']}: {r['away_inj_starters_out']}, "
              f"{r['home_team']}: {r['home_inj_starters_out']}")
        for k, txt, e in pick_texts(r):
            print(f"   -> {k}: {txt} (ventaja {e:.1f})")
        if r["completed"]:
            print(f"   RESULTADO REAL: {r['away_team']} {r['label_away_points']:.0f} - "
                  f"{r['home_team']} {r['label_home_points']:.0f}")
        print()
    if not a.no_log:
        log_predictions(P, bt, bm)


if __name__ == "__main__":
    main()
