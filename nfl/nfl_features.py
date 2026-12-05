"""
Features de cada juego de NFL ANTES de que se juegue (lo que el modelo puede
saber de verdad en ese momento) - mismo papel que nba_report.py en la app de
NBA. La MISMA funcion se usa para armar el dataset de entrenamiento (juegos
pasados) y para predecir los juegos de esta semana, para que no haya
diferencia entre como se calcula una variable al entrenar y al predecir.

Que se toma en cuenta (por equipo local y visitante):
  - Ofensiva y defensiva con metricas modernas: EPA por jugada (total, por
    pase, por carrera, en 1o y 2o down), % de jugadas exitosas, jugadas
    explosivas, % de sacks, entregas de balon, 3er down, % de drives que
    anotan, TD en zona roja, puntos a favor/en contra, ritmo (jugadas por
    juego), yardas de castigo. Promedio movil con mas peso a lo reciente
    (vida media de 6 juegos) y que "regresa a la media" en cada temporada
    nueva (los rosters cambian).
  - Rating Elo (fuerza general, ajusta por rival y margen de victoria).
  - QB titular: su EPA por dropback (rating que aprende juego a juego),
    experiencia, y si es distinto al QB de la semana pasada (lesion del
    titular, suplente) - es lo que mas mueve una linea en la NFL.
  - Lesionados: titulares Out/Doubtful en el reporte oficial, pesados por
    % de snaps y posicion (ofensiva y defensiva por separado).
  - Descanso: dias desde el ultimo juego, si viene de semana libre (bye),
    semana corta (jueves), diferencia de descanso.
  - Local/visitante, campo neutral, juego divisional, playoffs, distancia
    de viaje, cambio de zona horaria (equipo del Pacifico a la 1pm del Este).
  - Clima: domo/techo cerrado, temperatura, viento, lluvia/nieve, frio
    extremo, tipo de pasto.
"""

import math

import numpy as np
import pandas as pd

import nfl_data as d

HALF_LIFE_GAMES = 6.0
SEASON_CARRY = 0.45      # cuanto peso conserva la temporada pasada al empezar la nueva
SHRINK_K = 2.0           # "juegos fantasma" de promedio de liga (estabiliza inicios de temporada)

ROLL_STATS = ["epa_play", "success", "pass_epa", "rush_epa", "early_epa", "explosive", "sack_rate",
              "turnovers", "third_conv", "score_rate", "rz_td_rate", "pts", "plays", "cpoe"]
OWN_ONLY = ["pass_rate", "pen_yards"]

ELO_K = 20.0
ELO_HFA = 48.0
ELO_REVERT = 1 / 3
ELO_PER_POINT = 25.0

QB_PRIOR_EPA = -0.05     # un QB sin historia se asume debajo del promedio (suplente tipico)
QB_PRIOR_DB = 150.0
QB_DECAY_GAME = 0.95
QB_SEASON_CARRY = 0.75


def _team_game_table(games, team_games):
    """Una fila por (juego, equipo) jugado, con su ofensiva (o_*) y la
    ofensiva del rival = su defensiva (d_*)."""
    done = games[games["completed"]]
    tg = team_games.copy()
    tg["team"] = tg["team"].map(d.norm_team)
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        x = done[["game_id", "season", "gameday", f"{side}_team", f"{opp}_team",
                  f"{side}_score", f"{opp}_score"]].copy()
        x.columns = ["game_id", "season", "gameday", "team", "opp", "pts", "pts_allowed"]
        rows.append(x)
    base = pd.concat(rows, ignore_index=True)
    own = tg.drop(columns=["season"], errors="ignore")
    base = base.merge(own, on=["game_id", "team"], how="left")
    opp_stats = tg[["game_id", "team"] + [c for c in ROLL_STATS if c in tg.columns and c != "pts"]].rename(
        columns={"team": "opp"})
    opp_stats = opp_stats.rename(columns={c: f"d_{c}" for c in opp_stats.columns if c not in ("game_id", "opp")})
    base = base.merge(opp_stats, on=["game_id", "opp"], how="left")
    base["d_pts"] = base["pts_allowed"]
    base = base.rename(columns={c: f"o_{c}" for c in ROLL_STATS + OWN_ONLY if c in base.columns})
    return base.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def _rolling_team_features(games, tgt):
    """Para cada (juego, equipo) del calendario (jugado o no), el promedio
    movil ponderado de sus juegos ANTERIORES."""
    stat_cols = [c for c in tgt.columns if c.startswith("o_") or c.startswith("d_")]
    league_mean = tgt[stat_cols].mean()
    decay = 0.5 ** (1 / HALF_LIFE_GAMES)

    by_team = {t: g for t, g in tgt.groupby("team")}
    out = {}
    for team in d.TEAMS:
        hist = by_team.get(team)
        hist_iter = hist.itertuples(index=False) if hist is not None else iter(())
        hist_rows = list(hist_iter)
        sched = games[(games["home_team"] == team) | (games["away_team"] == team)]
        S = np.zeros(len(stat_cols))
        W = np.zeros(len(stat_cols))
        n_season = 0
        last_season = None
        last_date = None
        hi = 0
        for g in sched.itertuples(index=False):
            # incorporar todos los juegos jugados ANTES de este
            while hi < len(hist_rows) and (hist_rows[hi].gameday < g.gameday):
                h = hist_rows[hi]._asdict()
                if last_season is not None and h["season"] != last_season:
                    S *= SEASON_CARRY
                    W *= SEASON_CARRY
                    n_season = 0
                vals = np.array([h[c] for c in stat_cols], dtype=float)
                ok = ~np.isnan(vals)
                S = S * decay
                W = W * decay
                S[ok] += vals[ok]
                W[ok] += 1
                n_season += 1
                last_season = h["season"]
                last_date = h["gameday"]
                hi += 1
            if last_season is not None and g.season != last_season:
                carry = SEASON_CARRY
                n_now = 0
            else:
                carry = 1.0
                n_now = n_season
            Sx, Wx = S * carry, W * carry
            feat = (Sx + SHRINK_K * league_mean.values) / (Wx + SHRINK_K)
            rec = dict(zip(stat_cols, feat))
            rec["season_games"] = n_now
            out[(g.game_id, team)] = rec
    return out


def _elo(games):
    """Elo pre-juego de cada equipo (estilo FiveThirtyEight)."""
    elo = {t: 1500.0 for t in d.TEAMS}
    last_season = {}
    pre = {}
    for g in games.itertuples(index=False):
        for t in (g.home_team, g.away_team):
            if last_season.get(t) is not None and last_season[t] != g.season:
                elo[t] = elo[t] * (1 - ELO_REVERT) + 1505 * ELO_REVERT
            last_season[t] = g.season
        pre[g.game_id] = (elo[g.home_team], elo[g.away_team])
        if not g.completed:
            continue
        hfa = 0 if g.location == "Neutral" else ELO_HFA
        diff = elo[g.home_team] + hfa - elo[g.away_team]
        exp_home = 1 / (1 + 10 ** (-diff / 400))
        margin = g.home_score - g.away_score
        res = 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5)
        winner_diff = diff if margin > 0 else -diff
        mult = math.log(abs(margin) + 1) * (2.2 / (winner_diff * 0.001 + 2.2)) if margin != 0 else 1.0
        delta = ELO_K * mult * (res - exp_home)
        elo[g.home_team] += delta
        elo[g.away_team] -= delta
    return pre, elo


def _qb_ratings(games, qb_games):
    """Rating de cada QB (EPA por dropback, con historia ponderada) ANTES de
    cada juego, y el QB titular de cada equipo en su juego anterior."""
    qg = qb_games.copy()
    qg["team"] = qg["team"].map(d.norm_team)
    by_game = {k: v for k, v in qg.groupby("game_id")}
    state = {}  # qb_id -> [S_epa, S_db, total_db, last_season]
    pre = {}
    last_starter = {}

    def rating(qid, season):
        st = state.get(qid)
        if st is None:
            return QB_PRIOR_EPA, 0.0
        s_epa, s_db, tot, ls = st
        if ls != season:
            s_epa, s_db = s_epa * QB_SEASON_CARRY, s_db * QB_SEASON_CARRY
        return (s_epa + QB_PRIOR_EPA * QB_PRIOR_DB) / (s_db + QB_PRIOR_DB), tot

    for g in games.itertuples(index=False):
        rec = {}
        for side in ("home", "away"):
            team = getattr(g, f"{side}_team")
            qid = getattr(g, f"{side}_qb_id")
            r, tot = rating(qid, g.season) if isinstance(qid, str) else (np.nan, np.nan)
            prev = last_starter.get(team)
            prev_r = rating(prev, g.season)[0] if prev else np.nan
            rec[side] = {"qb_rating": r, "qb_exp": math.log1p(tot) if tot == tot else np.nan,
                         "qb_changed": float(prev is not None and isinstance(qid, str) and qid != prev),
                         "qb_delta": (r - prev_r) if (prev and r == r) else 0.0,
                         "qb_name": getattr(g, f"{side}_qb_name")}
        pre[g.game_id] = rec
        if not g.completed:
            continue
        rows = by_game.get(g.game_id)
        if rows is not None:
            for q in rows.itertuples(index=False):
                st = state.get(q.qb_id, [0.0, 0.0, 0.0, q.season])
                if st[3] != q.season:
                    st[0] *= QB_SEASON_CARRY
                    st[1] *= QB_SEASON_CARRY
                st[0] = st[0] * QB_DECAY_GAME + q.qb_epa_sum
                st[1] = st[1] * QB_DECAY_GAME + q.dropbacks
                st[2] += q.dropbacks
                st[3] = q.season
                state[q.qb_id] = st
        for side in ("home", "away"):
            qid = getattr(g, f"{side}_qb_id")
            if isinstance(qid, str):
                last_starter[getattr(g, f"{side}_team")] = qid
    return pre, state


def _indoor(roof, stadium_id):
    if isinstance(roof, str) and roof:
        return 1.0 if roof in ("dome", "closed") else 0.0
    default = d.STADIUMS.get(stadium_id, (0, 0, "outdoors"))[2]
    return 1.0 if default in ("dome", "retractable") else 0.0


def build_features(games, hist, weather_override=None, qb_override=None, injury_override=None):
    """Regresa un DataFrame con una fila por juego del calendario (jugados y
    por jugar) con todas las features pre-juego + etiquetas (si ya se jugo)
    + lineas de la casa (para comparar, NO se usan como feature).

    weather_override: {game_id: {"temp","wind","precip"}} (pronostico)
    qb_override: {(game_id, team): qb_id} (si el titular anunciado cambia)
    injury_override: {(game_id, team): {"inj_off","inj_def","inj_starters_out"}}
    """
    games = games.copy()
    if qb_override:
        for (gid, team), qid in qb_override.items():
            m = games["game_id"] == gid
            side = "home" if (games.loc[m, "home_team"] == team).any() else "away"
            games.loc[m, f"{side}_qb_id"] = qid
            names = hist["qb"].loc[hist["qb"]["qb_id"] == qid, "qb_name"]
            games.loc[m, f"{side}_qb_name"] = names.iloc[-1] if len(names) else qid

    tgt = _team_game_table(games, hist["team"])
    roll = _rolling_team_features(games, tgt)
    elo_pre, _ = _elo(games)
    qb_pre, _ = _qb_ratings(games, hist["qb"])

    wx = hist["wx"].set_index("game_id") if not hist["wx"].empty else pd.DataFrame()
    inj = hist["inj"]
    inj_idx = inj.set_index(["season", "week", "team"]) if not inj.empty else None
    inj_seasons = set(inj.loc[inj["inj_off"].notna(), "season"].unique()) if not inj.empty else set()

    rows = []
    for g in games.itertuples(index=False):
        r = {"game_id": g.game_id, "season": g.season, "week": g.week, "game_type": g.game_type,
             "gameday": g.gameday, "gametime": g.gametime, "home_team": g.home_team, "away_team": g.away_team,
             "stadium_id": g.stadium_id, "stadium": g.stadium}
        for side in ("home", "away"):
            team = getattr(g, f"{side}_team")
            f = roll.get((g.game_id, team), {})
            for k, v in f.items():
                r[f"{side}_{k}"] = v
            q = qb_pre[g.game_id][side]
            for k, v in q.items():
                r[f"{side}_{k}"] = v
            # lesionados
            key = (g.season, g.week, team)
            if injury_override and (g.game_id, team) in injury_override:
                vals = injury_override[(g.game_id, team)]
            elif inj_idx is not None and key in inj_idx.index:
                vals = inj_idx.loc[key].to_dict()
            elif g.season in inj_seasons:
                vals = {"inj_off": 0.0, "inj_def": 0.0, "inj_starters_out": 0.0}
            else:
                vals = {"inj_off": np.nan, "inj_def": np.nan, "inj_starters_out": np.nan}
            for k in ("inj_off", "inj_def", "inj_starters_out"):
                r[f"{side}_{k}"] = vals.get(k, np.nan)
            rest = getattr(g, f"{side}_rest")
            r[f"{side}_rest"] = rest
            r[f"{side}_off_bye"] = float(rest >= 12) if rest == rest else np.nan
            r[f"{side}_short_week"] = float(rest <= 5) if rest == rest else np.nan

        eh, ea = elo_pre[g.game_id]
        r["home_elo"], r["away_elo"] = eh, ea
        neutral = g.location == "Neutral"
        r["neutral"] = float(neutral)
        r["elo_diff"] = eh - ea + (0 if neutral else ELO_HFA)
        r["div_game"] = float(g.div_game) if g.div_game == g.div_game else 0.0
        r["playoff"] = float(g.game_type != "REG")
        r["rest_diff"] = (r["home_rest"] - r["away_rest"]) if (r["home_rest"] == r["home_rest"]
                                                                 and r["away_rest"] == r["away_rest"]) else np.nan

        # Viaje y zona horaria del visitante
        venue = d.STADIUMS.get(g.stadium_id)
        away_home = d.STADIUMS.get(d.TEAM_HOME_STADIUM.get(g.away_team))
        home_home = d.STADIUMS.get(d.TEAM_HOME_STADIUM.get(g.home_team))
        r["away_travel_mi"] = d.haversine_miles(away_home[:2], venue[:2]) if (venue and away_home) else np.nan
        r["home_travel_mi"] = d.haversine_miles(home_home[:2], venue[:2]) if (venue and home_home) else np.nan
        r["away_tz_shift"] = d.TEAM_TZ.get(g.home_team, 0) - d.TEAM_TZ.get(g.away_team, 0)
        early = str(g.gametime)[:2] in ("09", "12", "13")
        r["away_west_early"] = float(early and d.TEAM_TZ.get(g.away_team, 0) <= -2)

        # Clima
        indoor = _indoor(g.roof, g.stadium_id)
        r["indoor"] = indoor
        r["turf"] = float(isinstance(g.surface, str) and "grass" not in g.surface.lower()) if isinstance(
            g.surface, str) and g.surface else np.nan
        temp, wind, precip = g.temp, g.wind, np.nan
        if g.game_id in getattr(wx, "index", []):
            w = wx.loc[g.game_id]
            temp = temp if temp == temp else w["w_temp"]
            wind = wind if wind == wind else w["w_wind"]
            precip = w["w_precip"]
        if weather_override and g.game_id in weather_override and weather_override[g.game_id]:
            wo = weather_override[g.game_id]
            temp, wind, precip = wo.get("temp", temp), wo.get("wind", wind), wo.get("precip", precip)
        if indoor:
            temp, wind, precip = 70.0, 0.0, 0.0
        r["temp"], r["wind"], r["precip"] = temp, wind, precip
        r["cold"] = float(temp <= 32) if temp == temp else np.nan
        r["windy"] = float(wind >= 15) if wind == wind else np.nan

        # Diferencias clave (ayudan a los modelos lineales)
        for s in ("epa_play", "pass_epa", "rush_epa", "success"):
            r[f"diff_off_{s}"] = r.get(f"home_o_{s}", np.nan) - r.get(f"away_o_{s}", np.nan)
            r[f"diff_def_{s}"] = r.get(f"home_d_{s}", np.nan) - r.get(f"away_d_{s}", np.nan)
        r["matchup_home"] = r.get("home_o_epa_play", np.nan) + r.get("away_d_epa_play", np.nan)
        r["matchup_away"] = r.get("away_o_epa_play", np.nan) + r.get("home_d_epa_play", np.nan)
        r["qb_diff"] = r.get("home_qb_rating", np.nan) - r.get("away_qb_rating", np.nan)

        # Formula simple (Fase 1, igual que el "baseline" de NBA/MLB)
        hp = (r.get("home_o_pts", np.nan) + r.get("away_d_pts", np.nan)) / 2
        ap = (r.get("away_o_pts", np.nan) + r.get("home_d_pts", np.nan)) / 2
        r["baseline_home_points"], r["baseline_away_points"] = hp, ap
        r["baseline_total_points"] = hp + ap
        r["baseline_home_margin"] = r["elo_diff"] / ELO_PER_POINT

        # Lineas de la casa (cierre, segun nflverse) - solo para comparar
        r["line_spread_home"] = g.spread_line  # + = local favorito por N
        r["line_total"] = g.total_line
        r["line_home_ml"], r["line_away_ml"] = g.home_moneyline, g.away_moneyline
        r["home_qb_id"], r["away_qb_id"] = g.home_qb_id, g.away_qb_id

        # Etiquetas
        r["completed"] = bool(g.completed)
        if g.completed:
            r["label_home_points"], r["label_away_points"] = g.home_score, g.away_score
            r["label_total_points"] = g.home_score + g.away_score
            r["label_home_margin"] = g.home_score - g.away_score
            r["label_home_win"] = (1.0 if g.home_score > g.away_score else
                                   0.0 if g.home_score < g.away_score else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


FEATURES = (
    [f"{s}_{p}{k}" for s in ("home", "away") for p in ("o_", "d_") for k in ROLL_STATS]
    + [f"{s}_o_{k}" for s in ("home", "away") for k in OWN_ONLY]
    + [f"{s}_{k}" for s in ("home", "away") for k in
       ("season_games", "qb_rating", "qb_exp", "qb_changed", "qb_delta",
        "inj_off", "inj_def", "inj_starters_out", "rest", "off_bye", "short_week", "elo", "travel_mi")]
    + ["elo_diff", "neutral", "div_game", "playoff", "rest_diff", "away_tz_shift", "away_west_early",
       "indoor", "turf", "temp", "wind", "precip", "cold", "windy", "week",
       "matchup_home", "matchup_away", "qb_diff"]
    + [f"diff_{a}_{s}" for a in ("off", "def") for s in ("epa_play", "pass_epa", "rush_epa", "success")]
)


def model_input(bundle, row):
    """Arma el DataFrame de 1+ filas con las columnas en el orden que espera
    el modelo (mismo helper que nba_report.model_input)."""
    df = row if isinstance(row, pd.DataFrame) else pd.DataFrame([row])
    for f in bundle["features"]:
        if f not in df.columns:
            df[f] = np.nan
    return df[bundle["features"]].astype(float)
