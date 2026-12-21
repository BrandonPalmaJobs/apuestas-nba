"""
Usa los modelos entrenados (nba_props_train.py) para predecir los props de
jugador (puntos, rebotes, asistencias, triples, combinados PRA/PR/PA/RA,
robos, bloqueos, perdidas - ver props_config.py) en su proximo juego real.

Dos modos:
  - UN jugador:  python nba_props_predict.py "LeBron James" "Lakers" "Celtics"
  - TODOS los jugadores de TODOS los juegos de hoy (predict_slate, lo usa la
    app de Streamlit): python nba_props_predict.py --hoy

Si le pasas la linea real de tu casa (--linea points=24.5 --linea pra=38.5)
calcula la probabilidad de over/under y la ventaja contra el momio (--momio).
"""

import argparse
import os
import statistics
import sys
from datetime import date

import joblib
import pandas as pd

import nba_data as n
import nba_props_data as pdata
import nba_props_train as ptr
import nba_props_track as pt
import nba_report as r
import props_config as pc

WINDOW = 10
APP_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Datos recientes
# ---------------------------------------------------------------------------

def _game_entry(g, entry, stats):
    return {"date": g["date"], "season": g.get("season"), **pc.normalize_stats(stats),
            "starter": bool(entry["starter"]), "group": n.position_group(entry)}


# Con menos de estos juegos en su equipo actual, un recien llegado no puede ser
# pick solido: en 69 cambios de equipo guardados (dic-2026) su promedio
# anterior sobreestima un poco esos primeros juegos (~0.4 pts, ~1.2 min).
NEW_TEAM_MIN_GAMES = 3
_OTHER_INDEX = {"size": None, "season": None, "by_player": {}}


def _season_player_index(season):
    """{player_id: [(fecha, event_id, equipo, entrada del roster)]} con los
    juegos de ESTA temporada que ya estan en el cache (el reentrenamiento
    diario trae a los 30 equipos): no cuesta llamadas a ESPN."""
    cache = n._load_summary_cache()
    if _OTHER_INDEX["size"] == len(cache) and _OTHER_INDEX["season"] == season:
        return _OTHER_INDEX["by_player"]
    start, end = f"{season - 1}-10-01", f"{season}-09-01"
    by_player = {}
    for key, roster in list(cache.items()):
        if not key.startswith("roster:"):
            continue
        _, eid, tid = key.split(":")
        when = (cache.get(f"comp:{eid}") or {}).get("date") or ""
        if not start <= when < end:
            continue
        for entry in roster or []:
            if not entry["did_not_play"]:
                by_player.setdefault(str(entry["player_id"]), []).append((when, eid, tid, entry))
    _OTHER_INDEX.update(size=len(cache), season=season, by_player=by_player)
    return by_player


def add_previous_team_games(games, team_espn_id, player_id, season, window=WINDOW):
    """Completa los juegos de un jugador con los que jugo ESTA temporada en
    OTRO equipo (traspasos y firmas), en orden cronologico y sin pasar de
    `window`. Los agregados llevan "otro_equipo" (abreviatura)."""
    out = list(games)
    for when, eid, tid, entry in sorted(_season_player_index(season).get(str(player_id), []),
                                        key=lambda x: x[0], reverse=True)[:window]:
        if tid == str(team_espn_id) or not n.player_stats_cached(eid, tid, entry["player_id"]):
            continue
        stats = n.espn_player_game_stats(eid, tid, entry["player_id"])
        if stats and stats.get("minutes"):
            other = n.team_by_espn_id(tid) or {}
            out.append({**_game_entry({"date": when, "season": season}, entry, stats),
                        "otro_equipo": other.get("abbreviation") or "otro"})
    out.sort(key=lambda g: g["date"] or "")
    return out[-window:]


def new_team_info(games):
    """(juegos con su equipo actual, equipo anterior) - el equipo anterior es
    "" si toda la ventana es con el equipo actual."""
    prev = [g["otro_equipo"] for g in games if g.get("otro_equipo")]
    return len(games) - len(prev), (prev[-1] if prev else "")


def player_recent_games(team_espn_id, player_id, season, window=WINDOW, buffer=6):
    """Ultimos `window` juegos REALES en los que el jugador SI jugo, en orden
    cronologico. Completa con la temporada anterior al arranque (ver
    nba_data.espn_recent_games). `buffer` juegos extra por si se salto alguno."""
    games = n.espn_recent_games(team_espn_id, season=season, last_n=window + buffer)
    out = []
    for g in reversed(games):
        if len(out) >= window:
            break
        try:
            roster = n.espn_game_roster(g["id"], team_espn_id)
        except Exception:
            continue
        entry = next((e for e in roster if str(e["player_id"]) == str(player_id)), None)
        if not entry or entry["did_not_play"]:
            continue
        try:
            stats = n.espn_player_game_stats(g["id"], team_espn_id, player_id)
        except Exception:
            continue
        if not stats or not stats.get("minutes"):
            continue
        out.append(_game_entry(g, entry, stats))
    out.reverse()
    return add_previous_team_games(out, team_espn_id, player_id, season, window)


def team_players_recent_games(team_espn_id, season, window=WINDOW, buffer=4, on_progress=None):
    """Lo mismo que player_recent_games pero para TODO el roster a la vez:
    se pide el roster de cada juego una sola vez. Regresa
    {player_id: {"name": ..., "games": [...]}} con los ultimos `window`
    juegos de cada jugador (mas reciente al final)."""
    games = n.espn_recent_games(team_espn_id, season=season, last_n=window + buffer)
    players = {}
    for gi, g in enumerate(reversed(games)):
        if on_progress:
            on_progress(gi, len(games))
        try:
            roster = n.espn_game_roster(g["id"], team_espn_id)
        except Exception:
            continue
        for entry in roster:
            if entry["did_not_play"]:
                continue
            pid = str(entry["player_id"])
            info = players.setdefault(pid, {"name": entry["name"], "games": []})
            if len(info["games"]) >= window:
                continue
            try:
                stats = n.espn_player_game_stats(g["id"], team_espn_id, pid)
            except Exception:
                continue
            if stats and stats.get("minutes"):
                info["games"].append(_game_entry(g, entry, stats))
    for info in players.values():
        info["games"].reverse()
    # Solo quien SIGUE en el equipo: al arranque de temporada la ventana trae
    # juegos de la temporada pasada, con jugadores que ya se fueron.
    # El nombre sale del roster (completo): el del box score es solo apellido.
    roster = n.current_roster(team_espn_id)
    if roster:
        players = {pid: {**info, "name": roster[pid]} for pid, info in players.items() if pid in roster}
        # Recien llegados: tambien sus juegos de esta temporada con el equipo
        # anterior (aunque todavia no debuten con este).
        for pid, name in roster.items():
            info = players.get(pid) or {"name": name, "games": []}
            merged = add_previous_team_games(info["games"], team_espn_id, pid, season, window)
            if merged:
                players[pid] = {**info, "games": merged}
    return players


def opp_allowed_by_position(opponent, season, group, window=WINDOW, _cache=None):
    """Version en vivo de nba_props_data.opp_allowed_asof: lo que la defensa
    de `opponent` le permitio a titulares del grupo de posicion `group` en
    sus ultimos `window` juegos (por 36 min). Pasa `_cache` (un dict) para
    reusar las entradas entre varios jugadores contra el mismo rival."""
    if not group:
        return None
    key = str(opponent["espn_id"])
    if _cache is not None and key in _cache:
        entries = _cache[key]
    else:
        entries = []
        for g in n.espn_recent_games(opponent["espn_id"], season=season, last_n=window):
            other = g["opponent_espn_id"]
            try:
                roster = n.espn_game_roster(g["id"], other)
            except Exception:
                continue
            for entry in roster:
                if not entry["starter"] or entry["did_not_play"]:
                    continue
                try:
                    stats = n.espn_player_game_stats(g["id"], other, entry["player_id"])
                except Exception:
                    continue
                if stats and stats.get("minutes"):
                    entries.append({**pc.normalize_stats(stats), "group": n.position_group(entry)})
        if _cache is not None:
            _cache[key] = entries
    return pdata.allowed_per36(entries, group)


# Estados de ESPN que cuentan como "no juega" para repartir su produccion.
# Questionable / Day-To-Day NO cuentan (la mayoria termina jugando) - se
# muestran aparte como aviso.
OUT_STATUSES = ("out", "doubtful", "suspension", "suspended")


def parse_injuries(rep_team):
    """[(nombre_minusculas, estado_minusculas)] del reporte de lesionados."""
    out = []
    for item in rep_team.get("injuries_auto") or []:
        name, _, status = item.partition(" (")
        out.append((name.strip().lower(), status.rstrip(")").strip().lower()))
    return out


def _name_match(a, b):
    return a == b or (len(a) > 4 and (a in b or b in a))


def absent_teammates(rep_team, team_players, player_id=None, manual_out=()):
    """Version en vivo de la deteccion de ausentes del entrenamiento:
    companeros reportados Out/Doubtful HOY que estaban en la rotacion
    reciente. Regresa (lista para vacated_features, nombres fuera, nombres
    en duda)."""
    injuries = parse_injuries(rep_team)
    absent, out_names, doubtful_names = [], [], []
    for pid, info in (team_players or {}).items():
        if player_id is not None and str(pid) == str(player_id):
            continue
        name = (info.get("name") or "").lower()
        status = next((st for nm, st in injuries if _name_match(nm, name)), None)
        if name in manual_out:  # baja confirmada a mano (ultimo minuto)
            status = "out (confirmado)"
        if status is None:
            continue
        if any(s in status for s in OUT_STATUSES):
            # Solo juegos con ESTE equipo: lo que hacia en otro no deja hueco aqui.
            a = pdata.absent_info([g for g in info["games"] if not g.get("otro_equipo")])
            if a:
                absent.append(a)
                out_names.append(info["name"])
        else:
            doubtful_names.append(f"{info['name']} ({status})")
    return absent, out_names, doubtful_names


# ---------------------------------------------------------------------------
# Features y prediccion
# ---------------------------------------------------------------------------

_MINUTES_MODEL = {}


def apply_minutes_model(row, model_dir=APP_DIR):
    """Etapa 1 del modelo de 2 etapas: minutos proyectados y produccion por
    minuto x minutos (ver nba_props_train.train_minutes_model)."""
    path = os.path.join(model_dir, ptr.MINUTES_MODEL_PATH)
    if path not in _MINUTES_MODEL:
        _MINUTES_MODEL[path] = joblib.load(path) if os.path.exists(path) else None
    mm = _MINUTES_MODEL[path]
    if not mm:
        return row
    df = pd.DataFrame([row])
    pm = float(mm["model"].predict(df.reindex(columns=mm["features"]))[0])
    return ptr.add_minutes_derived(df, [pm]).iloc[0].to_dict()


def build_props_row(recent, rep_team, rep_opp, is_home=None, opp_allowed=None, season=None, absent=None,
                    opp_absent=None):
    """Fila de features para los modelos de props - la MISMA para el CLI, la
    app y la tanda del dia, con las mismas columnas que arma
    nba_props_data.py al entrenar (las que un modelo viejo no use se ignoran)."""
    last3 = recent[-3:]
    team_adv, opp_adv = rep_team["advanced"], rep_opp["advanced"]
    proj_margin = r.matchup_margin(team_adv, opp_adv)
    row = {
        "team_off_rtg": team_adv["off_rtg"], "team_pace": team_adv["pace"],
        "opp_def_rtg": opp_adv["def_rtg"], "opp_pace": opp_adv["pace"],
        "days_rest": rep_team.get("days_rest"), "b2b": int(bool(rep_team.get("is_b2b"))),
        "is_home": None if is_home is None else int(bool(is_home)),
        "proj_margin": proj_margin,
        "proj_blowout": abs(proj_margin) if proj_margin is not None else None,
        "start_rate": r._avg([1.0 if g.get("starter") else 0.0 for g in recent]),
    }
    for k in list(pc.BASE_STATS) + list(pc.COMBOS):
        row[pc.avg_feature(k)] = r._avg([pc.stat_value(g, k) for g in recent])
        row[f"{pc.avg_feature(k)}_last3"] = r._avg([pc.stat_value(g, k) for g in last3])
    row.update(pdata.season_features(recent, season or n.current_nba_season()))
    # Companeros fuera hoy y la produccion que dejan libre (ver absent_teammates).
    row.update(pdata.vacated_features(absent or [], pdata.main_group(recent)))
    for k in pc.ALLOWED_STATS:
        row[pc.allow_feature(k)] = (opp_allowed or {}).get(k)
    # Rival: su rotacion fuera hoy (su defensor de la misma posicion pesa mas)
    row.update({f"opp_{k}": v for k, v in
                pdata.vacated_features(opp_absent or [], pdata.main_group(recent)).items()})
    # Fatiga fina del equipo del jugador
    venue = None
    if is_home is not None:
        venue = ((rep_team.get("team") if is_home else rep_team.get("opponent")) or {}).get("espn_id")
    row.update({f"fat_{k}": v for k, v in r.rep_fatigue(rep_team, venue).items()})
    return apply_minutes_model(row)


def load_bundles(model_dir=APP_DIR):
    """Todos los modelos de props entrenados que existan, en el orden de
    props_config.TARGETS: {llave: bundle}."""
    out = {}
    for k in pc.TARGETS:
        path = os.path.join(model_dir, f"model_props_{k}.joblib")
        if os.path.exists(path):
            out[k] = joblib.load(path)
    return out


def predict_row(bundles, row):
    """{llave: prediccion} para todos los modelos cargados."""
    preds = {}
    for k, bundle in bundles.items():
        X = r.model_input(bundle, row)
        # + correccion del sesgo reciente medido al entrenar (ver
        # nba_props_train.recent_bias); modelos viejos no la traen.
        preds[k] = float(bundle["model"].predict(X)[0]) + float(bundle.get("bias", 0.0) or 0.0)
    return preds


def default_line(pred):
    """Linea inicial sugerida: la prediccion redondeada a .5."""
    return max(0.5, (pred // 1) + 0.5)


def american_to_prob(odds):
    """Momio americano -> probabilidad implicita (con el margen de la casa)."""
    odds = float(odds)
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def over_under(bundle, pred, line, odds=-110):
    """Probabilidad de over/under contra una linea y ventaja contra el momio.
    None si el modelo no trae curva de error o no se dio linea."""
    curve = bundle.get("sigma_curve")
    if line is None or not curve:
        return None
    p_over = ptr.prob_over(pred, line, curve)
    p_need = american_to_prob(odds)
    # Props de jugador: SOLO overs (decision del usuario) - la ventaja se mide
    # siempre del lado del over, aunque el under sea mas probable.
    best = "OVER"
    p_best = p_over
    return {"line": line, "p_over": p_over, "p_under": 1 - p_over, "pick": best,
            "p_pick": p_best, "p_needed": p_need, "edge": p_best - p_need}


# ---------------------------------------------------------------------------
# Tanda del dia: todos los jugadores de todos los juegos
# ---------------------------------------------------------------------------

def _names_out(rep, players, manual_out=()):
    return absent_teammates(rep, players, manual_out=manual_out)[1]


def predict_slate(bundles, season=None, game_date=None, window=WINDOW, min_minutes=pdata.MIN_AVG_MINUTES,
                  on_progress=None, manual_out=()):
    """Predice TODOS los props de TODOS los jugadores (12+ min promedio) de
    los juegos de `game_date` (hoy por default). Excluye a quien ESPN
    reporta fuera (Out). Regresa un DataFrame: una fila por jugador con
    pred_<prop> para cada prop, mas datos del juego para registrar apuestas.

    on_progress(texto, fraccion) para mostrar avance (puede tardar varios
    minutos la primera vez del dia: los juegos recientes se descargan una
    vez y quedan en cache)."""
    season = season or n.current_nba_season()
    games = n.games_on_date(game_date or date.today())
    if not games:
        return pd.DataFrame()

    allowed_cache = {}
    rows = []
    total_teams = len(games) * 2
    done = 0
    for game in games:
        home, away = n.team_by_espn_id(game["home_espn_id"]), n.team_by_espn_id(game["away_espn_id"])
        if not home or not away:
            continue
        # Primero ambos equipos (reportes y jugadores): cada lado necesita
        # saber quien falta del OTRO (lesiones del rival).
        sides = {}
        for team, opponent in ((home, away), (away, home)):
            label = f"{team['abbreviation']} vs {opponent['abbreviation']}"

            def prog(i, tot, label=label, done=done):
                if on_progress:
                    on_progress(f"{label}: juego {i + 1}/{tot}", (done + i / max(tot, 1)) / total_teams)

            try:
                rep_t = r.team_side_report(team, opponent, season, window, as_of_date=game["date"])
                players_t = team_players_recent_games(team["espn_id"], season, window=window, on_progress=prog)
                sides[str(team["espn_id"])] = (rep_t, players_t)
            except Exception as e:
                print(f"  [salteado] {label}: {e}", file=sys.stderr)
            finally:
                done += 1
                n.flush_cache()

        for team, opponent, is_home in ((home, away, True), (away, home, False)):
            if str(team["espn_id"]) not in sides or str(opponent["espn_id"]) not in sides:
                continue
            rep_team, players = sides[str(team["espn_id"])]
            rep_opp, opp_players = sides[str(opponent["espn_id"])]
            if not rep_team["advanced"] or not rep_opp["advanced"]:
                continue
            opp_absent, _, _ = absent_teammates(rep_opp, opp_players, manual_out=manual_out)
            _, team_out, _ = absent_teammates(rep_team, players, manual_out=manual_out)
            team_out = {x.lower() for x in team_out}
            for pid, info in players.items():
                recent = info["games"]
                if len(recent) < 3 or info["name"].lower() in team_out | set(manual_out):
                    continue
                own_status = next((st for nm, st in parse_injuries(rep_team)
                                   if _name_match(nm, info["name"].lower())), "")
                if any(s in own_status for s in OUT_STATUSES):
                    continue
                own_games, prev_team = new_team_info(recent)
                absent, out_names, doubt_names = absent_teammates(rep_team, players, player_id=pid,
                                                                  manual_out=manual_out)
                avg_min = r._avg([g["minutes"] for g in recent])
                if avg_min is None or avg_min < min_minutes:
                    continue
                try:
                    allowed = opp_allowed_by_position(opponent, season, pdata.main_group(recent), window,
                                                      _cache=allowed_cache)
                except Exception:
                    allowed = None
                row = build_props_row(recent, rep_team, rep_opp, is_home=is_home, opp_allowed=allowed,
                                      season=season, absent=absent, opp_absent=opp_absent)
                preds = predict_row(bundles, row)
                rows.append({
                    "player_id": pid, "player": info["name"], "team": team["full_name"],
                    "team_abbr": team["abbreviation"], "team_espn_id": team["espn_id"],
                    "opponent": opponent["full_name"], "opp_abbr": opponent["abbreviation"],
                    "event_id": game["event_id"], "game_date": game["date"],
                    "min": round(avg_min, 1), "starter_rate": row["start_rate"],
                    "companeros_fuera": ", ".join(out_names), "en_duda": ", ".join(doubt_names),
                    "pts_libres_misma_pos": round(row["vacated_points_same_pos"], 1),
                    "min_proyectados": round(row["proj_minutes"], 1) if row.get("proj_minutes") else None,
                    "rival_fuera": ", ".join(_names_out(rep_opp, opp_players, manual_out)),
                    **{f"pred_{k}": v for k, v in preds.items()},
                    **{f"avg_{k}": row.get(pc.avg_feature(k)) for k in preds},
                    # Para los picks recomendados: juego por juego reciente
                    # (mas reciente al final) y estado propio en el reporte.
                    **{f"recent_{k}": [pc.stat_value(g, k) for g in recent] for k in preds},
                    "recent_min": [g["minutes"] for g in recent],
                    "season_games": row.get("season_games"),
                    "estado_propio": own_status,
                    "juegos_equipo": own_games, "equipo_anterior": prev_team,
                })
    n.flush_cache()
    return pd.DataFrame(rows).sort_values(["game_date", "team", "min"], ascending=[True, True, False])


# ---------------------------------------------------------------------------
# Picks recomendados: los mas solidos de cada equipo
# ---------------------------------------------------------------------------

# Props que se consideran para picks (los de linea chica - robos, bloqueos,
# perdidas - dependen de 1 jugada y son demasiado volatiles para "seguros").
# P+R y R+A tambien quedan fuera: en el backtest fueron los menos confiables.
# Solo estadisticas sencillas (decision del usuario: nada de combinados
# tipo PRA o P+A): puntos, rebotes y asistencias, cada una por separado.
PICK_PROPS = ["points", "rebounds", "assists"]
# Linea minima para que el pick valga la pena (un "over 2.5 puntos" es casi
# seguro pero ninguna casa lo paga).
PICK_MIN_LINE = {"points": 9.5, "rebounds": 3.5, "assists": 2.5, "threes": 1.5,
                 "pra": 14.5, "pr": 11.5, "pa": 11.5, "ra": 5.5}
# Umbrales elegidos con backtest en juegos no vistos (nov-2026): con 70% / 80%
# y correccion de sesgo, 76% de acierto (82% esta temporada) vs 65% antes.
PICK_MIN_PROB = 0.70        # probabilidad minima del modelo
PICK_MIN_HIT = 0.80         # minimo de juegos recientes en que paso la linea
PICK_MIN_GAMES = 5
PICK_MIN_MINUTES = 22
PICK_MAX_MIN_CV = 0.25      # minutos estables: desviacion <= 25% del promedio
PICK_EXCLUDE_STATUS = ("out", "doubtful", "questionable", "day-to-day", "susp")


# La linea del pick no puede estar demasiado lejos del promedio del jugador:
# las casas ponen su linea cerca del promedio, y una linea regalada (over 3.5
# rebotes a alguien que promedia 8) no existe o no paga nada.
PICK_OVER_MIN_FRAC = 0.80   # over: linea >= 80% de su promedio
PICK_UNDER_MAX_FRAC = 1.20  # under: linea <= 120% de su promedio


def _pick_for_prop(pred, values, curve, min_line, avg=None):
    """Por cada lado, la linea MAS EXIGENTE (mas alta para over, mas baja
    para under) que el jugador rompe con seguridad segun DOS pruebas a la
    vez: probabilidad del modelo y cuantas veces la paso en sus juegos
    recientes. Regresa el lado mas solido o None."""
    vals = [v for v in values if v is not None]
    if len(vals) < PICK_MIN_GAMES or not curve:
        return None
    avg = avg if avg else sum(vals) / len(vals)
    best = None
    top = int(max(vals + [pred])) + 1
    for side in ("OVER",):  # props de jugador: solo overs
        side_best = None
        for base in range(0, top + 1):
            line = base + 0.5
            if line < min_line:
                continue
            if side == "OVER" and line < PICK_OVER_MIN_FRAC * avg:
                continue
            if side == "UNDER" and line > PICK_UNDER_MAX_FRAC * avg:
                continue
            # Seleccion con la probabilidad SIN calibrar (los umbrales se
            # eligieron asi en el backtest: ~75% de acierto con 70%/80%); lo que
            # se MUESTRA es la calibrada, que es mas realista.
            p_raw = ptr.prob_over(pred, line, curve, raw=True)
            p_sel = p_raw if side == "OVER" else 1 - p_raw
            p_cal = ptr.prob_over(pred, line, curve)
            p_model = p_cal if side == "OVER" else 1 - p_cal
            hits = sum(v > line for v in vals) if side == "OVER" else sum(v < line for v in vals)
            if p_sel < PICK_MIN_PROB or hits / len(vals) < PICK_MIN_HIT:
                continue
            hit_adj = (hits + 1) / (len(vals) + 2)  # 8/10 pesa mas que 4/5
            cand = {"side": side, "line": line, "p_model": p_model, "hits": hits, "n": len(vals),
                    "score": min(p_sel, hit_adj)}
            if side_best is None or (line > side_best["line"] if side == "OVER" else line < side_best["line"]):
                side_best = cand
        if side_best and (best is None or side_best["score"] > best["score"]):
            best = side_best
    return best


FALLBACK_MIN_MINUTES = 15


def _fallback_pick(pred, values, curve, min_line, avg=None):
    """Cuando nadie mas pasa las pruebas: la linea mas segura que todavia
    sea realista (al menos 80% de su promedio). Se marca como NO solida."""
    vals = [v for v in values if v is not None]
    if len(vals) < 3 or not curve:
        return None
    avg = avg if avg else sum(vals) / len(vals)
    line = max(min_line, int(PICK_OVER_MIN_FRAC * avg) + 0.5)
    p_raw = ptr.prob_over(pred, line, curve, raw=True)
    hits = sum(v > line for v in vals)
    return {"side": "OVER", "line": line, "p_model": ptr.prob_over(pred, line, curve), "hits": hits,
            "n": len(vals), "score": min(p_raw, (hits + 1) / (len(vals) + 2))}


def _pick_row(row, k, cand, solid):
    return {
        "player_id": row["player_id"], "player": row["player"], "team": row["team"],
        "team_abbr": row["team_abbr"], "team_espn_id": row["team_espn_id"],
        "opponent": row["opponent"], "opp_abbr": row["opp_abbr"], "event_id": row["event_id"],
        "game_date": row["game_date"], "min": row["min"], "prop": k,
        "side": cand["side"], "line": cand["line"], "pred": row[f"pred_{k}"],
        "avg": row.get(f"avg_{k}"), "p_model": cand["p_model"],
        "hits": cand["hits"], "n": cand["n"], "score": cand["score"], "solido": solid,
        "companeros_fuera": row.get("companeros_fuera") or "",
        "juegos_equipo": row.get("juegos_equipo"), "equipo_anterior": row.get("equipo_anterior") or "",
        "recent": [v for v in (row.get(f"recent_{k}") or []) if v is not None],
    }


def _is_newcomer(row):
    return bool(row.get("equipo_anterior")) and (row.get("juegos_equipo") or 0) < NEW_TEAM_MIN_GAMES


def player_pick(row, k, bundles):
    """Pick de un jugador elegido a mano: la linea solida si la tiene; si no,
    la mas segura realista (marcada como no solida)."""
    if k not in bundles or f"pred_{k}" not in row:
        return None
    curve = bundles[k].get("sigma_curve")
    cand = _pick_for_prop(row[f"pred_{k}"], row.get(f"recent_{k}") or [], curve, PICK_MIN_LINE[k],
                          avg=row.get(f"avg_{k}"))
    if cand:
        return _pick_row(row, k, cand, not _is_newcomer(row))
    cand = _fallback_pick(row[f"pred_{k}"], row.get(f"recent_{k}") or [], curve, PICK_MIN_LINE[k],
                          avg=row.get(f"avg_{k}"))
    return _pick_row(row, k, cand, False) if cand else None


def recommend_picks(df, bundles, per_stat=2):
    """Por cada juego y cada estadistica (puntos, rebotes, asistencias),
    SIEMPRE `per_stat` jugadores (de ambos equipos): primero los que pasan
    todas las pruebas (solidos) y, si faltan, se completa con los mejores
    que siguen, marcados como NO solidos."""
    import statistics as stx
    picks = []
    for _, row in df.iterrows():
        status = str(row.get("estado_propio") or "").lower()
        if any(x in status for x in PICK_EXCLUDE_STATUS):
            continue
        mins = [m for m in (row.get("recent_min") or []) if m]
        if len(mins) < 3 or stx.mean(mins) < FALLBACK_MIN_MINUTES:
            continue
        stable = (len(mins) >= PICK_MIN_GAMES and stx.mean(mins) >= PICK_MIN_MINUTES
                  and stx.pstdev(mins) / stx.mean(mins) <= PICK_MAX_MIN_CV
                  and not _is_newcomer(row))
        for k in PICK_PROPS:
            if k not in bundles or f"pred_{k}" not in row:
                continue
            curve = bundles[k].get("sigma_curve")
            cand = _pick_for_prop(row[f"pred_{k}"], row.get(f"recent_{k}") or [], curve, PICK_MIN_LINE[k],
                                  avg=row.get(f"avg_{k}")) if stable else None
            if cand:
                picks.append(_pick_row(row, k, cand, True))
                continue
            cand = _fallback_pick(row[f"pred_{k}"], row.get(f"recent_{k}") or [], curve, PICK_MIN_LINE[k],
                                  avg=row.get(f"avg_{k}"))
            if cand:
                picks.append(_pick_row(row, k, cand, False))
    if not picks:
        return pd.DataFrame()
    out = pd.DataFrame(picks).sort_values(["solido", "score"], ascending=[False, False])
    return out.groupby(["event_id", "prop"], sort=False).head(per_stat).reset_index(drop=True)


def evaluate_line(pred, recent, curve, line):
    """Para una linea elegida por el usuario: probabilidad realista de over y
    cuantas veces la rompio en sus juegos recientes."""
    p = ptr.prob_over(pred, line, curve) if curve else None
    hits = sum(v > line for v in recent)
    return p, hits, len(recent)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_lines(items):
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        if k in pc.TARGETS and v:
            out[k] = float(v)
    return out


def main():
    parser = argparse.ArgumentParser(description="Predice props de jugador NBA")
    parser.add_argument("jugador", nargs="?", help="Nombre (o parte del nombre) del jugador")
    parser.add_argument("equipo_jugador", nargs="?", help="Equipo del jugador")
    parser.add_argument("equipo_rival", nargs="?", help="Equipo rival")
    parser.add_argument("--hoy", action="store_true",
                         help="Predice a TODOS los jugadores de los juegos de hoy y guarda props_hoy.csv")
    parser.add_argument("--season", type=int, default=None,
                         help="Anio en que TERMINA la temporada. Default: temporada actual")
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--linea", action="append", metavar="PROP=LINEA",
                         help=f"Linea de tu casa, ej. --linea points=24.5 --linea pra=38.5 "
                              f"(props: {', '.join(pc.TARGETS)})")
    parser.add_argument("--momio", type=float, default=-110,
                         help="Momio americano del over/under (default -110)")
    args = parser.parse_args()

    bundles = load_bundles()
    if not bundles:
        print("No hay modelos de props entrenados - corre nba_retrain_pipeline.py primero.")
        return
    season = args.season or n.current_nba_season()

    if args.hoy:
        df = predict_slate(bundles, season=season, window=args.window,
                           on_progress=lambda t, f: print(f"  [{f:.0%}] {t}", file=sys.stderr))
        if df.empty:
            print("No hay juegos hoy (o no se pudo descargar el calendario).")
            return
        df.to_csv("props_hoy.csv", index=False)
        cols = ["player", "team_abbr", "opp_abbr", "min"] + [f"pred_{k}" for k in bundles]
        print(df[cols].round(1).to_string(index=False))
        print(f"\n{len(df)} jugadores - guardado en props_hoy.csv")
        return

    if not (args.jugador and args.equipo_jugador and args.equipo_rival):
        parser.error("indica jugador, equipo y rival, o usa --hoy")

    team = n.resolve_team(args.equipo_jugador)
    opponent = n.resolve_team(args.equipo_rival)
    player_id, player_name = n.resolve_player_espn(team["espn_id"], args.jugador, season=season)
    if not player_id:
        print(f"No encontre a '{args.jugador}' en el roster de {team['full_name']} (temporada {season}).")
        return
    print(f"Jugador: {player_name} ({team['full_name']}) vs {opponent['full_name']}\n")

    try:
        matchup = n.find_next_matchup(team, opponent)
    except Exception:
        matchup = None
    as_of_date = matchup["date"] if matchup else None

    try:
        recent = player_recent_games(team["espn_id"], player_id, season, window=args.window)
        rep_team = r.team_side_report(team, opponent, season, args.window, as_of_date=as_of_date)
        rep_opp = r.team_side_report(opponent, team, season, args.window, as_of_date=as_of_date)
        opp_allowed = opp_allowed_by_position(opponent, season, pdata.main_group(recent), window=args.window) \
            if len(recent) >= 3 else None
        team_players = team_players_recent_games(team["espn_id"], season, window=args.window)
    finally:
        n.flush_cache()

    if len(recent) < 3:
        print(f"Muy pocos juegos recientes registrados ({len(recent)}) para predecir con confianza.")
        return
    if not rep_team["advanced"] or not rep_opp["advanced"]:
        print("No hay suficientes datos de equipo recientes para calcular el contexto del rival.")
        return

    is_home = str(matchup.get("home_espn_id")) == str(team["espn_id"]) if matchup else None
    absent, out_names, doubt_names = absent_teammates(rep_team, team_players, player_id=player_id)
    row = build_props_row(recent, rep_team, rep_opp, is_home=is_home, opp_allowed=opp_allowed, season=season,
                          absent=absent)
    if out_names:
        print(f"Companeros FUERA hoy: {', '.join(out_names)} -> dejan {row['vacated_points']:.1f} pts, "
              f"{row['vacated_assists']:.1f} ast, {row['vacated_minutes']:.0f} min libres "
              f"({row['vacated_points_same_pos']:.1f} pts de su misma posicion)")
    if doubt_names:
        print(f"En duda (no se cuentan como fuera): {', '.join(doubt_names)}")
    preds = predict_row(bundles, row)
    lines = _parse_lines(args.linea)

    print(f"Ultimos {len(recent)} juegos: " + ", ".join(
        f"{g['points']:.0f}p/{g['rebounds']:.0f}r/{g['assists']:.0f}a" for g in recent) + "\n")
    print("=" * 70)
    for k, pred in preds.items():
        bundle = bundles[k]
        avg = row[pc.avg_feature(k)]
        line = lines.get(k, default_line(pred))
        ou = over_under(bundle, pred, line, args.momio)
        txt = f"{pc.LABELS[k]:<12} {pred:5.1f}  (promedio {avg:.1f})"
        if ou:
            veredicto = "VALOR" if ou["edge"] > 0 else "sin ventaja"
            txt += (f"  | over {line}: {ou['p_over']:.0%} -> "
                    f"{ou['pick']} ({ou['edge']:+.1%}, {veredicto})")
        print(txt)

    if matchup and all(k in preds for k in ("points", "rebounds", "assists")):
        pt.log_prediction(pt.build_log_row(
            event_id=matchup["event_id"], game_date=matchup["date"],
            player_id=player_id, player_name=player_name,
            team=team["full_name"], team_espn_id=team["espn_id"], opponent=opponent["full_name"],
            pred_points=preds["points"], model_points=bundles["points"]["model_name"],
            baseline_points=row["avg_points"],
            pred_rebounds=preds["rebounds"], model_rebounds=bundles["rebounds"]["model_name"],
            baseline_rebounds=row["avg_rebounds"],
            pred_assists=preds["assists"], model_assists=bundles["assists"]["model_name"],
            baseline_assists=row["avg_assists"],
        ))


if __name__ == "__main__":
    main()
