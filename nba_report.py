"""
Reporte pre-apuesta para un juego de NBA entre dos equipos: ofensiva/defensiva
avanzada (calculada con formulas estandar a partir de boxscores reales de
ESPN, ventana movil de N juegos), impacto de lesionados (On/Off Net Rating
via pbpstats.com), fatiga de calendario, y proyeccion de puntos por cuarto y
marcador final.

FASE 1 (formulas transparentes, sin modelo entrenado todavia - eso es la
Fase 2, una vez confirmado que este reporte funciona bien).

Uso:
    python nba_report.py "Lakers" "Celtics"
    python nba_report.py "Lakers" "Celtics" --last-n 5 --season 2025
    python nba_report.py "Lakers" "Celtics" --lesionado-a "LeBron James"

Notas:
  - stats.nba.com esta bloqueado a nivel de red para este usuario - este
    reporte usa ESPN (boxscores) + pbpstats.com (on/off por lesionados) en
    su lugar. Ver nba_data.py para el detalle de por que y que se pierde
    (Screen Assists, Deflection Rate, Box-Outs, Loose Balls - solo existen
    en tracking de video propietario de la NBA, ninguna fuente publica las
    tiene).
  - --season es el anio en que TERMINA la temporada (2025 para 2024-25).
    Como la temporada nueva puede no haber arrancado, usa una temporada
    pasada para practicar (ej. --season 2025).
"""

import argparse
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import nba_data as n

DEFAULT_LAST_N = 10


def pct(x):
    return "N/D" if x is None else f"{x * 100:.1f}%"


def num(x, nd=1):
    return "N/D" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# Formulas estandar (Dean Oliver / Four Factors) - publicas, no propietarias.
# Se calculan a partir de los conteos crudos del boxscore de ESPN porque
# ESPN no trae los ratings ya calculados (a diferencia de stats.nba.com).
# ---------------------------------------------------------------------------

def _v(stats, key, default=0.0):
    val = stats.get(key, default)
    return val if isinstance(val, (int, float)) else default


def possessions(stats):
    fga = _v(stats, "fieldGoalsAttempted")
    fta = _v(stats, "freeThrowsAttempted")
    oreb = _v(stats, "offensiveRebounds")
    tov = _v(stats, "totalTurnovers") or _v(stats, "turnovers")
    return fga - oreb + tov + 0.4 * fta


def game_advanced(my_stats, opp_stats, my_points, opp_points, n_quarters):
    """OffRtg/DefRtg/Net/Pace/eFG%/TS%/TOV%/OREB%/DREB%/AST-Ratio de UN
    juego, desde la perspectiva de 'my_stats'."""
    my_poss = possessions(my_stats)
    opp_poss = possessions(opp_stats)
    game_poss = (my_poss + opp_poss) / 2
    if game_poss <= 0:
        return None

    minutes = 48 + max(0, n_quarters - 4) * 5
    fgm = _v(my_stats, "fieldGoalsMade")
    fga = _v(my_stats, "fieldGoalsAttempted")
    fg3m = _v(my_stats, "threePointFieldGoalsMade")
    fta = _v(my_stats, "freeThrowsAttempted")
    oreb = _v(my_stats, "offensiveRebounds")
    dreb = _v(my_stats, "defensiveRebounds")
    ast = _v(my_stats, "assists")
    tov = _v(my_stats, "totalTurnovers") or _v(my_stats, "turnovers")
    opp_oreb = _v(opp_stats, "offensiveRebounds")
    opp_dreb = _v(opp_stats, "defensiveRebounds")

    return {
        "off_rtg": my_points / game_poss * 100,
        "def_rtg": opp_points / game_poss * 100,
        "net_rtg": (my_points - opp_points) / game_poss * 100,
        "pace": game_poss * (48 / minutes) if minutes else None,
        "efg_pct": (fgm + 0.5 * fg3m) / fga if fga else None,
        "ts_pct": my_points / (2 * (fga + 0.44 * fta)) if (fga or fta) else None,
        "tov_pct": tov / game_poss if game_poss else None,
        "oreb_pct": oreb / (oreb + opp_dreb) if (oreb + opp_dreb) else None,
        "dreb_pct": dreb / (dreb + opp_oreb) if (dreb + opp_oreb) else None,
        "ast_pct": ast / fgm if fgm else None,
        "fast_break_pts": _v(my_stats, "fastBreakPoints", None),
        "points_in_paint": _v(my_stats, "pointsInPaint", None),
    }


def _avg(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _pbp_game_advanced(team_row, opp_points):
    """Convierte una fila de n.pbp_team_game_log() al mismo formato que
    game_advanced() (ESPN), para que el resto del reporte no note la
    diferencia de fuente. OffRtg se calcula contra OffPoss (posesiones
    PROPIAS en ataque) y DefRtg contra DefPoss (posesiones PROPIAS en
    defensa) - son distintas entre si (una tipica es ~99 vs ~101, nunca
    exactamente iguales), NO la suma combinada TotalPoss (usar esa da un
    rating como la mitad del real). No trae fast_break_pts/points_in_paint
    - pbpstats no las expone con ese desglose en este endpoint - quedan en
    None (son solo de contexto/diagnostico, no entran a la formula de
    proyeccion ni pesan mucho en el modelo entrenado)."""
    off_poss = team_row.get("OffPoss")
    def_poss = team_row.get("DefPoss")
    points = team_row.get("Points")
    if not off_poss or points is None:
        return None
    makes = (team_row.get("FG2M") or 0) + (team_row.get("FG3M") or 0)
    turnovers = team_row.get("Turnovers")
    return {
        "off_rtg": points / off_poss * 100,
        "def_rtg": (opp_points / def_poss * 100) if (opp_points is not None and def_poss) else None,
        "net_rtg": ((points / off_poss - opp_points / def_poss) * 100)
                   if (opp_points is not None and def_poss) else None,
        "pace": team_row.get("Pace"),
        "efg_pct": team_row.get("EfgPct"),
        "ts_pct": team_row.get("TsPct"),
        "tov_pct": (turnovers / off_poss) if turnovers is not None else None,
        "oreb_pct": team_row.get("OffFGReboundPct"),
        "dreb_pct": team_row.get("DefFGReboundPct"),
        "ast_pct": (team_row.get("Assists") / makes) if makes else None,
        "fast_break_pts": None,
        "points_in_paint": None,
    }


def _team_rolling_report_pbp_fallback(team, last_n, season):
    """RESPALDO independiente de ESPN via pbpstats.com (deriva de las
    jugadas oficiales de la NBA, en servidores distintos a los de ESPN) -
    se activa solo cuando ESPN falla, para que un bloqueo de ESPN no tumbe
    el reporte por completo. No trae puntos por cuarto (pbpstats no los
    expone en este endpoint), asi que mientras se este en este modo el
    desglose por cuarto usa el reparto neutral 25/25/25/25 (ya es el
    comportamiento default de team_side_report cuando no hay datos de
    cuarto, no hace falta logica nueva para eso)."""
    try:
        schedule = n.pbp_season_schedule(season)
        rows = n.pbp_team_game_log(team["nba_id"], season)
    except Exception as e:
        print(f"    ERROR: tambien fallo el respaldo pbpstats.com para {team['full_name']}: {e}", file=sys.stderr)
        return []

    schedule_by_id = {g["GameId"]: g for g in schedule}
    rows_sorted = sorted(rows, key=lambda row: row.get("Date") or "")
    window = rows_sorted[-last_n:] if last_n else rows_sorted

    per_game = []
    for row in window:
        game = schedule_by_id.get(row.get("GameId"))
        if not game:
            continue
        is_home = str(game.get("HomeTeamId")) == str(team["nba_id"])
        opp_points = game.get("AwayPoints") if is_home else game.get("HomePoints")
        adv = _pbp_game_advanced(row, opp_points)
        if not adv:
            continue
        fake_event = {"id": row.get("GameId"), "date": row.get("Date"), "opponent_espn_id": None}
        per_game.append((fake_event, adv, []))
    return per_game


def team_rolling_report(team, last_n, season):
    """Recolecta los ultimos N juegos YA jugados del equipo, junta el
    boxscore propio y del rival de cada uno, y promedia las metricas
    avanzadas calculadas juego por juego (ventana movil, no temporada
    completa). Si ESPN falla (bloqueo, limite de solicitudes agotado),
    cae automaticamente al respaldo de pbpstats.com en vez de dejar el
    reporte sin datos."""
    try:
        games = n.espn_recent_games(team["espn_id"], season=season, last_n=last_n)
    except Exception as e:
        print(f"  ESPN fallo para {team['full_name']} ({e}) - usando respaldo pbpstats.com...", file=sys.stderr)
        return _team_rolling_report_pbp_fallback(team, last_n, season)

    per_game = []
    for e in games:
        opp_espn_id = e["opponent_espn_id"]
        try:
            my_stats, quarters = n.team_game_boxscore(e["id"], team["espn_id"])
            opp_stats, opp_quarters = n.team_game_boxscore(e["id"], opp_espn_id)
        except Exception as ex:
            print(f"    [salteado] juego {e['id']}: {ex}", file=sys.stderr)
            continue
        if not my_stats or not opp_stats or not quarters or not opp_quarters:
            continue
        my_points = sum(quarters)
        opp_points = sum(opp_quarters)
        adv = game_advanced(my_stats, opp_stats, my_points, opp_points, len(quarters))
        if adv:
            per_game.append((e, adv, quarters))

    if not per_game:
        print(f"  ESPN no devolvio datos utilizables para {team['full_name']} - "
              f"usando respaldo pbpstats.com...", file=sys.stderr)
        return _team_rolling_report_pbp_fallback(team, last_n, season)
    return per_game


def probable_lineup(team, season, last_n=5, injured_names=None):
    """Aproximacion de la alineacion titular probable: los 5 jugadores que
    MAS seguido empezaron de titulares en los ultimos `last_n` juegos ya
    jugados de este equipo, EXCLUYENDO a quien este reportado lesionado
    ahora mismo (injured_names) - si el titular habitual esta lesionado, se
    promueve al siguiente jugador con mas arranques recientes en su lugar,
    en vez de solo marcarlo con una advertencia y dejarlo en la lista. La
    NBA no publica una alineacion 'confirmada' con dias de anticipacion
    como si lo hace MLB con el orden al bat (los titulares se confirman
    horas antes del juego) - esto sigue siendo una inferencia a partir del
    patron reciente, marcada como tal en el reporte, no una confirmacion
    oficial."""
    try:
        games = n.espn_played_games(team["espn_id"], season=season, last_n=last_n)
    except Exception as e:
        print(f"    (no se pudo calcular alineacion probable: {e})", file=sys.stderr)
        return None

    counts = {}
    names = {}
    n_games_checked = 0
    for g in games:
        try:
            roster = n.espn_game_roster(g["id"], team["espn_id"])
        except Exception:
            continue
        n_games_checked += 1
        for entry in roster:
            if entry["starter"] and not entry["did_not_play"]:
                pid = entry["player_id"]
                counts[pid] = counts.get(pid, 0) + 1
                names[pid] = entry["name"]
    if not counts or not n_games_checked:
        return None

    # Solo quien SIGUE en el equipo HOY: los ultimos juegos traen a jugadores
    # ya traspasados (ej. Aaron Gordon en Denver tras irse a Clippers). De paso
    # se usa el nombre completo del roster: el box score solo trae el apellido
    # y no cruzaba con el reporte de lesionados.
    roster = n.current_roster(team["espn_id"])
    if roster:
        names = {pid: roster.get(str(pid), nm) for pid, nm in names.items()}

    injured_names = injured_names or []
    ranked = sorted(counts.items(), key=lambda x: -x[1])

    def _is_injured(name):
        name_l = name.lower()
        return any(name_l in inj or inj in name_l for inj in injured_names)

    players = []
    excluidos = []
    ya_no_estan = []
    for pid, c in ranked:
        if roster and str(pid) not in roster:
            ya_no_estan.append({"player_id": pid, "name": names[pid], "starts": c})
            continue
        if _is_injured(names[pid]):
            excluidos.append({"player_id": pid, "name": names[pid], "starts": c})
            continue
        players.append({"player_id": pid, "name": names[pid], "starts": c})
        if len(players) == 5:
            break

    return {"players": players, "excluidos_por_lesion": excluidos,
            "ya_no_estan": ya_no_estan, "roster_confirmado": bool(roster), "n_games_checked": n_games_checked}


def team_side_report(team, opponent, season, last_n, lesionado_override=None, as_of_date=None):
    per_game = team_rolling_report(team, last_n, season)
    if not per_game:
        return {"team": team, "opponent": opponent, "advanced": None, "quarter_profile": None,
                "n_games": 0, "injury_impact": None}

    advanced = {
        "off_rtg": _avg([g[1]["off_rtg"] for g in per_game]),
        "def_rtg": _avg([g[1]["def_rtg"] for g in per_game]),
        "net_rtg": _avg([g[1]["net_rtg"] for g in per_game]),
        "pace": _avg([g[1]["pace"] for g in per_game]),
        "efg_pct": _avg([g[1]["efg_pct"] for g in per_game]),
        "ts_pct": _avg([g[1]["ts_pct"] for g in per_game]),
        "tov_pct": _avg([g[1]["tov_pct"] for g in per_game]),
        "oreb_pct": _avg([g[1]["oreb_pct"] for g in per_game]),
        "dreb_pct": _avg([g[1]["dreb_pct"] for g in per_game]),
        "ast_pct": _avg([g[1]["ast_pct"] for g in per_game]),
        "fast_break_pts": _avg([g[1]["fast_break_pts"] for g in per_game]),
        "points_in_paint": _avg([g[1]["points_in_paint"] for g in per_game]),
    }

    # Perfil de reparto por cuarto (promedio de que % de sus puntos anota en
    # cada cuarto en estos mismos N juegos)
    q_totals = [0.0, 0.0, 0.0, 0.0]
    counted = 0
    for _, _, quarters in per_game:
        if len(quarters) < 4:
            continue
        total = sum(quarters[:4])
        if total <= 0:
            continue
        for i in range(4):
            q_totals[i] += quarters[i] / total
        counted += 1
    quarter_profile = {
        "q1": q_totals[0] / counted, "q2": q_totals[1] / counted,
        "q3": q_totals[2] / counted, "q4": q_totals[3] / counted,
        "n_games": counted,
    } if counted else {"q1": 0.25, "q2": 0.25, "q3": 0.25, "q4": 0.25, "n_games": 0}

    # Fatiga: dias de descanso / back-to-back antes del PROXIMO juego real.
    # Solo tiene sentido si hay un juego programado real (as_of_date) - al
    # practicar con una temporada pasada (sin partido futuro), calcularlo
    # contra la fecha de hoy da un numero sin sentido (cientos de "dias de
    # descanso"), asi que se omite en ese caso.
    last_game_date = per_game[-1][0].get("date")
    days_rest = None
    is_b2b = False
    if last_game_date and as_of_date:
        from datetime import datetime as dt
        last_dt = dt.fromisoformat(last_game_date.replace("Z", "+00:00")).date()
        ref_date = dt.fromisoformat(as_of_date).date() if isinstance(as_of_date, str) else as_of_date
        days_rest = (ref_date - last_dt).days
        is_b2b = days_rest <= 1

    season_feats = team_season_features(
        [{"season": e.get("season"), "advanced": adv} for e, adv, _ in per_game], season)

    # Lesionados actuales de ESPN (roster + status) - solo informativo, para
    # saber a quien vale la pena forzar con --lesionado-a/-b (el impacto
    # numerico via On/Off solo se calcula para el jugador forzado, no para
    # toda la lista, porque cada consulta a pbpstats cuesta una llamada).
    injuries_auto, injuries_detail, injuries_error = [], [], None
    try:
        injuries_detail, errs = n.espn_team_injuries(team["espn_id"])
        if errs and not injuries_detail:
            injuries_error = "; ".join(errs)
        for inj in injuries_detail:
            injuries_auto.append(f"{inj['name']} ({inj['status']})")
    except Exception as e:
        injuries_error = str(e)
    if injuries_error:
        print(f"    (no se pudo consultar lesionados: {injuries_error})", file=sys.stderr)

    # injured_names alimenta la EXCLUSION dentro de probable_lineup (no solo
    # una advertencia despues) - si el titular habitual esta en el reporte
    # de lesionados, no debe aparecer como probable hasta que ya no este en
    # esa lista (sin importar el status exacto: Out/Questionable/Day-to-Day
    # todos cuentan como "lesionado" para efectos de la alineacion probable).
    injured_names_lower = [inj.split(" (")[0].lower() for inj in injuries_auto]
    lineup_probable = probable_lineup(team, season, injured_names=injured_names_lower)

    injury_impact = None
    if lesionado_override:
        try:
            pid, pname = n.resolve_player_id(team["nba_id"], lesionado_override, season=season)
            if pid:
                results = n.pbp_player_on_off(team["nba_id"], pid, season=season)
                net = results.get("OffPossessions") or results.get("NetRating") or results
                injury_impact = {"player": pname, "raw": net}
        except Exception as e:
            print(f"    (no se pudo calcular impacto de lesionado: {e})", file=sys.stderr)

    # Cuantos de los 5 titulares habituales (mismo criterio de probable_lineup)
    # estan ausentes AHORA por lesion - se reusa "excluidos_por_lesion" en vez
    # de calcular esto por separado. Es la version EN VIVO del feature
    # "home_missing_regulars"/"away_missing_regulars" que entrena
    # nba_train_data.py (ahi se mide retrospectivamente quien de la rotacion
    # habitual NO jugo en cada juego historico, en vez de depender de un
    # reporte de lesionados dia-por-dia que no existe publicamente).
    # Solo cuentan los que de verdad no juegan (Out/Doubtful/Suspension): un
    # Questionable o Day-To-Day casi siempre termina jugando.
    status_by_name = {n._norm_name(inj.split(" (")[0]): inj.lower() for inj in injuries_auto}
    def _is_out(name):
        st_ = status_by_name.get(n._norm_name(name), "")
        return any(x in st_ for x in ("(out", "(doubtful", "(susp"))
    missing_regulars = (sum(1 for p in lineup_probable["excluidos_por_lesion"]
                            if _is_out(p["name"] if isinstance(p, dict) else p))
                        if lineup_probable else None)

    return {
        "team": team, "opponent": opponent, "advanced": advanced,
        "quarter_profile": quarter_profile, "n_games": len(per_game),
        "injuries_auto": injuries_auto, "injuries_detail": injuries_detail, "injuries_error": injuries_error,
        "lineup_probable": lineup_probable,
        "days_rest": days_rest, "is_b2b": is_b2b, "injury_impact": injury_impact,
        "missing_regulars": missing_regulars, "season_feats": season_feats,
        # Para la fatiga fina (fatigue_features): juegos previos con su ciudad
        # y si hubo tiempo extra, y la fecha del juego a predecir.
        "fatigue_prior": _fatigue_prior(per_game), "game_date": as_of_date,
    }


# Metricas que tambien se promedian SOLO con juegos de esta temporada, para
# que el modelo de equipo le de prioridad a la temporada actual cuando la
# ventana todavia trae juegos de la pasada (arranque de temporada).
SEASON_KEYS = ["off_rtg", "def_rtg", "net_rtg", "pace"]


# Zona horaria (horas respecto a UTC, horario estandar) de la arena de cada
# equipo, por espn_id - para medir viajes / cambios de zona horaria.
TEAM_TZ = {1: -5, 2: -5, 17: -5, 30: -5, 4: -6, 5: -5, 6: -6, 7: -7, 8: -5, 9: -8, 10: -6, 11: -5,
           12: -8, 13: -8, 29: -6, 14: -5, 15: -6, 16: -6, 3: -6, 18: -5, 25: -6, 19: -5, 20: -5,
           21: -7, 22: -8, 23: -8, 24: -6, 28: -5, 26: -7, 27: -5}


def _to_date(iso):
    return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).astimezone(
        ZoneInfo("America/New_York")).date()


def _fatigue_prior(per_game):
    out = []
    for e, _, quarters in per_game:
        venue = None
        try:
            comp = n.espn_competition_detail(e["id"])
            venue = next((c.get("espn_id") for c in comp.get("competitors", [])
                          if c.get("home_away") == "home"), None)
        except Exception:
            pass
        out.append({"date": e.get("date"), "n_quarters": len(quarters) if quarters else 4,
                    "venue_id": int(venue) if venue else None})
    return out


def rep_fatigue(rep, venue_team_id=None):
    """Fatiga fina en vivo a partir de un team_side_report."""
    gd = rep.get("game_date") or datetime.now().astimezone().isoformat()
    if gd and "T" not in str(gd):
        gd = f"{gd}T23:00:00+00:00"
    return fatigue_features((rep.get("fatigue_prior") or [])[-8:], gd, venue_team_id)


def fatigue_features(prior, game_date, venue_team_id=None):
    """Fatiga mas fina que el back-to-back. prior: juegos previos del equipo
    (mas reciente al final) como dicts con "date", y opcional "n_quarters"
    (>4 = hubo tiempo extra) y "venue_id" (espn_id del equipo local = ciudad
    donde se jugo). Misma funcion al entrenar y al predecir.
      - three_in_four: este es su 3er juego (o mas) en 4 noches
      - games_last_7: juegos en los 7 dias previos
      - ot_prev: su juego anterior se fue a tiempo extra
      - tz_shift: horas de diferencia entre la ciudad del juego anterior y
        la de este (viaje / cambio de zona horaria)"""
    out = {"three_in_four": 0, "games_last_7": 0, "ot_prev": 0, "tz_shift": None}
    if not prior or not game_date:
        return out
    try:
        d0 = _to_date(game_date)
        days = [(d0 - _to_date(g["date"])).days for g in prior if g.get("date")]
    except Exception:
        return out
    out["three_in_four"] = int(sum(1 for x in days if 1 <= x <= 3) >= 2)
    out["games_last_7"] = sum(1 for x in days if 1 <= x <= 7)
    last = prior[-1]
    out["ot_prev"] = int((last.get("n_quarters") or 4) > 4)
    if venue_team_id is not None and last.get("venue_id") is not None:
        a, b = TEAM_TZ.get(int(last["venue_id"])), TEAM_TZ.get(int(venue_team_id))
        if a is not None and b is not None:
            out["tz_shift"] = abs(a - b)
    return out


def team_season_features(prior_games, cur_season):
    """prior_games: juegos de la ventana como dicts con "season" y "advanced".
    Regresa season_games (cuantos son de esta temporada) y <metrica>_season
    (promedio solo con esos; vacio si aun no hay). Misma funcion al entrenar
    (nba_train_data) y al predecir (team_side_report)."""
    cur = [g for g in prior_games if g.get("season") == cur_season and g.get("advanced")]
    out = {"season_games": len(cur)}
    for k in SEASON_KEYS:
        out[f"{k}_season"] = _avg([g["advanced"].get(k) for g in cur]) if cur else None
    return out


def ml_extra_features(rep_home, rep_away):
    """Variables del modelo de equipo que no salen de 'advanced': prioridad a
    esta temporada. Se usan igual en nba_predict.py y streamlit_app.py."""
    row = {}
    venue = (rep_home.get("team") or {}).get("espn_id")
    for side, rep in (("home", rep_home), ("away", rep_away)):
        for k, v in (rep.get("season_feats") or {}).items():
            row[f"{side}_{k}"] = v
        for k, v in rep_fatigue(rep, venue).items():
            row[f"{side}_{k}"] = v
    # Proyeccion de la formula simple - la misma de
    # nba_train_data._baseline_projection. Cuando la formula le gana al modelo
    # entrenado, el "modelo" guardado es la formula y lee estas columnas.
    h, a = rep_home.get("advanced") or {}, rep_away.get("advanced") or {}
    pace = _avg([h.get("pace"), a.get("pace")]) or 99.0
    home_rtg = _avg([h.get("off_rtg"), a.get("def_rtg")])
    away_rtg = _avg([a.get("off_rtg"), h.get("def_rtg")])
    if home_rtg is not None and away_rtg is not None:
        home_pts = home_rtg * pace / 100 * (0.97 if rep_home.get("is_b2b") else 1)
        away_pts = away_rtg * pace / 100 * (0.97 if rep_away.get("is_b2b") else 1)
        row.update({"baseline_home_points": home_pts, "baseline_away_points": away_pts,
                    "baseline_total_points": home_pts + away_pts, "baseline_home_margin": home_pts - away_pts})
    return row


DEFAULT_MARGIN_SIGMA = 14.5


def win_prob_from_margin(margin, bundle_margin=None):
    """Probabilidad de que gane el local a partir del margen predicho (curva
    normal con el error tipico del modelo de margen). Asi el money line y el
    spread siempre cuentan la misma historia."""
    from scipy.stats import norm
    sigma = (bundle_margin or {}).get("sigma") or DEFAULT_MARGIN_SIGMA
    return float(norm.cdf(float(margin) / float(sigma)))


def model_input(bundle, row):
    """DataFrame de una fila con las columnas que el modelo necesita (las de
    entrenamiento, mas la columna de la formula si el modelo es la formula)."""
    import pandas as pd
    cols = list(bundle["features"])
    col = getattr(bundle["model"], "col", None)
    if col and col not in cols:
        cols.append(col)
    return pd.DataFrame([row]).reindex(columns=cols)


def matchup_margin(team_adv, opp_adv):
    """Margen proyectado (puntos) desde la perspectiva de `team`, con la misma
    formula transparente de project_points: rating ofensivo propio contra el
    defensivo del rival (y viceversa), escalado por el ritmo promedio. Lo usan
    los props de jugador para anticipar palizas (las estrellas juegan menos
    minutos cuando el juego se decide temprano). Recibe los dicts de metricas
    avanzadas (los de team_side_report()['advanced'] o los de la ventana movil
    de entrenamiento - mismas llaves)."""
    pace = _avg([team_adv.get("pace"), opp_adv.get("pace")]) or 99.0
    team_rtg = _avg([team_adv.get("off_rtg"), opp_adv.get("def_rtg")])
    opp_rtg = _avg([opp_adv.get("off_rtg"), team_adv.get("def_rtg")])
    if team_rtg is None or opp_rtg is None:
        return None
    return (team_rtg - opp_rtg) * pace / 100


def project_points(team_rep, opp_rep):
    adv, opp_adv = team_rep["advanced"], opp_rep["advanced"]
    if not adv or not opp_adv or adv.get("off_rtg") is None or opp_adv.get("def_rtg") is None:
        return None
    pace = _avg([adv.get("pace"), opp_adv.get("pace")]) or 99.0
    expected_rtg = _avg([adv["off_rtg"], opp_adv["def_rtg"]])
    projected_points = expected_rtg * (pace / 100)
    if team_rep.get("is_b2b"):
        projected_points *= 0.97
    return {"pace": pace, "projected_points": projected_points}


def quarter_breakdown(projected_points, quarter_profile):
    qp = quarter_profile
    q = [projected_points * qp[f"q{i}"] for i in range(1, 5)]
    return {"q1": q[0], "q2": q[1], "q3": q[2], "q4": q[3],
            "mitad1": q[0] + q[1], "mitad2": q[2] + q[3], "n_games_muestra": qp["n_games"]}


def print_team_block(rep, projection, quarters):
    t = rep["team"]
    print(f"\n{'-' * 60}")
    print(f"{t['full_name']} ({t['abbreviation']}) - {rep['n_games']} juegos en la ventana")
    print(f"{'-' * 60}")

    adv = rep["advanced"]
    if not adv:
        print("  Sin datos suficientes (revisa que el equipo tenga juegos jugados en la temporada elegida).")
        return
    print(f"  OffRtg: {num(adv['off_rtg'])}  |  DefRtg: {num(adv['def_rtg'])}  |  "
          f"Net: {num(adv['net_rtg'])}  |  Pace: {num(adv['pace'])}")
    print(f"  eFG%: {pct(adv['efg_pct'])}  |  TS%: {pct(adv['ts_pct'])}  |  TOV%: {pct(adv['tov_pct'])}")
    print(f"  OREB%: {pct(adv['oreb_pct'])}  |  DREB%: {pct(adv['dreb_pct'])}  |  "
          f"AST% (de canastas asistidas): {pct(adv['ast_pct'])}")
    print(f"  Pts contraataque: {num(adv['fast_break_pts'])}  |  Pts en la pintura: {num(adv['points_in_paint'])}")

    alerta_b2b = " [BACK-TO-BACK]" if rep.get("is_b2b") else ""
    print(f"  Descanso: {rep.get('days_rest', 'N/D')} dia(s){alerta_b2b}")

    lp = rep.get("lineup_probable")
    if lp:
        print(f"  Alineacion PROBABLE (mas titular en sus ultimos {lp['n_games_checked']} juegos, "
              f"NO confirmada oficialmente, excluye lesionados):")
        for p in lp["players"]:
            print(f"    - {p['name']} (titular en {p['starts']}/{lp['n_games_checked']})")
        if lp.get("excluidos_por_lesion"):
            excl = ", ".join(f"{p['name']} ({p['starts']}/{lp['n_games_checked']})"
                              for p in lp["excluidos_por_lesion"])
            print(f"    (excluidos por lesion: {excl})")
        if lp.get("ya_no_estan"):
            print(f"    (ya no estan en el equipo: {', '.join(p['name'] for p in lp['ya_no_estan'])})")
        if not lp.get("roster_confirmado", True):
            print("    (OJO: no se pudo confirmar el roster de hoy)")
    else:
        print("  Alineacion probable: N/D (sin juegos recientes suficientes).")

    if rep.get("injuries_auto"):
        print(f"  Lesionados (reporte de ESPN): {', '.join(rep['injuries_auto'][:8])}")
    else:
        if rep.get("injuries_error"):
            print(f"  Lesionados: NO SE PUDO CONSULTAR ESPN ({rep['injuries_error']})")
        else:
            print("  Lesionados: ninguno reportado por ESPN.")

    if rep.get("injury_impact"):
        print(f"  LESIONADO forzado: {rep['injury_impact']['player']} - impacto On/Off: "
              f"{rep['injury_impact']['raw']}")

    if projection:
        print(f"\n  >>> Puntos proyectados: {num(projection['projected_points'])} "
              f"(pace combinado: {num(projection['pace'])})")
    if quarters:
        print(f"  Desglose por cuarto (patron historico, {quarters['n_games_muestra']} juegos de muestra):")
        print(f"    Q1: {num(quarters['q1'])}  Q2: {num(quarters['q2'])}  (Mitad 1: {num(quarters['mitad1'])})")
        print(f"    Q3: {num(quarters['q3'])}  Q4: {num(quarters['q4'])}  (Mitad 2: {num(quarters['mitad2'])})")


def main():
    parser = argparse.ArgumentParser(description="Reporte pre-apuesta NBA para dos equipos")
    parser.add_argument("equipo_a")
    parser.add_argument("equipo_b")
    parser.add_argument("--season", type=int, default=None,
                         help="Anio en que TERMINA la temporada (2025 para 2024-25). Default: temporada actual")
    parser.add_argument("--last-n", type=int, default=DEFAULT_LAST_N,
                         help=f"Ventana movil de juegos (default {DEFAULT_LAST_N})")
    parser.add_argument("--lesionado-a", default=None, help="Forzar jugador lesionado del Equipo A")
    parser.add_argument("--lesionado-b", default=None, help="Forzar jugador lesionado del Equipo B")
    args = parser.parse_args()

    season = args.season or n.current_nba_season()
    team_a = n.resolve_team(args.equipo_a)
    team_b = n.resolve_team(args.equipo_b)
    if team_a["nba_id"] == team_b["nba_id"]:
        print(f"ERROR: '{args.equipo_a}' y '{args.equipo_b}' son el mismo equipo.")
        return

    print("=" * 60)
    print(f"REPORTE NBA: {team_a['full_name']} vs {team_b['full_name']}")
    print(f"Temporada: {season - 1}-{str(season)[2:]}  |  Ventana movil: ultimos {args.last_n} juegos")
    print("=" * 60)

    try:
        matchup = n.find_next_matchup(team_a, team_b)
    except Exception as e:
        print(f"\n(no se pudo buscar el proximo juego: {e})", file=sys.stderr)
        matchup = None
    if matchup:
        print(f"\nProximo juego programado: {matchup['date']} "
              f"({'Local' if matchup['home_espn_id'] == team_a['espn_id'] else 'Visitante'}: {team_a['full_name']})")
    else:
        print("\nNo encontre un juego programado entre estos dos equipos en los proximos 14 dias - "
              "se muestran datos generales de cada equipo (util para practicar con temporadas pasadas).")

    print("\nCalculando metricas avanzadas de cada equipo (esto pide varios juegos, puede tardar un minuto)...")
    try:
        as_of_date = matchup["date"] if matchup else None
        rep_a = team_side_report(team_a, team_b, season, args.last_n, lesionado_override=args.lesionado_a, as_of_date=as_of_date)
        rep_b = team_side_report(team_b, team_a, season, args.last_n, lesionado_override=args.lesionado_b, as_of_date=as_of_date)
    finally:
        # Guarda en cache los juegos ya jugados que se hayan descargado en
        # esta corrida (aunque algo mas haya fallado a medias) - la proxima
        # vez que se pida cualquiera de esos mismos juegos, ya no se le pide
        # nada a ESPN.
        n.flush_cache()

    proj_a = project_points(rep_a, rep_b)
    proj_b = project_points(rep_b, rep_a)
    q_a = quarter_breakdown(proj_a["projected_points"], rep_a["quarter_profile"]) if proj_a else None
    q_b = quarter_breakdown(proj_b["projected_points"], rep_b["quarter_profile"]) if proj_b else None

    print_team_block(rep_a, proj_a, q_a)
    print_team_block(rep_b, proj_b, q_b)

    if proj_a and proj_b:
        print(f"\n{'=' * 60}")
        print("MARCADOR FINAL PROYECTADO")
        print(f"{'=' * 60}")
        print(f"  {team_a['full_name']}: {num(proj_a['projected_points'])}")
        print(f"  {team_b['full_name']}: {num(proj_b['projected_points'])}")
        total = proj_a["projected_points"] + proj_b["projected_points"]
        favorito = team_a if proj_a["projected_points"] > proj_b["projected_points"] else team_b
        margen = abs(proj_a["projected_points"] - proj_b["projected_points"])
        print(f"  Total proyectado: {num(total)}")
        print(f"  Favorito (formula, no modelo entrenado): {favorito['full_name']} por {num(margen)}")
        print("\n  NOTA: Fase 1 (formula transparente) - sin modelos de ML ni picks con confianza "
              "calibrada todavia. Eso es la Fase 2, una vez confirmado que este reporte funciona bien.")
    else:
        print("\nNo se pudo proyectar el marcador (faltan datos suficientes de alguno de los dos equipos).")


if __name__ == "__main__":
    main()
