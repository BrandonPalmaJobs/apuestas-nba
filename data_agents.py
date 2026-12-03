"""
Agentes de datos: UNO POR FUENTE, trabajando EN PARALELO.

Cada agente descarga su fuente, la LIMPIA y VALIDA (duplicados, juegos
incompletos, valores imposibles, datos viejos) y entrega un reporte de
estado. Despues el modelo usa los datos ya limpios (quedan en el cache, asi
que las predicciones corren mucho mas rapido).

    Agente         Fuente                         Que limpia / valida
    ------------   ----------------------------   ---------------------------------------------
    estadisticas   ESPN juego por juego           juegos sin cuartos, minutos/puntos imposibles,
                   (equipos y jugadores)          duplicados
    lesiones       ESPN (liga, equipo, roster)    estados normalizados, duplicados, fuentes caidas
    momios         lineas reales de tu casa       momios/lineas invalidos, duplicados
                   (+ The Odds API si hay clave)
    localia        historial local / visitante    equipos con muy pocos juegos de local o visita
    calendario     calendario ESPN                descanso, back-to-back, 3 en 4 noches, viajes,
                                                  horas de inicio raras

Uso:
    reports = run_agents(date.today(), on_progress=print)
    python data_agents.py            # corre los 5 agentes para hoy e imprime el reporte
"""

import os
import statistics
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime

import pandas as pd

import nba_data as n
import nba_report as r

APP_DIR = os.path.dirname(os.path.abspath(__file__))
RECENT_GAMES = 20  # 2x la ventana: alcanza para ~10 de local y ~10 de visita


def _report(name, fuente):
    return {"agente": name, "fuente": fuente, "estado": "ok", "registros": 0, "limpiados": 0,
            "avisos": [], "errores": [], "segundos": 0.0,
            "actualizado": datetime.now().isoformat(timespec="seconds")}


def _teams_of(games):
    out = {}
    for g in games:
        for tid in (g["home_espn_id"], g["away_espn_id"]):
            t = n.team_by_espn_id(tid)
            if t:
                out[str(t["espn_id"])] = t
    return out


# ---------------------------------------------------------------------------
# 1. Estadisticas
# ---------------------------------------------------------------------------

def agent_stats(games, season):
    rep = _report("estadisticas", "ESPN juego por juego")
    seen = set()
    for tid, team in _teams_of(games).items():
        try:
            recent = n.espn_recent_games(team["espn_id"], season=season, last_n=RECENT_GAMES)
        except Exception as e:
            rep["errores"].append(f"{team['abbreviation']}: {str(e)[:80]}")
            continue
        for g in recent:
            key = (g["id"], tid)
            if key in seen:
                rep["limpiados"] += 1  # duplicado
                continue
            seen.add(key)
            try:
                stats, quarters = n.team_game_boxscore(g["id"], team["espn_id"])
                roster = n.espn_game_roster(g["id"], team["espn_id"])
            except Exception as e:
                rep["errores"].append(f"{team['abbreviation']} juego {g['id']}: {str(e)[:60]}")
                continue
            if not quarters or len(quarters) < 4:
                rep["limpiados"] += 1
                rep["avisos"].append(f"{team['abbreviation']} juego {g['id']}: sin marcador por cuarto (se omite)")
                continue
            pts = sum(quarters)
            if not 50 <= pts <= 200:
                rep["limpiados"] += 1
                rep["avisos"].append(f"{team['abbreviation']} juego {g['id']}: {pts} puntos, imposible (se omite)")
                continue
            rep["registros"] += 1
            # Stats de cada jugador que jugo (deja el cache listo para los props)
            for entry in roster or []:
                if entry.get("did_not_play"):
                    continue
                try:
                    ps = n.espn_player_game_stats(g["id"], team["espn_id"], entry["player_id"])
                except Exception:
                    continue
                mins = (ps or {}).get("minutes")
                if mins is not None and not 0 <= mins <= 65:
                    rep["limpiados"] += 1
                    rep["avisos"].append(f"{entry.get('name')}: {mins} minutos en un juego (dato raro)")
    return rep


# ---------------------------------------------------------------------------
# 2. Lesiones
# ---------------------------------------------------------------------------

VALID_STATUS = ("out", "doubtful", "questionable", "day-to-day", "probable", "suspension", "suspended")


def agent_injuries(games, season):
    rep = _report("lesiones", "ESPN: liga + equipo + roster")
    n._INJURY_CACHE.update(at=0, league=None)  # siempre el reporte al momento
    por_equipo = {}
    for tid, team in _teams_of(games).items():
        try:
            injuries, errs = n.espn_team_injuries(team["espn_id"])
        except Exception as e:
            rep["errores"].append(f"{team['abbreviation']}: {str(e)[:80]}")
            continue
        if errs and not injuries:
            rep["errores"].append(f"{team['abbreviation']}: ninguna fuente respondio")
            continue
        nombres = set()
        for inj in injuries:
            st = inj["status"].lower()
            if inj["name"].lower() in nombres:
                rep["limpiados"] += 1
                continue
            nombres.add(inj["name"].lower())
            if not any(v in st for v in VALID_STATUS):
                rep["avisos"].append(f"{team['abbreviation']}: estado raro '{inj['status']}' de {inj['name']}")
            rep["registros"] += 1
        por_equipo[team["abbreviation"]] = len(nombres)
    rep["detalle"] = por_equipo
    return rep


# ---------------------------------------------------------------------------
# 3. Momios / lineas reales
# ---------------------------------------------------------------------------

def agent_odds(games, season):
    import lines_track as lt
    rep = _report("momios", "lineas reales guardadas" + (" + The Odds API" if os.environ.get("ODDS_API_KEY")
                                                         else ""))
    path = os.path.join(APP_DIR, lt.LINES_PATH)
    if not os.path.exists(path):
        rep["avisos"].append("Aun no hay lineas reales guardadas")
    else:
        df = pd.read_csv(path, dtype=str)
        before = len(df)
        df = df.drop_duplicates(subset=["market", "event_id", "subject_id", "stat"], keep="last")
        rep["limpiados"] += before - len(df)
        odds = pd.to_numeric(df["odds"], errors="coerce")
        line = pd.to_numeric(df["line"], errors="coerce")
        bad = odds.isna() | ((odds > -100) & (odds < 100)) | (odds.abs() > 5000) | line.isna() | (line <= 0)
        if bad.any():
            rep["limpiados"] += int(bad.sum())
            rep["avisos"].append(f"{int(bad.sum())} linea(s) con momio o linea invalida (se ignoran)")
        rep["registros"] = int((~bad).sum())
        hoy = {g["event_id"] for g in games}
        rep["detalle"] = {"lineas de hoy": int(df["event_id"].isin(hoy).sum()),
                          "liquidadas": int((df["evaluated"].astype(str).str.lower() == "true").sum())}
    if not os.environ.get("ODDS_API_KEY"):
        rep["avisos"].append("The Odds API sin clave: solo se usan las lineas que guardas a mano")
    return rep


# ---------------------------------------------------------------------------
# 4. Localia
# ---------------------------------------------------------------------------

def agent_venue(games, season):
    rep = _report("localia", "historial como local / visitante")
    detalle = {}
    for g in games:
        for tid, want_home in ((g["home_espn_id"], True), (g["away_espn_id"], False)):
            team = n.team_by_espn_id(tid)
            if not team:
                continue
            try:
                recent = n.espn_recent_games(team["espn_id"], season=season, last_n=RECENT_GAMES)
            except Exception as e:
                rep["errores"].append(f"{team['abbreviation']}: {str(e)[:80]}")
                continue
            same = 0
            for x in recent:
                try:
                    comp = n.espn_competition_detail(x["id"])
                except Exception:
                    continue
                is_home = any(c.get("home_away") == "home" and str(c.get("espn_id")) == str(tid)
                              for c in comp.get("competitors", []))
                same += int(is_home == want_home)
            rep["registros"] += same
            lado = "local" if want_home else "visita"
            detalle[f"{team['abbreviation']} ({lado})"] = same
            if same < 3:
                rep["avisos"].append(f"{team['abbreviation']}: solo {same} juegos recientes de {lado} "
                                     f"(el ajuste por localia pesa menos)")
    rep["detalle"] = detalle
    return rep


# ---------------------------------------------------------------------------
# 5. Calendario
# ---------------------------------------------------------------------------

def agent_schedule(games, season):
    rep = _report("calendario", "calendario ESPN")
    detalle = {}
    for g in games:
        start = g.get("start")
        if start:
            try:
                h = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(r.ZoneInfo("America/New_York")).hour
                if not (11 <= h <= 23):
                    rep["avisos"].append(f"Juego {g['event_id']}: hora de inicio rara ({h}:00 ET)")
            except Exception:
                rep["limpiados"] += 1
        for tid in (g["home_espn_id"], g["away_espn_id"]):
            team = n.team_by_espn_id(tid)
            if not team:
                continue
            try:
                recent = n.espn_recent_games(team["espn_id"], season=season, last_n=8)
            except Exception as e:
                rep["errores"].append(f"{team['abbreviation']}: {str(e)[:80]}")
                continue
            prior = []
            for x in recent:
                try:
                    comp = n.espn_competition_detail(x["id"])
                    venue = next((c.get("espn_id") for c in comp.get("competitors", [])
                                  if c.get("home_away") == "home"), None)
                except Exception:
                    venue = None
                prior.append({"date": x.get("date"), "venue_id": int(venue) if venue else None})
            fat = r.fatigue_features(prior, start or f"{g['date']}T23:00:00+00:00", g["home_espn_id"])
            rep["registros"] += 1
            tags = []
            if fat["three_in_four"]:
                tags.append("3 en 4 noches")
            if fat["tz_shift"]:
                tags.append(f"viaje {fat['tz_shift']} h")
            if prior and prior[-1].get("date"):
                try:
                    dias = (r._to_date(start or g["date"] + "T23:00:00+00:00") - r._to_date(prior[-1]["date"])).days
                    if dias == 1:
                        tags.append("back-to-back")
                except Exception:
                    pass
            detalle[team["abbreviation"]] = ", ".join(tags) or "descansado"
    rep["detalle"] = detalle
    return rep


AGENTS = {
    "estadisticas": agent_stats,
    "lesiones": agent_injuries,
    "momios": agent_odds,
    "localia": agent_venue,
    "calendario": agent_schedule,
}


def run_agents(game_date=None, season=None, on_progress=None, max_workers=5):
    """Corre los 5 agentes EN PARALELO para los juegos de `game_date`.
    Regresa (juegos, {agente: reporte}). Al final guarda el cache una vez."""
    season = season or n.current_nba_season()
    games = n.games_on_date(game_date or date.today())
    reports = {}
    if not games:
        return games, reports
    t0 = time.time()

    def _run(name, fn):
        s = time.time()
        try:
            rep = fn(games, season)
        except Exception as e:
            rep = _report(name, "")
            rep["errores"].append(f"fallo el agente: {str(e)[:120]}")
            rep["traceback"] = traceback.format_exc()[-500:]
        rep["segundos"] = round(time.time() - s, 1)
        if rep["errores"]:
            rep["estado"] = "error" if not rep["registros"] else "parcial"
        elif rep["avisos"]:
            rep["estado"] = "avisos"
        return name, rep

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run, name, fn) for name, fn in AGENTS.items()]
        for f in as_completed(futs):
            name, rep = f.result()
            reports[name] = rep
            if on_progress:
                on_progress(name, rep, len(reports) / len(AGENTS))
    n.flush_cache()
    for rep in reports.values():
        rep["total_segundos"] = round(time.time() - t0, 1)
    return games, reports


def reports_table(reports):
    icon = {"ok": "✅", "avisos": "⚠️", "parcial": "🟠", "error": "❌"}
    rows = []
    for name in AGENTS:
        rep = reports.get(name)
        if not rep:
            continue
        rows.append({"Agente": f"{icon.get(rep['estado'], '')} {name}", "Fuente": rep["fuente"],
                     "Registros": rep["registros"], "Limpiados": rep["limpiados"],
                     "Avisos": len(rep["avisos"]), "Errores": len(rep["errores"]),
                     "Segundos": rep["segundos"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    games, reps = run_agents(on_progress=lambda nm, rep, f: print(f"  [{f:.0%}] {nm}: {rep['estado']} "
                                                                     f"({rep['segundos']}s)"))
    print(f"{len(games)} juegos")
    print(reports_table(reps).to_string(index=False))
