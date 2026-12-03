"""
Agentes de datos: UNO POR FUENTE, trabajando EN PARALELO.

Ademas: "noticias" (alertas del dia) y "rivales" (historial contra el rival).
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


# ---------------------------------------------------------------------------
# 6. Noticias
# ---------------------------------------------------------------------------

NEWS_MAX_HOURS = 36
# palabra clave (en ingles, como publica ESPN) -> alerta
NEWS_FLAGS = [
    (("ruled out", " out ", "will miss", "sidelined", "out for"), "fuera"),
    (("questionable", "doubtful", "game-time", "probable"), "en duda"),
    (("minutes restriction", "minutes limit", "limited minutes"), "minutos limitados"),
    (("rest", "load management", "day off"), "descanso"),
    (("starting", "will start", "start in place", "lineup"), "titular/alineacion"),
    (("return", "back from", "cleared", "available"), "regresa"),
    (("trade", "traded", "acquire", "waive", "sign"), "movimiento de roster"),
    (("suspend",), "suspendido"),
]


def _news_flags(text):
    t = f" {text.lower()} "
    return [flag for words, flag in NEWS_FLAGS if any(w in t for w in words)]


def agent_news(games, season):
    """Noticias del dia de los equipos que juegan (ESPN). Marca las que hablan
    de bajas, dudas, descanso, restriccion de minutos, titulares, regresos,
    traspasos o suspensiones. Limpia duplicados y noticias viejas."""
    rep = _report("noticias", "ESPN noticias (liga y equipos)")
    teams = _teams_of(games)
    abbr = {tid: t["abbreviation"] for tid, t in teams.items()}
    articles, seen = [], set()
    urls = [f"{n.ESPN_BASE}/news"] + [f"{n.ESPN_BASE}/news?team={tid}" for tid in teams]
    for url in urls:
        try:
            data = n.get_json(url, params={"limit": 50})
        except Exception as e:
            rep["errores"].append(f"{url.split('/')[-1]}: {str(e)[:60]}")
            continue
        for a in data.get("articles", []):
            aid = str(a.get("id") or a.get("headline"))
            if aid in seen:
                rep["limpiados"] += 1
                continue
            seen.add(aid)
            articles.append(a)
    now = datetime.now().astimezone()
    out = []
    for a in articles:
        pub = a.get("published") or a.get("lastModified") or ""
        try:
            age_h = (now - datetime.fromisoformat(pub.replace("Z", "+00:00"))).total_seconds() / 3600
        except Exception:
            age_h = None
        if age_h is not None and age_h > NEWS_MAX_HOURS:
            rep["limpiados"] += 1  # vieja
            continue
        team_ids = {str(c.get("teamId") or (c.get("team") or {}).get("id")) for c in a.get("categories", [])
                    if c.get("type") == "team"}
        hit = [abbr[t] for t in team_ids if t in abbr]
        if not hit:
            continue
        text = f"{a.get('headline', '')} {a.get('description', '')}"
        out.append({"equipo": "/".join(sorted(hit)), "titular": a.get("headline", ""),
                    "alertas": _news_flags(text), "publicado": pub,
                    "link": ((a.get("links") or {}).get("web") or {}).get("href", "")})
    out.sort(key=lambda x: (not x["alertas"], x["publicado"]), reverse=False)
    rep["noticias"] = out
    rep["registros"] = len(out)
    importantes = [x for x in out if x["alertas"]]
    rep["detalle"] = {"noticias de hoy": len(out), "con alerta": len(importantes)}
    for x in importantes[:15]:
        rep["avisos"].append(f"{x['equipo']}: {x['titular']} ({', '.join(x['alertas'])})")
    return rep


# ---------------------------------------------------------------------------
# 7. Rivales (historial contra el equipo de hoy)
# ---------------------------------------------------------------------------

H2H_STATS = ("points", "rebounds", "assists")


def _player_lines(event_id, team_id):
    out = {}
    try:
        roster = n.espn_game_roster(event_id, team_id)
    except Exception:
        return out
    for e in roster or []:
        if e.get("did_not_play"):
            continue
        try:
            st_ = n.espn_player_game_stats(event_id, team_id, e["player_id"])
        except Exception:
            continue
        if st_ and st_.get("minutes"):
            out[str(e["player_id"])] = {"name": e.get("name"), **{k: st_.get(k) for k in H2H_STATS}}
    return out


def agent_rivals(games, season):
    """Como le ha ido a cada jugador CONTRA el rival de hoy (esta temporada y
    la anterior) comparado con su promedio reciente. Solo informativo: con
    2-4 juegos por temporada es poca muestra, se muestra con su numero de
    juegos para que se tome con cuidado."""
    rep = _report("rivales", "ESPN: juegos previos contra el rival de hoy")
    players = {}
    for g in games:
        for tid, oid in ((g["home_espn_id"], g["away_espn_id"]), (g["away_espn_id"], g["home_espn_id"])):
            team = n.team_by_espn_id(tid)
            if not team:
                continue
            h2h_games = []
            for s_ in (season - 1, season):
                try:
                    played = n.espn_played_games(team["espn_id"], season=s_)
                except Exception as e:
                    rep["errores"].append(f"{team['abbreviation']} {s_}: {str(e)[:60]}")
                    continue
                h2h_games += [x for x in played if str(x.get("opponent_espn_id")) == str(oid)]
            try:
                base_games = n.espn_recent_games(team["espn_id"], season=season, last_n=RECENT_GAMES)
            except Exception:
                base_games = []
            base = {}
            for x in base_games:
                for pid, line in _player_lines(x["id"], team["espn_id"]).items():
                    base.setdefault(pid, []).append(line)
            vs = {}
            for x in h2h_games:
                for pid, line in _player_lines(x["id"], team["espn_id"]).items():
                    vs.setdefault(pid, []).append(line)
            for pid, lines in vs.items():
                if pid not in base:  # ya no esta en el equipo / no juega
                    continue
                info = {"name": lines[0]["name"], "team": team["abbreviation"], "n": len(lines)}
                for k in H2H_STATS:
                    vals = [l[k] for l in lines if l.get(k) is not None]
                    bvals = [l[k] for l in base[pid] if l.get(k) is not None]
                    info[k] = round(statistics.mean(vals), 1) if vals else None
                    info[f"base_{k}"] = round(statistics.mean(bvals), 1) if bvals else None
                players[pid] = info
                rep["registros"] += 1
    rep["jugadores"] = players
    # Detalle: los cambios mas grandes en puntos con 2+ juegos
    top = sorted((p for p in players.values() if p["n"] >= 2 and p["points"] is not None
                  and p["base_points"] is not None),
                 key=lambda p: abs(p["points"] - p["base_points"]), reverse=True)[:10]
    rep["detalle"] = {f"{p['name']} ({p['team']})": f"{p['points']} pts vs este rival en {p['n']} juegos "
                                                     f"(su promedio {p['base_points']})" for p in top}
    return rep


AGENTS = {
    "estadisticas": agent_stats,
    "lesiones": agent_injuries,
    "momios": agent_odds,
    "localia": agent_venue,
    "calendario": agent_schedule,
    "noticias": agent_news,
    "rivales": agent_rivals,
}


def run_agents(game_date=None, season=None, on_progress=None, max_workers=7):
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
