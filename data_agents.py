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
import re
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
    rep["detalle"] = {}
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
        rep["detalle"].update({"lineas de hoy": int(df["event_id"].isin(hoy).sum()),
                               "liquidadas": int((df["evaluated"].astype(str).str.lower() == "true").sum())})
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        rep["avisos"].append("The Odds API sin clave: solo se usan las lineas que guardas a mano")
        return rep
    # Lineas del MERCADO (varias casas) para los juegos de hoy: consenso
    # (mediana) de total, spread del local y probabilidad sin el margen de
    # la casa. 1 consulta trae todos los juegos (cuesta 3 creditos).
    try:
        import requests
        resp = requests.get("https://api.the-odds-api.com/v4/sports/basketball_nba/odds",
                            params={"regions": "us", "markets": "h2h,spreads,totals", "oddsFormat": "american",
                                    "apiKey": key}, timeout=20)
        if resp.status_code != 200:
            rep["errores"].append(f"The Odds API respondio {resp.status_code}: {resp.text[:80]}")
            return rep
        events = resp.json()
        rep["detalle"]["consultas restantes del mes"] = resp.headers.get("x-requests-remaining")
    except Exception as e:
        rep["errores"].append(f"The Odds API: {str(e)[:80]}")
        return rep
    mercado = market_consensus(events, games)
    rep["mercado"] = mercado
    rep["registros"] += len(mercado)
    for eid, m in mercado.items():
        rep["detalle"][m["juego"]] = (f"total {m['total']}, spread local {m['spread_local']:+}, "
                                      f"local gana {m['prob_local']:.0%} ({m['casas']} casas)")
    return rep


def _team_by_name(name):
    name = (name or "").lower()
    for t in n.TEAMS:
        nick = t["full_name"].lower().split()[-1]
        if t["full_name"].lower() == name or name.endswith(nick):
            return t
    return None


def market_consensus(events, games):
    """Mediana de varias casas: total, spread del local y probabilidad de que
    gane el local (sin el margen de la casa). {event_id_espn: {...}}"""
    by_pair = {(str(g["home_espn_id"]), str(g["away_espn_id"])): g["event_id"] for g in games}
    out = {}
    for ev in events:
        h, a = _team_by_name(ev.get("home_team")), _team_by_name(ev.get("away_team"))
        if not h or not a:
            continue
        eid = by_pair.get((str(h["espn_id"]), str(a["espn_id"])))
        if not eid:
            continue
        totals, spreads, probs = [], [], []
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                oc = mk.get("outcomes", [])
                if mk.get("key") == "totals":
                    pts = [o.get("point") for o in oc if o.get("name") == "Over" and o.get("point") is not None]
                    totals += pts
                elif mk.get("key") == "spreads":
                    spreads += [o["point"] for o in oc if _team_by_name(o.get("name")) is h and "point" in o]
                elif mk.get("key") == "h2h" and len(oc) == 2:
                    imp = {}
                    for o in oc:
                        pr = o.get("price")
                        if pr is None:
                            continue
                        imp[o.get("name")] = 100 / (pr + 100) if pr > 0 else -pr / (-pr + 100)
                    hn = next((k for k in imp if _team_by_name(k) is h), None)
                    if hn and len(imp) == 2:
                        probs.append(imp[hn] / sum(imp.values()))
        if not (totals or spreads or probs):
            continue
        out[eid] = {"juego": f"{a['abbreviation']} @ {h['abbreviation']}",
                    "total": statistics.median(totals) if totals else None,
                    "spread_local": statistics.median(spreads) if spreads else 0,
                    "prob_local": statistics.median(probs) if probs else 0.5,
                    "casas": len(ev.get("bookmakers", []))}
    return out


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


# ---------------------------------------------------------------------------
# 8. Reporte OFICIAL de lesiones de la NBA (PDF)
# ---------------------------------------------------------------------------

import threading as _threading
_OFFICIAL_LOCK = _threading.Lock()
NBA_INJ_BASE = "https://ak-static.cms.nba.com/referee/injury/"
OFFICIAL_STATUSES = ("Out", "Questionable", "Doubtful", "Probable", "Available")
_INJ_ROW = re.compile(r"([A-Z][A-Za-z'\.\- ]+?), ([A-Z][A-Za-z'\.\- ]+?)\s+(" + "|".join(OFFICIAL_STATUSES)
                      + r")\b\s*(.*)$")


def _http_get(url, headers=None, timeout=20):
    import requests
    n._wait_global_slot()
    return requests.get(url, headers={**n.HEADERS, **(headers or {})}, timeout=timeout)


def official_report_urls(now_et, hours_back=8):
    """Nombres posibles del PDF mas reciente (la NBA lo publica cada 15 min
    o cada hora segun la temporada), del mas nuevo al mas viejo."""
    from datetime import timedelta
    t = now_et.replace(minute=(now_et.minute // 15) * 15, second=0, microsecond=0)
    out = []
    for _ in range(hours_back * 4):
        h12 = t.hour % 12 or 12
        ampm = "AM" if t.hour < 12 else "PM"
        d = t.strftime("%Y-%m-%d")
        out.append(f"{NBA_INJ_BASE}Injury-Report_{d}_{h12:02d}_{t.minute:02d}{ampm}.pdf")
        if t.minute == 0:
            out.append(f"{NBA_INJ_BASE}Injury-Report_{d}_{h12:02d}{ampm}.pdf")
        t -= timedelta(minutes=15)
    return out


def parse_official_report(text):
    """Texto del PDF -> {espn_id: [lesion]} (sin los 'Available')."""
    by_team, current = {}, None
    names = sorted(((t["full_name"], str(t["espn_id"])) for t in n.TEAMS), key=lambda x: -len(x[0]))
    for raw in (text or "").splitlines():
        line = raw.strip()
        for full, tid in names:
            if full in line:
                current = tid
                line = line.split(full, 1)[1].strip()
                break
        m = _INJ_ROW.search(line)
        if not m or current is None:
            continue
        last, first, status, reason = m.groups()
        if status == "Available":
            continue
        by_team.setdefault(current, []).append({
            "name": f"{first.strip()} {last.strip()}", "status": status, "detail": reason.strip()[:80],
            "return_date": "", "athlete_id": ""})
    return by_team


def agent_official_injuries(games, season):
    rep = _report("lesiones_oficial", "NBA: reporte oficial de lesiones (PDF)")
    try:
        import io
        import pdfplumber
    except Exception as e:
        rep["errores"].append(f"falta pdfplumber: {e}")
        return rep
    now_et = datetime.now(r.ZoneInfo("America/New_York"))
    pdf_bytes, url_ok = None, None
    for url in official_report_urls(now_et):
        try:
            resp = _http_get(url, timeout=15)
        except Exception:
            continue
        if resp.status_code == 200 and resp.content[:4] == b"%PDF":
            pdf_bytes, url_ok = resp.content, url
            break
        if resp.status_code == 403:
            rep["errores"].append("NBA bloqueo la descarga del reporte (403)")
            return rep
    if not pdf_bytes:
        rep["errores"].append("no se encontro el reporte oficial de las ultimas 8 horas")
        return rep
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    by_team = parse_official_report(text)
    hoy = set(_teams_of(games))
    with _OFFICIAL_LOCK:  # el agente de alineaciones escribe en la misma lista
        for tid in list(n.OFFICIAL_INJURIES):
            n.OFFICIAL_INJURIES[tid] = [i for i in n.OFFICIAL_INJURIES[tid] if "alineacion" in i.get("detail", "")]
        for tid, injs in by_team.items():
            cur = n.OFFICIAL_INJURIES.setdefault(tid, [])
            known = {i["name"].lower() for i in cur}
            cur.extend(i for i in injs if i["name"].lower() not in known)
    for tid, injs in by_team.items():
        if tid in hoy:
            rep["registros"] += len(injs)
    rep["detalle"] = {"reporte": url_ok.rsplit("/", 1)[-1],
                      **{n.team_by_espn_id(t)["abbreviation"]: ", ".join(f"{i['name']} ({i['status']})" for i in v)
                         for t, v in by_team.items() if t in hoy}}
    return rep


# ---------------------------------------------------------------------------
# 9. Alineaciones (NBA.com: titulares esperados / confirmados)
# ---------------------------------------------------------------------------

# Por si alguna fuente usa la abreviatura corta de ESPN
ESPN_SHORT_TO_NBA = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
NBA_HEADERS = {"Referer": "https://www.nba.com/", "Origin": "https://www.nba.com", "Accept": "application/json"}


def _espn_team_from_nba_abbr(abbr):
    a = ESPN_SHORT_TO_NBA.get(abbr, abbr)
    return next((t for t in n.TEAMS if t["abbreviation"] == a), None)


def agent_lineups(games, season):
    """Titulares de cada equipo segun NBA.com ('Expected' o 'Confirmed', unos
    30 min antes del juego). Si la alineacion esta CONFIRMADA y un jugador
    aparece inactivo, se cuenta como FUERA en todos los calculos."""
    rep = _report("alineaciones", "NBA.com: alineaciones del dia")
    d = (games[0]["date"] if games else date.today().isoformat()).replace("-", "")
    url = f"https://stats.nba.com/js/data/leaders/00_daily_lineups_{d}.json"
    try:
        resp = _http_get(url, headers=NBA_HEADERS, timeout=15)
        if resp.status_code != 200:
            rep["errores"].append(f"NBA.com respondio {resp.status_code}")
            return rep
        data = resp.json()
    except Exception as e:
        rep["errores"].append(f"no se pudo leer: {str(e)[:80]}")
        return rep
    detalle = {}
    for gm in data.get("games", []):
        for side in ("homeTeam", "awayTeam"):
            tm = gm.get(side) or {}
            team = _espn_team_from_nba_abbr(tm.get("teamAbbreviation", ""))
            if not team:
                continue
            players = tm.get("players") or []
            starters = [f"{p.get('firstName', '')} {p.get('lastName', '')}".strip() for p in players
                        if p.get("position")]
            status = next((p.get("lineupStatus") for p in players if p.get("lineupStatus")), "")
            inactive = [f"{p.get('firstName', '')} {p.get('lastName', '')}".strip() for p in players
                        if str(p.get("rosterStatus", "")).lower() == "inactive"]
            if status.lower() == "confirmed":
                extra = [{"name": nm, "status": "Out", "detail": "inactivo (alineacion confirmada)",
                          "return_date": "", "athlete_id": ""} for nm in inactive]
                with _OFFICIAL_LOCK:
                    cur = n.OFFICIAL_INJURIES.setdefault(str(team["espn_id"]), [])
                    known = {i["name"].lower() for i in cur}
                    cur.extend(x for x in extra if x["name"].lower() not in known)
            rep["registros"] += len(starters)
            detalle[team["abbreviation"]] = f"{status or 'sin estado'}: {', '.join(starters) or '-'}"
    if not detalle:
        rep["avisos"].append("NBA.com aun no publica alineaciones de hoy (salen unas horas antes)")
    rep["detalle"] = detalle
    return rep


# ---------------------------------------------------------------------------
# 10. Estadisticas avanzadas de jugador (NBA.com tracking)
# ---------------------------------------------------------------------------

ADVANCED = {}  # nombre en minusculas -> {"asist_potenciales": x, "oport_rebote": y}


def _nba_stats(measure, season):
    s_ = f"{season - 1}-{str(season)[-2:]}"
    url = ("https://stats.nba.com/stats/leaguedashptstats?LastNGames=10&LeagueID=00&PerMode=PerGame"
           f"&PlayerOrTeam=Player&PtMeasureType={measure}&Season={s_}&SeasonType=Regular%20Season"
           "&Month=0&OpponentTeamID=0&PORound=0&TeamID=0")
    resp = _http_get(url, headers={**NBA_HEADERS, "x-nba-stats-origin": "stats", "x-nba-stats-token": "true"},
                     timeout=20)
    resp.raise_for_status()
    rs = resp.json()["resultSets"][0]
    return [dict(zip(rs["headers"], row)) for row in rs["rowSet"]]


def agent_advanced(games, season):
    """Asistencias potenciales y oportunidades de rebote (ultimos 10 juegos):
    dicen cuanto 'genera' un jugador aunque el tiro no entre. Solo
    informativo en cada pick. NBA.com suele bloquear servidores en la nube:
    si pasa, el agente lo reporta y no afecta nada mas."""
    rep = _report("avanzadas", "NBA.com: tracking (asist. potenciales, oport. de rebote)")
    for measure, col, key in (("Passing", "POTENTIAL_AST", "asist_potenciales"),
                              ("Rebounding", "REB_CHANCES", "oport_rebote")):
        try:
            rows = _nba_stats(measure, season)
        except Exception as e:
            rep["errores"].append(f"{measure}: {str(e)[:80]}")
            continue
        for row in rows:
            name = str(row.get("PLAYER_NAME", "")).lower()
            val = row.get(col)
            if not name or val is None:
                rep["limpiados"] += 1
                continue
            ADVANCED.setdefault(name, {})[key] = round(float(val), 1)
            rep["registros"] += 1
    rep["jugadores"] = dict(ADVANCED)
    return rep


# ---------------------------------------------------------------------------
# 11. Arbitros del dia
# ---------------------------------------------------------------------------

def agent_referees(games, season):
    """Cuadrilla de arbitros de cada juego (official.nba.com, se publica en
    la manana). Informativo: aun no hay historial de tendencias por arbitro."""
    rep = _report("arbitros", "official.nba.com: asignaciones")
    try:
        resp = _http_get("https://official.nba.com/referee-assignments/", timeout=20)
        if resp.status_code != 200:
            rep["errores"].append(f"respondio {resp.status_code}")
            return rep
        html = resp.text
    except Exception as e:
        rep["errores"].append(str(e)[:80])
        return rep
    detalle = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I):
        cells = [re.sub(r"<[^>]+>", " ", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S | re.I)]
        cells = [re.sub(r"\s+", " ", c).strip() for c in cells]
        if len(cells) >= 4 and "@" in cells[0]:
            detalle[cells[0]] = ", ".join(c for c in cells[1:4] if c)
            rep["registros"] += 1
    if not detalle:
        rep["avisos"].append("aun no se publican los arbitros de hoy (salen en la manana)")
    rep["detalle"] = detalle
    return rep


# ---------------------------------------------------------------------------
# 12. Auditor: revisa como va el sistema y avisa si algo empeora
# ---------------------------------------------------------------------------

AUDIT_DAYS = 14


def agent_auditor(games, season):
    """Revisa cada dia: (1) que los modelos sigan ganandole a la formula
    simple y no empeoren respecto a la ultima semana; (2) el record real de
    tus apuestas y lineas guardadas por categoria. Las categorias que fallan
    quedan EN ALERTA (la app lo muestra junto a esos picks)."""
    import lines_track as lt
    rep = _report("auditor", "metricas nocturnas + tus resultados reales")
    alerta = set()
    detalle = {}
    # 1) Modelos de props: modelo vs formula y tendencia
    try:
        h = pd.read_csv(os.path.join(APP_DIR, "training_history_props.csv"))
        last = h.iloc[-1]
        for k in ("points", "rebounds", "assists"):
            m, b = last.get(f"mae_{k}"), last.get(f"mae_{k}_baseline")
            if pd.notna(m) and pd.notna(b):
                detalle[f"modelo {k}"] = f"error {m:.2f} vs formula {b:.2f}"
                if m > b:
                    alerta.add(k)
                    rep["avisos"].append(f"{k}: el modelo ya no le gana a la formula simple")
            prev = h[f"mae_{k}"].iloc[-8:-1] if f"mae_{k}" in h else pd.Series(dtype=float)
            if len(prev) >= 3 and pd.notna(m) and m > prev.mean() * 1.05:
                alerta.add(k)
                rep["avisos"].append(f"{k}: el error subio {m / prev.mean() - 1:.0%} vs la ultima semana")
        rep["registros"] += 1
    except Exception as e:
        rep["errores"].append(f"historial de props: {str(e)[:60]}")
    # 2) Tus apuestas de props (ultimos 14 dias)
    try:
        b_ = pd.read_csv(os.path.join(APP_DIR, "props_bets_log.csv"))
        b_ = b_[b_["evaluated"].astype(str).str.lower() == "true"]
        b_ = b_[pd.to_datetime(b_["logged_at"], errors="coerce") >= pd.Timestamp.now() - pd.Timedelta(days=AUDIT_DAYS)]
        for k, g in b_[b_["result"].isin(["W", "L"])].groupby("stat"):
            acc = (g["result"] == "W").mean()
            detalle[f"tus apuestas {k}"] = f"{(g['result'] == 'W').sum()}-{(g['result'] == 'L').sum()} ({acc:.0%})"
            if len(g) >= 20 and acc < 0.5:
                alerta.add(k)
                rep["avisos"].append(f"{k}: tus apuestas van {acc:.0%} en {len(g)} (ultimos {AUDIT_DAYS} dias)")
            rep["registros"] += len(g)
    except Exception:
        pass
    # 3) Lineas reales de la casa
    try:
        ldf = pd.read_csv(os.path.join(APP_DIR, lt.LINES_PATH), dtype=str)
        estado, n_, acc = lt.quarter_status(ldf)
        detalle["1Q/2Q vs lineas reales"] = f"{estado} ({n_} lineas" + (f", {acc:.0%})" if acc is not None else ")")
        if estado == "sin_ventaja":
            alerta.add("q1q2")
    except Exception:
        pass
    rep["categorias_en_alerta"] = sorted(alerta)
    rep["detalle"] = detalle
    return rep


AGENTS = {
    "estadisticas": agent_stats,
    "lesiones": agent_injuries,
    "momios": agent_odds,
    "localia": agent_venue,
    "calendario": agent_schedule,
    "noticias": agent_news,
    "rivales": agent_rivals,
    "lesiones_oficial": agent_official_injuries,
    "alineaciones": agent_lineups,
    "avanzadas": agent_advanced,
    "arbitros": agent_referees,
    "auditor": agent_auditor,
}


def run_agents(game_date=None, season=None, on_progress=None, max_workers=6):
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
