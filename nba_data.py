"""
Capa de acceso a datos de NBA. stats.nba.com esta bloqueado a nivel de red
para este usuario (confirmado con ERR_CONNECTION_RESET incluso en un
navegador normal, no es bot-detection) - este modulo usa dos fuentes
alternas, ambas verificadas con datos reales:

  - ESPN (site.api.espn.com, sports.core.api.espn.com): boxscores completos
    por equipo y jugador, calendario, marcador por cuarto, lesionados. De
    aqui se CALCULAN las metricas avanzadas (OffRtg/DefRtg/Pace/eFG%/TS%/
    Four Factors) con las formulas estandar de Dean Oliver - son formulas
    publicas, no un invento propio.
  - pbpstats.com (api.pbpstats.com): On/Off Net Rating por jugador (para
    medir impacto de lesionados) y datos de tiro por zona, derivados de las
    jugadas oficiales de la NBA por un proyecto independiente.

Lo que NINGUNA fuente publica tiene (solo existe en el tracking de video
propietario de la NBA/Second Spectrum): Screen Assists, Deflection Rate,
Box-Outs, Loose Balls, Box Creation exacto. Se omiten del reporte en vez de
inventarlos.
"""

import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_CORE_BASE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
PBP_BASE = "https://api.pbpstats.com"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}

# ---------------------------------------------------------------------------
# Cache en disco de resumenes de juegos YA jugados - un juego terminado
# nunca cambia, asi que se guarda para siempre. Esto es lo que de verdad
# evita disparar el limite de solicitudes de ESPN: distintos reportes
# comparten muchos de los mismos juegos recientes entre si (ej. el ultimo
# juego de los Lakers aparece en CUALQUIER reporte que incluya a los
# Lakers), asi que con el tiempo la gran mayoria de las solicitudes de un
# reporte nuevo ya estan en cache y no vuelven a pedirse.
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
_SUMMARY_CACHE_PATH = os.path.join(_CACHE_DIR, "game_summaries.json")
_summary_cache = None
_cache_dirty = False


# El cache se guarda en VARIOS archivos (cache/summaries/part_XX.json):
# un solo archivo paso los 100 MB que GitHub permite y se rechazo el
# guardado de todo un reentrenamiento. Cada llave va a un archivo fijo
# segun su hash, asi cada archivo se queda chico (~1/16 del total).
_SHARD_DIR = os.path.join(_CACHE_DIR, "summaries")
# En la app de Streamlit el cache NUEVO se escribe en una carpeta aparte, NO
# versionada (cache_local/): si la app modificaba cache/summaries/, Streamlit
# Cloud ya no podia actualizarse con el codigo nuevo de GitHub (cambios
# locales en archivos que el reentrenamiento nocturno tambien modifica) y se
# quedaba en la version vieja. GitHub Actions sigue escribiendo en el repo.
_LOCAL_SHARD_DIR = os.path.join(os.path.dirname(_CACHE_DIR), "cache_local", "summaries")


def _write_dir():
    return _LOCAL_SHARD_DIR if os.environ.get("NBA_CACHE_WRITE_LOCAL") else _SHARD_DIR
N_SHARDS = 16


import threading as _threading
_FLUSH_LOCK = _threading.Lock()


def _shard_of(key):
    import zlib
    return zlib.crc32(key.encode("utf-8")) % N_SHARDS


def _shard_path(i, base=None):
    return os.path.join(base or _SHARD_DIR, f"part_{i:02d}.json")


def _load_summary_cache():
    global _summary_cache, _cache_dirty
    if _summary_cache is None:
        cache = {}
        dirs = [_SHARD_DIR] + ([_LOCAL_SHARD_DIR] if _write_dir() != _SHARD_DIR else [])
        for base in dirs:  # repo primero; lo local (mas nuevo) encima
            for i in range(N_SHARDS):
                p = _shard_path(i, base)
                if os.path.exists(p):
                    try:
                        with open(p, "r", encoding="utf-8") as f:
                            cache.update(json.load(f))
                    except Exception:
                        pass
        # Migracion: el archivo unico viejo se lee una vez y se reparte
        if os.path.exists(_SUMMARY_CACHE_PATH):
            try:
                with open(_SUMMARY_CACHE_PATH, "r", encoding="utf-8") as f:
                    old = json.load(f)
                for k, v in old.items():
                    cache.setdefault(k, v)
                _cache_dirty = True
            except Exception:
                pass
        _summary_cache = cache
    return _summary_cache


def flush_cache():
    """Guarda a disco el cache (repartido en N_SHARDS archivos). Se llama al
    final de cada etapa, no en cada request."""
    global _cache_dirty
    if not _cache_dirty or _summary_cache is None:
        return
    import threading
    os.makedirs(_write_dir(), exist_ok=True)
    # Varias pestanas de la app pueden descargar y guardar al mismo tiempo
    # (cada una es un hilo del mismo proceso): se copia el cache de golpe
    # (atomico) antes de recorrerlo, y cada guardado usa su propio archivo
    # temporal - asi no truena con "dictionary changed size during iteration"
    # ni se pisan los archivos.
    with _FLUSH_LOCK:
        snapshot = _summary_cache.copy()
        shards = [{} for _ in range(N_SHARDS)]
        for k, v in snapshot.items():
            shards[_shard_of(k)][k] = v
        _write_shards(shards)
    if os.path.exists(_SUMMARY_CACHE_PATH) and _write_dir() == _SHARD_DIR:
        try:
            os.remove(_SUMMARY_CACHE_PATH)
        except OSError:
            pass
    _cache_dirty = False


def _write_shards(shards):
    import threading
    for i, part in enumerate(shards):
        tmp = _shard_path(i, _write_dir()) + f".{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(part, f, sort_keys=True, separators=(",", ":"))  # orden fijo = diffs chicos
        os.replace(tmp, _shard_path(i, _write_dir()))


def get_json(url, params=None, retries=3, timeout=25, min_interval=0.3):
    """GET con reintentos - mismo patron que apuestas_mlb/mlb_first_inning_report.py:
    con muchas llamadas seguidas, un solo timeout no debe tumbar toda una
    corrida.

    Diferencia importante con MLB: 403/429 (limite de solicitudes) NO se
    reintenta - reintentar un rechazo por limite de solicitudes no lo
    arregla, solo hace que un reporte que falla tarde varios MINUTOS en vez
    de fallar rapido en segundos (nos paso probando este mismo codigo).
    Tambien se espera un mínimo entre llamadas para no disparar ese limite
    en primer lugar durante un reporte normal (~20-40 requests)."""
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=timeout)
            if r.status_code in (403, 429):
                raise requests.exceptions.HTTPError(
                    f"{r.status_code} - limite de solicitudes o bloqueo (no se reintenta)", response=r)
            r.raise_for_status()
            time.sleep(min_interval)
            return r.json()
        except requests.exceptions.HTTPError as e:
            # 403/429 = limite de ESPN; 404 = el recurso no existe (ej. stats de
            # un jugador inactivo) - reintentar ninguno de los dos sirve, solo
            # tira ~6 s por llamada.
            if e.response is not None and e.response.status_code in (403, 404, 429):
                raise
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise last_err


def current_nba_season():
    """Anio de temporada que espera ESPN/pbpstats: la NBA arranca en
    octubre - antes de eso, 'la temporada actual' sigue siendo la que
    termino en la primavera de este mismo anio calendario."""
    d = date.today()
    year = d.year + 1 if d.month >= 10 else d.year
    return year


def season_label(season_end_year=None):
    """Convierte el anio en que TERMINA la temporada (ej. 2025) al formato
    'YYYY-YY' que usa pbpstats (ej. '2024-25')."""
    y = (season_end_year or current_nba_season()) - 1
    return f"{y}-{str(y + 1)[2:]}"


# ---------------------------------------------------------------------------
# Equipos (lista estatica - los IDs coinciden entre ESPN y pbpstats/stats.nba)
# ---------------------------------------------------------------------------

TEAMS = [
    {"nba_id": 1610612737, "espn_id": 1, "full_name": "Atlanta Hawks", "abbreviation": "ATL"},
    {"nba_id": 1610612738, "espn_id": 2, "full_name": "Boston Celtics", "abbreviation": "BOS"},
    {"nba_id": 1610612751, "espn_id": 17, "full_name": "Brooklyn Nets", "abbreviation": "BKN"},
    {"nba_id": 1610612766, "espn_id": 30, "full_name": "Charlotte Hornets", "abbreviation": "CHA"},
    {"nba_id": 1610612741, "espn_id": 4, "full_name": "Chicago Bulls", "abbreviation": "CHI"},
    {"nba_id": 1610612739, "espn_id": 5, "full_name": "Cleveland Cavaliers", "abbreviation": "CLE"},
    {"nba_id": 1610612742, "espn_id": 6, "full_name": "Dallas Mavericks", "abbreviation": "DAL"},
    {"nba_id": 1610612743, "espn_id": 7, "full_name": "Denver Nuggets", "abbreviation": "DEN"},
    {"nba_id": 1610612765, "espn_id": 8, "full_name": "Detroit Pistons", "abbreviation": "DET"},
    {"nba_id": 1610612744, "espn_id": 9, "full_name": "Golden State Warriors", "abbreviation": "GSW"},
    {"nba_id": 1610612745, "espn_id": 10, "full_name": "Houston Rockets", "abbreviation": "HOU"},
    {"nba_id": 1610612754, "espn_id": 11, "full_name": "Indiana Pacers", "abbreviation": "IND"},
    {"nba_id": 1610612746, "espn_id": 12, "full_name": "LA Clippers", "abbreviation": "LAC"},
    {"nba_id": 1610612747, "espn_id": 13, "full_name": "Los Angeles Lakers", "abbreviation": "LAL"},
    {"nba_id": 1610612763, "espn_id": 29, "full_name": "Memphis Grizzlies", "abbreviation": "MEM"},
    {"nba_id": 1610612748, "espn_id": 14, "full_name": "Miami Heat", "abbreviation": "MIA"},
    {"nba_id": 1610612749, "espn_id": 15, "full_name": "Milwaukee Bucks", "abbreviation": "MIL"},
    {"nba_id": 1610612750, "espn_id": 16, "full_name": "Minnesota Timberwolves", "abbreviation": "MIN"},
    {"nba_id": 1610612740, "espn_id": 3, "full_name": "New Orleans Pelicans", "abbreviation": "NOP"},
    {"nba_id": 1610612752, "espn_id": 18, "full_name": "New York Knicks", "abbreviation": "NYK"},
    {"nba_id": 1610612760, "espn_id": 25, "full_name": "Oklahoma City Thunder", "abbreviation": "OKC"},
    {"nba_id": 1610612753, "espn_id": 19, "full_name": "Orlando Magic", "abbreviation": "ORL"},
    {"nba_id": 1610612755, "espn_id": 20, "full_name": "Philadelphia 76ers", "abbreviation": "PHI"},
    {"nba_id": 1610612756, "espn_id": 21, "full_name": "Phoenix Suns", "abbreviation": "PHX"},
    {"nba_id": 1610612757, "espn_id": 22, "full_name": "Portland Trail Blazers", "abbreviation": "POR"},
    {"nba_id": 1610612758, "espn_id": 23, "full_name": "Sacramento Kings", "abbreviation": "SAC"},
    {"nba_id": 1610612759, "espn_id": 24, "full_name": "San Antonio Spurs", "abbreviation": "SAS"},
    {"nba_id": 1610612761, "espn_id": 28, "full_name": "Toronto Raptors", "abbreviation": "TOR"},
    {"nba_id": 1610612762, "espn_id": 26, "full_name": "Utah Jazz", "abbreviation": "UTA"},
    {"nba_id": 1610612764, "espn_id": 27, "full_name": "Washington Wizards", "abbreviation": "WAS"},
]


def resolve_team(query):
    q = query.strip().lower()
    for t in TEAMS:
        if q == t["full_name"].lower() or q == t["abbreviation"].lower():
            return t
    for t in TEAMS:
        if q == t["full_name"].lower().split()[-1]:
            return t
    for t in TEAMS:
        if q in t["full_name"].lower():
            return t
    raise ValueError(f"No encontre un equipo de NBA que coincida con '{query}'")


# ---------------------------------------------------------------------------
# ESPN: calendario, boxscores, jugadores, lesionados
# ---------------------------------------------------------------------------

def espn_team_event_ids(espn_team_id, season=None):
    """IDs de todos los juegos (regular season) de un equipo en una
    temporada, en orden cronologico. Usa la API 'core' de ESPN (temporada
    en la URL) porque la API 'site' con ?season= en query string regresa
    403 para temporadas que no sean la actual - la 'core' si acepta
    temporadas pasadas, util para practicar antes de que arranque la
    temporada nueva."""
    import re
    data = get_json(
        f"{ESPN_CORE_BASE}/seasons/{season or current_nba_season()}/types/2/teams/{espn_team_id}/events",
        params={"limit": 100},
    )
    ids = []
    for item in data.get("items", []):
        m = re.search(r"/events/(\d+)", item.get("$ref", ""))
        if m:
            ids.append(m.group(1))
    return ids


def espn_completed_event_ids_current(espn_team_id):
    """IDs de los juegos YA TERMINADOS de la temporada actual, en orden
    cronologico, con UNA llamada al calendario del equipo (API 'site', la
    misma de find_next_matchup). espn_team_event_ids trae el calendario
    COMPLETO (82 juegos, incluidos los de abril que aun no se juegan) - al
    tomar "los ultimos N" de esa lista salian juegos futuros: lento (una
    llamada por cada uno) y ademas sin juegos de esta temporada."""
    data = get_json(f"{ESPN_BASE}/teams/{espn_team_id}/schedule")
    done = []
    for e in data.get("events", []):
        comp = (e.get("competitions") or [{}])[0]
        if ((comp.get("status") or {}).get("type") or {}).get("completed"):
            done.append((e.get("date") or "", str(e["id"])))
    return [eid for _, eid in sorted(done)]


def espn_played_games(espn_team_id, season=None, last_n=None, request_delay=0.6):
    """Lista de los ultimos N juegos YA jugados de un equipo (id, fecha,
    rival) - usa el API 'core' (ver espn_competition_detail), que no esta
    bloqueado a diferencia del 'site' (site.api.espn.com/summary, el que se
    usaba antes y empezo a dar 403 incluso desde una red residencial normal
    despues de varias pruebas seguidas)."""
    ids = None
    if (season or current_nba_season()) == current_nba_season():
        try:
            ids = espn_completed_event_ids_current(espn_team_id)
        except Exception as e:
            print(f"  calendario del equipo fallo ({e}) - uso la lista completa", file=sys.stderr)
    if ids is None:
        ids = espn_team_event_ids(espn_team_id, season=season)
    ids_to_check = ids[-(last_n * 2):] if last_n else ids  # margen por si algun juego no cargo bien
    games = []
    fallos_403 = 0
    ultimo_error = None
    for eid in reversed(ids_to_check):
        if last_n and len(games) >= last_n:
            break
        # La pausa es para no saturar a ESPN - si el juego ya esta en cache no
        # se le pide nada, asi que no hace falta esperar.
        if not competition_cached(eid):
            time.sleep(request_delay)
        try:
            comp = espn_competition_detail(eid)
        except Exception as e:
            ultimo_error = e
            if "403" in str(e) or "429" in str(e):
                fallos_403 += 1
            continue
        if not comp.get("completed"):
            continue
        opp = next((c for c in comp["competitors"] if str(c["espn_id"]) != str(espn_team_id)), None)
        if not opp:
            continue
        games.append({"id": eid, "date": comp.get("date"), "opponent_espn_id": opp["espn_id"]})
    if not games and (fallos_403 or ultimo_error):
        raise RuntimeError(
            f"No se pudo traer ningun juego ({fallos_403} de ellos por limite de solicitudes/bloqueo). "
            f"Ultimo error: {ultimo_error}. Espera unos minutos antes de reintentar - ESPN limita cuantas "
            f"solicitudes seguidas acepta.")
    games.sort(key=lambda g: g.get("date") or "")
    return games


def espn_recent_games(espn_team_id, season=None, last_n=10, request_delay=0.6):
    """Como espn_played_games, pero si la temporada actual todavia no tiene
    `last_n` juegos (arranque de temporada), completa la ventana con los
    ULTIMOS juegos de la temporada anterior. Asi las predicciones funcionan
    desde el dia 1 con una ventana completa, igual que el entrenamiento
    (nba_train_data.collect_series_for_seasons). Conforme avanza la
    temporada, los juegos viejos salen solos de la ventana.

    Solo para predicciones - el entrenamiento recolecta temporadas completas
    con espn_played_games directo."""
    season = season or current_nba_season()
    games = espn_played_games(espn_team_id, season=season, last_n=last_n, request_delay=request_delay)
    for g in games:
        g["season"] = season
    missing = last_n - len(games) if last_n else 0
    if missing > 0:
        try:
            prev = espn_played_games(espn_team_id, season=season - 1, last_n=missing,
                                     request_delay=request_delay)
        except Exception as e:
            print(f"  No se pudo completar con la temporada anterior: {e}", file=sys.stderr)
            prev = []
        for g in prev:
            g["season"] = season - 1
        seen = {g["id"] for g in games}
        games = [g for g in prev if g["id"] not in seen] + games
        games.sort(key=lambda g: g.get("date") or "")
    return games


def competition_cached(event_id):
    return f"comp:{event_id}" in _load_summary_cache()


def espn_competition_detail(event_id):
    """Quienes jugaron (IDs de equipo ESPN) y si el juego ya termino - UNA
    llamada ligera al API 'core' (sin noticias/videos/jugada por jugada
    como el 'summary' viejo). Se cachea en disco solo si el juego ya
    termino (uno en vivo puede seguir cambiando)."""
    global _cache_dirty
    cache = _load_summary_cache()
    key = f"comp:{event_id}"
    if key in cache:
        return cache[key]

    data = get_json(f"{ESPN_CORE_BASE}/events/{event_id}/competitions/{event_id}")
    completed = False
    try:
        status_url = data.get("status", {}).get("$ref", "").replace("http://", "https://")
        if status_url:
            status = get_json(status_url)
            completed = bool(status.get("type", {}).get("completed"))
    except Exception:
        pass

    result = {
        "completed": completed,
        "date": data.get("date"),
        "competitors": [{"espn_id": c.get("id"), "home_away": c.get("homeAway")}
                         for c in data.get("competitors", [])],
    }
    if completed:
        cache[key] = result
        _cache_dirty = True
    return result


def espn_team_game_stats(event_id, espn_team_id):
    """Estadisticas de UN equipo en UN juego ya jugado - valores numericos
    ya limpios (a diferencia del 'summary' viejo, que traia todo como texto
    tipo '46-86' y habia que partir a mano)."""
    global _cache_dirty
    cache = _load_summary_cache()
    key = f"stats:{event_id}:{espn_team_id}"
    if key in cache:
        return cache[key]
    data = get_json(f"{ESPN_CORE_BASE}/events/{event_id}/competitions/{event_id}"
                     f"/competitors/{espn_team_id}/statistics")
    out = {}
    for cat in data.get("splits", {}).get("categories", []):
        for s in cat.get("stats", []):
            out[s["name"]] = s.get("value")
    cache[key] = out
    _cache_dirty = True
    return out


def espn_team_game_linescores(event_id, espn_team_id):
    """Puntos por cuarto de UN equipo en UN juego ya jugado, en orden."""
    global _cache_dirty
    cache = _load_summary_cache()
    key = f"lines:{event_id}:{espn_team_id}"
    if key in cache:
        return cache[key]
    data = get_json(f"{ESPN_CORE_BASE}/events/{event_id}/competitions/{event_id}"
                     f"/competitors/{espn_team_id}/linescores")
    items = sorted(data.get("items", []), key=lambda x: x.get("period", 0))
    quarters = [float(item.get("value", 0) or 0) for item in items]
    cache[key] = quarters
    _cache_dirty = True
    return quarters


def team_game_boxscore(event_id, espn_team_id):
    """Estadisticas + puntos por cuarto de UN equipo en UN juego ya jugado."""
    stats = espn_team_game_stats(event_id, espn_team_id)
    quarters = espn_team_game_linescores(event_id, espn_team_id)
    return stats, quarters


def espn_game_roster(event_id, espn_team_id):
    """Roster de UN equipo en UN juego ya jugado: quien jugo, quien empezo
    (starter), y su playerId - la base para props de jugador (Fase 3).

    Se cachea en disco (igual que las stats de jugador) una vez que el juego
    TERMINO: el roster de un juego terminado ya no cambia, y re-pedirlo era
    lo que mas tardaba en cada reentrenamiento (miles de juegos x 2 pasos)."""
    global _cache_dirty
    cache = _load_summary_cache()
    key = f"roster:{event_id}:{espn_team_id}"
    if key in cache:
        return cache[key]
    out = _fetch_game_roster(event_id, espn_team_id)
    try:
        finished = bool(espn_competition_detail(event_id).get("completed"))
    except Exception:
        finished = False
    if finished and out:
        cache[key] = out
        _cache_dirty = True
    return out


def _fetch_game_roster(event_id, espn_team_id):
    data = get_json(f"{ESPN_CORE_BASE}/events/{event_id}/competitions/{event_id}"
                     f"/competitors/{espn_team_id}/roster", params={"limit": 30})
    out = []
    for entry in data.get("entries", []):
        pos = entry.get("position") or {}
        out.append({
            "player_id": entry.get("playerId"),
            "name": entry.get("displayName"),
            "starter": bool(entry.get("starter")),
            "did_not_play": bool(entry.get("didNotPlay")),
            # La posicion puede venir directa (abbreviation) o como $ref a
            # otro recurso de ESPN - position_group() resuelve ambos casos.
            "position_abbr": pos.get("abbreviation"),
            "position_ref": pos.get("$ref"),
        })
    return out


# Grupos de posicion para "defensa del rival por posicion": bases/escoltas,
# aleros y grandes. Tres grupos en vez de cinco posiciones para tener
# suficientes jugadores por grupo en una ventana de 10 juegos.
_POSITION_GROUPS = {
    "PG": "G", "SG": "G", "G": "G",
    "SF": "W", "GF": "W", "F": "W",
    "PF": "B", "C": "B", "FC": "B", "CF": "B",
}


def position_group(roster_entry):
    """'G' (base/escolta), 'W' (alero) o 'B' (grande) para una entrada de
    espn_game_roster - None si ESPN no trae la posicion. Si solo viene la
    referencia ($ref), se pide UNA vez por posicion y se cachea en disco."""
    global _cache_dirty
    abbr = roster_entry.get("position_abbr")
    ref = roster_entry.get("position_ref")
    if not abbr and ref:
        cache = _load_summary_cache()
        key = f"pos:{ref.split('?')[0]}"
        if key not in cache:
            try:
                cache[key] = get_json(ref).get("abbreviation")
            except Exception:
                return None
            _cache_dirty = True
        abbr = cache[key]
    if not abbr:
        return None
    return _POSITION_GROUPS.get(str(abbr).upper().replace("-", ""))


def player_stats_cached(event_id, espn_team_id, player_id):
    """True si las stats de ese jugador en ese juego ya estan en el cache de
    disco (no cuesta ninguna llamada a ESPN)."""
    return f"pstats:{event_id}:{espn_team_id}:{player_id}" in _load_summary_cache()


def espn_player_game_stats(event_id, espn_team_id, player_id):
    """Estadisticas de UN jugador en UN juego ya jugado - mismo formato
    plano que espn_team_game_stats (categories/stats -> {name: value}),
    trae 'points'/'rebounds'/'assists'/'minutes' ya limpios. Cacheado en
    disco igual que los boxscores de equipo."""
    global _cache_dirty
    cache = _load_summary_cache()
    key = f"pstats:{event_id}:{espn_team_id}:{player_id}"
    if key in cache:
        return cache[key]
    try:
        data = get_json(f"{ESPN_CORE_BASE}/events/{event_id}/competitions/{event_id}"
                         f"/competitors/{espn_team_id}/roster/{player_id}/statistics/0")
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            # ESPN no tiene stats de ese jugador en ese juego (inactivo): se
            # guarda vacio para no volver a pedirlo en cada corrida.
            cache[key] = {}
            _cache_dirty = True
            return {}
        raise
    out = {}
    for cat in data.get("splits", {}).get("categories", []):
        for s in cat.get("stats", []):
            out[s["name"]] = s.get("value")
    cache[key] = out
    _cache_dirty = True
    return out


def player_boxscores(event_id):
    """Estadisticas de todos los jugadores que SI jugaron, de ambos equipos,
    en un juego ya jugado - reescrita sobre el API 'core' (ver
    espn_game_roster/espn_player_game_stats) para props de jugador
    (Fase 3)."""
    comp = espn_competition_detail(event_id)
    out = []
    for c in comp["competitors"]:
        team_espn_id = c["espn_id"]
        for entry in espn_game_roster(event_id, team_espn_id):
            if entry["did_not_play"]:
                continue
            stats = espn_player_game_stats(event_id, team_espn_id, entry["player_id"])
            out.append({**entry, "team_espn_id": team_espn_id, "stats": stats})
    return out


def espn_team_season_roster(espn_team_id, season=None):
    """Roster COMPLETO del equipo para una temporada (no un juego
    especifico) - para resolver el nombre de un jugador a su ID antes de
    poder pedir su historial de juegos y para saber quien SIGUE en el equipo
    (los cambios de equipo, firmas y cortes). Se cachea en disco maximo
    ROSTER_MAX_HOURS: antes se guardaba para siempre y no se enteraba de los
    movimientos del mercado."""
    global _cache_dirty
    season = season or current_nba_season()
    if season == current_nba_season():
        now = current_roster(espn_team_id)
        if now:
            return [{"player_id": pid, "name": name} for pid, name in now.items()]
    cache = _load_summary_cache()
    key = f"roster_season:{espn_team_id}:{season}"
    cached = cache.get(key)
    if isinstance(cached, dict) and time.time() - cached.get("fetched", 0) < ROSTER_MAX_HOURS * 3600:
        return cached["players"]
    data = get_json(f"{ESPN_CORE_BASE}/seasons/{season}/teams/{espn_team_id}/athletes", params={"limit": 50})
    out = []
    for item in data.get("items", []):
        ref = item.get("$ref", "").replace("http://", "https://")
        try:
            detail = get_json(ref)
        except Exception:
            continue
        out.append({"player_id": detail.get("id"), "name": detail.get("displayName")})
    if out:
        cache[key] = {"fetched": time.time(), "players": out}
        _cache_dirty = True
    return out


ROSTER_MAX_HOURS = 12
# El roster de HOY se vuelve a pedir cada 2 h. Si ESPN falla se usa el ultimo
# bueno, pero nunca uno de mas de 24 h (un trade ya lo habria cambiado).
ROSTER_NOW_HOURS = 2
ROSTER_STALE_HOURS = 24


def current_roster(espn_team_id):
    """{id (texto): nombre completo} del roster de HOY (site /teams/{id}/roster,
    una sola consulta). None si no se pudo confirmar.

    NO se usa la lista por temporada de la API 'core' como respaldo: es de
    toda la temporada, no de hoy, y puede conservar a jugadores ya
    traspasados."""
    global _cache_dirty
    cache = _load_summary_cache()
    key = f"roster_now:{espn_team_id}"
    cached = cache.get(key)
    age = time.time() - cached.get("fetched", 0) if isinstance(cached, dict) else None
    if age is not None and age < ROSTER_NOW_HOURS * 3600:
        return dict(cached["players"])
    try:
        athletes = _roster_athletes(get_json(f"{ESPN_BASE}/teams/{espn_team_id}/roster"))
    except Exception as e:
        print(f"  no se pudo consultar el roster actual ({e})", file=sys.stderr)
        athletes = []
    players = {a["id"]: a["name"] for a in athletes}
    if len(players) >= 8:  # menos que eso es una respuesta incompleta
        cache[key] = {"fetched": time.time(), "players": players}
        _cache_dirty = True
        return dict(players)
    if age is not None and age < ROSTER_STALE_HOURS * 3600:
        return dict(cached["players"])
    return None


def current_roster_ids(espn_team_id):
    """IDs (texto) de quienes estan HOY en el roster del equipo - None si no
    se pudo consultar (en ese caso no se filtra nada)."""
    return set(current_roster(espn_team_id) or ()) or None


def resolve_player_espn(espn_team_id, name_query, season=None):
    roster = espn_team_season_roster(espn_team_id, season=season)
    q = name_query.strip().lower()
    for p in roster:
        if q == (p["name"] or "").lower():
            return p["player_id"], p["name"]
    for p in roster:
        if q in (p["name"] or "").lower():
            return p["player_id"], p["name"]
    return None, None


def _injury_from_obj(obj):
    """Convierte un objeto de lesion de ESPN (cualquiera de sus formatos) a
    {name, status, detail, return_date}. None si no es una lesion."""
    athlete = obj.get("athlete") if isinstance(obj.get("athlete"), dict) else {}
    name = athlete.get("displayName") or athlete.get("fullName") or obj.get("displayName") or obj.get("name")
    status = obj.get("status")
    if isinstance(status, dict):
        status = status.get("name") or status.get("description") or status.get("type")
    typ = obj.get("type") if isinstance(obj.get("type"), dict) else {}
    status = status or typ.get("description") or typ.get("name")
    if not name or not status:
        return None
    details = obj.get("details") if isinstance(obj.get("details"), dict) else {}
    detail = " ".join(str(x) for x in (details.get("type"), details.get("location"), details.get("detail"))
                      if x and str(x).lower() != "other") or obj.get("shortComment") or ""
    return {"name": name, "status": str(status).strip().title(), "detail": str(detail)[:80],
            "return_date": details.get("returnDate") or "",
            "athlete_id": str(athlete.get("id") or "")}


def _walk_injuries(node, team_id=None, out=None):
    """Recorre cualquier JSON de ESPN y junta las lesiones, recordando de que
    equipo son (el endpoint de toda la liga las agrupa por equipo)."""
    if out is None:
        out = []
    if isinstance(node, list):
        for x in node:
            _walk_injuries(x, team_id, out)
    elif isinstance(node, dict):
        if isinstance(node.get("athlete"), dict) and ("status" in node or "type" in node):
            inj = _injury_from_obj(node)
            if inj:
                inj["team_id"] = str(team_id) if team_id is not None else None
                out.append(inj)
            return out
        # Formato del roster: el jugador trae su propia lista "injuries" y
        # cada lesion NO repite al jugador adentro.
        if isinstance(node.get("injuries"), list) and node.get("displayName") and not node.get("abbreviation"):
            loose = [x for x in node["injuries"] if isinstance(x, dict) and "athlete" not in x]
            for x in loose:
                inj = _injury_from_obj({**x, "athlete": {"displayName": node["displayName"],
                                                         "id": node.get("id")}})
                if inj:
                    inj["team_id"] = str(team_id) if team_id is not None else None
                    out.append(inj)
            if loose:
                return out
        tid = team_id
        if "injuries" in node and node.get("id") is not None and (node.get("displayName") or node.get("abbreviation")):
            tid = node["id"]
        if isinstance(node.get("team"), dict) and node["team"].get("id"):
            tid = node["team"]["id"]
        for v in node.values():
            if isinstance(v, (list, dict)):
                _walk_injuries(v, tid, out)
    return out


_INJURY_CACHE = {"at": 0, "league": None}
INJURY_CACHE_MIN = 10


def espn_league_injuries():
    """Reporte de lesionados de TODA la liga (una llamada), agrupado por
    equipo: {team_id: [lesiones]}. Se guarda en memoria 10 min para no
    repetir la consulta en cada equipo del dia."""
    if _INJURY_CACHE["league"] is not None and time.time() - _INJURY_CACHE["at"] < INJURY_CACHE_MIN * 60:
        return _INJURY_CACHE["league"]
    data = get_json(f"{ESPN_BASE}/injuries")
    by_team = {}
    for inj in _walk_injuries(data):
        by_team.setdefault(inj["team_id"], []).append(inj)
    _INJURY_CACHE.update(at=time.time(), league=by_team)
    return by_team


def _core_team_injuries(espn_team_id):
    data = get_json(f"{ESPN_CORE_BASE}/teams/{espn_team_id}/injuries", params={"limit": 50})
    out = []
    for item in data.get("items", []):
        ref = (item.get("$ref") or "").replace("http://", "https://")
        try:
            inj = get_json(ref) if ref else item
            ath = inj.get("athlete") or {}
            if ath.get("$ref") and not ath.get("displayName"):
                inj["athlete"] = get_json(ath["$ref"].replace("http://", "https://"))
        except Exception:
            continue
        parsed = _injury_from_obj(inj)
        if parsed:
            out.append(parsed)
    return out


# ---------------------------------------------------------------------------
# Reporte OFICIAL de lesiones de la NBA (PDF). Se actualiza antes que ESPN y
# MANDA sobre ESPN: si la NBA pone a un jugador "Available", deja de contar
# como baja aunque ESPN siga diciendo "Out" (paso con Jaylen Brown).
# ---------------------------------------------------------------------------

NBA_INJ_BASE = "https://ak-static.cms.nba.com/referee/injury/"
_OFFICIAL_STATUSES = ("Out", "Questionable", "Doubtful", "Probable", "Available")
_OFFICIAL = {"at": 0, "data": None, "url": None, "error": ""}
OFFICIAL_CACHE_MIN = 15


def _official_report_urls(hours_back=8):
    from datetime import timedelta
    now_et = datetime.now(ZoneInfo("America/New_York"))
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
    """Texto del PDF -> {espn_id: {nombre_normalizado: {name, status, detail}}},
    INCLUIDOS los 'Available' (sirven para quitar bajas viejas de ESPN)."""
    import re
    row = re.compile(r"([A-Z][A-Za-z'\.\- ]+?), ([A-Z][A-Za-z'\.\- ]+?)\s+(" + "|".join(_OFFICIAL_STATUSES)
                     + r")\b\s*(.*)$")
    by_team, current = {}, None
    names = sorted(((t["full_name"], str(t["espn_id"])) for t in TEAMS), key=lambda x: -len(x[0]))
    for raw in (text or "").splitlines():
        line = raw.strip()
        for full, tid in names:
            if full in line:
                current = tid
                line = line.split(full, 1)[1].strip()
                break
        m = row.search(line)
        if not m or current is None:
            continue
        last, first, status, reason = m.groups()
        name = f"{first.strip()} {last.strip()}"
        by_team.setdefault(current, {})[_norm_name(name)] = {
            "name": name, "status": status, "detail": reason.strip()[:80], "return_date": "", "athlete_id": ""}
    return by_team


OFFICIAL_INDEX_URLS = [
    "https://official.nba.com/nba-injury-report-2026-27-season/",
    "https://official.nba.com/nba-injury-report-2025-26-season/",
]


def _official_links_from_index():
    """Links a PDFs del indice oficial de la NBA, del mas nuevo al mas viejo."""
    import re
    links = []
    for page in OFFICIAL_INDEX_URLS:
        try:
            r = requests.get(page, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                links += re.findall(r'https?://[^"\'\s]+Injury-Report_[^"\'\s]+?\.pdf', r.text)
        except Exception:
            pass
        if links:
            break

    def key(u):
        import re as _re
        m = _re.search(r"_(\d{4}-\d{2}-\d{2})_(\d{2})(?:_(\d{2}))?(AM|PM)", u)
        if not m:
            return ""
        h = int(m.group(2)) % 12 + (12 if m.group(4) == "PM" else 0)
        return f"{m.group(1)} {h:02d}:{m.group(3) or '00'}"
    return sorted(set(links), key=key, reverse=True)


def _fetch_pdf(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            return r.content
    except Exception:
        pass
    return None


def official_injury_report():
    """El reporte oficial mas reciente (cache 15 min). {} si no se pudo.
    1) busca el link en el indice oficial; 2) si no, prueba los nombres de
    archivo de las ultimas horas EN PARALELO. Ojo: el servidor responde 403
    (no 404) cuando un archivo no existe, asi que un 403 NO es bloqueo."""
    if _OFFICIAL["data"] is not None and time.time() - _OFFICIAL["at"] < OFFICIAL_CACHE_MIN * 60:
        return _OFFICIAL["data"]
    data, err = {}, ""
    try:
        import io
        from concurrent.futures import ThreadPoolExecutor
        import pdfplumber
        content, used = None, None
        for url in _official_links_from_index()[:3]:
            content = _fetch_pdf(url)
            if content:
                used = url
                break
        if content is None:
            cands = _official_report_urls(hours_back=12)
            with ThreadPoolExecutor(max_workers=8) as ex:
                results = list(ex.map(_fetch_pdf, cands))
            for url, c in zip(cands, results):  # cands va del mas nuevo al mas viejo
                if c:
                    content, used = c, url
                    break
        if content is None:
            err = "no se encontro el PDF del reporte oficial"
        else:
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
            data = parse_official_report(text)
            _OFFICIAL["url"] = used
            if not data:
                err = "el PDF se descargo pero no se pudo leer"
    except Exception as e:
        err = str(e)[:120]
    if err:
        print(f"  reporte oficial NBA no disponible: {err}", file=sys.stderr)
    _OFFICIAL.update(at=time.time(), data=data, error=err)
    # si fallo, reintentar en 3 min y no en 15
    if not data:
        _OFFICIAL["at"] = time.time() - (OFFICIAL_CACHE_MIN - 3) * 60
    return data


def espn_team_injuries(espn_team_id):
    """Lesionados ACTUALES de un equipo, juntando varias fuentes de ESPN (si
    una falla o viene vacia, se usan las demas):
      1. reporte de toda la liga (site /injuries)
      2. reporte del equipo (site /teams/{id}/injuries)
      3. roster del equipo, que trae la lesion de cada jugador
      4. API 'core' del equipo
    Regresa (lesiones, errores). Lista vacia SIN errores = de verdad no hay
    lesionados; con errores = no se pudo confirmar."""
    found, errors = {}, []

    def add(items, source):
        for inj in items:
            key = inj["name"].lower()
            if key not in found:
                found[key] = {**inj, "source": source}

    roster_box = {}

    def _roster_source():
        data = get_json(f"{ESPN_BASE}/teams/{espn_team_id}/roster")
        roster_box["athletes"] = _roster_athletes(data)
        return _walk_injuries(data)

    sources = [
        ("liga", lambda: espn_league_injuries().get(str(espn_team_id), [])),
        ("roster", _roster_source),
        ("equipo", lambda: _walk_injuries(get_json(f"{ESPN_BASE}/teams/{espn_team_id}/injuries"))),
        ("core", lambda: _core_team_injuries(espn_team_id)),
    ]
    for source, fn in sources:
        if source == "core" and found:
            continue  # la API 'core' es lenta (una llamada por jugador): solo si nada mas trajo datos
        try:
            add(fn(), source)
        except Exception as e:
            errors.append(f"{source}: {str(e)[:120]}")
    # FILTRO DE ROSTER: algunas fuentes de ESPN (p. ej. /teams/{id}/injuries)
    # a veces regresan lesionados de TODA la liga; antes se aceptaban y un
    # equipo salia con bajas de otros (Jaylen Brown, LeBron... en los 76ers).
    # Solo cuenta quien este hoy en el roster de ESTE equipo; si el roster no
    # se pudo consultar, al menos se descartan los marcados de otro equipo.
    tid = str(espn_team_id)
    items = [i for i in found.values() if i.get("team_id") in (None, "", "None", tid)]
    athletes = roster_box.get("athletes") or []
    if not athletes:
        try:
            athletes = [{"id": p.get("player_id"), "name": p.get("name")}
                        for p in espn_team_season_roster(espn_team_id)]
        except Exception:
            athletes = []
    if athletes:
        ids = {str(a["id"]) for a in athletes if a.get("id")}
        names = {_norm_name(a["name"]) for a in athletes if a.get("name")}
        items = [i for i in items
                 if (i.get("athlete_id") and str(i["athlete_id"]) in ids) or _norm_name(i["name"]) in names]
    else:
        # Sin roster para confirmar: la fuente "equipo" es la que mezcla
        # equipos, asi que sus datos no se usan.
        items = [i for i in items if i.get("source") != "equipo"]
    # El reporte OFICIAL de la NBA manda: corrige estados, quita a los que
    # la NBA ya pone "Available" y agrega bajas que ESPN aun no tiene.
    official = official_injury_report().get(tid) or {}
    if official:
        merged = []
        for i in items:
            o = official.get(_norm_name(i["name"]))
            if o is None:
                merged.append(i)
            elif o["status"] != "Available":
                merged.append({**i, "status": o["status"], "detail": o["detail"] or i.get("detail", ""),
                               "source": "nba_oficial"})
            # Available -> ya no es baja
        have = {_norm_name(i["name"]) for i in merged}
        merged += [{**o, "source": "nba_oficial"} for k, o in official.items()
                   if o["status"] != "Available" and k not in have]
        items = merged
    if items or found or official:
        errors = []  # alguna fuente si respondio: la lista es confiable
    return items, errors


def _roster_athletes(data):
    """Jugadores (id, nombre) del JSON de roster de ESPN, en cualquiera de
    sus formatos (lista plana o agrupada por posicion)."""
    out = []

    def walk(node):
        if isinstance(node, list):
            for x in node:
                walk(x)
        elif isinstance(node, dict):
            if node.get("displayName") and node.get("id") and ("jersey" in node or "position" in node
                                                                 or "injuries" in node or "fullName" in node):
                out.append({"id": str(node["id"]), "name": node["displayName"]})
                return
            for k in ("athletes", "items"):
                if k in node:
                    walk(node[k])

    walk(data)
    return out


def _norm_name(name):
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    for suf in (" jr.", " jr", " sr.", " sr", " iii", " ii", " iv"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return " ".join(s.replace(".", "").replace("'", "").split())


def find_next_matchup(team_a, team_b, days_ahead=14):
    """Busca el proximo juego programado entre dos equipos en el calendario
    de ESPN del equipo A. Usa la API 'site' SIN parametro de temporada (asi
    es como responde bien - con ?season= en query string da 403, ver
    espn_team_event_ids) - siempre trae el calendario proximo/actual, que es
    justo lo que hace falta aqui (juegos futuros, no historicos)."""
    data = get_json(f"{ESPN_BASE}/teams/{team_a['espn_id']}/schedule")
    events = data.get("events", [])
    today = date.today()
    for e in sorted(events, key=lambda e: e.get("date", "")):
        comp = e.get("competitions", [{}])[0]
        competitors = comp.get("competitors", [])
        ids = {str(c.get("team", {}).get("id")) for c in competitors}
        if str(team_b["espn_id"]) not in ids:
            continue
        game_date = datetime.fromisoformat(e["date"].replace("Z", "+00:00")).date()
        if game_date < today or game_date > today + timedelta(days=days_ahead):
            continue
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        return {
            "event_id": e["id"], "date": game_date.isoformat(),
            "home_espn_id": home.get("team", {}).get("id") if home else None,
        }
    return None


def team_by_espn_id(espn_id):
    return next((t for t in TEAMS if str(t["espn_id"]) == str(espn_id)), None)


def _game_day_et(iso_date):
    """Fecha del juego en hora del Este (la que usa la NBA): un juego de las
    8pm ET aparece en ESPN como 00:00Z del dia SIGUIENTE."""
    from zoneinfo import ZoneInfo
    dt_utc = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
    return dt_utc.astimezone(ZoneInfo("America/New_York")).date()


def games_on_date(day=None):
    """Juegos de la NBA programados para `day` (hoy por default, fecha del
    Este): [{"event_id", "date", "home_espn_id", "away_espn_id"}].
    Primero intenta el scoreboard de ESPN (1 llamada); si falla, recorre el
    calendario de los 30 equipos (el mismo endpoint de find_next_matchup)."""
    day = day or date.today()
    if isinstance(day, str):
        day = date.fromisoformat(day)
    games = {}

    def add(e):
        comp = e.get("competitions", [{}])[0]
        competitors = comp.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away or not e.get("date") or _game_day_et(e["date"]) != day:
            return
        games[str(e["id"])] = {
            "event_id": str(e["id"]), "date": day.isoformat(), "start": e["date"],
            "home_espn_id": str((home.get("team") or {}).get("id") or home.get("id")),
            "away_espn_id": str((away.get("team") or {}).get("id") or away.get("id")),
        }

    try:
        data = get_json(f"{ESPN_BASE}/scoreboard", params={"dates": day.strftime("%Y%m%d")})
        for e in data.get("events", []):
            add(e)
    except Exception as ex:
        print(f"  scoreboard de ESPN fallo ({ex}) - uso el calendario de cada equipo", file=sys.stderr)
    if not games:
        for t in TEAMS:
            try:
                for e in get_json(f"{ESPN_BASE}/teams/{t['espn_id']}/schedule").get("events", []):
                    add(e)
            except Exception:
                continue
    return sorted(games.values(), key=lambda g: g["event_id"])


# ---------------------------------------------------------------------------
# pbpstats.com: On/Off Net Rating (impacto de lesionados) y tiro por zona
# ---------------------------------------------------------------------------

def pbp_team_roster(nba_team_id, season=None):
    """season = anio en que TERMINA la temporada (ej. 2025 para 2024-25),
    igual convencion que el resto del modulo."""
    data = get_json(f"{PBP_BASE}/get-team-players-for-season", params={
        "League": "nba", "Season": season_label(season),
        "SeasonType": "Regular Season", "TeamId": str(nba_team_id),
    })
    return data.get("players", {})  # {player_id: nombre}


def pbp_player_on_off(nba_team_id, player_id, season=None):
    """Net Rating (y otras metricas) del EQUIPO con este jugador en cancha
    vs. fuera - la base para medir el impacto real de una lesion."""
    data = get_json(f"{PBP_BASE}/get-on-off/nba/player", params={
        "Season": season_label(season), "SeasonType": "Regular Season",
        "TeamId": str(nba_team_id), "PlayerId": str(player_id),
    })
    return data.get("results", {})


def pbp_season_schedule(season=None):
    """Calendario COMPLETO de la temporada con marcador final, via
    pbpstats.com (fuente independiente de ESPN, deriva de las jugadas
    oficiales de la NBA) - un solo llamado trae los ~1230 juegos de toda
    la liga con local/visitante y marcador final. Se usa como RESPALDO si
    ESPN se bloquea (ver team_rolling_report en nba_report.py)."""
    data = get_json(f"{PBP_BASE}/get-games/nba", params={
        "Season": season_label(season), "SeasonType": "Regular Season",
    })
    return data.get("results", [])


def pbp_team_game_log(nba_team_id, season=None):
    """Historial de TODOS los juegos ya jugados de un equipo en la
    temporada, con estadisticas avanzadas YA CALCULADAS por pbpstats.com
    (EfgPct, TsPct, Pace, rebote%, etc.) - un solo llamado trae la
    temporada completa, a diferencia de ESPN que pide juego por juego.
    Respaldo independiente si ESPN se bloquea."""
    data = get_json(f"{PBP_BASE}/get-game-logs/nba", params={
        "Season": season_label(season), "SeasonType": "Regular Season",
        "EntityType": "Team", "EntityId": str(nba_team_id),
    })
    return data.get("multi_row_table_data", [])


def resolve_player_id(nba_team_id, name_query, season=None):
    roster = pbp_team_roster(nba_team_id, season=season)
    q = name_query.strip().lower()
    for pid, name in roster.items():
        if q == name.lower():
            return pid, name
    for pid, name in roster.items():
        if q in name.lower():
            return pid, name
    return None, None
