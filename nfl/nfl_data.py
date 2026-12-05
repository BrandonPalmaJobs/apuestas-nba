"""
Datos de NFL para el sistema de apuestas (mismo papel que nba_data.py en la
app de NBA y ml_data.py en la de MLB): descarga y resume TODO lo que el
modelo necesita.

Fuente principal: nflverse (https://github.com/nflverse/nflverse-data),
datos publicos y gratuitos que se actualizan solos cada noche durante la
temporada:
  - games.csv: calendario + resultados desde 1999, con QB titular de cada
    juego, techo (domo/abierto), superficie, temperatura, viento, dias de
    descanso, si es juego divisional y las LINEAS de las casas (spread,
    total, money line) - perfecto para comparar el modelo contra la casa.
  - play_by_play_<anio>.parquet: jugada por jugada con EPA (Expected Points
    Added) y "success" - las metricas ofensivas/defensivas modernas.
  - injuries_<anio>.parquet: reporte oficial de lesionados (Out, Doubtful,
    Questionable) de cada semana.
  - snap_counts_<anio>.parquet: porcentaje de snaps de cada jugador - para
    saber si un lesionado era titular o un suplente que casi no juega.

Clima de juegos FUTUROS: pronostico de Open-Meteo (gratis, sin llave) por
coordenadas del estadio a la hora de la patada inicial. Para juegos pasados
se usa el clima real registrado (games.csv + texto de clima del play by
play).

Para no descargar ~25 temporadas de play by play cada vez, el resumen por
equipo-juego, QB-juego, clima y lesionados de temporadas TERMINADAS se
guarda en data/*.csv (se suben al repo). Solo la temporada en curso se baja
de nuevo (un archivo de ~15 MB), por eso reentrenar tarda segundos/minutos
y no horas.
"""

import io
import math
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = f"{NFLVERSE}/schedules/games.csv"

FIRST_SEASON = 2006  # 20 temporadas completas de historia + la actual

# Franquicias que cambiaron de ciudad: se unifican con su abreviatura actual
# para que la historia del equipo sea continua.
TEAM_MAP = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

TEAMS = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}

# Estadios: (latitud, longitud, techo por defecto). "dome" = cerrado siempre,
# "retractable" = puede abrir/cerrar, "outdoors" = abierto.
STADIUMS = {
    "ATL00": (33.758, -84.401, "dome"), "ATL97": (33.755, -84.401, "retractable"),
    "BAL00": (39.278, -76.623, "outdoors"), "BOS00": (42.091, -71.264, "outdoors"),
    "BUF00": (42.774, -78.787, "outdoors"), "BUF01": (43.641, -79.389, "dome"),
    "CAR00": (35.226, -80.853, "outdoors"), "CHI98": (41.862, -87.617, "outdoors"),
    "CIN00": (39.095, -84.516, "outdoors"), "CLE00": (41.506, -81.700, "outdoors"),
    "DAL00": (32.748, -97.093, "retractable"), "DAL99": (32.840, -96.911, "outdoors"),
    "DEN00": (39.744, -105.020, "outdoors"), "DET00": (42.340, -83.046, "dome"),
    "FRA00": (50.069, 8.645, "outdoors"), "GER00": (48.219, 11.625, "outdoors"),
    "GNB00": (44.501, -88.062, "outdoors"), "HOU00": (29.685, -95.411, "retractable"),
    "IND00": (39.760, -86.164, "retractable"), "IND99": (39.763, -86.163, "dome"),
    "JAX00": (30.324, -81.637, "outdoors"), "KAN00": (39.049, -94.484, "outdoors"),
    "LAX01": (33.953, -118.339, "dome"), "LAX97": (33.864, -118.261, "outdoors"),
    "LAX99": (34.014, -118.288, "outdoors"), "LON00": (51.556, -0.280, "outdoors"),
    "LON01": (51.456, -0.342, "outdoors"), "LON02": (51.604, -0.066, "outdoors"),
    "MAD01": (40.453, -3.688, "retractable"), "MEL00": (-37.820, 144.983, "outdoors"),
    "MEX00": (19.303, -99.150, "outdoors"), "MIA00": (25.958, -80.239, "outdoors"),
    "MIN00": (44.974, -93.258, "dome"), "MIN01": (44.974, -93.258, "dome"),
    "MIN98": (44.976, -93.225, "outdoors"), "MUN01": (48.219, 11.625, "outdoors"),
    "NAS00": (36.166, -86.771, "outdoors"), "NOR00": (29.951, -90.081, "dome"),
    "NYC00": (40.812, -74.077, "outdoors"), "NYC01": (40.814, -74.074, "outdoors"),
    "OAK00": (37.752, -122.201, "outdoors"), "PAR00": (48.924, 2.360, "retractable"),
    "PHI00": (39.901, -75.168, "outdoors"), "PHO00": (33.528, -112.263, "retractable"),
    "PIT00": (40.447, -80.016, "outdoors"), "RIO00": (-22.912, -43.230, "outdoors"),
    "SAO00": (-23.545, -46.474, "outdoors"), "SDG00": (32.783, -117.120, "outdoors"),
    "SEA00": (47.595, -122.332, "outdoors"), "SFO00": (37.714, -122.386, "outdoors"),
    "SFO01": (37.403, -121.970, "outdoors"), "STL00": (38.633, -90.188, "dome"),
    "TAM00": (27.976, -82.503, "outdoors"), "VEG00": (36.091, -115.184, "dome"),
    "WAS00": (38.908, -76.864, "outdoors"),
}

# Casa actual de cada franquicia (para la distancia de viaje del visitante).
TEAM_HOME_STADIUM = {
    "ARI": "PHO00", "ATL": "ATL97", "BAL": "BAL00", "BUF": "BUF00", "CAR": "CAR00", "CHI": "CHI98",
    "CIN": "CIN00", "CLE": "CLE00", "DAL": "DAL00", "DEN": "DEN00", "DET": "DET00", "GB": "GNB00",
    "HOU": "HOU00", "IND": "IND00", "JAX": "JAX00", "KC": "KAN00", "LA": "LAX01", "LAC": "LAX01",
    "LV": "VEG00", "MIA": "MIA00", "MIN": "MIN01", "NE": "BOS00", "NO": "NOR00", "NYG": "NYC01",
    "NYJ": "NYC01", "PHI": "PHI00", "PIT": "PIT00", "SEA": "SEA00", "SF": "SFO01", "TB": "TAM00",
    "TEN": "NAS00", "WAS": "WAS00",
}

# Zona horaria (horas respecto a la costa Este) - un equipo del Pacifico
# jugando a la 1pm del Este juega "a las 10am" de su reloj biologico.
TEAM_TZ = {t: 0 for t in TEAMS}
TEAM_TZ.update({"CHI": -1, "DAL": -1, "HOU": -1, "KC": -1, "MIN": -1, "NO": -1, "GB": -1, "TEN": -1,
                "DEN": -2, "ARI": -2,  # ARI no usa horario de verano, en temporada NFL es ~ -2/-3
                "LA": -3, "LAC": -3, "LV": -3, "SEA": -3, "SF": -3})

PRECIP_RE = re.compile(r"rain|snow|shower|drizzle|sleet|storm|flurr|precip", re.IGNORECASE)

_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "apuestas-nfl/1.0"


def norm_team(t):
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return t
    return TEAM_MAP.get(t, t)


def current_nfl_season(today=None):
    """La temporada NFL se nombra por el anio en que EMPIEZA (sept); enero y
    febrero (playoffs) pertenecen a la temporada del anio anterior."""
    today = today or date.today()
    return today.year if today.month >= 3 else today.year - 1


def resolve_team(name):
    s = str(name).strip().upper()
    if s in TEAMS:
        return s
    s = TEAM_MAP.get(s, s)
    if s in TEAMS:
        return s
    low = str(name).strip().lower()
    for abbr, full in TEAMS.items():
        if low in full.lower():
            return abbr
    raise ValueError(f"No reconozco el equipo '{name}'")


def _get(url, timeout=120):
    for attempt in range(4):
        try:
            r = _SESSION.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if attempt == 3:
                raise
            print(f"  (reintento {attempt + 1} de {url}: {e})", file=sys.stderr)
    return None


def _read_parquet_url(url, columns=None):
    content = _get(url)
    if content is None:
        return None
    df = pd.read_parquet(io.BytesIO(content), columns=columns)
    return df


# ---------------------------------------------------------------------------
# Calendario / resultados / lineas
# ---------------------------------------------------------------------------

def load_games(refresh=True):
    """games.csv completo de nflverse (todas las temporadas), con equipos
    normalizados. Se guarda una copia local por si la red falla."""
    local = os.path.join(DATA_DIR, "games_cache.csv")
    df = None
    if refresh:
        try:
            content = _get(GAMES_URL)
            if content:
                df = pd.read_csv(io.BytesIO(content))
                df.to_csv(local, index=False)
        except Exception as e:
            print(f"(no se pudo bajar games.csv: {e} - uso la copia local)", file=sys.stderr)
    if df is None:
        df = pd.read_csv(local)
    df = df[df["season"] >= FIRST_SEASON].copy()
    for c in ("home_team", "away_team"):
        df[c] = df[c].map(norm_team)
    df["gameday"] = pd.to_datetime(df["gameday"])
    df["completed"] = df["home_score"].notna() & df["away_score"].notna()
    return df.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Play by play -> resumen por equipo-juego, QB-juego y clima
# ---------------------------------------------------------------------------

PBP_COLS = [
    "game_id", "season", "week", "posteam", "defteam", "pass", "rush", "epa", "success",
    "qb_dropback", "sack", "interception", "fumble_lost", "yards_gained", "down",
    "third_down_converted", "third_down_failed", "fixed_drive", "drive_inside20",
    "fixed_drive_result", "passer_id", "passer", "qb_epa", "weather", "temp", "wind", "roof",
    "penalty", "penalty_team", "penalty_yards", "cpoe", "field_goal_attempt", "field_goal_result",
]


def _parse_weather(text):
    out = {"w_temp": np.nan, "w_wind": np.nan, "w_precip": np.nan}
    if not isinstance(text, str) or not text.strip():
        return out
    m = re.search(r"Temp:\s*(-?\d+)", text)
    if m:
        out["w_temp"] = float(m.group(1))
    m = re.search(r"Wind:\s*[A-Za-z]*\s*(\d+)\s*mph", text, re.IGNORECASE)
    if m:
        out["w_wind"] = float(m.group(1))
    elif re.search(r"wind:\s*calm", text, re.IGNORECASE):
        out["w_wind"] = 0.0
    out["w_precip"] = 1.0 if PRECIP_RE.search(text.split("Temp")[0]) else 0.0
    return out


def summarize_pbp(pbp):
    """Regresa (team_games, qb_games, weather) a partir del play by play de
    una temporada."""
    pbp = pbp.copy()
    for c in ("posteam", "defteam", "penalty_team"):
        pbp[c] = pbp[c].map(norm_team)
    plays = pbp[((pbp["pass"] == 1) | (pbp["rush"] == 1)) & pbp["epa"].notna() & pbp["posteam"].notna()].copy()
    plays["is_pass"] = (plays["pass"] == 1).astype(float)
    plays["explosive"] = (((plays["pass"] == 1) & (plays["yards_gained"] >= 20)) |
                          ((plays["rush"] == 1) & (plays["yards_gained"] >= 10))).astype(float)
    plays["early"] = plays["down"].isin([1, 2]).astype(float)
    plays["early_epa"] = np.where(plays["early"] == 1, plays["epa"], np.nan)
    plays["pass_epa"] = np.where(plays["pass"] == 1, plays["epa"], np.nan)
    plays["rush_epa"] = np.where(plays["rush"] == 1, plays["epa"], np.nan)
    plays["db"] = (plays["qb_dropback"] == 1).astype(float)
    plays["turnover"] = (plays["interception"].fillna(0) + plays["fumble_lost"].fillna(0)).clip(0, 1)

    g = plays.groupby(["game_id", "posteam"])
    tg = pd.DataFrame({
        "plays": g.size(),
        "epa_play": g["epa"].mean(),
        "success": g["success"].mean(),
        "pass_epa": g["pass_epa"].mean(),
        "rush_epa": g["rush_epa"].mean(),
        "early_epa": g["early_epa"].mean(),
        "pass_rate": g["is_pass"].mean(),
        "explosive": g["explosive"].mean(),
        "sack_rate": g["sack"].sum() / g["db"].sum().replace(0, np.nan),
        "turnovers": g["turnover"].sum(),
        "cpoe": g["cpoe"].mean(),
        "third_conv": g["third_down_converted"].sum() /
                      (g["third_down_converted"].sum() + g["third_down_failed"].sum()).replace(0, np.nan),
    }).reset_index().rename(columns={"posteam": "team"})

    drives = pbp[pbp["posteam"].notna() & pbp["fixed_drive"].notna()].groupby(
        ["game_id", "posteam", "fixed_drive"]).agg(
        inside20=("drive_inside20", "max"), result=("fixed_drive_result", "last")).reset_index()
    drives["td"] = (drives["result"] == "Touchdown").astype(float)
    drives["scored"] = drives["result"].isin(["Touchdown", "Field goal"]).astype(float)
    dg = drives.groupby(["game_id", "posteam"])
    dsum = pd.DataFrame({
        "drives": dg.size(),
        "score_rate": dg["scored"].mean(),
        "rz_trips": dg["inside20"].sum(),
        "rz_td": dg.apply(lambda d: d.loc[d["inside20"] == 1, "td"].sum(), include_groups=False),
    }).reset_index().rename(columns={"posteam": "team"})
    dsum["rz_td_rate"] = dsum["rz_td"] / dsum["rz_trips"].replace(0, np.nan)
    tg = tg.merge(dsum[["game_id", "team", "drives", "score_rate", "rz_td_rate"]], on=["game_id", "team"], how="left")

    pen = pbp[(pbp["penalty"] == 1) & pbp["penalty_team"].notna()].groupby(["game_id", "penalty_team"])[
        "penalty_yards"].sum().reset_index().rename(columns={"penalty_team": "team", "penalty_yards": "pen_yards"})
    tg = tg.merge(pen, on=["game_id", "team"], how="left")
    tg["pen_yards"] = tg["pen_yards"].fillna(0)

    fg = pbp[pbp["field_goal_attempt"] == 1].groupby(["game_id", "posteam"]).agg(
        fga=("field_goal_attempt", "size"),
        fgm=("field_goal_result", lambda s: (s == "made").sum())).reset_index().rename(columns={"posteam": "team"})
    tg = tg.merge(fg, on=["game_id", "team"], how="left")

    # QB: dropbacks y EPA por QB por juego
    db = pbp[(pbp["qb_dropback"] == 1) & pbp["passer_id"].notna() & pbp["qb_epa"].notna()]
    qg = db.groupby(["game_id", "posteam", "passer_id"]).agg(
        qb_name=("passer", "last"), dropbacks=("qb_epa", "size"), qb_epa_sum=("qb_epa", "sum"),
        qb_success=("success", "mean")).reset_index().rename(columns={"posteam": "team", "passer_id": "qb_id"})

    # Clima real del juego (texto oficial)
    first = pbp.groupby("game_id").agg(weather=("weather", "first")).reset_index()
    wx = pd.concat([first[["game_id"]], first["weather"].apply(_parse_weather).apply(pd.Series)], axis=1)
    return tg, qg, wx


def download_pbp_summary(season):
    url = f"{NFLVERSE}/pbp/play_by_play_{season}.parquet"
    print(f"  bajando play by play {season}...", flush=True)
    pbp = _read_parquet_url(url)
    if pbp is None:
        return None
    pbp = pbp[[c for c in PBP_COLS if c in pbp.columns]]
    return summarize_pbp(pbp)


# ---------------------------------------------------------------------------
# Lesionados: impacto por equipo-semana (titulares fuera, segun snaps)
# ---------------------------------------------------------------------------

OFF_POS = {"QB", "RB", "FB", "WR", "TE", "T", "G", "C", "OL", "OT", "OG"}
DEF_POS = {"DE", "DT", "NT", "DL", "LB", "ILB", "OLB", "MLB", "CB", "S", "FS", "SS", "DB"}
# Peso por posicion (que tanto mueve la aguja perder a un titular ahi).
POS_WEIGHT = {"QB": 0.0,  # el QB se mide aparte (rating del QB titular)
              "WR": 1.0, "TE": 0.8, "RB": 0.6, "FB": 0.2,
              "T": 1.0, "OT": 1.0, "G": 0.7, "OG": 0.7, "C": 0.8, "OL": 0.8,
              "DE": 1.0, "OLB": 0.9, "DT": 0.8, "NT": 0.6, "DL": 0.9, "LB": 0.7, "ILB": 0.7, "MLB": 0.7,
              "CB": 1.0, "S": 0.7, "FS": 0.7, "SS": 0.7, "DB": 0.8}


def _norm_name(s):
    s = str(s).lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


def injury_impact(season, injuries=None, snaps=None):
    """Por (temporada, semana, equipo): cuanto pierde el equipo por jugadores
    Out/Doubtful en el reporte oficial de ESA semana, pesando cada uno por el
    % de snaps que jugaba en sus ultimos 4 juegos (titular = ~1.0, suplente
    = ~0.1) y por su posicion. El QB no entra aqui (se mide con el rating
    del QB titular, que ya refleja si juega el suplente)."""
    if injuries is None:
        injuries = _read_parquet_url(f"{NFLVERSE}/injuries/injuries_{season}.parquet")
    if snaps is None:
        snaps = _read_parquet_url(f"{NFLVERSE}/snap_counts/snap_counts_{season}.parquet")
    if injuries is None or injuries.empty:
        return pd.DataFrame()
    inj = injuries[injuries["report_status"].isin(["Out", "Doubtful"])].copy()
    inj["team"] = inj["team"].map(norm_team)
    inj["key"] = inj["full_name"].map(_norm_name)
    rows = []
    have_snaps = snaps is not None and not snaps.empty
    if have_snaps:
        snaps = snaps.copy()
        snaps["team"] = snaps["team"].map(norm_team)
        snaps["key"] = snaps["player"].map(_norm_name)
        snaps["pct"] = snaps[["offense_pct", "defense_pct"]].max(axis=1)
        snaps = snaps.sort_values("week")
    for (week, team), grp in inj.groupby(["week", "team"]):
        off = dfn = 0.0
        n_starters = 0
        for _, p in grp.iterrows():
            pos = str(p.get("position") or "")
            w = POS_WEIGHT.get(pos, 0.3)
            if pos == "QB" or w == 0:
                continue
            if have_snaps:
                hist = snaps[(snaps["team"] == team) & (snaps["key"] == p["key"]) & (snaps["week"] < week)].tail(4)
                share = float(hist["pct"].mean()) if len(hist) else 0.0
            else:
                share = np.nan
            if np.isnan(share):
                continue
            imp = w * share
            if pos in OFF_POS:
                off += imp
            elif pos in DEF_POS:
                dfn += imp
            if share >= 0.6:
                n_starters += 1
        rows.append({"season": season, "week": int(week), "team": team,
                     "inj_off": off if have_snaps else np.nan, "inj_def": dfn if have_snaps else np.nan,
                     "inj_starters_out": n_starters if have_snaps else np.nan,
                     "inj_listed_out": len(grp)})
    return pd.DataFrame(rows)


def current_injury_report(season, week):
    """Lista legible (para la app) de Out/Doubtful/Questionable de la semana."""
    injuries = _read_parquet_url(f"{NFLVERSE}/injuries/injuries_{season}.parquet")
    if injuries is None:
        return pd.DataFrame()
    inj = injuries[(injuries["week"] == week) & injuries["report_status"].notna()].copy()
    inj["team"] = inj["team"].map(norm_team)
    return inj[["team", "full_name", "position", "report_status", "report_primary_injury", "practice_status"]]


# ---------------------------------------------------------------------------
# Historico guardado en data/ (temporadas terminadas) + temporada en curso
# ---------------------------------------------------------------------------

HIST_FILES = {"team": "team_games.csv", "qb": "qb_games.csv", "wx": "game_weather.csv", "inj": "injury_impact.csv"}


def _hist_path(kind):
    return os.path.join(DATA_DIR, HIST_FILES[kind])


def build_history(seasons, verbose=True):
    """Descarga y resume las temporadas indicadas y las AGREGA/REEMPLAZA en
    data/*.csv. Se usa para precargar la historia (una vez) y para refrescar
    la temporada en curso cada semana."""
    parts = {k: [] for k in HIST_FILES}
    for s in seasons:
        res = download_pbp_summary(s)
        if res is None:
            print(f"  (sin play by play para {s})")
            continue
        tg, qg, wx = res
        tg.insert(1, "season", s)
        qg.insert(1, "season", s)
        parts["team"].append(tg)
        parts["qb"].append(qg)
        parts["wx"].append(wx)
        if s >= 2009:
            try:
                ii = injury_impact(s)
                if not ii.empty:
                    parts["inj"].append(ii)
            except Exception as e:
                print(f"  (lesionados {s} no disponibles: {e})")
        if verbose:
            print(f"  {s}: {len(tg)} equipo-juegos, {len(qg)} QB-juegos", flush=True)
    for kind, lst in parts.items():
        if not lst:
            continue
        new = pd.concat(lst, ignore_index=True)
        path = _hist_path(kind)
        if os.path.exists(path):
            old = pd.read_csv(path)
            if "season" in old.columns and "season" in new.columns:
                old = old[~old["season"].isin(new["season"].unique())]
            else:  # clima: por game_id
                old = old[~old["game_id"].isin(new["game_id"])]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path, index=False, float_format="%.5g")


def load_history():
    out = {}
    for kind in HIST_FILES:
        path = _hist_path(kind)
        out[kind] = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    return out


def refresh_current_season(season=None):
    """Re-descarga solo la temporada en curso (rapido) para que el modelo use
    los juegos de la semana pasada y el reporte de lesionados mas nuevo."""
    season = season or current_nfl_season()
    build_history([season])


# ---------------------------------------------------------------------------
# Clima (pronostico) para juegos futuros
# ---------------------------------------------------------------------------

def forecast_weather(stadium_id, kickoff_utc):
    """Pronostico de Open-Meteo a la hora del juego: temperatura (F), viento
    (mph) y si hay probabilidad alta de lluvia/nieve. None si no se pudo."""
    info = STADIUMS.get(stadium_id)
    if not info:
        return None
    lat, lon, _ = info
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lat}&longitude={lon}&hourly=temperature_2m,wind_speed_10m,wind_gusts_10m,"
           "precipitation_probability,precipitation,snowfall"
           "&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=UTC&forecast_days=16")
    try:
        r = _SESSION.get(url, timeout=8)
        r.raise_for_status()
        h = r.json()["hourly"]
    except Exception as e:
        print(f"(clima no disponible para {stadium_id}: {e})", file=sys.stderr)
        return None
    times = pd.to_datetime(h["time"], utc=True)
    # promedio de las 3 horas del juego
    mask = (times >= kickoff_utc - timedelta(minutes=30)) & (times <= kickoff_utc + timedelta(hours=3))
    if not mask.any():
        return None
    sel = lambda k: np.nanmean(np.array(h[k], dtype=float)[mask])
    precip_prob = sel("precipitation_probability")
    precip = sel("precipitation")
    snow = sel("snowfall")
    return {"temp": round(float(sel("temperature_2m")), 1), "wind": round(float(sel("wind_speed_10m")), 1),
            "gusts": round(float(sel("wind_gusts_10m")), 1),
            "precip_prob": None if np.isnan(precip_prob) else round(float(precip_prob)),
            "precip": 1.0 if ((not np.isnan(precip_prob) and precip_prob >= 50) or precip >= 0.02 or snow > 0) else 0.0,
            "snow": bool(snow > 0)}


def kickoff_utc(gameday, gametime):
    """gameday/gametime de nflverse estan en hora del Este (ET)."""
    from zoneinfo import ZoneInfo
    d = pd.Timestamp(gameday).date()
    hh, mm = (str(gametime) if isinstance(gametime, str) else "13:00").split(":")[:2]
    local = datetime(d.year, d.month, d.day, int(hh), int(mm), tzinfo=ZoneInfo("America/New_York"))
    return pd.Timestamp(local).tz_convert("UTC")


def haversine_miles(a, b):
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    d = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 3959 * 2 * math.asin(math.sqrt(d))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Precarga/refresca el historico de NFL en data/")
    ap.add_argument("--from", dest="start", type=int, default=FIRST_SEASON)
    ap.add_argument("--to", dest="end", type=int, default=None)
    ap.add_argument("--current", action="store_true", help="Solo la temporada en curso")
    a = ap.parse_args()
    if a.current:
        refresh_current_season()
    else:
        build_history(range(a.start, (a.end or current_nfl_season()) + 1))
