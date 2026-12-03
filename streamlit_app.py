"""
Interfaz web (Streamlit) para el sistema de apuestas NBA - reemplaza a los
.bat: se corre desde cualquier navegador (incluido el del celular) una vez
publicada en Streamlit Community Cloud.

No reimplementa el analisis: llama exactamente a las mismas funciones que
ya usan nba_report.py / nba_predict.py / nba_props_predict.py /
nba_track.py. Este archivo solo se encarga de la parte visual (formularios,
tarjetas, tablas) y de que el reentrenamiento se guarde de forma permanente
en GitHub (ver git_sync.py) - mismo patron que apuestas_mlb/streamlit_app.py.

Correr localmente para probar:
    streamlit run streamlit_app.py
"""

import os as _os
_os.environ.setdefault("NBA_CACHE_WRITE_LOCAL", "1")  # ver nba_data._LOCAL_SHARD_DIR

import json
import os
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np

import joblib
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import git_sync
import nba_data as n
import nba_investor_emails as ie
import nba_investors as inv
import nba_props_predict as pp
import nba_props_track as pt
import props_config as pc
import nba_quarters as nq
import lines_track as lt
import data_agents as da

try:  # clave de The Odds API (Settings -> Secrets en Streamlit) para el agente de momios
    if st.secrets.get("ODDS_API_KEY"):
        _os.environ.setdefault("ODDS_API_KEY", st.secrets["ODDS_API_KEY"])
except Exception:
    pass
import nba_report as r
import nba_track as track

st.set_page_config(page_title="NBA Apuestas", page_icon="🏀", layout="wide")


# ---------------------------------------------------------------------------
# Utilidades compartidas (mismo patron que apuestas_mlb/streamlit_app.py)
# ---------------------------------------------------------------------------

class _LiveLog:
    def __init__(self, placeholder, max_lines=300):
        self.placeholder = placeholder
        self.lines = []
        self.max_lines = max_lines

    def write(self, s):
        for part in s.splitlines():
            if part.strip():
                self.lines.append(part)
        self.placeholder.code("\n".join(self.lines[-self.max_lines:]) or " ")

    def flush(self):
        pass


@contextmanager
def live_log(placeholder):
    log = _LiveLog(placeholder)
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = log, log
    try:
        yield log
    finally:
        sys.stdout, sys.stderr = old_out, old_err


def check_password():
    """Si se configuro APP_PASSWORD en Secrets, pide un PIN antes de mostrar
    la app. Si no se configuro, no bloquea nada (util para probar local)."""
    if "APP_PASSWORD" not in st.secrets:
        return True
    if st.session_state.get("_authed"):
        return True
    st.title("🏀 NBA Apuestas")
    with st.form("login"):
        pw = st.text_input("PIN de acceso", type="password")
        submitted = st.form_submit_button("Entrar")
    if submitted:
        if pw == st.secrets["APP_PASSWORD"]:
            st.session_state["_authed"] = True
            st.rerun()
        else:
            st.error("PIN incorrecto.")
    return False


@st.cache_resource
def _load_bundle_cached(path, mtime):
    return joblib.load(path)


def load_bundle(path):
    """Carga un modelo .joblib, cacheado por ruta + fecha de modificacion -
    si se reentrena y el archivo cambia, se vuelve a cargar solo."""
    if not os.path.exists(path):
        return None
    return _load_bundle_cached(path, os.path.getmtime(path))


def _stream_subprocess(cmd, log_placeholder):
    process = subprocess.Popen(
        cmd, cwd=APP_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, encoding="utf-8", errors="replace",
    )
    lines = []
    for line in process.stdout:
        lines.append(line.rstrip("\n"))
        log_placeholder.code("\n".join(lines[-300:]))
    process.wait()
    return process.returncode


def pct(x):
    return "N/D" if x is None else f"{x * 100:.1f}%"


def num(x, nd=1):
    return "N/D" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# Reporte del juego (reemplaza correr_reporte.bat + correr_prediccion.bat)
# ---------------------------------------------------------------------------

def render_team_block(rep, projection, quarters, col):
    t = rep["team"]
    with col:
        st.markdown(f"#### {t['full_name']} ({t['abbreviation']})")
        adv = rep["advanced"]
        if not adv:
            st.warning("Sin datos suficientes para este equipo en la temporada elegida.")
            return
        st.caption(f"{rep['n_games']} juegos en la ventana")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("OffRtg", num(adv["off_rtg"]))
        c2.metric("DefRtg", num(adv["def_rtg"]))
        c3.metric("Net", num(adv["net_rtg"]))
        c4.metric("Pace", num(adv["pace"]))
        c1.metric("eFG%", pct(adv["efg_pct"]))
        c2.metric("TS%", pct(adv["ts_pct"]))
        c3.metric("TOV%", pct(adv["tov_pct"]))
        c4.metric("AST%", pct(adv["ast_pct"]))
        c1.metric("OREB%", pct(adv["oreb_pct"]))
        c2.metric("DREB%", pct(adv["dreb_pct"]))
        c3.metric("Contraataque", num(adv["fast_break_pts"]))
        c4.metric("Pintura", num(adv["points_in_paint"]))

        if rep.get("days_rest") is not None:
            alerta = " ⚠️ BACK-TO-BACK" if rep.get("is_b2b") else ""
            st.caption(f"Descanso: {rep['days_rest']} dia(s){alerta}")

        lp = rep.get("lineup_probable")
        if lp:
            st.markdown(f"**Alineación probable** (más titular en sus últimos "
                        f"{lp['n_games_checked']} juegos - NO confirmada oficialmente, "
                        f"excluye lesionados):")
            for p in lp["players"]:
                st.caption(f"- {p['name']} (titular en {p['starts']}/{lp['n_games_checked']} juegos)")
            if lp.get("excluidos_por_lesion"):
                excl = ", ".join(f"{p['name']} ({p['starts']}/{lp['n_games_checked']})"
                                  for p in lp["excluidos_por_lesion"])
                st.caption(f"⚠️ Excluidos por lesión: {excl}")
        else:
            st.caption("Alineación probable: N/D (sin juegos recientes suficientes).")

        detail = rep.get("injuries_detail") or []
        if detail:
            st.markdown(f"**Lesionados ({len(detail)}, reporte de ESPN al momento):**")
            iconos = {"out": "🔴", "doubtful": "🟠", "questionable": "🟡", "day-to-day": "🟡", "probable": "🟢"}
            for inj in sorted(detail, key=lambda x: list(iconos).index(x["status"].lower())
                              if x["status"].lower() in iconos else 9):
                icono = iconos.get(inj["status"].lower(), "⚪")
                extra = " · ".join(x for x in (inj.get("detail"), f"regreso aprox. {inj['return_date'][:10]}"
                                                 if inj.get("return_date") else "") if x)
                st.caption(f"{icono} **{inj['name']}** — {inj['status']}" + (f" ({extra})" if extra else ""))
        elif rep.get("injuries_auto"):
            st.markdown("**Lesionados (reporte de ESPN):**")
            for inj in rep["injuries_auto"]:
                st.caption(f"- {inj}")
        elif rep.get("injuries_error"):
            st.error(f"No se pudo consultar el reporte de lesionados de ESPN. Revisalo a mano antes de apostar. "
                     f"({rep['injuries_error'][:150]})")
        else:
            st.caption("Lesionados: ninguno reportado por ESPN.")
        if rep.get("injury_impact"):
            st.caption(f"LESIONADO forzado: {rep['injury_impact']['player']} - "
                       f"impacto On/Off: {rep['injury_impact']['raw']}")

        if projection:
            st.metric("Puntos proyectados (formula Fase 1)", num(projection["projected_points"]),
                      help=f"Pace combinado: {num(projection['pace'])}")
        if quarters:
            st.caption(f"Q1: {num(quarters['q1'])}  Q2: {num(quarters['q2'])}  "
                       f"Q3: {num(quarters['q3'])}  Q4: {num(quarters['q4'])}  "
                       f"(muestra: {quarters['n_games_muestra']} juegos)")


def build_full_report_nba(equipo_a, equipo_b, season, last_n, lesionado_a, lesionado_b, local_practica):
    team_a = n.resolve_team(equipo_a)
    team_b = n.resolve_team(equipo_b)
    if team_a["nba_id"] == team_b["nba_id"]:
        raise ValueError(f"'{equipo_a}' y '{equipo_b}' son el mismo equipo.")

    try:
        matchup = n.find_next_matchup(team_a, team_b)
    except Exception:
        matchup = None

    if matchup:
        home_is_a = matchup["home_espn_id"] == team_a["espn_id"]
        team_home, team_away = (team_a, team_b) if home_is_a else (team_b, team_a)
        as_of_date = matchup["date"]
    else:
        team_home, team_away = (team_a, team_b) if local_practica == "A" else (team_b, team_a)
        as_of_date = None

    try:
        rep_a = r.team_side_report(team_a, team_b, season, last_n, lesionado_override=lesionado_a or None,
                                    as_of_date=as_of_date)
        rep_b = r.team_side_report(team_b, team_a, season, last_n, lesionado_override=lesionado_b or None,
                                    as_of_date=as_of_date)
    finally:
        n.flush_cache()

    proj_a = r.project_points(rep_a, rep_b)
    proj_b = r.project_points(rep_b, rep_a)
    q_a = r.quarter_breakdown(proj_a["projected_points"], rep_a["quarter_profile"]) if proj_a else None
    q_b = r.quarter_breakdown(proj_b["projected_points"], rep_b["quarter_profile"]) if proj_b else None

    rep_home, rep_away = (rep_a, rep_b) if team_home is team_a else (rep_b, rep_a)
    ml_row = None
    if rep_home["advanced"] and rep_away["advanced"]:
        ml_row = {}
        for k in rep_home["advanced"].keys():
            ml_row[f"home_{k}"] = rep_home["advanced"].get(k)
            ml_row[f"away_{k}"] = rep_away["advanced"].get(k)
        ml_row["home_days_rest"] = rep_home.get("days_rest")
        ml_row["away_days_rest"] = rep_away.get("days_rest")
        ml_row["home_b2b"] = int(bool(rep_home.get("is_b2b")))
        ml_row["away_b2b"] = int(bool(rep_away.get("is_b2b")))
        ml_row["home_missing_regulars"] = rep_home.get("missing_regulars")
        ml_row["away_missing_regulars"] = rep_away.get("missing_regulars")
        ml_row.update(r.ml_extra_features(rep_home, rep_away))

    return {
        "team_a": team_a, "team_b": team_b, "team_home": team_home, "team_away": team_away,
        "matchup": matchup, "rep_a": rep_a, "rep_b": rep_b, "proj_a": proj_a, "proj_b": proj_b,
        "q_a": q_a, "q_b": q_b, "ml_row": ml_row, "season": season,
    }


def render_nba_report(team_a, team_b, team_home, team_away, matchup, rep_a, rep_b, proj_a, proj_b,
                       q_a, q_b, ml_row, season):
    if matchup:
        st.success(f"Proximo juego real: {matchup['date']} - Local: {team_home['full_name']}")
    else:
        st.info(f"No hay un juego programado entre estos dos equipos en los proximos 14 dias - "
                f"modo practica (local asumido: {team_home['full_name']}).")

    c1, c2 = st.columns(2)
    render_team_block(rep_a, proj_a, q_a, c1)
    render_team_block(rep_b, proj_b, q_b, c2)

    if proj_a and proj_b:
        st.subheader("Marcador proyectado (formula Fase 1)")
        total = proj_a["projected_points"] + proj_b["projected_points"]
        favorito = team_a if proj_a["projected_points"] > proj_b["projected_points"] else team_b
        margen = abs(proj_a["projected_points"] - proj_b["projected_points"])
        st.write(f"**{team_a['full_name']}**: {num(proj_a['projected_points'])}  |  "
                 f"**{team_b['full_name']}**: {num(proj_b['projected_points'])}  |  "
                 f"Total: {num(total)}  |  Favorito (formula): {favorito['full_name']} por {num(margen)}")

    st.subheader("Prediccion con modelo entrenado (Fase 2)")
    bundle_total = load_bundle(os.path.join(APP_DIR, "model_nba_total.joblib"))
    bundle_margin = load_bundle(os.path.join(APP_DIR, "model_nba_margin.joblib"))
    bundle_win = load_bundle(os.path.join(APP_DIR, "model_nba_win.joblib"))
    if not (bundle_total and bundle_margin):
        st.warning("Todavia no hay modelos entrenados de equipo - ve a 'Reentrenar modelos'.")
        return
    if not ml_row:
        st.warning("No hay suficientes datos recientes de alguno de los dos equipos para predecir con el modelo.")
        return

    def _predict(bundle, row):
        X = r.model_input(bundle, row)
        model = bundle["model"]
        return model.predict_proba(X)[0, 1] if hasattr(model, "predict_proba") else model.predict(X)[0]

    pred_total = _predict(bundle_total, ml_row)
    pred_margin = _predict(bundle_margin, ml_row)
    # Money line calculado DESDE el margen predicho (antes era un modelo
    # aparte que a veces contradecia al spread: DEN +3.8 pero "PHI 62.5%").
    prob_home_win = r.win_prob_from_margin(pred_margin, bundle_margin)

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Puntos totales ({bundle_total['model_name']})", num(pred_total))
    c2.metric(f"Margen local, {team_home['abbreviation']}-{team_away['abbreviation']} "
              f"({bundle_margin['model_name']})", f"{pred_margin:+.1f}")
    favorito_ml = team_home if prob_home_win >= 0.5 else team_away
    prob_fav = prob_home_win if prob_home_win >= 0.5 else 1 - prob_home_win
    c3.metric("Probabilidad de ganar", f"{favorito_ml['abbreviation']} {prob_fav*100:.1f}%",
              help=f"Sale del margen predicho y del error tipico del modelo, asi siempre coincide con el "
                   f"spread. Probabilidad de que gane el local ({team_home['full_name']}): {prob_home_win*100:.1f}%")

    # Mercado (agente de momios, si hay clave de The Odds API)
    mkt = ((((st.session_state.get("agents_report") or {}).get("reports") or {}).get("momios") or {})
           .get("mercado") or {}).get(str(matchup["event_id"]) if matchup else "")
    if mkt:
        st.caption(f"💹 Mercado ({mkt['casas']} casas): total {mkt['total']} (modelo {num(pred_total)}) · "
                   f"spread local {mkt['spread_local']:+} (modelo {-pred_margin:+.1f}) · "
                   f"gana el local {mkt['prob_local']:.0%} (modelo {prob_home_win:.0%})")

    # Aviso si la formula simple (Fase 1) y el modelo no coinciden en el favorito
    if proj_a and proj_b:
        fav_formula = team_a if proj_a["projected_points"] > proj_b["projected_points"] else team_b
        if fav_formula["espn_id"] != favorito_ml["espn_id"]:
            st.info(f"La formula simple (arriba) ve favorito a {fav_formula['full_name']}, pero el modelo entrenado "
                    f"ve a {favorito_ml['full_name']}. Toma como referencia el MODELO: es el que se prueba contra "
                    f"juegos reales cada noche; la formula es solo un calculo de apoyo.")

    if matchup and st.session_state.get("nba_log_this", True):
        track.log_prediction({
            "logged_date": date.today().isoformat(), "event_id": matchup["event_id"],
            "game_date": matchup["date"], "home_team": team_home["abbreviation"],
            "away_team": team_away["abbreviation"],
            "home_espn_id": team_home["espn_id"], "away_espn_id": team_away["espn_id"],
            "pred_total": pred_total, "model_total": bundle_total["model_name"], "baseline_total": None,
            "pred_margin": pred_margin, "model_margin": bundle_margin["model_name"], "baseline_margin": None,
            "pred_prob_home_win": prob_home_win, "model_win": "desde margen (" + bundle_margin["model_name"] + ")",
            "actual_home_points": None, "actual_away_points": None, "actual_total": None,
            "actual_margin": None, "actual_home_win": None, "evaluated": False,
        })
        st.caption("Prediccion guardada en predictions_log_nba.csv para evaluar despues del juego.")


def render_reporte_tab():
    st.header("📋 Reporte del juego")
    st.caption("Metricas avanzadas de ventana movil, proyeccion por formula (Fase 1) y prediccion "
               "con modelo entrenado (Fase 2: puntos totales, spread, money line). 1-2 min.")

    team_names = sorted(t["full_name"] for t in n.TEAMS)
    with st.form("form_reporte_nba"):
        c1, c2 = st.columns(2)
        equipo_a = c1.selectbox("Equipo A", team_names, index=0)
        equipo_b = c2.selectbox("Equipo B", team_names, index=min(1, len(team_names) - 1))
        with st.expander("Opciones avanzadas"):
            season = st.number_input("Temporada (anio en que TERMINA)", value=n.current_nba_season(), step=1)
            last_n = st.number_input("Ventana movil (juegos)", value=r.DEFAULT_LAST_N, step=1, min_value=3)
            lesionado_a = st.text_input("Forzar lesionado Equipo A (impacto On/Off)")
            lesionado_b = st.text_input("Forzar lesionado Equipo B (impacto On/Off)")
            local_practica = st.radio("Si NO hay juego real programado, quien es local:", ["A", "B"],
                                       horizontal=True)
            st.session_state["nba_log_this"] = st.checkbox(
                "Guardar esta prediccion en el historial de seguimiento (solo si hay juego real)", value=True)
        submitted = st.form_submit_button("Generar reporte", type="primary", use_container_width=True)

    if submitted:
        with st.spinner("Calculando metricas avanzadas de ambos equipos..."):
            try:
                result = build_full_report_nba(equipo_a, equipo_b, int(season), int(last_n),
                                                lesionado_a, lesionado_b, local_practica)
                st.session_state["nba_report_result"] = result
                st.session_state["nba_report_error"] = None
            except Exception as e:
                st.session_state["nba_report_result"] = None
                st.session_state["nba_report_error"] = f"{type(e).__name__}: {e}"

    if st.session_state.get("nba_report_error"):
        st.error(st.session_state["nba_report_error"])
    if st.session_state.get("nba_report_result"):
        render_nba_report(**st.session_state["nba_report_result"])


# ---------------------------------------------------------------------------
# Props de jugador (reemplaza correr_prediccion_props.bat)
# ---------------------------------------------------------------------------

def render_props_tab():
    st.header("🏀 Props de jugador")
    st.caption("Puntos, rebotes y asistencias de un jugador en su proximo juego real. Despues de predecir, "
               "mueve la linea para ver como cambia la probabilidad del over.")

    team_names = sorted(t["full_name"] for t in n.TEAMS)
    with st.form("form_props"):
        jugador = st.text_input("Jugador (nombre o parte del nombre)")
        c1, c2 = st.columns(2)
        equipo_jugador = c1.selectbox("Equipo del jugador", team_names, index=0)
        equipo_rival = c2.selectbox("Equipo rival", team_names, index=min(1, len(team_names) - 1))
        c3, c4 = st.columns(2)
        season = c3.number_input("Temporada (anio en que TERMINA)", value=n.current_nba_season(), step=1,
                                  key="props_season")
        window = c4.number_input("Ventana movil (juegos)", value=pp.WINDOW, step=1, min_value=3,
                                  key="props_window")
        log_this = st.checkbox(
            "Guardar esta prediccion en el historial de seguimiento (solo si hay juego real)", value=True)
        submitted = st.form_submit_button("Predecir", type="primary", use_container_width=True)

    # El resultado se guarda en session_state: asi, al mover una linea o el
    # momio (lo que hace que Streamlit vuelva a correr la pagina), la
    # prediccion sigue en pantalla sin volver a descargar nada.
    if submitted:
        result = _compute_props(jugador, equipo_jugador, equipo_rival, int(season), int(window), log_this)
        if result is None:
            st.session_state.pop("props_result", None)
            return
        st.session_state["props_result"] = result
        st.session_state["props_run_id"] = st.session_state.get("props_run_id", 0) + 1

    result = st.session_state.get("props_result")
    if result:
        _render_props_result(result, st.session_state.get("props_run_id", 0))


def _compute_props(jugador, equipo_jugador, equipo_rival, season, window, log_this):
    team = n.resolve_team(equipo_jugador)
    opponent = n.resolve_team(equipo_rival)

    player_id, player_name = n.resolve_player_espn(team["espn_id"], jugador, season=season)
    if not player_id:
        st.error(f"No encontre a '{jugador}' en el roster de {team['full_name']} (temporada {season}).")
        return None

    bundles = {k: load_bundle(os.path.join(APP_DIR, f"model_props_{k}.joblib")) for k in pc.TARGETS}
    bundles = {k: b for k, b in bundles.items() if b}
    if not bundles:
        st.warning("Todavia no hay modelos de props entrenados - ve a 'Reentrenar modelos'.")
        return None

    try:
        matchup = n.find_next_matchup(team, opponent)
    except Exception:
        matchup = None
    as_of_date = matchup["date"] if matchup else None

    with st.spinner(f"Calculando historial reciente de {player_name}..."):
        try:
            recent = pp.player_recent_games(team["espn_id"], player_id, season, window=window)
            rep_team = r.team_side_report(team, opponent, season, window, as_of_date=as_of_date)
            rep_opp = r.team_side_report(opponent, team, season, window, as_of_date=as_of_date)
        finally:
            n.flush_cache()

    if len(recent) < 3:
        st.warning(f"Muy pocos juegos recientes registrados ({len(recent)}) para predecir con confianza.")
        return None
    if not rep_team["advanced"] or not rep_opp["advanced"]:
        st.warning("No hay suficientes datos de equipo recientes para calcular el contexto del rival.")
        return None

    is_home = str(matchup.get("home_espn_id")) == str(team["espn_id"]) if matchup else None
    with st.spinner("Revisando que tanto permite el rival a jugadores de su posicion..."):
        try:
            opp_allowed = pp.opp_allowed_by_position(opponent, season, pp.pdata.main_group(recent), window=window)
        except Exception:
            opp_allowed = None
        finally:
            n.flush_cache()
    with st.spinner("Revisando companeros lesionados..."):
        try:
            team_players = pp.team_players_recent_games(team["espn_id"], season, window=window)
        except Exception:
            team_players = {}
        try:
            opp_players = pp.team_players_recent_games(opponent["espn_id"], season, window=window)
        except Exception:
            opp_players = {}
        finally:
            n.flush_cache()
    manual_out = _manual_out()
    absent, out_names, doubt_names = pp.absent_teammates(rep_team, team_players, player_id=player_id,
                                                         manual_out=manual_out)
    opp_absent, opp_out_names, _ = pp.absent_teammates(rep_opp, opp_players, manual_out=manual_out)
    row = pp.build_props_row(recent, rep_team, rep_opp, is_home=is_home, opp_allowed=opp_allowed, season=season,
                             absent=absent, opp_absent=opp_absent)

    raw = pp.predict_row(bundles, row)
    preds = {k: {"pred": v, "model_name": bundles[k]["model_name"], "baseline": row[pc.avg_feature(k)],
                 "mediana": statistics.median(pc.stat_value(g, k) for g in recent),
                 "sigma_curve": bundles[k].get("sigma_curve")}
             for k, v in raw.items()}

    if matchup and log_this and all(k in preds for k in ("points", "rebounds", "assists")):
        pt.log_prediction(pt.build_log_row(
            event_id=matchup["event_id"], game_date=matchup["date"],
            player_id=player_id, player_name=player_name,
            team=team["full_name"], team_espn_id=team["espn_id"], opponent=opponent["full_name"],
            pred_points=preds["points"]["pred"], model_points=preds["points"]["model_name"],
            baseline_points=preds["points"]["baseline"],
            pred_rebounds=preds["rebounds"]["pred"], model_rebounds=preds["rebounds"]["model_name"],
            baseline_rebounds=preds["rebounds"]["baseline"],
            pred_assists=preds["assists"]["pred"], model_assists=preds["assists"]["model_name"],
            baseline_assists=preds["assists"]["baseline"],
        ))
        st.toast("Prediccion guardada en el historial de seguimiento.")

    return {
        "player_name": player_name, "team": team["full_name"], "opponent": opponent["full_name"],
        "recent": [{k: g[k] for k in ("points", "rebounds", "assists")} for g in recent],
        "days_rest": rep_team.get("days_rest"), "is_b2b": rep_team.get("is_b2b"),
        "preds": preds,
        "out_names": out_names, "doubt_names": doubt_names, "opp_out_names": opp_out_names,
        "proj_minutes": row.get("proj_minutes"),
        "vacated": {k: row[k] for k in row if k.startswith("vacated_")},
        # Datos del juego real (para registrar apuestas); None si no hay
        # partido programado entre estos dos equipos.
        "game": {"event_id": matchup["event_id"], "game_date": matchup["date"], "player_id": player_id,
                 "team_espn_id": team["espn_id"]} if matchup else None,
    }


def _register_bet(res, stat, p, line, side, momio, ou):
    p_side = ou["p_over"] if side == "OVER" else ou["p_under"]
    p_needed = pp.american_to_prob(momio)
    pt.log_bet({
        **res["game"], "player_name": res["player_name"], "team": res["team"], "opponent": res["opponent"],
        "stat": stat, "line": line, "side": side, "odds": momio,
        "pred": round(p["pred"], 2), "model": p["model_name"],
        "p_model": round(p_side, 4), "p_needed": round(p_needed, 4), "edge": round(p_side - p_needed, 4),
    }, log_path=os.path.join(APP_DIR, pt.BETS_PATH))
    ok, msg = git_sync.commit_and_push([pt.BETS_PATH], f"Apuesta registrada: {res['player_name']} {stat} "
                                       f"{side} {line}", st.secrets, APP_DIR)
    label = pt.STAT_LABELS[stat].lower()
    st.toast(f"Registrada: {res['player_name']} {side.lower()} {line} {label} ({momio:+d})"
             + ("" if ok else " - ojo: no se pudo guardar en GitHub"))


def _render_props_result(res, run_id):
    st.subheader(f"{res['player_name']} ({res['team']}) vs {res['opponent']}")
    recent = res["recent"]
    st.caption(f"Ultimos {len(recent)} juegos: " + ", ".join(
        f"{g['points']:.0f}p/{g['rebounds']:.0f}r/{g['assists']:.0f}a" for g in recent))
    if res.get("days_rest") is not None:
        alerta = " ⚠️ BACK-TO-BACK" if res.get("is_b2b") else ""
        st.caption(f"Descanso del equipo: {res['days_rest']} dia(s){alerta}")
    if res.get("out_names"):
        v = res["vacated"]
        st.info(f"🚑 Fuera hoy: {', '.join(res['out_names'])}. Dejan libres ~{v['vacated_points']:.0f} pts, "
                f"{v['vacated_rebounds']:.0f} reb, {v['vacated_assists']:.0f} ast y {v['vacated_minutes']:.0f} min "
                f"(de su misma posicion: {v['vacated_points_same_pos']:.0f} pts). Ya esta en la prediccion.")
    if res.get("opp_out_names"):
        st.caption(f"🛡️ Fuera en el rival: {', '.join(res['opp_out_names'])} (ya esta en la prediccion)")
    if res.get("proj_minutes"):
        st.caption(f"⏱️ Minutos proyectados hoy: {res['proj_minutes']:.1f}")
    if res.get("doubt_names"):
        st.caption("⚠️ En duda (no se cuentan como fuera; revisa antes del juego): " + ", ".join(res["doubt_names"]))

    momio = st.number_input("Momio del over (americano)", value=-110, step=5,
                             key=f"props_momio_{run_id}",
                             help="El momio que te da tu casa. -110 es el mas comun.")

    for idx, stat in enumerate(res["preds"]):
        if idx % 3 == 0:
            cols = st.columns(3)
        col = cols[idx % 3]
        label = pc.LABELS[stat]
        p = res["preds"][stat]
        pred = p["pred"]
        with col:
            st.metric(f"{label} ({p['model_name']})", num(pred),
                      delta=f"{pred - p['baseline']:+.1f} vs. promedio propio")
            st.caption(f"Mediana ultimos {len(recent)}: {p['mediana']:.1f}")
            # Linea inicial = la prediccion redondeada a .5 (lo mas cercano a
            # "50/50" para el modelo). La key cambia en cada nueva prediccion
            # para que el valor inicial se reinicie con el nuevo jugador.
            line = st.number_input(f"Linea {label.lower()}", value=float(pp.default_line(pred)), step=1.0,
                                    min_value=0.5, format="%.1f", key=f"props_line_{stat}_{run_id}")
            if not p.get("sigma_curve"):
                st.caption("Reentrena los modelos para ver probabilidades.")
                continue
            ou = pp.over_under({"sigma_curve": p["sigma_curve"]}, pred, line, momio)
            st.session_state.setdefault("single_lines", {})[stat] = (line, pred, ou["p_over"] if ou else None,
                                                                      p["model_name"])
            st.progress(ou["p_over"], text=f"Over {line:.1f}: **{ou['p_over']:.0%}**")
            if ou["edge"] > 0:
                st.success(f"Over con ventaja: {ou['p_over']:.0%} vs {ou['p_needed']:.0%} que pide el momio "
                           f"({ou['edge']:+.1%})")
            else:
                st.caption(f"Sin ventaja en el over: el modelo le da {ou['p_over']:.0%}, "
                           f"el momio pide {ou['p_needed']:.0%}. Prueba una linea mas baja.")
            if res.get("game"):
                if st.button("Aposte over", key=f"bet_{stat}_OVER_{run_id}", use_container_width=True):
                    _register_bet(res, stat, p, line, "OVER", momio, ou)

    if res.get("game"):
        st.divider()
        if st.button("💾 Guardar estas lineas de la casa (aunque no apuestes)", key=f"save_single_{run_id}",
                     help="Cambia cada linea a la que da tu casa y guardalas: asi medimos al modelo contra "
                          "lineas reales"):
            g = res["game"]
            rows_ = [{"market": "prop", "event_id": g["event_id"], "game_date": g["game_date"],
                      "subject_id": g["player_id"], "subject": res["player_name"],
                      "team_espn_id": g["team_espn_id"], "stat": k, "line": v[0], "odds": momio,
                      "pred": round(v[1], 2), "p_over": round(v[2], 4) if v[2] is not None else None, "model": v[3]}
                     for k, v in (st.session_state.get("single_lines") or {}).items()]
            _save_house_lines(rows_, f"Lineas de la casa: {res['player_name']}")


# ---------------------------------------------------------------------------
# Props de TODOS los juegos del dia
# ---------------------------------------------------------------------------

def render_slate_tab():
    st.header("📅 Props de todos los juegos de hoy")
    st.caption("Predice todos los props de todos los jugadores (12+ min) de los juegos del dia. "
               "Escribe la linea de tu casa en la columna 'Linea' y se recalculan las probabilidades.")

    bundles = {k: load_bundle(os.path.join(APP_DIR, f"model_props_{k}.joblib")) for k in pc.TARGETS}
    bundles = {k: b for k, b in bundles.items() if b}
    if not bundles:
        st.warning("Todavia no hay modelos de props entrenados - ve a 'Reentrenar modelos'.")
        return

    c1, c2 = st.columns([2, 1])
    dia = c1.date_input("Dia de los juegos", value=date.today(), key="slate_day")
    c2.write("")
    recalc = st.session_state.pop("slate_recalc", False)
    if c2.button("Cargar juegos", type="primary", use_container_width=True) or recalc:
        n._INJURY_CACHE.update(at=0, league=None)  # reporte de lesionados al momento
        _run_agents_ui(dia)
        bar = st.progress(0.0, text="Buscando juegos...")
        try:
            df = pp.predict_slate(bundles, game_date=dia, manual_out=_manual_out(),
                                  on_progress=lambda t, f: bar.progress(min(max(f, 0.0), 1.0), text=t))
        except Exception as e:
            bar.empty()
            st.error(f"No se pudieron cargar los juegos: {e}")
            return
        bar.empty()
        if df.empty:
            st.info("No hay juegos ese dia.")
            st.session_state.pop("slate_df", None)
            return
        st.session_state["slate_df"] = df
        st.session_state["slate_run"] = st.session_state.get("slate_run", 0) + 1
        for k in pc.TARGETS:
            st.session_state.pop(f"slate_lines_{k}", None)

    df = st.session_state.get("slate_df")
    if df is None:
        st.info("Toca 'Cargar juegos'. La primera vez del dia tarda unos minutos (descarga los juegos "
                "recientes de cada equipo); despues queda en cache.")
        return
    run = st.session_state.get("slate_run", 0)

    st.caption(f"{len(df)} jugadores · {df['event_id'].nunique()} juegos")
    if _manual_out_editor(sorted(df["player"].unique()), key="slate"):
        st.session_state["slate_recalc"] = True
        st.rerun()

    tab_picks, tab_todos = st.tabs(["⭐ Picks recomendados", "📋 Todos los jugadores"])
    with tab_picks:
        _render_recommended_picks(df, bundles, run)
    with tab_todos:
        _render_slate_table(df, bundles, run)


def _save_house_lines(rows, msg):
    """Guarda lineas reales de la casa y las sube a GitHub."""
    k = lt.log_lines(rows, path=os.path.join(APP_DIR, lt.LINES_PATH))
    ok, info = git_sync.commit_and_push([lt.LINES_PATH], msg, st.secrets, APP_DIR)
    st.toast(f"{k} linea(s) guardada(s)" + ("" if ok else " (no se pudo subir a GitHub)"))


def _run_agents_ui(dia):
    """Corre los agentes de datos EN PARALELO antes de predecir: dejan los
    datos limpios en el cache y las predicciones corren despues mas rapido."""
    with st.status("🛰️ Agentes de datos trabajando en paralelo...", expanded=False) as box:
        def prog(name, rep_, frac):
            icon = {"ok": "✅", "avisos": "⚠️", "parcial": "🟠", "error": "❌"}.get(rep_["estado"], "")
            box.write(f"{icon} {name}: {rep_['registros']} registros, {rep_['limpiados']} limpiados "
                      f"({rep_['segundos']}s)")
        try:
            _, reps = da.run_agents(dia, on_progress=prog)
        except Exception as e:
            box.update(label=f"Agentes: no se pudieron correr ({e})", state="error")
            return {}
        st.session_state["agents_report"] = {"dia": str(dia), "reports": reps}
        malos = [k for k, v in reps.items() if v["estado"] in ("error", "parcial")]
        total = max((v.get("total_segundos", 0) for v in reps.values()), default=0)
        box.update(label=(f"🛰️ Agentes listos en {total:.0f}s" + (f" · revisar: {', '.join(malos)}" if malos else "")),
                   state="error" if malos else "complete")
    return reps


def render_agents_tab():
    st.header("🛰️ Fuentes de datos (agentes)")
    st.caption("Un agente por fuente trabajando en paralelo. Cada uno descarga, limpia y valida su fuente "
               "antes de que el modelo la use. Corren solos al tocar 'Cargar juegos'.")
    dia = st.date_input("Dia", value=date.today(), key="agents_day")
    if st.button("Correr agentes ahora", type="primary"):
        _run_agents_ui(dia)
    data = st.session_state.get("agents_report")
    if not data:
        st.info("Todavia no corren los agentes en esta sesion.")
        return
    reps = data["reports"]
    st.caption(f"Ultima corrida: juegos del {data['dia']}")
    st.dataframe(da.reports_table(reps), hide_index=True, use_container_width=True)
    for name in da.AGENTS:
        rep_ = reps.get(name)
        if not rep_:
            continue
        with st.expander(f"{name} — {rep_['fuente']}"):
            if name == "noticias" and rep_.get("noticias"):
                for a in rep_["noticias"][:40]:
                    flags = " ".join(f"`{f}`" for f in a["alertas"])
                    st.markdown(f"**{a['equipo']}** · {a['titular']} {flags}  \n"
                                f"<small>{a['publicado'][:16].replace('T', ' ')} · [ver nota]({a['link']})</small>",
                                unsafe_allow_html=True)
            elif rep_.get("detalle"):
                st.write(rep_["detalle"])
            for a in rep_["avisos"][:30]:
                st.caption(f"⚠️ {a}")
            for e in rep_["errores"][:30]:
                st.caption(f"❌ {e}")
            if not rep_["avisos"] and not rep_["errores"]:
                st.caption("Sin problemas.")


def _manual_out():
    return {x.lower() for x in st.session_state.get("manual_out") or ()}


def _manual_out_editor(names, key):
    """Bajas confirmadas de ultimo minuto (ej. al salir los quintetos 30 min
    antes): se cuentan como FUERA en todos los calculos (props de sus
    companeros y rivales, picks, totales 1Q/2Q). Regresa True si se pidio
    recalcular."""
    with st.expander("🚨 Bajas de ultimo minuto (marcar y recalcular)"):
        st.caption("Si confirman que un jugador NO juega y el reporte de ESPN aun no lo dice, marcalo aqui "
                   "y recalcula. Se aplica a todas las secciones mientras tengas la app abierta.")
        current = [x for x in (st.session_state.get("manual_out") or []) if x in names]
        sel = st.multiselect("Jugadores fuera (confirmado)", names, default=current, key=f"mo_sel_{key}")
        if st.button("Recalcular con estas bajas", key=f"mo_btn_{key}"):
            st.session_state["manual_out"] = sel
            return True
    return False


def _render_pick_card(p, bundles, momio, run, origen="recomendado"):
    """Una tarjeta de pick: linea, aciertos, prob. realista, 'Probar otra
    linea' y boton 'Aposte'."""
    label = pc.LABELS[p["prop"]]
    if origen == "manual":
        icono, nota = "👤", " · *agregado por ti*"
    elif p.get("solido", True):
        icono, nota = "⭐", ""
    else:
        icono, nota = "⚠️", " · *no pasa todas las pruebas (relleno)*"
    col1, col2 = st.columns([4, 1])
    col1.markdown(
        f"{icono} **{p['player']}** ({p['team_abbr']}) — Mas de **{p['line']:.1f}**{nota}  \n"
        f"La rompio **{p['hits']} de {p['n']}** · prob. realista {p['p_model']:.0%} · "
        f"prediccion {p['pred']:.1f} (promedio {p['avg']:.1f}) · {p['min']:.0f} min"
        + (f"  \n🚑 Fuera en su equipo: {p['companeros_fuera']}" if p["companeros_fuera"] else ""))
    # Historial contra el rival de hoy (agente "rivales"), solo informativo
    h2h = (((st.session_state.get("agents_report") or {}).get("reports") or {}).get("rivales") or {}) \
        .get("jugadores", {}).get(str(p["player_id"]))
    if h2h and h2h.get(p["prop"]) is not None:
        col1.caption(f"🆚 Contra este rival: {h2h[p['prop']]} {label.lower()} en {h2h['n']} juego(s) "
                     f"(su promedio reciente: {h2h.get('base_' + p['prop'])})"
                     + (" · poca muestra" if h2h["n"] < 3 else ""))
    adv = da.ADVANCED.get(str(p["player"]).lower(), {})
    if p["prop"] == "assists" and adv.get("asist_potenciales") is not None:
        col1.caption(f"📊 Asistencias potenciales: {adv['asist_potenciales']} por juego (ultimos 10)")
    if p["prop"] == "rebounds" and adv.get("oport_rebote") is not None:
        col1.caption(f"📊 Oportunidades de rebote: {adv['oport_rebote']} por juego (ultimos 10)")
    key = f"{run}_{origen}_{p['event_id']}_{p['player_id']}_{p['prop']}"
    e1, e2 = col1.columns([1, 2])
    my_line = e1.number_input("Probar otra linea", value=float(p["line"]), step=1.0, min_value=0.5,
                              format="%.1f", key=f"pick_line_{key}")
    curve = bundles[p["prop"]].get("sigma_curve")
    p_new, hits_new, n_new = pp.evaluate_line(p["pred"], p["recent"] or [], curve, my_line)
    if my_line != p["line"]:
        prob_txt = f"prob. realista **{p_new:.0%}**" if p_new is not None else ""
        e2.markdown(f"<br>Mas de **{my_line:.1f}**: {prob_txt} · la rompio **{hits_new} de {n_new}**",
                    unsafe_allow_html=True)
    if col2.button("Aposte", key=f"pick_bet_{key}", use_container_width=True):
        p_needed = pp.american_to_prob(momio)
        p_bet = p_new if p_new is not None else p["p_model"]
        pt.log_bet({
            "event_id": p["event_id"], "game_date": p["game_date"], "player_id": p["player_id"],
            "player_name": p["player"], "team": p["team"], "team_espn_id": p["team_espn_id"],
            "opponent": p["opponent"], "stat": p["prop"], "line": my_line, "side": "OVER",
            "odds": momio, "pred": round(p["pred"], 2),
            "model": "pick manual" if origen == "manual" else "pick recomendado",
            "p_model": round(p_bet, 4), "p_needed": round(p_needed, 4), "edge": round(p_bet - p_needed, 4),
        }, log_path=os.path.join(APP_DIR, pt.BETS_PATH))
        ok, msg = git_sync.commit_and_push([pt.BETS_PATH], f"Pick registrado: {p['player']}", st.secrets, APP_DIR)
        st.toast(f"Registrado: {p['player']} mas de {my_line} {label.lower()}"
                 + ("" if ok else " (no se pudo guardar en GitHub)"))


def _render_recommended_picks(df, bundles, run):
    if "recent_points" not in df.columns:
        st.info("Vuelve a tocar 'Cargar juegos' para calcular los picks recomendados.")
        return
    c1, c2 = st.columns([2, 1])
    per_stat = c1.radio("Jugadores por categoria", [1, 2], index=1, horizontal=True, key="picks_per_stat")
    momio = c2.number_input("Momio", value=-110, step=5, key="picks_momio",
                            help="Las lineas seguras suelen pagar menos (ej. -150). Pon el que te de tu casa.")
    picks = pp.recommend_picks(df, bundles, per_stat=per_stat)
    st.caption(
        f"Por cada partido, en PUNTOS, REBOTES y ASISTENCIAS: ⭐ = pasa todas las pruebas ({pp.PICK_MIN_MINUTES}+ "
        f"minutos estables, sin lesion, la rompio en {pp.PICK_MIN_HIT:.0%}+ de sus juegos y el modelo lo ve "
        f"arriba). ⚠️ = relleno para completar la categoria: el mejor que sigue, con su linea mas segura, pero "
        f"NO paso todas las pruebas. 👤 = jugador que agregaste tu. En todos puedes probar otra linea.")

    iconos = {"points": "🏀 Puntos", "rebounds": "💪 Rebotes", "assists": "🎯 Asistencias"}
    for event_id in df["event_id"].unique():
        gdf = df[df["event_id"] == event_id]
        g = picks[picks["event_id"] == event_id] if not picks.empty else picks
        r0 = gdf.iloc[0]
        st.subheader(f"{r0['team_abbr']} vs {r0['opp_abbr']}")
        alerta = set((((st.session_state.get("agents_report") or {}).get("reports") or {}).get("auditor") or {})
                     .get("categorias_en_alerta") or [])
        for k in pp.PICK_PROPS:
            st.markdown(f"**{iconos[k]}**")
            if k in alerta:
                st.warning("🔎 El auditor marco esta categoria EN ALERTA (ultimamente falla mas de lo normal): "
                           "tomala con mas cuidado. Detalle en 'Fuentes de datos'.")
            gk = g[g["prop"] == k] if not g.empty else g
            if gk.empty:
                st.caption("Ningun jugador con minutos suficientes para esta categoria.")
            shown = set()
            for _, p in gk.iterrows():
                shown.add(p["player_id"])
                _render_pick_card(p, bundles, momio, run)
            # Agregar jugadores a mano
            opciones = {f"{x['player']} ({x['team_abbr']})": x["player_id"]
                        for _, x in gdf.sort_values("min", ascending=False).iterrows()
                        if x["player_id"] not in shown}
            elegidos = st.multiselect(f"➕ Agregar jugador en {iconos[k].split(' ', 1)[1].lower()}",
                                      list(opciones), key=f"add_{run}_{event_id}_{k}")
            for nombre in elegidos:
                row = gdf[gdf["player_id"] == opciones[nombre]].iloc[0]
                mp = pp.player_pick(row, k, bundles)
                if mp:
                    _render_pick_card(mp, bundles, momio, run, origen="manual")
                else:
                    st.caption(f"{nombre}: no hay suficientes juegos recientes para calcularlo.")
        st.divider()


def _render_slate_table(df, bundles, run):
    available = [k for k in pc.TARGETS if f"pred_{k}" in df.columns]
    f1, f2, f3 = st.columns([2, 2, 1])
    stat = f1.selectbox("Prop", available, format_func=lambda k: pc.LABELS[k], key="slate_stat")
    equipos = f2.multiselect("Equipos", sorted(df["team_abbr"].unique()), key="slate_teams")
    momio = f3.number_input("Momio", value=-110, step=5, key="slate_momio")
    solo_valor = st.toggle("Solo jugadas con ventaja (ordenadas de mayor a menor)", key="slate_value")

    view = df if not equipos else df[df["team_abbr"].isin(equipos)]
    lines_key = f"slate_lines_{stat}"
    lines = st.session_state.setdefault(lines_key, {})
    curve = bundles[stat].get("sigma_curve")

    table = []
    for _, row in view.iterrows():
        pred = row[f"pred_{stat}"]
        line = lines.get(row["player_id"], pp.default_line(pred))
        ou = pp.over_under({"sigma_curve": curve}, pred, line, momio) if curve else None
        table.append({
            "player_id": row["player_id"], "Jugador": row["player"],
            "Partido": f"{row['team_abbr']} vs {row['opp_abbr']}", "Min": row["min"],
            "Prediccion": round(pred, 1), "Promedio": round(row[f"avg_{stat}"], 1)
            if pd.notna(row.get(f"avg_{stat}")) else None,
            "Fuera en su equipo": row.get("companeros_fuera") or "",
            "Linea": float(line),
            "Over %": round(ou["p_over"] * 100) if ou else None,
            "Ventaja %": round(ou["edge"] * 100, 1) if ou else None,
            "Aposte": "",
        })
    tdf = pd.DataFrame(table)
    if solo_valor and "Ventaja %" in tdf and curve:
        tdf = tdf[tdf["Ventaja %"] > 0].sort_values("Ventaja %", ascending=False)
    if tdf.empty:
        st.info("Ninguna jugada con ventaja con estas lineas.")
        return
    if not curve:
        st.caption("Reentrena los modelos para ver probabilidades.")

    edited = st.data_editor(
        tdf, key=f"slate_editor_{stat}_{run}_{len(lines)}", hide_index=True, use_container_width=True,
        column_order=["Jugador", "Partido", "Min", "Prediccion", "Promedio", "Fuera en su equipo", "Linea", "Over %",
                      "Ventaja %", "Aposte"],
        disabled=["Jugador", "Partido", "Min", "Prediccion", "Promedio", "Fuera en su equipo", "Over %",
                  "Ventaja %"],
        column_config={
            "Linea": st.column_config.NumberColumn(step=0.5, format="%.1f", min_value=0.5),
            "Over %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
            "Ventaja %": st.column_config.NumberColumn(format="%+.1f"),
            "Aposte": st.column_config.SelectboxColumn(options=["", "OVER"],
                                                       help="Marca lo que apostaste y registralo abajo"),
        },
    )

    # Si cambiaste alguna linea, se guarda y se recalcula la tabla.
    changed = False
    for _, e in edited.iterrows():
        orig = tdf.loc[tdf["player_id"] == e["player_id"], "Linea"].iloc[0]
        if pd.notna(e["Linea"]) and float(e["Linea"]) != float(orig):
            lines[e["player_id"]] = float(e["Linea"])
            changed = True
    if changed:
        st.rerun()

    if lines and st.button(f"💾 Guardar las {len(lines)} linea(s) de la casa que escribiste ({pc.LABELS[stat]})",
                           key=f"save_lines_{stat}_{run}",
                           help="Aunque no apuestes: sirve para medir al modelo contra tus lineas reales"):
        rows_ = []
        for pid, ln in lines.items():
            m_ = view[view["player_id"] == pid]
            if m_.empty:
                continue
            src = m_.iloc[0]
            ou_ = pp.over_under({"sigma_curve": curve}, src[f"pred_{stat}"], ln, momio) if curve else None
            rows_.append({"market": "prop", "event_id": src["event_id"], "game_date": src["game_date"],
                          "subject_id": src["player_id"], "subject": src["player"],
                          "team_espn_id": src["team_espn_id"], "stat": stat, "line": ln, "odds": momio,
                          "pred": round(src[f"pred_{stat}"], 2), "p_over": round(ou_["p_over"], 4) if ou_ else None,
                          "model": bundles[stat]["model_name"]})
        _save_house_lines(rows_, f"Lineas de la casa: {len(rows_)} props")

    marcadas = edited[edited["Aposte"] == "OVER"]
    if len(marcadas) and st.button(f"Registrar {len(marcadas)} apuesta(s) marcada(s)", type="primary"):
        for _, e in marcadas.iterrows():
            src = view[view["player_id"] == e["player_id"]].iloc[0]
            pred = src[f"pred_{stat}"]
            ou = pp.over_under({"sigma_curve": curve}, pred, float(e["Linea"]), momio) if curve else None
            p_side = (ou["p_over"] if e["Aposte"] == "OVER" else ou["p_under"]) if ou else None
            p_needed = pp.american_to_prob(momio)
            pt.log_bet({
                "event_id": src["event_id"], "game_date": src["game_date"], "player_id": src["player_id"],
                "player_name": src["player"], "team": src["team"], "team_espn_id": src["team_espn_id"],
                "opponent": src["opponent"], "stat": stat, "line": float(e["Linea"]), "side": e["Aposte"],
                "odds": momio, "pred": round(pred, 2), "model": bundles[stat]["model_name"],
                "p_model": None if p_side is None else round(p_side, 4), "p_needed": round(p_needed, 4),
                "edge": None if p_side is None else round(p_side - p_needed, 4),
            }, log_path=os.path.join(APP_DIR, pt.BETS_PATH))
        ok, msg = git_sync.commit_and_push([pt.BETS_PATH], f"Apuestas registradas ({len(marcadas)})",
                                           st.secrets, APP_DIR)
        (st.success if ok else st.warning)(
            f"{len(marcadas)} apuesta(s) registrada(s)." + ("" if ok else f" Ojo: {msg}"))


# ---------------------------------------------------------------------------
# Totales del 1er y 2do cuarto
# ---------------------------------------------------------------------------

def _render_quarter_verdict():
    """El aviso de la seccion ya no es opinion: depende de las lineas REALES
    de la casa guardadas y liquidadas. Se liquidan solas al abrir la seccion."""
    lpath = os.path.join(APP_DIR, lt.LINES_PATH)
    if not os.path.exists(lpath):
        df = None
    else:
        if not st.session_state.get("q_settled"):
            st.session_state["q_settled"] = True
            try:
                before = pd.read_csv(lpath, dtype=str)["evaluated"].astype(str).str.lower().eq("true").sum()
                df = lt.settle(lpath)
                if df is not None and df["evaluated"].astype(str).str.lower().eq("true").sum() > before:
                    git_sync.commit_and_push([lt.LINES_PATH], "Liquida lineas de la casa", st.secrets, APP_DIR)
            except Exception:
                pass
        df = pd.read_csv(lpath, dtype=str)
    estado, n_, acc = lt.quarter_status(df)
    meta = lt.VERDICT_MIN_LINES
    if estado == "comprobado":
        st.success(f"✅ **Comprobado:** contra {n_} lineas REALES de tu casa, el modelo acerto {acc:.0%} "
                   f"(se necesita 52.4% para ganar con -110).")
    elif estado == "sin_ventaja":
        st.error(f"❌ **Sin ventaja:** contra {n_} lineas reales de tu casa acerto solo {acc:.0%}. "
                 f"No conviene apostar en base a esta seccion.")
    elif estado == "limite":
        st.warning(f"⚖️ **En el limite:** {acc:.0%} de acierto en {n_} lineas reales. Gana poco o nada despues "
                   f"del margen de la casa.")
    else:
        avance = f" Van {n_}, con {acc:.0%} de acierto." if n_ else ""
        st.warning(f"🧪 **En prueba hasta juntar {meta} lineas reales de tu casa liquidadas.**{avance} "
                   f"Guarda las lineas de Playdoit con '💾' (aunque no apuestes): al llegar a {meta}, este aviso "
                   f"cambia solo a ✅ Comprobado (56%+), ❌ Sin ventaja (menos de 52.4%) o ⚖️ En el limite.")
        st.progress(min(n_ / meta, 1.0), text=f"{n_} / {meta} lineas reales")


def render_quarters_tab():
    st.header("⏱️ Totales 1er y 2do cuarto")
    _render_quarter_verdict()

    bundles = {q: load_bundle(os.path.join(APP_DIR, f"model_quarter_{q}.joblib")) for q in nq.QUARTERS}
    bundles = {q: b for q, b in bundles.items() if b}
    if not bundles:
        st.info("Todavia no hay modelos de cuartos entrenados: se generan en el siguiente reentrenamiento.")
        return

    c1, c2 = st.columns([2, 1])
    dia = c1.date_input("Dia de los juegos", value=date.today(), key="q_day")
    c2.write("")
    q_recalc = st.session_state.pop("q_recalc", False)
    if c2.button("Cargar juegos", type="primary", use_container_width=True, key="q_load") or q_recalc:
        n._INJURY_CACHE.update(at=0, league=None)
        _run_agents_ui(dia)
        games = n.games_on_date(dia)
        results = []
        bar = st.progress(0.0, text="Calculando...")
        for i, g in enumerate(games):
            home, away = n.team_by_espn_id(g["home_espn_id"]), n.team_by_espn_id(g["away_espn_id"])
            if not home or not away:
                continue
            bar.progress(i / max(len(games), 1), text=f"{away['abbreviation']} @ {home['abbreviation']}")
            try:
                pred = nq.predict_game(bundles, home, away, g.get("start"), manual_out=_manual_out())
            except Exception as e:
                pred = None
                st.caption(f"{away['abbreviation']} @ {home['abbreviation']}: no se pudo calcular ({e})")
            finally:
                n.flush_cache()
            if pred:
                results.append({"game": g, "home": home, "away": away, "pred": pred})
        bar.empty()
        st.session_state["q_results"] = results
        st.session_state["q_run"] = st.session_state.get("q_run", 0) + 1

    results = st.session_state.get("q_results")
    if results is None:
        st.info("Toca 'Cargar juegos'.")
        return
    if not results:
        st.info("No hay juegos ese dia.")
        return
    run = st.session_state.get("q_run", 0)
    all_names = sorted({nm for res in results for nm in res["pred"].get("roster_names", [])})
    if _manual_out_editor(all_names, key="quarters"):
        st.session_state["q_recalc"] = True
        st.rerun()
    m1, m2 = st.columns([1, 2])
    formato = m1.radio("Momio", ["Decimal", "Americano"], horizontal=True, key="q_odds_fmt",
                       help="Playdoit y otras casas en Mexico usan decimal (ej. 1.68)")
    if formato == "Decimal":
        dec = m2.number_input("Momio decimal", value=1.91, step=0.01, min_value=1.01, format="%.2f",
                              key=f"q_momio_dec_{run}")
        # decimal -> americano (es lo que usan los calculos)
        momio = (dec - 1) * 100 if dec >= 2 else -100 / (dec - 1)
        m2.caption(f"Necesitas acertar mas de {1 / dec:.1%} para ganar dinero con este momio")
    else:
        momio = m2.number_input("Momio americano", value=-110, step=5, key=f"q_momio_{run}")

    for res in results:
        home, away, pred, g = res["home"], res["away"], res["pred"], res["game"]
        start = g.get("start")
        hora = ""
        if start:
            try:
                hora = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(
                    ZoneInfo("America/Mexico_City")).strftime("%H:%M")
            except Exception:
                hora = ""
        st.subheader(f"{away['abbreviation']} @ {home['abbreviation']}" + (f" · {hora} (CDMX)" if hora else ""))
        hf, af, row = pred["home_f"], pred["away_f"], pred["row"]

        alertas = []
        for t, f, outs in ((home, hf, pred.get("home_out_names")), (away, af, pred.get("away_out_names"))):
            if f.get("b2b"):
                alertas.append(f"😴 {t['abbreviation']} en back-to-back")
            if outs:
                alertas.append(f"🚑 {t['abbreviation']} sin titular(es): {', '.join(outs)}")
        if row.get("matinee"):
            alertas.append("🌞 Juego de tarde (historicamente tiende al under en el 1Q)")
        if alertas:
            st.caption(" · ".join(alertas))

        cols = st.columns(len(bundles))
        for col, (q, b) in zip(cols, bundles.items()):
            with col:
                p = pred[q]
                casa = pred.get(f"{q}_casa")
                st.metric(f"Total {nq.LABELS[q]}", f"{p:.1f}",
                          delta=f"{p - casa:+.1f} vs linea estilo casa" if casa else None)
                if pred.get(f"{q}_home") is not None:
                    st.markdown(f"**{away['abbreviation']} {pred[f'{q}_away']:.1f} – "
                                f"{home['abbreviation']} {pred[f'{q}_home']:.1f}**")
                st.caption(
                    f"{home['abbreviation']} anota {hf.get(f'{q}_for', 0):.1f} / permite {hf.get(f'{q}_against', 0):.1f} · "
                    f"{away['abbreviation']} anota {af.get(f'{q}_for', 0):.1f} / permite {af.get(f'{q}_against', 0):.1f} "
                    f"(ultimos {min(hf.get('n_games', 0), af.get('n_games', 0))} juegos)"
                    + (f" · ritmo del cuarto ~{nq._avg([hf.get(f'{q}_poss'), af.get(f'{q}_poss')]):.1f} posesiones"
                       if hf.get(f"{q}_poss") and af.get(f"{q}_poss") else ""))
                default = float(np.floor(casa) + 0.5) if casa else float(np.floor(p) + 0.5)
                line = st.number_input(f"Linea {nq.LABELS[q]}", value=default, step=0.5, min_value=10.5,
                                        format="%.1f", key=f"q_line_{q}_{g['event_id']}_{run}")
                ou = nq.over_under(b, p, line, momio)
                st.session_state.setdefault("q_lines", {})[(g["event_id"], q, "total")] = (
                    line, p, ou["p_over"] if ou else None, home["espn_id"], away["espn_id"])
                if not ou:
                    continue
                st.progress(ou["p_over"], text=f"Over {line:.1f}: **{ou['p_over']:.0%}**")
                st.progress(ou["p_under"], text=f"Under {line:.1f}: **{ou['p_under']:.0%}**")
                if ou["edge"] > 0:
                    st.success(f"{ou['pick']} {ou['p_pick']:.0%} vs {ou['p_needed']:.0%} que pide el momio "
                               f"({ou['edge']:+.1%})")
                else:
                    st.caption(f"Sin ventaja: lo mas probable es {ou['pick']} {ou['p_pick']:.0%}, "
                               f"el momio pide {ou['p_needed']:.0%}")

                # Lineas por equipo en el cuarto
                for t, side in ((away, "away"), (home, "home")):
                    tp = pred.get(f"{q}_{side}")
                    if tp is None:
                        continue
                    st.markdown(f"**{t['abbreviation']}** en el {nq.LABELS[q]}: {tp:.1f} pts")
                    tline = st.number_input(f"Linea {t['abbreviation']} {nq.LABELS[q]}",
                                            value=float(np.floor(tp) + 0.5), step=0.5, min_value=5.5,
                                            format="%.1f", key=f"q_tline_{q}_{side}_{g['event_id']}_{run}")
                    tou = nq.over_under(b, tp, tline, momio, team=True)
                    st.session_state.setdefault("q_lines", {})[(g["event_id"], q, side)] = (
                        tline, tp, tou["p_over"] if tou else None, t["espn_id"],
                        (away if side == "home" else home)["espn_id"])
                    if not tou:
                        continue
                    st.progress(tou["p_over"], text=f"Over {tline:.1f}: **{tou['p_over']:.0%}**")
                    st.progress(tou["p_under"], text=f"Under {tline:.1f}: **{tou['p_under']:.0%}**")
                    if tou["edge"] > 0:
                        st.success(f"{tou['pick']} {tou['p_pick']:.0%} vs {tou['p_needed']:.0%} "
                                   f"({tou['edge']:+.1%})")
        if st.button("💾 Guardar las lineas de la casa de este juego (aunque no apuestes)",
                     key=f"q_save_{g['event_id']}_{run}"):
            rows_ = []
            for (eid, q, side), v in (st.session_state.get("q_lines") or {}).items():
                if eid != g["event_id"]:
                    continue
                line_, pred_, pov, tid, oid = v
                rows_.append({"market": "q_total" if side == "total" else "q_team", "event_id": eid,
                              "game_date": g["date"], "subject_id": tid if side != "total" else f"{oid}@{tid}",
                              "subject": (n.team_by_espn_id(tid) or {}).get("abbreviation", "") if side != "total"
                              else f"{away['abbreviation']} @ {home['abbreviation']}",
                              "team_espn_id": tid, "opp_espn_id": oid, "stat": q, "line": line_, "odds": momio,
                              "pred": round(pred_, 2), "p_over": round(pov, 4) if pov is not None else None,
                              "model": bundles[q]["model_name"]})
            _save_house_lines(rows_, f"Lineas de la casa 1Q/2Q: {away['abbreviation']} @ {home['abbreviation']}")
        st.divider()


# ---------------------------------------------------------------------------
# Evaluar predicciones (reemplaza evaluar_predicciones.bat)
# ---------------------------------------------------------------------------

def render_evaluar():
    st.header("📈 Evaluar predicciones vs. resultado real")
    st.caption("Compara cada prediccion de equipo guardada en el historial contra lo que realmente "
               "paso en el juego, una vez que termino.")

    log_path = os.path.join(APP_DIR, "predictions_log_nba.csv")

    if st.button("Evaluar ahora", type="primary"):
        placeholder = st.empty()
        with live_log(placeholder):
            track.evaluate_log(log_path)
        ok, msg = git_sync.commit_and_push(
            ["predictions_log_nba.csv"], f"Evalua predicciones {date.today().isoformat()}", st.secrets, APP_DIR,
        )
        (st.success if ok else st.warning)(msg)

    if os.path.exists(log_path):
        st.subheader("Historial de predicciones")
        st.dataframe(pd.read_csv(log_path).tail(30), hide_index=True, use_container_width=True)
    else:
        st.info("Todavia no hay predicciones guardadas - genera un reporte con un juego real primero.")

    st.divider()
    st.header("📈 Evaluar props (jugador) vs. resultado real")
    st.caption("Mismo seguimiento, pero para las predicciones de puntos/rebotes/asistencias de jugador.")

    props_log_path = os.path.join(APP_DIR, "props_predictions_log.csv")

    if st.button("Evaluar props ahora", type="primary"):
        placeholder = st.empty()
        with live_log(placeholder):
            pt.evaluate_log(props_log_path)
            n.flush_cache()
        ok, msg = git_sync.commit_and_push(
            ["props_predictions_log.csv"], f"Evalua predicciones de props {date.today().isoformat()}",
            st.secrets, APP_DIR,
        )
        (st.success if ok else st.warning)(msg)

    st.divider()
    st.header("📏 El modelo contra las lineas REALES de tu casa")
    st.caption("Las lineas que guardaste con '💾 Guardar lineas' (props y 1Q/2Q), aunque no hayas apostado. "
               "Es la prueba que importa: si el modelo le gana a las lineas de tu casa.")
    lpath = os.path.join(APP_DIR, lt.LINES_PATH)
    if st.button("Liquidar lineas de juegos terminados", key="settle_lines"):
        with st.spinner("Revisando resultados..."):
            ldf = lt.settle(lpath)
        ok, msg = git_sync.commit_and_push([lt.LINES_PATH], f"Liquida lineas de la casa {date.today().isoformat()}",
                                           st.secrets, APP_DIR)
        (st.success if ok else st.warning)(msg)
    if os.path.exists(lpath):
        ldf = pd.read_csv(lpath, dtype=str)
        summ = lt.summarize(ldf)
        pend = (ldf["evaluated"].str.lower() != "true").sum()
        st.caption(f"{len(ldf)} lineas guardadas · {pend} pendientes de liquidar")
        if not summ.empty:
            st.dataframe(summ, hide_index=True, use_container_width=True)
            st.caption("Con menos de ~50 lineas por mercado, los porcentajes aun son mayormente suerte.")
    else:
        st.info("Todavia no hay lineas guardadas.")

    st.divider()
    st.header("💰 Apuestas de props registradas")
    st.caption("Las que marcaste con 'Aposte over/under' en la pestana Props, contra el resultado real. "
               "Es la medida que importa: si el modelo te deja dinero contra las lineas de tu casa.")
    bets_path = os.path.join(APP_DIR, pt.BETS_PATH)
    if st.button("Liquidar apuestas terminadas", type="primary"):
        with st.spinner("Revisando resultados..."):
            try:
                pt.evaluate_bets(bets_path)
            finally:
                n.flush_cache()
        ok, msg = git_sync.commit_and_push([pt.BETS_PATH], f"Liquida apuestas de props {date.today().isoformat()}",
                                           st.secrets, APP_DIR)
        (st.success if ok else st.warning)(msg)
    if os.path.exists(bets_path):
        bets = pd.read_csv(bets_path)
        summary = pt.summarize_bets(bets)
        if summary:
            st.dataframe(pd.DataFrame([
                {"Grupo": k, "Record (G-P-Push)": f"{b['ganadas']}-{b['perdidas']}-{b['push']}",
                 "Acierto": f"{b['acierto']:.1%}" if b["acierto"] is not None else "N/D",
                 "Unidades": f"{b['unidades']:+.2f}", "ROI": f"{b['roi']:+.1%}"}
                for k, b in summary.items()]), hide_index=True, use_container_width=True)
            st.caption("Para salir ganando con momio -110 necesitas acertar mas de 52.4%. "
                       "Con menos de ~100 apuestas, el resultado todavia es mayormente suerte.")
        st.dataframe(bets[["game_date", "player_name", "stat", "side", "line", "odds", "p_model", "edge",
                           "actual", "result", "profit_units"]].tail(50), hide_index=True,
                     use_container_width=True)
    else:
        st.info("Todavia no hay apuestas registradas.")

    if os.path.exists(props_log_path):
        st.subheader("Historial de predicciones de props")
        st.dataframe(pd.read_csv(props_log_path).tail(30), hide_index=True, use_container_width=True)
    else:
        st.info("Todavia no hay predicciones de props guardadas - genera una en la pestana Props primero.")


# ---------------------------------------------------------------------------
# Reentrenar modelos (reemplaza reentrenar_modelos.bat / reentrenar_props.bat)
# ---------------------------------------------------------------------------

def _run_retrain_nba(skip_props):
    season = n.current_nba_season()

    with st.status("Paso 1/4 · Recolectando dataset historico de equipos (liga completa)...",
                    expanded=True) as status:
        log = st.empty()
        rc = _stream_subprocess(
            [sys.executable, "-u", "nba_train_data.py", "--season", str(season), "--out", "training_data_nba.csv"],
            log)
        if rc != 0:
            status.update(label="Paso 1/4 fallo", state="error")
            st.error("La recoleccion de equipos fallo (revisa el log). Se detiene el reentrenamiento.")
            return
        status.update(label="Paso 1/4 listo", state="complete")

    with st.status("Paso 2/4 · Reentrenando modelos de equipo (total/margen/money line)...",
                    expanded=True) as status:
        log = st.empty()
        rc = _stream_subprocess([sys.executable, "-u", "nba_train.py", "--data", "training_data_nba.csv"], log)
        status.update(label="Paso 2/4 listo" if rc == 0 else "Paso 2/4 con advertencias",
                       state="complete" if rc == 0 else "error")

    if skip_props:
        st.info("Paso 3-4/4 omitidos (solo equipo).")
    else:
        with st.status("Paso 3/4 · Recolectando dataset historico de props de jugador (liga completa)...",
                        expanded=True) as status:
            log = st.empty()
            rc = _stream_subprocess(
                [sys.executable, "-u", "nba_props_data.py", "--season", str(season),
                 "--out", "training_data_props.csv"], log)
            if rc != 0:
                status.update(label="Paso 3/4 fallo", state="error")
                st.warning("La recoleccion de props fallo - se guardan los modelos de equipo igual.")
            else:
                status.update(label="Paso 3/4 listo", state="complete")
                with st.status("Paso 4/4 · Reentrenando modelos de props...", expanded=True) as status2:
                    log2 = st.empty()
                    rc2 = _stream_subprocess(
                        [sys.executable, "-u", "nba_props_train.py", "--data", "training_data_props.csv"], log2)
                    status2.update(label="Paso 4/4 listo" if rc2 == 0 else "Paso 4/4 con advertencias",
                                    state="complete" if rc2 == 0 else "error")

    st.success("Reentrenamiento terminado. Los modelos nuevos ya se usan en esta app.")

    files_to_save = [
        "model_nba_total.joblib", "model_nba_total.joblib.metrics.json",
        "model_nba_margin.joblib", "model_nba_margin.joblib.metrics.json",
        "model_nba_win.joblib", "model_nba_win.joblib.metrics.json",
        "training_data_nba.csv", "training_history_nba.csv",
        *[f for k in pc.TARGETS for f in (f"model_props_{k}.joblib", f"model_props_{k}.joblib.metrics.json")
          if os.path.exists(os.path.join(APP_DIR, f))],
        "training_data_props.csv", "training_history_props.csv",
        *[f"cache/summaries/part_{i:02d}.json" for i in range(n.N_SHARDS)
          if os.path.exists(os.path.join(APP_DIR, "cache", "summaries", f"part_{i:02d}.json"))],
    ]
    ok, msg = git_sync.commit_and_push(
        files_to_save, f"Reentrenamiento automatico {date.today().isoformat()}", st.secrets, APP_DIR,
    )
    (st.success if ok else st.warning)(msg)


def render_reentrenar():
    st.header("🔁 Reentrenar modelos")
    st.success(
        "El reentrenamiento ya corre solo cada 3 dias en GitHub Actions (servidor de GitHub, no "
        "depende de esta pestana ni de tu conexion) - no hace falta que uses el boton de abajo a "
        "menos que quieras forzar un reentrenamiento ahora mismo. Revisa el progreso o dispáralo a "
        "mano en tu repo de GitHub → pestaña **Actions**."
    )
    with st.expander("Reentrenar manualmente desde aqui (no recomendado - ver de arriba)"):
        st.write(
            "Vuelve a entrenar los modelos con **todos** los juegos jugados hasta hoy. La PRIMERA vez "
            "(sin cache poblado) puede tardar **horas** porque recolecta la liga completa de ESPN con "
            "pausas deliberadas para no disparar su limite de solicitudes - necesita que esta pestaña "
            "se quede conectada TODO ese tiempo sin cortes. Por eso el reentrenamiento automatico de "
            "GitHub Actions (arriba) es la forma recomendada."
        )
        if not git_sync.is_configured(st.secrets):
            st.warning(
                "GITHUB_TOKEN / GITHUB_REPO no configurados en Secrets: los modelos reentrenados solo "
                "van a durar hasta que la app se reinicie o se duerma por inactividad."
            )
        skip_props = st.checkbox("Solo equipo (omitir props de jugador - mucho mas rapido)", value=False)
        confirmado = st.checkbox("Entiendo que esto puede tardar horas y no voy a cerrar la app mientras corre.")
        if st.button("Iniciar reentrenamiento", type="primary", disabled=not confirmado):
            _run_retrain_nba(skip_props)

    hist_path = os.path.join(APP_DIR, "training_history_nba.csv")
    if os.path.exists(hist_path):
        st.subheader("Historial de reentrenamientos (equipo)")
        st.dataframe(pd.read_csv(hist_path).tail(10), hide_index=True, use_container_width=True)
    hist_props_path = os.path.join(APP_DIR, "training_history_props.csv")
    if os.path.exists(hist_props_path):
        st.subheader("Historial de reentrenamientos (props)")
        st.dataframe(pd.read_csv(hist_props_path).tail(10), hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# Inversionistas (registro de apuestas reales + saldo por persona)
# ---------------------------------------------------------------------------

def _materialize_google_credentials():
    raw = st.secrets["GOOGLE_CREDENTIALS_JSON"]
    content = raw if isinstance(raw, str) else json.dumps(dict(raw))
    path = os.path.join(tempfile.gettempdir(), "nba_app_google_credentials.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


@st.cache_resource
def _get_investors_client():
    creds_path = _materialize_google_credentials()
    return inv.get_client(creds_path)


# Streamlit vuelve a correr TODO el script en cada clic/interaccion, asi que
# sin cachear esto la misma lectura de Google Sheets se repetia muchas mas
# veces de lo que parece (cambiar de pestaña, abrir un selectbox, etc.) -
# eso fue lo que disparo un limite real de solicitudes de Google. Un TTL
# corto (20s) evita eso sin que los datos se vean desactualizados por
# mucho tiempo; ademas, cualquier accion que ESCRIBE (_invalidar_cache_inversionistas)
# limpia el cache de inmediato para que el usuario siempre vea su cambio
# reflejado al toque.
@st.cache_data(ttl=20)
def _cached_list_investors(_gc, tier):
    return inv.list_investors(_gc, tier)


@st.cache_data(ttl=20)
def _cached_get_investor_balance(_gc, tier, nombre):
    return inv.get_investor_balance(_gc, tier, nombre)


@st.cache_data(ttl=20)
def _cached_get_full_history(_gc, tier, nombre):
    return inv.get_full_history(_gc, tier, nombre)


def _invalidar_cache_inversionistas():
    _cached_list_investors.clear()
    _cached_get_investor_balance.clear()
    _cached_get_full_history.clear()


def render_inversionistas():
    st.header("💰 Inversionistas")
    st.caption("Registro de apuestas reales por inversionista, guardado en Google Sheets - "
               "cada nivel es un Sheet separado, cada inversionista tiene su propia pestaña con "
               "su historial y saldo. Los momios son formato AMERICANO (+150, -170), no porcentajes.")

    if "GOOGLE_CREDENTIALS_JSON" not in st.secrets:
        st.warning(
            "Falta el secret GOOGLE_CREDENTIALS_JSON (la misma cuenta de servicio de Google que ya "
            "se usa en el proyecto de MLB sirve aqui). Comparte la carpeta 'apuestas financieras' de "
            "Drive con el correo de esa cuenta de servicio (permiso Editor) y agrega el secret."
        )
        return

    try:
        gc = _get_investors_client()
    except Exception as e:
        st.error(f"No se pudo conectar a Google Sheets: {e}")
        return

    tab_apuesta, tab_mov, tab_alta, tab_editar, tab_nivel, tab_ver, tab_analisis, tab_correo = st.tabs([
        "Registrar apuesta", "Retiro / Deposito", "Agregar inversionista",
        "Editar / Eliminar", "Cambiar de nivel", "Ver inversionistas", "📊 Analisis", "Enviar correo (prueba)",
    ])

    with tab_alta:
        with st.form("form_alta_inversionista"):
            tier = st.selectbox("Nivel", list(inv.TIER_SHEET_NAMES.keys()),
                                 format_func=lambda x: f"${x:,}")
            nombre = st.text_input("Nombre")
            telefono = st.text_input("Telefono")
            correo = st.text_input("Correo")
            submitted = st.form_submit_button("Agregar", type="primary")
        if submitted:
            if not nombre or not correo:
                st.error("Nombre y correo son obligatorios.")
            else:
                try:
                    inv.add_investor(gc, tier, nombre.strip(), telefono.strip(), correo.strip())
                    _invalidar_cache_inversionistas()
                    st.success(f"{nombre} agregado al nivel ${tier:,} con saldo inicial ${tier:,}.")
                except Exception as e:
                    st.error(str(e))

    with tab_apuesta:
        with st.form("form_registrar_apuesta"):
            tier2 = st.selectbox("Nivel", list(inv.TIER_SHEET_NAMES.keys()),
                                  format_func=lambda x: f"${x:,}", key="bet_tier")
            try:
                investors = _cached_list_investors(gc, tier2)
            except Exception as e:
                investors = []
                st.error(f"No se pudo leer el Sheet de ${tier2:,}: {e}")
            nombres = [i["nombre"] for i in investors]
            aplicar_a_todos = st.checkbox(
                f"Registrar esta misma apuesta para TODOS los inversionistas del nivel "
                f"(actualmente {len(nombres)})")
            inversionista = st.selectbox("Inversionista", nombres, disabled=aplicar_a_todos) \
                if nombres else None
            partido = st.text_input("Partido al que se aposto (ej. 'Lakers vs Celtics')")
            apuesta = st.text_input("Apuesta que se realizo (ej. 'Lakers -4.5' o 'Over 220.5')")
            c1, c2 = st.columns(2)
            monto = c1.number_input("Inversion actual ($ apostado)", min_value=0.0, step=10.0)
            momio = c2.number_input("Momio americano (ej. 150 o -170)", step=5, format="%d")
            resultado = st.radio("Resultado", ["Gano", "Perdio", "Push"], horizontal=True)
            submitted2 = st.form_submit_button("Registrar apuesta", type="primary", disabled=not nombres)
        if submitted2:
            if not partido or not apuesta or momio == 0:
                st.error("Completa partido, apuesta y un momio distinto de 0.")
            elif not aplicar_a_todos and not inversionista:
                st.error("Selecciona un inversionista, o marca la casilla de aplicar a todos.")
            else:
                objetivo = nombres if aplicar_a_todos else [inversionista]
                for nom in objetivo:
                    try:
                        row = inv.log_bet(gc, tier2, nom, partido, apuesta, monto, int(momio), resultado)
                        _invalidar_cache_inversionistas()
                        ganancia = row["Ganada / Perdida"]
                        signo = "+" if ganancia >= 0 else ""
                        st.success(f"{nom}: {resultado} {signo}{ganancia:.2f} - "
                                   f"saldo nuevo: ${row['Inversion despues de apuesta']:,.2f}")
                    except Exception as e:
                        st.error(f"{nom}: {e}")

    with tab_mov:
        st.caption("Retiro o deposito de fondos FUERA de una apuesta (ej. el inversionista retira "
                   "ganancias y se queda con su monto nominal). NO cambia de nivel automaticamente "
                   "- para eso usa la pestaña 'Cambiar de nivel'.")
        with st.form("form_movimiento"):
            tier_m = st.selectbox("Nivel", list(inv.TIER_SHEET_NAMES.keys()),
                                   format_func=lambda x: f"${x:,}", key="mov_tier")
            try:
                investors_m = _cached_list_investors(gc, tier_m)
            except Exception as e:
                investors_m = []
                st.error(f"No se pudo leer el Sheet de ${tier_m:,}: {e}")
            nombres_m = [i["nombre"] for i in investors_m]
            inversionista_m = st.selectbox("Inversionista", nombres_m, key="mov_inv") if nombres_m else None
            tipo_m = st.radio("Tipo", ["Retiro", "Deposito"], horizontal=True)
            monto_m = st.number_input("Monto ($)", min_value=0.0, step=10.0)
            submitted_m = st.form_submit_button("Registrar movimiento", type="primary", disabled=not nombres_m)
        if submitted_m:
            if not inversionista_m or monto_m <= 0:
                st.error("Selecciona un inversionista y un monto mayor a 0.")
            else:
                try:
                    row = inv.log_movement(gc, tier_m, inversionista_m, tipo_m, monto_m)
                    _invalidar_cache_inversionistas()
                    st.success(f"{tipo_m} de ${monto_m:,.2f} registrado para {inversionista_m} - "
                               f"saldo nuevo: ${row['Inversion despues de apuesta']:,.2f}")
                except Exception as e:
                    st.error(str(e))

    with tab_editar:
        st.caption("Editar telefono/correo, o eliminar por completo (borra tambien su pestaña de "
                   "historial en el Sheet - accion irreversible).")
        tier_e = st.selectbox("Nivel", list(inv.TIER_SHEET_NAMES.keys()),
                               format_func=lambda x: f"${x:,}", key="edit_tier")
        try:
            investors_e = _cached_list_investors(gc, tier_e)
        except Exception as e:
            investors_e = []
            st.error(f"No se pudo leer el Sheet de ${tier_e:,}: {e}")
        nombres_e = [i["nombre"] for i in investors_e]
        inversionista_e = st.selectbox("Inversionista", nombres_e, key="edit_inv") if nombres_e else None

        if inversionista_e:
            datos = next(i for i in investors_e if i["nombre"] == inversionista_e)
            with st.form("form_editar_inversionista"):
                nuevo_tel = st.text_input("Telefono", value=datos["telefono"])
                nuevo_correo = st.text_input("Correo", value=datos["correo"])
                guardar = st.form_submit_button("Guardar cambios", type="primary")
            if guardar:
                try:
                    inv.update_investor(gc, tier_e, inversionista_e, nuevo_tel.strip(), nuevo_correo.strip())
                    _invalidar_cache_inversionistas()
                    st.success(f"{inversionista_e} actualizado.")
                except Exception as e:
                    st.error(str(e))

            st.divider()
            confirmar_borrar = st.checkbox(f"Entiendo que esto borra a {inversionista_e} y TODO su "
                                            f"historial de apuestas, sin poder deshacerlo.")
            if st.button("Eliminar inversionista", disabled=not confirmar_borrar):
                try:
                    inv.delete_investor(gc, tier_e, inversionista_e)
                    _invalidar_cache_inversionistas()
                    st.success(f"{inversionista_e} eliminado del nivel ${tier_e:,}.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    with tab_nivel:
        st.caption("Mueve a un inversionista de un nivel a otro (ej. de $1,000 a $3,000) - solo pasa "
                   "cuando tu lo pides aqui, nunca automatico por cambios de saldo. Su historial viejo "
                   "se queda intacto en la hoja anterior, solo deja de contar ahi como activo.")
        with st.form("form_cambiar_nivel"):
            tier_origen = st.selectbox("Nivel actual", list(inv.TIER_SHEET_NAMES.keys()),
                                        format_func=lambda x: f"${x:,}", key="nivel_origen")
            try:
                investors_n = _cached_list_investors(gc, tier_origen)
            except Exception as e:
                investors_n = []
                st.error(f"No se pudo leer el Sheet de ${tier_origen:,}: {e}")
            nombres_n = [i["nombre"] for i in investors_n]
            inversionista_n = st.selectbox("Inversionista", nombres_n, key="nivel_inv") if nombres_n else None
            opciones_destino = [t for t in inv.TIER_SHEET_NAMES if t != tier_origen]
            tier_destino = st.selectbox("Nuevo nivel", opciones_destino, format_func=lambda x: f"${x:,}")
            usar_saldo_actual = st.checkbox("Usar su saldo actual como saldo inicial en el nuevo nivel",
                                             value=True)
            saldo_manual = None
            if not usar_saldo_actual:
                saldo_manual = st.number_input("Saldo inicial en el nuevo nivel ($)", min_value=0.0, step=10.0)
            submitted_n = st.form_submit_button("Cambiar de nivel", type="primary", disabled=not nombres_n)
        if submitted_n:
            if not inversionista_n:
                st.error("Selecciona un inversionista.")
            else:
                try:
                    inv.move_investor_tier(gc, tier_origen, tier_destino, inversionista_n,
                                            nuevo_saldo=saldo_manual)
                    _invalidar_cache_inversionistas()
                    st.success(f"{inversionista_n} paso del nivel ${tier_origen:,} al nivel ${tier_destino:,}.")
                except Exception as e:
                    st.error(str(e))

    with tab_ver:
        tier3 = st.selectbox("Nivel", list(inv.TIER_SHEET_NAMES.keys()),
                              format_func=lambda x: f"${x:,}", key="view_tier")
        try:
            investors3 = _cached_list_investors(gc, tier3)
        except Exception as e:
            investors3 = []
            st.error(f"No se pudo leer el Sheet de ${tier3:,}: {e}")
        if not investors3:
            st.info("Sin inversionistas registrados en este nivel todavia.")
        for i in investors3:
            saldo = _cached_get_investor_balance(gc, tier3, i["nombre"])
            ganancia = saldo - tier3
            delta_txt = f"{'+' if ganancia >= 0 else ''}{ganancia:,.2f} desde el inicio"
            st.metric(i["nombre"], f"${saldo:,.2f}", delta=delta_txt)

    with tab_analisis:
        st.caption("Grafica de saldo a traves del tiempo, historial completo y estadisticas "
                   "(efectividad, total apostado) de un inversionista especifico.")
        tier_x = st.selectbox("Nivel", list(inv.TIER_SHEET_NAMES.keys()),
                               format_func=lambda x: f"${x:,}", key="analisis_tier")
        try:
            investors_x = _cached_list_investors(gc, tier_x)
        except Exception as e:
            investors_x = []
            st.error(f"No se pudo leer el Sheet de ${tier_x:,}: {e}")
        nombres_x = [i["nombre"] for i in investors_x]
        if not nombres_x:
            st.info("Sin inversionistas registrados en este nivel todavia.")
        else:
            inversionista_x = st.selectbox("Inversionista", nombres_x, key="analisis_inv")
            try:
                historial = _cached_get_full_history(gc, tier_x, inversionista_x)
                saldo_actual = _cached_get_investor_balance(gc, tier_x, inversionista_x)
            except Exception as e:
                historial = []
                saldo_actual = tier_x
                st.error(f"No se pudo leer el historial: {e}")

            ganancia_total = saldo_actual - tier_x
            apuestas = [h for h in historial if h["apuesta"] not in ("Retiro", "Deposito")]
            ganadas = [h for h in apuestas if h["ganada_perdida"] > 0]
            perdidas = [h for h in apuestas if h["ganada_perdida"] < 0]
            total_apostado = sum(h["monto"] for h in apuestas)
            win_rate = (len(ganadas) / len(apuestas) * 100) if apuestas else None

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Saldo actual", f"${saldo_actual:,.2f}")
            c2.metric("Ganancia/Perdida total", f"${ganancia_total:,.2f}",
                      delta=f"{ganancia_total / tier_x * 100:+.1f}%")
            c3.metric("Apuestas (G-P)", f"{len(ganadas)}-{len(perdidas)}",
                      delta=f"{win_rate:.0f}% efectividad" if win_rate is not None else None)
            c4.metric("Total apostado", f"${total_apostado:,.2f}")

            if historial:
                df_hist = pd.DataFrame(historial)
                df_hist["fecha_dt"] = pd.to_datetime(df_hist["fecha"], errors="coerce")
                df_chart = df_hist.dropna(subset=["fecha_dt"]).sort_values("fecha_dt")

                if not df_chart.empty:
                    st.subheader("Saldo a traves del tiempo")
                    st.line_chart(df_chart.set_index("fecha_dt")["saldo"])

                if apuestas:
                    df_apuestas = pd.DataFrame(apuestas)
                    df_apuestas["fecha_dt"] = pd.to_datetime(df_apuestas["fecha"], errors="coerce")
                    df_apuestas = df_apuestas.dropna(subset=["fecha_dt"]).sort_values("fecha_dt")
                    if not df_apuestas.empty:
                        st.subheader("Ganancia/Perdida por apuesta")
                        st.bar_chart(df_apuestas.set_index("fecha_dt")["ganada_perdida"])

                st.subheader("Historial completo")
                st.dataframe(
                    df_hist[["fecha", "partido", "apuesta", "momio", "monto", "ganada_perdida", "saldo"]],
                    hide_index=True, use_container_width=True,
                )
            else:
                st.info("Sin movimientos registrados todavia para este inversionista.")

    with tab_correo:
        st.caption("Manda ahora mismo (sin esperar a las 11:50pm) el reporte del dia de hoy a un "
                   "inversionista, para probar el formato del correo.")
        if not (st.secrets.get("GMAIL_ADDRESS") and st.secrets.get("GMAIL_APP_PASSWORD")):
            st.warning(
                "Faltan los secrets GMAIL_ADDRESS y GMAIL_APP_PASSWORD. Genera una contraseña de "
                "aplicacion en myaccount.google.com/apppasswords (necesita verificacion en 2 pasos "
                "activada) y agrega ambos secrets en Streamlit."
            )
        else:
            tier_c = st.selectbox("Nivel", list(inv.TIER_SHEET_NAMES.keys()),
                                   format_func=lambda x: f"${x:,}", key="correo_tier")
            try:
                investors_c = _cached_list_investors(gc, tier_c)
            except Exception as e:
                investors_c = []
                st.error(f"No se pudo leer el Sheet de ${tier_c:,}: {e}")
            nombres_c = [i["nombre"] for i in investors_c]
            inversionista_c = st.selectbox("Inversionista", nombres_c, key="correo_inv") if nombres_c else None
            if inversionista_c:
                datos_c = next(i for i in investors_c if i["nombre"] == inversionista_c)
                st.caption(f"Correo: {datos_c['correo'] or 'N/D - agrega uno en Editar / Eliminar'}")
                if st.button("Enviar reporte de hoy ahora", type="primary", disabled=not datos_c["correo"]):
                    ok, msg = ie.send_daily_report(
                        gc, tier_c, inversionista_c, datos_c["correo"],
                        st.secrets["GMAIL_ADDRESS"], st.secrets["GMAIL_APP_PASSWORD"],
                    )
                    (st.success if ok else st.error)(msg)

                if st.button("Enviar recopilacion MENSUAL ahora (mes en curso)", disabled=not datos_c["correo"]):
                    ok, msg = ie.send_monthly_report(
                        gc, tier_c, inversionista_c, datos_c["correo"],
                        st.secrets["GMAIL_ADDRESS"], st.secrets["GMAIL_APP_PASSWORD"],
                        year=int(inv.cdmx_today()[:4]), month=int(inv.cdmx_today()[5:7]),
                    )
                    (st.success if ok else st.error)(msg)
                    st.caption("Nota: la corrida automatica del dia 1 manda el mes que ACABA DE TERMINAR - "
                               "esta prueba manda el mes EN CURSO (los datos que ya haya hasta hoy), para "
                               "poder ver el formato sin esperar a fin de mes.")

            st.divider()
            st.caption(f"O manda el reporte de hoy a TODOS los inversionistas del nivel ${tier_c:,} de una vez "
                       f"(lee el historial de todos en una sola llamada, no una por persona).")
            con_correo_c = [i for i in investors_c if i["correo"]]
            if st.button(f"Enviar reporte de HOY a todos los de ${tier_c:,}", disabled=not con_correo_c):
                resultados = ie.send_daily_reports_batch(
                    gc, tier_c, con_correo_c, st.secrets["GMAIL_ADDRESS"], st.secrets["GMAIL_APP_PASSWORD"])
                for nombre_r, ok, msg in resultados:
                    (st.success if ok else st.error)(f"{nombre_r}: {msg}")

            if st.button(f"Enviar recopilacion MENSUAL a todos los de ${tier_c:,}", disabled=not con_correo_c):
                resultados_m = ie.send_monthly_reports_batch(
                    gc, tier_c, con_correo_c, st.secrets["GMAIL_ADDRESS"], st.secrets["GMAIL_APP_PASSWORD"],
                    year=int(inv.cdmx_today()[:4]), month=int(inv.cdmx_today()[5:7]))
                for nombre_r, ok, msg in resultados_m:
                    (st.success if ok else st.error)(f"{nombre_r}: {msg}")


# ---------------------------------------------------------------------------
# Ajustes
# ---------------------------------------------------------------------------

def render_ajustes():
    st.header("⚙️ Ajustes")
    st.write("Estado de la configuracion (Settings → Secrets en Streamlit Cloud):")
    st.write(f"- GitHub (guardar reentrenamientos): {'✅ configurado' if git_sync.is_configured(st.secrets) else '❌ falta GITHUB_TOKEN / GITHUB_REPO'}")
    st.write(f"- Google Sheets (inversionistas): {'✅ configurado' if 'GOOGLE_CREDENTIALS_JSON' in st.secrets else '❌ falta GOOGLE_CREDENTIALS_JSON'}")
    st.write(f"- PIN de acceso: {'✅ configurado' if 'APP_PASSWORD' in st.secrets else 'ℹ️ no configurado (app abierta)'}")


# ---------------------------------------------------------------------------
# Navegacion
# ---------------------------------------------------------------------------

def main():
    if not check_password():
        return

    st.sidebar.title("🏀 NBA Apuestas")
    section = st.sidebar.radio("Seccion", [
        "📋 Reporte del juego",
        "📅 Props de hoy (todos)",
        "⏱️ Totales 1Q / 2Q",
        "🛰️ Fuentes de datos",
        "🏀 Props de jugador",
        "📈 Evaluar predicciones",
        "🔁 Reentrenar modelos",
        "💰 Inversionistas",
        "⚙️ Ajustes",
    ])

    if section == "📋 Reporte del juego":
        render_reporte_tab()
    elif section == "🛰️ Fuentes de datos":
        render_agents_tab()
    elif section == "⏱️ Totales 1Q / 2Q":
        render_quarters_tab()
    elif section == "📅 Props de hoy (todos)":
        render_slate_tab()
    elif section == "🏀 Props de jugador":
        render_props_tab()
    elif section == "📈 Evaluar predicciones":
        render_evaluar()
    elif section == "🔁 Reentrenar modelos":
        render_reentrenar()
    elif section == "💰 Inversionistas":
        render_inversionistas()
    elif section == "⚙️ Ajustes":
        render_ajustes()


if __name__ == "__main__":
    main()
