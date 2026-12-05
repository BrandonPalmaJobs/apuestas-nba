"""
Interfaz web (Streamlit) del sistema de apuestas NFL - mismo estilo y
patron que las apps de NBA (apuestas-nba/streamlit_app.py) y MLB: se usa
desde el celular o cualquier navegador una vez publicada en Streamlit
Community Cloud (Main file path: nfl/streamlit_app.py).

No reimplementa el analisis: llama a las mismas funciones que
nfl_predict.py / nfl_track.py / nfl_train.py. Este archivo solo pone la
parte visual y guarda en GitHub (git_sync.py) lo que debe sobrevivir a un
reinicio (predicciones y modelos reentrenados).

Correr localmente:
    streamlit run nfl/streamlit_app.py
"""

import json
import os
import subprocess
import sys
from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import git_sync
import nfl_data as d
import nfl_features as f
import nfl_predict as pr
import nfl_track as track
import nfl_train  # noqa: F401  (para poder cargar los .joblib)

st.set_page_config(page_title="NFL Apuestas", page_icon="🏈", layout="wide")


# ---------------------------------------------------------------------------
# Utilidades (mismo patron que NBA/MLB)
# ---------------------------------------------------------------------------

def _secrets():
    try:
        return dict(st.secrets)
    except Exception:
        return {}


def check_password():
    if "APP_PASSWORD" not in _secrets():
        return True
    if st.session_state.get("_authed"):
        return True
    st.title("🏈 NFL Apuestas")
    with st.form("login"):
        pw = st.text_input("PIN de acceso", type="password")
        ok = st.form_submit_button("Entrar")
    if ok:
        if pw == _secrets()["APP_PASSWORD"]:
            st.session_state["_authed"] = True
            st.rerun()
        else:
            st.error("PIN incorrecto.")
    return False


def _stream_subprocess(cmd, placeholder):
    p = subprocess.Popen(cmd, cwd=APP_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, encoding="utf-8", errors="replace")
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip("\n"))
        placeholder.code("\n".join(lines[-300:]))
    p.wait()
    return p.returncode


def num(x, nd=1):
    return "N/D" if x is None or x != x else f"{x:.{nd}f}"


def pct(x):
    return "N/D" if x is None or x != x else f"{x * 100:.1f}%"


def ml_str(p):
    v = pr.prob_to_ml(p)
    return "N/D" if v is None else f"{v:+d}"


@st.cache_data(ttl=1800, show_spinner=False)
def _week_cached(season, week, qb_override_json, inj_override_json, refresh_key):
    qb_override = {tuple(k.split("|")): v for k, v in json.loads(qb_override_json).items()}
    inj_override = {tuple(k.split("|")): v for k, v in json.loads(inj_override_json).items()}
    P, s, w, bt, bm = pr.prepare_week(season, week, refresh=True, weather=True,
                                      qb_override=qb_override or None, injury_override=inj_override or None)
    return P, s, w, bt["model_name"], bm["model_name"]


@st.cache_data(ttl=1800, show_spinner=False)
def _games_cached(refresh_key):
    return d.load_games(refresh=True)


@st.cache_data(ttl=1800, show_spinner=False)
def _injuries_cached(season, week, refresh_key):
    try:
        return d.current_injury_report(season, week)
    except Exception:
        return pd.DataFrame()


def _refresh_key():
    return st.session_state.get("refresh_key", 0)


def _qb_options(team):
    hist = d.load_history()["qb"]
    q = hist[hist["team"].map(d.norm_team) == team]
    if q.empty:
        return {}
    q = q[q["season"] >= q["season"].max() - 1]
    agg = q.groupby("qb_id").agg(name=("qb_name", "last"), db=("dropbacks", "sum")).sort_values("db", ascending=False)
    return {row.name: qid for qid, row in agg.iterrows()}


# ---------------------------------------------------------------------------
# Tarjeta de un juego
# ---------------------------------------------------------------------------

def render_game_card(r):
    home, away = r["home_team"], r["away_team"]
    hora = f"{str(r['gameday'])[:10]} · {r['gametime']} ET"
    with st.container(border=True):
        st.subheader(f"{d.TEAMS.get(away, away)} @ {d.TEAMS.get(home, home)}")
        st.caption(f"{hora} · {r['stadium']} · QBs: {r['away_qb_name']} vs {r['home_qb_name']}")

        fav_home = r["final_prob_home_win"] >= 0.5
        fav = home if fav_home else away
        pf = r["final_prob_home_win"] if fav_home else 1 - r["final_prob_home_win"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Marcador proyectado", f"{away} {r['final_away_points']:.0f} - {home} {r['final_home_points']:.0f}",
                  help="Modelo combinado con la linea de la casa (la mejor estimacion historica). "
                       f"Modelo solo: {away} {r['pred_away_points']:.1f} - {home} {r['pred_home_points']:.1f}")
        c2.metric("Ganador", f"{fav} {pf*100:.0f}%", help=f"Momio justo: {ml_str(pf)}. "
                  f"Modelo solo: {home} {r['prob_home_win']*100:.1f}% de ganar.")
        c3.metric("Spread (modelo)", f"{home} {(-r['pred_margin']):+.1f}",
                  delta=None if r["line_spread_home"] != r["line_spread_home"] else
                  f"Casa: {home} {(-r['line_spread_home']):+.1f}", delta_color="off")
        c4.metric("Total (modelo)", num(r["pred_total"]),
                  delta=None if r["line_total"] != r["line_total"] else f"Casa: {r['line_total']}", delta_color="off")

        picks = pr.pick_texts(r)
        if picks:
            txt = []
            for kind, t, e in picks:
                conf = pr.confidence_label(e)
                txt.append(f"**{kind}: {t}** · el modelo difiere {e:.1f} pts de la casa · confianza {conf}")
            st.success("  \n".join(txt))
        else:
            st.info("Sin pick: el modelo no difiere 3+ puntos de la linea de la casa (con menos ventaja, historicamente no le gana a la casa).")

        with st.expander("Detalle: clima, lesionados, ofensiva/defensiva"):
            if r["indoor"]:
                st.write("☁️ Clima: domo / techo cerrado (no afecta).")
            else:
                wf = r.get("weather_forecast") or {}
                pp = wf.get("precip_prob")
                extra = f" (prob. {pp}%)" if pp is not None else ""
                lluvia = ", lluvia/nieve probable" if r["precip"] == 1 else ""
                st.write(f"☁️ Clima: {num(r['temp'], 0)}°F, viento {num(r['wind'], 0)} mph{lluvia}{extra}")
            st.write(f"🚑 Titulares fuera (Out/Doubtful): {away} {num(r['away_inj_starters_out'],0)} "
                     f"(impacto ofensivo {num(r['away_inj_off'],2)}, defensivo {num(r['away_inj_def'],2)}) · "
                     f"{home} {num(r['home_inj_starters_out'],0)} (of {num(r['home_inj_off'],2)}, def {num(r['home_inj_def'],2)})")
            st.write(f"🛌 Descanso: {away} {num(r['away_rest'],0)} dias · {home} {num(r['home_rest'],0)} dias"
                     f"{' · juego divisional' if r['div_game'] else ''}"
                     f" · viaje del visitante {num(r['away_travel_mi'],0)} millas")
            rows = [
                ("Elo (fuerza general)", "elo", 0, False),
                ("Rating del QB (EPA/dropback)", "qb_rating", 3, False),
                ("Ofensiva: EPA por jugada", "o_epa_play", 3, False),
                ("Ofensiva: EPA por pase", "o_pass_epa", 3, False),
                ("Ofensiva: EPA por carrera", "o_rush_epa", 3, False),
                ("Ofensiva: % jugadas exitosas", "o_success", 3, False),
                ("Ofensiva: puntos por juego", "o_pts", 1, False),
                ("Ofensiva: % drives que anotan", "o_score_rate", 3, False),
                ("Ofensiva: TD en zona roja", "o_rz_td_rate", 3, False),
                ("Ofensiva: entregas por juego", "o_turnovers", 2, False),
                ("Defensiva: EPA permitido por jugada", "d_epa_play", 3, True),
                ("Defensiva: EPA permitido por pase", "d_pass_epa", 3, True),
                ("Defensiva: EPA permitido por carrera", "d_rush_epa", 3, True),
                ("Defensiva: % exito permitido", "d_success", 3, True),
                ("Defensiva: puntos permitidos", "d_pts", 1, True),
                ("Defensiva: % de sacks", "d_sack_rate", 3, False),
                ("Defensiva: entregas forzadas", "d_turnovers", 2, False),
            ]
            tbl = pd.DataFrame([{"Metrica": n, away: num(r.get(f"away_{k}"), nd), home: num(r.get(f"home_{k}"), nd)}
                                for n, k, nd, _ in rows])
            st.dataframe(tbl, hide_index=True, use_container_width=True)
            st.caption("EPA = puntos esperados agregados por jugada (ofensiva: mas alto = mejor; defensiva: mas "
                       "bajo = mejor). Promedio movil con mas peso a los juegos recientes.")
        if r["completed"]:
            st.write(f"**Resultado real:** {away} {r['label_away_points']:.0f} - {home} {r['label_home_points']:.0f}")


# ---------------------------------------------------------------------------
# Secciones
# ---------------------------------------------------------------------------

def render_semana():
    st.header("📅 Juegos de la semana")
    st.caption("Predicciones de todos los juegos: marcador, ganador, spread y total, comparados contra la linea "
               "de la casa. Toma en cuenta EPA ofensivo/defensivo, QB titular, lesionados, descanso, viaje, "
               "local/visitante y clima pronosticado.")
    games = _games_cached(_refresh_key())
    s0, w0 = pr.next_week(games)
    c1, c2, c3 = st.columns([1, 1, 2])
    season = c1.number_input("Temporada", value=int(s0 or d.current_nfl_season()), step=1)
    week = c2.number_input("Semana", value=int(w0 or 1), step=1, min_value=1, max_value=22)
    if c3.button("🔄 Actualizar datos (lesionados, QBs, clima)", use_container_width=True):
        st.session_state["refresh_key"] = _refresh_key() + 1
        st.cache_data.clear()

    qb_over = st.session_state.setdefault("qb_override", {})
    with st.expander("Cambiar QB titular (si se anuncia otro)"):
        sel = games[(games["season"] == season) & (games["week"] == week)]
        for g in sel.itertuples(index=False):
            if g.completed:
                continue
            cc = st.columns(2)
            for i, side in enumerate(("away", "home")):
                team = getattr(g, f"{side}_team")
                opts = _qb_options(team)
                cur = getattr(g, f"{side}_qb_name")
                names = [f"(anunciado: {cur})"] + [n for n in opts if n != cur]
                ch = cc[i].selectbox(f"{team} QB", names, key=f"qb_{g.game_id}_{team}")
                k = f"{g.game_id}|{team}"
                if ch.startswith("(anunciado"):
                    qb_over.pop(k, None)
                else:
                    qb_over[k] = opts[ch]

    with st.spinner("Bajando datos de esta semana y calculando (~20 s la primera vez)..."):
        try:
            P, s, w, mt, mm = _week_cached(int(season), int(week), json.dumps(qb_over, sort_keys=True), "{}",
                                           _refresh_key())
        except FileNotFoundError:
            st.warning("Todavia no hay modelos entrenados - ve a 'Reentrenar modelos'.")
            return
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            return
    if P.empty:
        st.info("No hay juegos en esa semana.")
        return
    st.caption(f"Modelos: total = {mt} · margen = {mm}. Temporada {s}, semana {w}.")

    # Resumen en tabla
    resumen = []
    for r in P.to_dict("records"):
        fav = r["home_team"] if r["final_prob_home_win"] >= 0.5 else r["away_team"]
        pf = max(r["final_prob_home_win"], 1 - r["final_prob_home_win"])
        picks = pr.pick_texts(r)
        resumen.append({
            "Juego": f"{r['away_team']} @ {r['home_team']}", "Dia": str(r["gameday"])[:10], "Hora ET": r["gametime"],
            "Marcador": f"{r['final_away_points']:.0f}-{r['final_home_points']:.0f}",
            "Ganador": f"{fav} {pf*100:.0f}%",
            "Spread casa": f"{r['home_team']} {(-r['line_spread_home']):+.1f}" if r["line_spread_home"] == r["line_spread_home"] else "",
            "Spread modelo": f"{r['home_team']} {(-r['pred_margin']):+.1f}",
            "Total casa": r["line_total"], "Total modelo": round(r["pred_total"], 1),
            "Picks": " · ".join(t for _, t, _ in picks),
        })
    st.dataframe(pd.DataFrame(resumen), hide_index=True, use_container_width=True)

    for r in P.sort_values(["gameday", "gametime"]).to_dict("records"):
        render_game_card(r)

    c1, c2 = st.columns(2)
    if c1.button("💾 Guardar estas predicciones para evaluarlas despues", type="primary", use_container_width=True):
        bt = joblib.load(pr.MODEL_TOTAL)
        bm = joblib.load(pr.MODEL_MARGIN)
        pr.log_predictions(P, bt, bm)
        ok, msg = git_sync.commit_and_push(["predictions_log_nfl.csv"], f"Predicciones NFL semana {w}",
                                           _secrets(), APP_DIR)
        (st.success if ok else st.warning)("Guardadas. " + msg)
    csv = P[["game_id", "away_team", "home_team", "away_qb_name", "home_qb_name", "pred_away_points",
             "pred_home_points", "pred_total", "pred_margin", "prob_home_win", "final_away_points",
             "final_home_points", "final_prob_home_win", "line_spread_home", "line_total", "edge_spread",
             "edge_total"]].round(3).to_csv(index=False).encode()
    c2.download_button("⬇️ Descargar CSV", csv, f"nfl_{s}_semana_{w}.csv", use_container_width=True)


def render_reporte():
    st.header("📋 Reporte de un juego")
    st.caption("Igual que 'Juegos de la semana' pero para un solo juego, con el reporte de lesionados completo.")
    games = _games_cached(_refresh_key())
    pend = games[~games["completed"]]
    if pend.empty:
        st.info("No hay juegos pendientes en el calendario.")
        return
    s0, w0 = pr.next_week(games)
    sel = games[(games["season"] == s0) & (games["week"] == w0)]
    labels = {f"{g.away_team} @ {g.home_team} ({str(g.gameday)[:10]})": g for g in sel.itertuples(index=False)}
    ch = st.selectbox("Juego", list(labels))
    g = labels[ch]
    with st.spinner("Calculando..."):
        P, s, w, _, _ = _week_cached(int(s0), int(w0), json.dumps(st.session_state.get("qb_override", {}),
                                                                  sort_keys=True), "{}", _refresh_key())
    row = P[P["game_id"] == g.game_id]
    if row.empty:
        st.warning("No se pudo calcular este juego.")
        return
    render_game_card(row.iloc[0].to_dict())
    inj = _injuries_cached(int(s0), int(w0), _refresh_key())
    if not inj.empty:
        st.subheader("🚑 Reporte oficial de lesionados")
        c1, c2 = st.columns(2)
        for col, team in ((c1, g.away_team), (c2, g.home_team)):
            t = inj[inj["team"] == team].rename(columns={"full_name": "Jugador", "position": "Pos",
                                                         "report_status": "Estatus", "report_primary_injury": "Lesion",
                                                         "practice_status": "Practica"}).drop(columns=["team"])
            col.write(f"**{team}**")
            col.dataframe(t, hide_index=True, use_container_width=True)


def render_evaluar():
    st.header("📈 Evaluar predicciones vs. resultado real")
    st.caption("Compara cada prediccion guardada contra lo que paso. Los resultados se leen de nflverse.")
    if st.button("Evaluar ahora", type="primary"):
        ph = st.empty()
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            track.evaluate_log()
        ph.code(buf.getvalue())
        ok, msg = git_sync.commit_and_push(["predictions_log_nfl.csv"], f"Evalua predicciones NFL {date.today()}",
                                           _secrets(), APP_DIR)
        (st.success if ok else st.warning)(msg)
    if os.path.exists(track.LOG_PATH):
        df = pd.read_csv(track.LOG_PATH)
        done = df[df["evaluated"].astype(str) == "True"]
        if not done.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Ganador acertado", pct(done["hit_winner"].mean()), help=f"{len(done)} juegos")
            c2.metric("Spread (pick vs casa)", pct(done["hit_spread"].mean()), help="Equilibrio a -110: 52.4%")
            c3.metric("Over/Under", pct(done["hit_total"].mean()))
        st.subheader("Historial")
        st.dataframe(df.tail(60), hide_index=True, use_container_width=True)
    else:
        st.info("Todavia no hay predicciones guardadas - guardalas desde 'Juegos de la semana'.")


def render_precision():
    st.header("🎯 Que tan bueno es el modelo")
    st.caption("Medido en las ultimas temporadas, en juegos que el modelo NUNCA vio al entrenar.")
    for title, path in (("Margen / spread / ganador", pr.MODEL_MARGIN), ("Puntos totales / over-under", pr.MODEL_TOTAL)):
        mpath = path + ".metrics.json"
        if not os.path.exists(mpath):
            continue
        with open(mpath) as fh:
            m = json.load(fh)
        st.subheader(title)
        st.dataframe(pd.DataFrame(m["comparacion"]), hide_index=True, use_container_width=True)
        vl = m.get("vs_line", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Error de la casa (MAE)", num(m.get("line_mae"), 2))
        c2.metric("Acierto vs casa (todos)", pct(vl.get("acierto")), help=f"{vl.get('juegos')} juegos")
        c3.metric("Acierto con ventaja 3+", pct(vl.get("acierto_dif_3+")), help=f"{vl.get('juegos_dif_3+')} juegos")
        c4.metric("Acierto con ventaja 5+", pct(vl.get("acierto_dif_5+")), help=f"{vl.get('juegos_dif_5+')} juegos")
        if "acc_win" in m:
            st.write(f"Ganador del juego (solo modelo): **{pct(m['acc_win'])}** · "
                     f"modelo + linea: **{pct(m.get('acc_win_blend'))}**")
    st.info("Como leer esto: la linea de cierre de las casas es muy precisa; el valor esta en los juegos donde el "
            "modelo difiere 3+ puntos de la linea. Para ganar dinero a momio -110 hace falta acertar 52.4% o mas.")
    hp = os.path.join(APP_DIR, "training_history_nfl.csv")
    if os.path.exists(hp):
        st.subheader("Historial de reentrenamientos")
        st.dataframe(pd.read_csv(hp).tail(15), hide_index=True, use_container_width=True)


def render_reentrenar():
    st.header("🔁 Reentrenar modelos")
    st.success("El reentrenamiento corre solo en GitHub Actions (martes, jueves y domingo en la madrugada), "
               "despues de cada jornada. Aqui puedes forzarlo ahora: tarda 1-2 minutos (la historia desde 2006 "
               "ya esta precargada; solo se baja la temporada en curso).")
    if not git_sync.is_configured(_secrets()):
        st.warning("GITHUB_TOKEN / GITHUB_REPO no configurados: el modelo reentrenado durara solo hasta que la app "
                   "se reinicie.")
    if st.button("Reentrenar ahora", type="primary"):
        with st.status("Reentrenando...", expanded=True) as status:
            log = st.empty()
            rc = _stream_subprocess([sys.executable, "-u", "nfl_retrain_pipeline.py", "--force"], log)
            status.update(label="Listo" if rc == 0 else "Con errores", state="complete" if rc == 0 else "error")
        st.cache_data.clear()
        st.cache_resource.clear()
        files = ["model_nfl_total.joblib", "model_nfl_total.joblib.metrics.json", "model_nfl_margin.joblib",
                 "model_nfl_margin.joblib.metrics.json", "training_data_nfl.csv", "training_history_nfl.csv",
                 "data/team_games.csv", "data/qb_games.csv", "data/game_weather.csv", "data/injury_impact.csv"]
        ok, msg = git_sync.commit_and_push(files, f"Reentrenamiento NFL {date.today()}", _secrets(), APP_DIR)
        (st.success if ok else st.warning)(msg)


def render_ajustes():
    st.header("⚙️ Ajustes")
    s = _secrets()
    st.write(f"- GitHub (guardar reentrenamientos y predicciones): "
             f"{'✅ configurado' if git_sync.is_configured(s) else '❌ falta GITHUB_TOKEN / GITHUB_REPO'}")
    st.write(f"- PIN de acceso: {'✅ configurado' if 'APP_PASSWORD' in s else 'ℹ️ no configurado (app abierta)'}")
    st.write("- Datos: nflverse (calendario, lineas, jugada por jugada, lesionados, snaps) + Open-Meteo (clima).")


def main():
    if not check_password():
        return
    st.sidebar.title("🏈 NFL Apuestas")
    section = st.sidebar.radio("Seccion", [
        "📅 Juegos de la semana",
        "📋 Reporte de un juego",
        "📈 Evaluar predicciones",
        "🎯 Precision del modelo",
        "🔁 Reentrenar modelos",
        "⚙️ Ajustes",
    ])
    if section == "📅 Juegos de la semana":
        render_semana()
    elif section == "📋 Reporte de un juego":
        render_reporte()
    elif section == "📈 Evaluar predicciones":
        render_evaluar()
    elif section == "🎯 Precision del modelo":
        render_precision()
    elif section == "🔁 Reentrenar modelos":
        render_reentrenar()
    elif section == "⚙️ Ajustes":
        render_ajustes()


if __name__ == "__main__":
    main()
