# NFL Apuestas — app web

Misma idea, estilo y forma de trabajar que las apps de NBA (raíz de este repo)
y MLB: interfaz Streamlit para usar desde el celular, modelos de machine
learning que se comparan siempre contra una fórmula simple y contra la línea
de la casa, registro de predicciones para evaluarlas después, y
reentrenamiento automático en GitHub Actions.

## Secciones

| Sección | Qué hace |
|---|---|
| 📅 Juegos de la semana | Todos los juegos: marcador proyectado, ganador (%), spread y total del modelo vs. la casa, picks cuando el modelo difiere 3+ pts de la línea, clima, lesionados, descanso, comparativo ofensiva/defensiva. Permite cambiar el QB titular si se anuncia otro. |
| 📋 Reporte de un juego | Un juego con el reporte oficial de lesionados completo. |
| 📈 Evaluar predicciones | Compara lo guardado contra el resultado real. |
| 🎯 Precisión del modelo | Métricas en juegos no vistos (2023-2026) y contra la línea de cierre. |
| 🔁 Reentrenar modelos | Reentrena en 1-2 minutos. |

## Qué toma en cuenta el modelo

- **Ofensiva y defensiva** (jugada por jugada desde 2006): EPA por jugada, por pase, por carrera, en 1o/2o down,
  % de jugadas exitosas, jugadas explosivas, sacks, entregas, 3er down, % de drives que anotan, TD en zona roja,
  puntos a favor/en contra, ritmo, castigos. Promedio móvil que pesa más lo reciente y regresa a la media cada
  temporada nueva.
- **QB titular**: rating de EPA por dropback que se actualiza juego a juego, experiencia, y si cambió respecto a
  la semana anterior (lesión, suplente).
- **Lesionados**: titulares Out/Doubtful del reporte oficial, pesados por % de snaps y posición.
- **Descanso**: días de descanso, semana libre (bye), semana corta, diferencia de descanso.
- **Local/visitante**, campo neutral, juego divisional, playoffs, millas de viaje, zona horaria
  (equipo del Pacífico jugando a la 1pm del Este).
- **Clima**: domo/techo, temperatura, viento, lluvia/nieve (pronóstico de Open-Meteo a la hora del juego),
  frío extremo, pasto o sintético.
- **Elo** (fuerza general ajustada por rival y margen).

## Modelo y precisión (juegos 2023-2026 que el modelo nunca vio)

- Gana la regresión lineal (ridge) contra gradient boosting, el ensamble y la fórmula Elo.
- Ganador del juego: 65% solo con el modelo, 68% combinando modelo + línea de la casa.
- La línea de cierre de las casas es muy precisa (error ~9.7 pts en el margen vs ~9.9 del modelo). Donde
  el modelo difiere **3+ pts** acertó 52% contra el spread (232 juegos) y con **5+ pts** 57% (60 juegos).
  El equilibrio a -110 es 52.4%. Por eso solo se marcan picks de spread/total con 3+ pts de diferencia,
  y **no** se recomiendan money lines (en la prueba perdieron dinero).

## Aprendizaje rápido

La historia 2006-2025 ya está resumida en `data/` (2.6 MB). Reentrenar solo baja la temporada en curso
(~15 MB de nflverse) y entrena en segundos, con más peso a las temporadas recientes. GitHub Actions
(`.github/workflows/retrain_nfl.yml`) reentrena martes, viernes y domingo en la mañana, así el resultado de
cada jornada ya cuenta para la siguiente.

## Desplegar en Streamlit Community Cloud

1. https://share.streamlit.io → "Create app"
2. Repository: `BrandonPalmaJobs/apuestas-nba`, Branch: `main`, **Main file path: `nfl/streamlit_app.py`**
3. Secrets (opcionales, los mismos que la app de NBA):
   ```
   GITHUB_TOKEN = "github_pat_..."
   GITHUB_REPO = "BrandonPalmaJobs/apuestas-nba"
   APP_PASSWORD = "tu PIN"
   ```

## Terminal

```
python nfl_predict.py              # predicciones de la próxima semana
python nfl_track.py --evaluate     # evaluar lo guardado
python nfl_retrain_pipeline.py     # reentrenar
python nfl_data.py --from 2006     # reconstruir toda la historia (1-2 min)
```

Fuentes: [nflverse](https://github.com/nflverse/nflverse-data) (calendario, líneas, jugada por jugada,
lesionados, snaps) y [Open-Meteo](https://open-meteo.com) (clima).
