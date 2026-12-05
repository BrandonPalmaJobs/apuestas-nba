"""
Entrena y evalua los modelos de NFL con el dataset de nfl_train_data.py
(mismo criterio que apuestas-nba/nba_train.py y apuestas-mlb/ml_train.py):
  - puntos totales del juego (regresion) -> over/under
  - margen del local, home - away (regresion) -> spread
  - probabilidad de que gane el local -> money line, calculada DESDE el
    margen predicho (asi nunca contradice al spread)

Compara siempre contra la formula transparente (columnas baseline_*: Elo
para el margen, promedio de puntos a favor/en contra para el total) - si el
modelo entrenado no le gana a la formula, se guarda la formula.

Ademas mide al modelo contra la LINEA DE CIERRE de las casas (que es el
rival de verdad): error promedio vs. el de la linea, y % de aciertos contra
el spread / over-under en juegos que el modelo nunca vio. Con eso se arma
una "mezcla" modelo + linea (pesos aprendidos en juegos no vistos) que es
la mejor estimacion del marcador cuando ya hay linea publicada.

Aprendizaje rapido: los juegos recientes pesan mas (peso 0.88^temporadas
atras) y el modelo final se reentrena con TODOS los juegos hasta hoy, asi
que el resultado del domingo ya cuenta para la siguiente semana. Entrenar
toma segundos.

Uso:
    python nfl_train.py --data training_data_nfl.csv
"""

import argparse
import json
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import nfl_features as f

FEATURES = list(f.FEATURES)
LABEL_TOTAL = "label_total_points"
LABEL_MARGIN = "label_home_margin"
LABEL_WIN = "label_home_win"
RECENCY = 0.88
TEST_SEASONS = 3  # se prueban las ultimas 3 temporadas (+ la actual)


class NaiveBaselineRegressor:
    """La formula guardada 'como si fuera un modelo' cuando es la que gana."""

    def __init__(self, col):
        self.col = col

    def predict(self, X):
        return np.asarray(X[self.col].values, dtype=float)


class EnsembleRegressor:
    """Promedio de regresion lineal (ridge) + gradient boosting."""

    def __init__(self, models):
        self.models = models

    def fit(self, X, y, sample_weight=None):
        self.models = [fit_model(clone(m), X, y, sample_weight) for m in self.models]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


NaiveBaselineRegressor.__module__ = "nfl_train"
EnsembleRegressor.__module__ = "nfl_train"


def make_ridge():
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("reg", RidgeCV(alphas=np.logspace(-1, 3.5, 25)))])


def make_hgb():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.04, max_iter=350, min_samples_leaf=40,
                                         l2_regularization=1.0, random_state=0)


def fit_model(model, X, y, w=None):
    if isinstance(model, Pipeline):
        return model.fit(X, y, reg__sample_weight=w)
    if isinstance(model, EnsembleRegressor):
        return model.fit(X, y, sample_weight=w)
    return model.fit(X, y, sample_weight=w)


def recency_weights(df):
    return RECENCY ** (df["season"].max() - df["season"]).values


def split(df):
    last = df["season"].max()
    test_start = last - TEST_SEASONS
    return df[df["season"] < test_start], df[df["season"] >= test_start]


def evaluate_regression(name, y_true, y_pred):
    return {"modelo": name, "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "rmse": round(float(mean_squared_error(y_true, y_pred) ** 0.5), 4)}


def vs_line(y, pred, line):
    """% de aciertos contra la linea (sin contar pushes) - total y cuando la
    diferencia modelo-linea es de 3+ puntos."""
    y, pred, line = map(lambda a: np.asarray(a, dtype=float), (y, pred, line))
    ok = ~np.isnan(line)
    y, pred, line = y[ok], pred[ok], line[ok]
    res = np.sign(y - line)
    pick = np.sign(pred - line)
    m = (res != 0) & (pick != 0)
    out = {"juegos": int(m.sum()), "acierto": round(float((pick[m] == res[m]).mean()), 4) if m.any() else None}
    for edge in (3, 5):
        me = m & (np.abs(pred - line) >= edge)
        out[f"acierto_dif_{edge}+"] = round(float((pick[me] == res[me]).mean()), 4) if me.any() else None
        out[f"juegos_dif_{edge}+"] = int(me.sum())
    return out


def train_regression(df, label, naive_col, line_col, title, model_out):
    train_df, test_df = split(df)
    X_tr, y_tr, w_tr = train_df[FEATURES], train_df[label], recency_weights(train_df)
    X_te, y_te = test_df[FEATURES], test_df[label]

    candidates = {
        "Regresion lineal (ridge)": make_ridge(),
        "Gradient Boosting": make_hgb(),
        "Ensamble (ridge + boosting)": EnsembleRegressor([make_ridge(), make_hgb()]),
    }
    preds = {f"Baseline (formula {title})": test_df[naive_col].values}
    fitted = {}
    for name, m in candidates.items():
        fitted[name] = fit_model(m, X_tr, y_tr, w_tr)
        preds[name] = fitted[name].predict(X_te)

    results = [evaluate_regression(n, y_te, p) for n, p in preds.items()]
    line_ok = test_df[line_col].notna()
    line_mae = float(mean_absolute_error(y_te[line_ok], test_df.loc[line_ok, line_col]))
    results_df = pd.DataFrame(results)
    print(f"\n--- {title}: comparacion en juegos NO vistos ({len(test_df)} juegos, "
          f"temporadas {test_df['season'].min()}-{test_df['season'].max()}) ---")
    print(results_df.to_string(index=False))
    print(f"Referencia - linea de cierre de las casas: MAE {line_mae:.3f} (el rival a vencer)")

    best_name = results_df.sort_values("mae").iloc[0]["modelo"]
    best_pred = preds[best_name]
    print(f"Mejor modelo ({title}) por MAE: {best_name}")

    record = vs_line(y_te, best_pred, test_df[line_col])
    print(f"Contra la linea (juegos no vistos): {record}")

    # Mezcla modelo + linea, aprendida en juegos no vistos
    blend = None
    if line_ok.sum() > 100:
        lr = LinearRegression().fit(np.column_stack([best_pred[line_ok.values], test_df.loc[line_ok, line_col]]),
                                    y_te[line_ok])
        blend_pred = lr.predict(np.column_stack([best_pred[line_ok.values], test_df.loc[line_ok, line_col]]))
        blend = {"w_model": float(lr.coef_[0]), "w_line": float(lr.coef_[1]), "intercept": float(lr.intercept_),
                 "mae": float(mean_absolute_error(y_te[line_ok], blend_pred))}
        print(f"Mezcla modelo+linea: {blend['w_model']:.2f}*modelo + {blend['w_line']:.2f}*linea "
              f"+ {blend['intercept']:.2f} -> MAE {blend['mae']:.3f}")

    if best_name.startswith("Baseline"):
        final = NaiveBaselineRegressor(naive_col)
    else:
        # modelo final con TODOS los juegos (incluye el domingo pasado)
        final = fit_model(clone(candidates[best_name]) if not isinstance(candidates[best_name], EnsembleRegressor)
                          else EnsembleRegressor([make_ridge(), make_hgb()]),
                          df[FEATURES], df[label], recency_weights(df))
    sigma = float(np.std(np.asarray(y_te) - best_pred))
    extra = {"sigma": sigma, "line_mae": line_mae, "vs_line": record, "blend": blend}
    if label == LABEL_MARGIN:
        ok = test_df[LABEL_WIN].notna().values
        p = norm.cdf(best_pred[ok] / sigma)
        yw = test_df[LABEL_WIN].values[ok]
        extra["brier_win"] = float(np.mean((p - yw) ** 2))
        extra["acc_win"] = float(np.mean((p >= 0.5) == (yw == 1)))
        print(f"Ganador desde el margen (sigma {sigma:.1f}): acierto {extra['acc_win']:.1%}, "
              f"Brier {extra['brier_win']:.4f}")
        if blend:
            bl = blend["w_model"] * best_pred + blend["w_line"] * test_df[line_col].fillna(0).values + blend["intercept"]
            okl = ok & test_df[line_col].notna().values
            pb = norm.cdf(bl[okl] / sigma)
            ybl = test_df[LABEL_WIN].values[okl]
            extra["acc_win_blend"] = float(np.mean((pb >= 0.5) == (ybl == 1)))
            print(f"Ganador desde la mezcla modelo+linea: acierto {extra['acc_win_blend']:.1%}")
    joblib.dump({"model": final, "features": FEATURES, "model_name": best_name, **extra}, model_out)
    print(f"Modelo guardado en {model_out}")

    if hasattr(final, "models") or isinstance(final, Pipeline):
        try:
            ridge = final if isinstance(final, Pipeline) else final.models[0]
            coefs = pd.Series(ridge.named_steps["reg"].coef_, index=FEATURES)
            top = coefs.abs().sort_values(ascending=False).head(12)
            print(f"\nVariables con mas peso ({title}, ridge, estandarizadas):")
            for k in top.index:
                print(f"  {k:<26} {coefs[k]:+.3f}")
        except Exception:
            pass
    return results, extra


def log_training_history(n_rows, res_total, ex_total, res_margin, ex_margin,
                         history_path=os.path.join(APP_DIR, "training_history_nfl.csv")):
    def best(results):
        r = pd.DataFrame(results).sort_values("mae").iloc[0]
        base = [x for x in results if x["modelo"].startswith("Baseline")][0]
        return r["modelo"], r["mae"], base["mae"]

    bt, mt, mtb = best(res_total)
    bm, mm, mmb = best(res_margin)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "n_rows": n_rows,
           "modelo_total": bt, "mae_total": mt, "mae_total_baseline": mtb, "mae_total_linea": round(ex_total["line_mae"], 4),
           "ou_acierto": ex_total["vs_line"]["acierto"],
           "modelo_margin": bm, "mae_margin": mm, "mae_margin_baseline": mmb,
           "mae_margin_linea": round(ex_margin["line_mae"], 4), "ats_acierto": ex_margin["vs_line"]["acierto"],
           "ganador_acierto": round(ex_margin.get("acc_win", np.nan), 4)}
    pd.DataFrame([row]).to_csv(history_path, mode="a", header=not os.path.exists(history_path), index=False)
    return row


def main():
    ap = argparse.ArgumentParser(description="Entrena los modelos de NFL (total, spread, money line)")
    ap.add_argument("--data", default=os.path.join(APP_DIR, "training_data_nfl.csv"))
    ap.add_argument("--model-total-out", default=os.path.join(APP_DIR, "model_nfl_total.joblib"))
    ap.add_argument("--model-margin-out", default=os.path.join(APP_DIR, "model_nfl_margin.joblib"))
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    df = df[df[LABEL_MARGIN].notna()].sort_values("gameday").reset_index(drop=True)
    global FEATURES
    FEATURES = [c for c in FEATURES if c in df.columns and df[c].notna().any()]
    print(f"Dataset: {len(df)} juegos ({df['season'].min()}-{df['season'].max()}), "
          f"{df[LABEL_WIN].mean():.1%} gana el local, {len(FEATURES)} variables")

    res_total, ex_total = train_regression(df, LABEL_TOTAL, "baseline_total_points", "line_total",
                                           "puntos totales", args.model_total_out)
    with open(args.model_total_out + ".metrics.json", "w") as fh:
        json.dump({"comparacion": res_total, **{k: v for k, v in ex_total.items()}}, fh, indent=2)

    res_margin, ex_margin = train_regression(df, LABEL_MARGIN, "baseline_home_margin", "line_spread_home",
                                             "margen local (spread)", args.model_margin_out)
    with open(args.model_margin_out + ".metrics.json", "w") as fh:
        json.dump({"comparacion": res_margin, **{k: v for k, v in ex_margin.items()}}, fh, indent=2)

    row = log_training_history(len(df), res_total, ex_total, res_margin, ex_margin)
    print("\n--- Guardado en training_history_nfl.csv ---")
    print(row)


if __name__ == "__main__":
    import nfl_train
    nfl_train.main()
