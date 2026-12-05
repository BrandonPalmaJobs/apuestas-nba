"""
Reentrenamiento de los modelos de NFL - el "aprendizaje continuo": cada
corrida baja los juegos nuevos de la temporada en curso (resultados, play by
play, lesionados, snaps), rearma el dataset y reentrena con TODO hasta hoy.
Como la historia 2006-temporada pasada ya esta guardada en data/, tarda
1-2 minutos (no horas).

Uso:
    python nfl_retrain_pipeline.py
    python nfl_retrain_pipeline.py --force           # ignora el freno de horas
    python nfl_retrain_pipeline.py --solo-entrenar   # sin descargar nada
"""

import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime

APP_DIR = os.path.dirname(os.path.abspath(__file__))


def hours_since_last(history=os.path.join(APP_DIR, "training_history_nfl.csv")):
    try:
        with open(history, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except FileNotFoundError:
        return None
    if not rows:
        return None
    return (datetime.now() - datetime.fromisoformat(rows[-1]["timestamp"])).total_seconds() / 3600


def run(cmd, desc):
    print(f"\n{'=' * 72}\n{desc}\n{'=' * 72}", flush=True)
    return subprocess.run([sys.executable, "-u"] + cmd, cwd=APP_DIR).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-hours-between", type=float, default=10)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--solo-entrenar", action="store_true")
    a = ap.parse_args()
    if not a.force:
        h = hours_since_last()
        if h is not None and h < a.min_hours_between:
            print(f"Ultimo reentrenamiento hace {h:.1f} h (< {a.min_hours_between}) - se omite. Usa --force.")
            return
    if not a.solo_entrenar:
        if not run(["nfl_train_data.py", "--refresh"], "PASO 1/2: Bajando la temporada en curso y armando el dataset"):
            sys.exit(1)
    if not run(["nfl_train.py"], "PASO 2/2: Reentrenando modelos (total, margen/spread, ganador)"):
        sys.exit(1)
    print("\nListo.")


if __name__ == "__main__":
    main()
