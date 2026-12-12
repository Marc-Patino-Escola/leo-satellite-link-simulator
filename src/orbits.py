from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skyfield.api import load, wgs84

# --- Parámetros de la estación terrena (UAB, Barcelona) ---
UAB_LAT = 41.5008
UAB_LON = 2.1078
UAB_ELEV_M = 150.0
MIN_ELEVATION_DEG = 10.0
HOURS_AHEAD = 48.0
LOCAL_TZ = ZoneInfo("Europe/Madrid")

TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
TLE_LOCAL_PATH = "data/stations.tle"


def load_satellite(name: str = "ISS (ZARYA)"):
    """Descarga (o carga desde caché) el TLE de CelesTrak y devuelve el satélite."""
    satellites = load.tle_file(TLE_URL, filename=TLE_LOCAL_PATH)
    by_name = {sat.name: sat for sat in satellites}
    if name not in by_name:
        raise ValueError(f"Satélite '{name}' no encontrado en el archivo TLE.")
    return by_name[name]


def find_passes(satellite, observer, hours: float = 48.0, min_elev: float = 10.0) -> pd.DataFrame:
    """Detecta todos los pases completos por encima de min_elev grados."""
    ts = load.timescale()
    t0 = ts.now()
    t1 = ts.tt_jd(t0.tt + hours / 24.0)

    times, events = satellite.find_events(observer, t0, t1, altitude_degrees=min_elev)
    difference = satellite - observer

    passes = []
    current_pass = {}

    for ti, event in zip(times, events):
        if event == 0:  # AOS (Acquisition of Signal - sube de 10°)
            current_pass = {"aos": ti}
        elif event == 1 and "aos" in current_pass:  # Culminación (máxima elevación)
            topocentric = difference.at(ti)
            alt, az, distance = topocentric.altaz()
            current_pass["tca"] = ti
            current_pass["max_elev_deg"] = alt.degrees
            current_pass["min_range_km"] = distance.km
        elif event == 2 and "tca" in current_pass:  # LOS (Loss of Signal - baja de 10°)
            current_pass["los"] = ti
            duration_s = (ti.tt - current_pass["aos"].tt) * 86400.0
            passes.append({
                "aos_local": current_pass["aos"].astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                "tca_local": current_pass["tca"].astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                "los_local": current_pass["los"].astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                "duration_s": round(duration_s, 1),
                "max_elev_deg": round(current_pass["max_elev_deg"], 2),
                "min_range_km": round(current_pass["min_range_km"], 1),
                "_aos_t": current_pass["aos"],
                "_los_t": current_pass["los"],
            })
            current_pass = {}

    return pd.DataFrame(passes)


def plot_best_pass(satellite, observer, best_pass_row):
    """Genera y guarda el gráfico de elevación frente al tiempo del mejor pase."""
    ts = load.timescale()
    t_aos = best_pass_row["_aos_t"]
    t_los = best_pass_row["_los_t"]

    # Muestreamos cada 2 segundos durante el pase
    duration_s = best_pass_row["duration_s"]
    n_points = int(duration_s / 2) + 1
    t_array = ts.tt_jd(np.linspace(t_aos.tt, t_los.tt, n_points))

    difference = satellite - observer
    alt, az, distance = difference.at(t_array).altaz()
    elapsed_min = (t_array.tt - t_aos.tt) * 1440.0  # minutos desde AOS

    plt.figure(figsize=(9, 4.5))
    plt.plot(elapsed_min, alt.degrees, color="#1f77b4", linewidth=2)
    plt.axhline(MIN_ELEVATION_DEG, color="gray", linestyle="--", label=f"Máscara ({MIN_ELEVATION_DEG}°)")
    plt.title(f"Mejor pase de la ISS sobre la UAB ({best_pass_row['tca_local']} hora local)")
    plt.xlabel("Tiempo desde AOS (minutos)")
    plt.ylabel("Elevación (grados)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path = "results/best_pass_elevation.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\nGráfico guardado en: {output_path}")


if __name__ == "__main__":
    sat = load_satellite("ISS (ZARYA)")
    uab = wgs84.latlon(UAB_LAT, UAB_LON, elevation_m=UAB_ELEV_M)

    df_passes = find_passes(sat, uab, hours=HOURS_AHEAD, min_elev=MIN_ELEVATION_DEG)

    if df_passes.empty:
        print("No se encontraron pases en las próximas 48 horas.")
    else:
        # Mostramos la tabla limpia (sin las columnas internas de tiempo)
        display_cols = ["aos_local", "tca_local", "los_local", "duration_s", "max_elev_deg", "min_range_km"]
        print(f"\nPases de la ISS sobre la UAB (próximas {int(HOURS_AHEAD)} h, elevación > {MIN_ELEVATION_DEG}°):\n")
        print(df_passes[display_cols].to_string(index=False))

        # Guardamos la tabla en CSV
        df_passes[display_cols].to_csv("results/iss_passes_48h.csv", index=False)

        # Buscamos el pase con mayor elevación máxima y lo graficamos
        best_idx = df_passes["max_elev_deg"].idxmax()
        plot_best_pass(sat, uab, df_passes.loc[best_idx])