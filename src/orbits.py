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

# --- Parámetros de enlace (caso base banda S) ---
FREQ_HZ = 2.2e9       # 2.2 GHz
C_KM_S = 299792.458   # Velocidad de la luz en km/s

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
        if event == 0:  # AOS
            current_pass = {"aos": ti}
        elif event == 1 and "aos" in current_pass:  # TCA (culminación)
            topocentric = difference.at(ti)
            alt, az, distance = topocentric.altaz()
            current_pass["tca"] = ti
            current_pass["max_elev_deg"] = alt.degrees
            current_pass["min_range_km"] = distance.km
        elif event == 2 and "tca" in current_pass:  # LOS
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


def sample_pass_geometry(
    satellite,
    observer,
    best_pass_row,
    step_s: float = 1.0,
    freq_hz: float = FREQ_HZ,
) -> pd.DataFrame:
    """Muestrea elevación, azimut, distancia oblicua, velocidad radial y Doppler."""
    ts = load.timescale()
    t_aos = best_pass_row["_aos_t"]
    t_los = best_pass_row["_los_t"]

    duration_s = best_pass_row["duration_s"]
    n_points = int(duration_s / step_s) + 1
    t_array = ts.tt_jd(np.linspace(t_aos.tt, t_los.tt, n_points))

    difference = satellite - observer
    topocentric = difference.at(t_array)
    alt, az, distance = topocentric.altaz()

    # Velocidad radial exacta: r_dot = (r · v) / |r|
    pos_km = topocentric.position.km
    vel_km_s = topocentric.velocity.km_per_s
    slant_range_km = np.linalg.norm(pos_km, axis=0)
    range_rate_km_s = np.sum(pos_km * vel_km_s, axis=0) / slant_range_km

    # Desplazamiento Doppler: df = -f0 * (r_dot / c)
    doppler_hz = -freq_hz * (range_rate_km_s / C_KM_S)
    elapsed_s = (t_array.tt - t_aos.tt) * 86400.0

    return pd.DataFrame({
        "elapsed_s": np.round(elapsed_s, 2),
        "elapsed_min": np.round(elapsed_s / 60.0, 4),
        "elevation_deg": np.round(alt.degrees, 3),
        "azimuth_deg": np.round(az.degrees, 3),
        "slant_range_km": np.round(slant_range_km, 3),
        "range_rate_km_s": np.round(range_rate_km_s, 4),
        "doppler_khz": np.round(doppler_hz / 1e3, 3),
    })


def plot_pass_geometry_and_doppler(df_geom: pd.DataFrame, best_pass_row):
    """Genera un gráfico de 2 paneles: Elevación/Distancia y Doppler."""
    t_min = df_geom["elapsed_min"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)

    # --- Panel 1: Elevación y Distancia Oblicua ---
    color_elev = "#1f77b4"
    color_dist = "#d62728"

    ax1.plot(t_min, df_geom["elevation_deg"], color=color_elev, linewidth=2, label="Elevación (°)")
    ax1.axhline(MIN_ELEVATION_DEG, color="gray", linestyle="--", linewidth=1, label=f"Máscara ({MIN_ELEVATION_DEG}°)")
    ax1.set_ylabel("Elevación (grados)", color=color_elev)
    ax1.tick_params(axis="y", labelcolor=color_elev)
    ax1.grid(True, alpha=0.3)

    ax1_r = ax1.twinx()
    ax1_r.plot(t_min, df_geom["slant_range_km"], color=color_dist, linewidth=2, linestyle="-.", label="Distancia oblicua (km)")
    ax1_r.set_ylabel("Distancia oblicua (km)", color=color_dist)
    ax1_r.tick_params(axis="y", labelcolor=color_dist)

    ax1.set_title(f"Geometría y Doppler — ISS sobre la UAB ({best_pass_row['tca_local']} hora local)")

    # Unir leyendas de ambos ejes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    # --- Panel 2: Efecto Doppler ---
    doppler = df_geom["doppler_khz"]
    max_dop = doppler.max()
    min_dop = doppler.min()
    t_zero = t_min.iloc[doppler.abs().idxmin()]

    ax2.plot(t_min, doppler, color="#2ca02c", linewidth=2, label=f"Doppler @ {FREQ_HZ/1e9:.1f} GHz")
    ax2.axhline(0, color="black", linestyle="--", linewidth=1)
    ax2.axvline(t_zero, color="gray", linestyle=":", linewidth=1, label=f"Cruce por cero (t={t_zero:.2f} min)")

    # Anotar máximo y mínimo
    ax2.annotate(f"Máx: +{max_dop:.1f} kHz", xy=(t_min.iloc[0], max_dop),
                 xytext=(t_min.iloc[0] + 0.3, max_dop - 10),
                 arrowprops=dict(arrowstyle="->", color="black"), fontsize=9)
    ax2.annotate(f"Mín: {min_dop:.1f} kHz", xy=(t_min.iloc[-1], min_dop),
                 xytext=(t_min.iloc[-1] - 1.8, min_dop + 10),
                 arrowprops=dict(arrowstyle="->", color="black"), fontsize=9)

    ax2.set_xlabel("Tiempo desde AOS (minutos)")
    ax2.set_ylabel("Desplazamiento Doppler (kHz)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    output_path = "results/best_pass_doppler.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Gráfico guardado en: {output_path}")


if __name__ == "__main__":
    sat = load_satellite("ISS (ZARYA)")
    uab = wgs84.latlon(UAB_LAT, UAB_LON, elevation_m=UAB_ELEV_M)

    df_passes = find_passes(sat, uab, hours=HOURS_AHEAD, min_elev=MIN_ELEVATION_DEG)

    if df_passes.empty:
        print("No se encontraron pases en las próximas 48 horas.")
    else:
        display_cols = ["aos_local", "tca_local", "los_local", "duration_s", "max_elev_deg", "min_range_km"]
        print(f"\nPases de la ISS sobre la UAB (próximas {int(HOURS_AHEAD)} h, elevación > {MIN_ELEVATION_DEG}°):\n")
        print(df_passes[display_cols].to_string(index=False))
        df_passes[display_cols].to_csv("results/iss_passes_48h.csv", index=False)

        best_idx = df_passes["max_elev_deg"].idxmax()
        best_pass = df_passes.loc[best_idx]

        df_geom = sample_pass_geometry(sat, uab, best_pass, step_s=1.0, freq_hz=FREQ_HZ)
        df_geom.to_csv("results/best_pass_geometry.csv", index=False)

        print("\n--- Resumen del mejor pase (Fase 2) ---")
        print(f"Elevación máxima:   {df_geom['elevation_deg'].max():.2f}°")
        print(f"Distancia mínima:   {df_geom['slant_range_km'].min():.1f} km")
        print(f"Distancia máxima:   {df_geom['slant_range_km'].max():.1f} km")
        print(f"Doppler máximo:    +{df_geom['doppler_khz'].max():.2f} kHz")
        print(f"Doppler mínimo:     {df_geom['doppler_khz'].min():.2f} kHz")

        plot_pass_geometry_and_doppler(df_geom, best_pass)