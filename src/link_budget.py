import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Constantes físicas ---
C_M_S = 299_792_458.0
K_BOLTZMANN_DB = 10.0 * np.log10(1.380649e-23)  # -228.599 dBW/(K·Hz)

# --- Hipótesis del caso base (Banda S) ---
DEFAULT_FREQ_HZ = 2.2e9
DEFAULT_EIRP_DBW = 10.0
DEFAULT_GT_DB_K = -5.0
DEFAULT_BITRATE_BPS = 1e6          # 1 Mbit/s
DEFAULT_REQ_EB_N0_DB = 9.6         # QPSK sin codificar para BER = 1e-5
DEFAULT_OTHER_LOSSES_DB = 0.0      # Pérdidas adicionales (apuntamiento, polarización, etc.)


def free_space_path_loss_db(distance_km, freq_hz: float = DEFAULT_FREQ_HZ):
    """Calcula las pérdidas en espacio libre (FSPL) en dB."""
    distance_m = np.asarray(distance_km, dtype=float) * 1e3
    wavelength_m = C_M_S / freq_hz
    return 20.0 * np.log10(4.0 * np.pi * distance_m / wavelength_m)


def carrier_to_noise_density_dbhz(
    fspl_db,
    eirp_dbw: float = DEFAULT_EIRP_DBW,
    gt_db_k: float = DEFAULT_GT_DB_K,
    other_losses_db: float = DEFAULT_OTHER_LOSSES_DB,
):
    """Calcula C/N0 en dB-Hz."""
    return eirp_dbw - fspl_db - other_losses_db + gt_db_k - K_BOLTZMANN_DB


def eb_n0_db(c_n0_dbhz, bitrate_bps: float = DEFAULT_BITRATE_BPS):
    """Convierte C/N0 (dB-Hz) a Eb/N0 (dB) para una tasa binaria dada."""
    return c_n0_dbhz - 10.0 * np.log10(bitrate_bps)


def link_margin_db(eb_n0_val_db, req_eb_n0_db: float = DEFAULT_REQ_EB_N0_DB):
    """Calcula el margen de enlace en dB respecto al Eb/N0 requerido."""
    return eb_n0_val_db - req_eb_n0_db


def compute_pass_link_budget(
    df_geom: pd.DataFrame,
    freq_hz: float = DEFAULT_FREQ_HZ,
    eirp_dbw: float = DEFAULT_EIRP_DBW,
    gt_db_k: float = DEFAULT_GT_DB_K,
    bitrate_bps: float = DEFAULT_BITRATE_BPS,
    req_eb_n0_db: float = DEFAULT_REQ_EB_N0_DB,
    other_losses_db: float = DEFAULT_OTHER_LOSSES_DB,
) -> pd.DataFrame:
    """Añade FSPL, C/N0, Eb/N0 y margen de enlace al DataFrame del pase."""
    df = df_geom.copy()
    df["fspl_db"] = np.round(free_space_path_loss_db(df["slant_range_km"], freq_hz), 3)
    df["c_n0_dbhz"] = np.round(
        carrier_to_noise_density_dbhz(df["fspl_db"], eirp_dbw, gt_db_k, other_losses_db), 3
    )
    df["eb_n0_db"] = np.round(eb_n0_db(df["c_n0_dbhz"], bitrate_bps), 3)
    df["margin_db"] = np.round(link_margin_db(df["eb_n0_db"], req_eb_n0_db), 3)
    return df


def plot_link_budget(df_lb: pd.DataFrame, req_eb_n0_db: float = DEFAULT_REQ_EB_N0_DB):
    """Genera el gráfico de Eb/N0 y margen de enlace durante el pase."""
    t_min = df_lb["elapsed_min"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Panel 1: Eb/N0
    ax1.plot(t_min, df_lb["eb_n0_db"], color="#1f77b4", linewidth=2, label="Eb/N0 recibido (dB)")
    ax1.axhline(
        req_eb_n0_db,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Umbral QPSK BER=1e-5 ({req_eb_n0_db:.1f} dB)",
    )
    ax1.fill_between(
        t_min,
        req_eb_n0_db,
        df_lb["eb_n0_db"],
        where=(df_lb["eb_n0_db"] >= req_eb_n0_db),
        color="#2ca02c",
        alpha=0.15,
        label="Zona con margen positivo",
    )
    ax1.set_ylabel("Eb/N0 (dB)")
    ax1.set_title("Presupuesto de enlace en Banda S (2.2 GHz, 1 Mbit/s, QPSK)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # Panel 2: Pérdidas en espacio libre (FSPL)
    ax2.plot(t_min, df_lb["fspl_db"], color="#ff7f0e", linewidth=2, label="FSPL (dB)")
    ax2.set_xlabel("Tiempo desde AOS (minutos)")
    ax2.set_ylabel("FSPL (dB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    output_path = "results/best_pass_link_budget.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\nGráfico guardado en: {output_path}")


if __name__ == "__main__":
    df_geom = pd.read_csv("results/best_pass_geometry.csv")
    df_lb = compute_pass_link_budget(df_geom)
    df_lb.to_csv("results/best_pass_link_budget.csv", index=False)

    worst = df_lb.loc[df_lb["eb_n0_db"].idxmin()]
    best = df_lb.loc[df_lb["eb_n0_db"].idxmax()]

    summary = pd.DataFrame({
        "Parámetro": ["Elevación (°)", "Distancia oblicua (km)", "FSPL (dB)", "C/N0 (dB-Hz)", "Eb/N0 (dB)", "Margen (dB)"],
        "Peor instante (AOS/LOS)": [
            worst["elevation_deg"], worst["slant_range_km"], worst["fspl_db"],
            worst["c_n0_dbhz"], worst["eb_n0_db"], worst["margin_db"]
        ],
        "Mejor instante (TCA)": [
            best["elevation_deg"], best["slant_range_km"], best["fspl_db"],
            best["c_n0_dbhz"], best["eb_n0_db"], best["margin_db"]
        ],
    })

    print("\n--- Resumen del presupuesto de enlace (Fase 3) ---\n")
    print(summary.to_string(index=False))

    plot_link_budget(df_lb)