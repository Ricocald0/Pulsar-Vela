# -*- coding: utf-8 -*-
# ==============================================================================
# SCRIPT 05: Generación de Figuras de Calidad Publicable IOP Publishing
#            Exportación dual vectorial (.pdf) y raster de alta resolución (.png, 300 dpi)
#            Paletas seguras para daltonismo (Okabe-Ito / Cividis), etiquetas en inglés
#            y colocación sin solapamientos.
# ==============================================================================

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Paleta Okabe-Ito segura para daltonismo (estándar AAS / IOP Publishing)
PALETTE = {
    "navy": "#004488",
    "blue": "#0072B2",
    "skyblue": "#56B4E9",
    "vermilion": "#D55E00",
    "orange": "#E69F00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#111111",
    "gray": "#7F8C8D",
    "lightgray": "#BDC3C7",
}

CLUSTER_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288", "#882255"]


def set_iop_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "axes.linewidth": 0.9,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_iop_fig(fig, stem):
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"  -> Guardada: {pdf_path.name} + {png_path.name} (300 dpi)")


def plot_mist_isochrones(ax, df_mist, show_legend=True, alpha_lines=0.90, lw=1.5):
    """
    Traza las 5 isocronas oficiales MIST v1.2 ([Fe/H]=0.0, v/vcrit=0.4) separando segmentos
    con saltos grandes de EEP para evitar cuerdas rectas artificiales, y punteando PMS (phase == -1).
    """
    age_styles = [
        (7.00, "10 Myr",  "#0072B2"),
        (7.50, "32 Myr",  "#009E73"),
        (8.00, "100 Myr", "#E69F00"),
        (9.00, "1 Gyr",   "#D55E00"),
        (9.70, "5 Gyr",   "#882255"),
    ]
    handles = []
    for log_a, label, col in age_styles:
        sub = df_mist[df_mist["log10_isochrone_age_yr"] == log_a].sort_values("EEP")
        # 1) Fase evolucionada 0 <= phase <= 3 (MS -> RGB -> Red Clump)
        ms = sub[(sub["phase"] >= 0.0) & (sub["phase"] <= 3.0)]
        if len(ms) > 1:
            eep_jumps = np.where(np.diff(ms["EEP"].to_numpy()) > 8)[0] + 1
            for xs, ys in zip(np.split(ms["bp_rp_0"].to_numpy(), eep_jumps), np.split(ms["M_G_0"].to_numpy(), eep_jumps)):
                if len(xs) > 1:
                    ax.plot(xs, ys, color=col, lw=lw, alpha=alpha_lines, zorder=5)
        # 2) Fase Pre-Secuencia Principal (phase == -1) punteada en 10 y 32 Myr
        if log_a in (7.00, 7.50):
            pms = sub[sub["phase"] == -1.0]
            if len(pms) > 1:
                eep_jumps_p = np.where(np.diff(pms["EEP"].to_numpy()) > 8)[0] + 1
                for xs, ys in zip(np.split(pms["bp_rp_0"].to_numpy(), eep_jumps_p), np.split(pms["M_G_0"].to_numpy(), eep_jumps_p)):
                    if len(xs) > 1:
                        ax.plot(xs, ys, color=col, lw=1.25, ls=":", alpha=alpha_lines, zorder=5)
        handles.append(Line2D([0], [0], color=col, lw=lw, label=f"MIST {label}"))
    handles.append(Line2D([0], [0], color="#333333", lw=1.25, ls=":", label="PMS track (10–32 Myr)"))
    return handles


# ==============================================================================
# FIGURA 1: Tomografía Volumétrica rho(d) (100-600 pc) + Extinción A_G(d)
# ==============================================================================
def make_fig1_tomography(df_tomo, phot_audit):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    d_mid = df_tomo["d_mid_pc"].values
    # Panel (a): Densidad numérica volumétrica real
    ax1.axvspan(215.25, 358.75, color=PALETTE["skyblue"], alpha=0.14, label="Vela shell (215–359 pc)")
    ax1.axvspan(287.0 - 18.0, 287.0 + 18.0, color=PALETTE["vermilion"], alpha=0.18, label=r"PSR J0835$-$4510 ($287\pm18$ pc)")
    ax1.axvline(287.0, color=PALETTE["vermilion"], ls="--", lw=1.4)

    ax1.errorbar(
        d_mid, df_tomo["rho_all_pc3"].values * 1e3,
        yerr=df_tomo["rho_all_err_pc3"].values * 1e3,
        fmt="o--", color=PALETTE["gray"], ms=4.0, lw=1.1, capsize=2, alpha=0.85,
        label=r"All Gaia DR3 ($G < 17$, Malmquist-limited)"
    )
    ax1.errorbar(
        d_mid, df_tomo["rho_vol_pc3"].values * 1e3,
        yerr=df_tomo["rho_vol_err_pc3"].values * 1e3,
        fmt="s-", color=PALETTE["navy"], ms=4.8, lw=1.6, capsize=2.5,
        label=r"Volume-complete ($M_{G,\mathrm{raw}} < 8.1$ mag)"
    )
    ax1.plot(
        d_mid, df_tomo["rho_ob_earlyA_pc3"].values * 1e3 * 25.0,
        "^-", color=PALETTE["green"], ms=4.5, lw=1.25,
        label=r"OB + Early-A density ($\times 25$)"
    )

    ax1.set_xlim(95, 605)
    ax1.set_ylim(0, max(df_tomo["rho_all_pc3"].max() * 1e3 * 1.18, 12.0))
    ax1.set_xlabel("Heliocentric Distance $d$ [pc]")
    ax1.set_ylabel(r"Volumetric Density $\rho(d)$ [$10^{-3}$ stars pc$^{-3}$]")
    ax1.set_title("(a) Volumetric Stellar Density", fontweight="bold", pad=8)
    leg1 = ax1.legend(loc="upper right", frameon=True, framealpha=0.96, edgecolor="#CCCCCC")
    leg1.set_zorder(20)
    ax1.grid(True, ls=":", alpha=0.35)

    # Panel (b): Perfil radial de extinción y auditoría de degeneración GSP-Phot Teff-A_G
    ax2.axvspan(287.0 - 18.0, 287.0 + 18.0, color=PALETTE["vermilion"], alpha=0.15)
    ax2.axvline(287.0, color=PALETTE["vermilion"], ls="--", lw=1.4, label=r"PSR J0835$-$4510 ($d_0 = 287$ pc)")

    # Perfil libre de sesgo K/M (Teff >= 4800 K)
    m_fg = np.isfinite(df_tomo["ag_med_teff4800"].values)
    ax2.plot(d_mid[m_fg], df_tomo["ag_med_teff4800"].values[m_fg], "s-", color=PALETTE["blue"],
             lw=1.7, ms=4.8, label=r"Unbiased anchors ($T_{\mathrm{eff}} \geq 4800$ K, median)")
    ax2.fill_between(
        d_mid[m_fg], df_tomo["ag_p16_teff4800"].values[m_fg], df_tomo["ag_p84_teff4800"].values[m_fg],
        color=PALETTE["blue"], alpha=0.18, label=r"$T_{\mathrm{eff}} \geq 4800$ K [P16, P84]"
    )

    # Perfil total (contaminado por enanas K/M a d < 320 pc)
    m_all = np.isfinite(df_tomo["ag_med_all"].values)
    ax2.plot(d_mid[m_all], df_tomo["ag_med_all"].values[m_all], "o:", color=PALETTE["vermilion"],
             lw=1.4, ms=4.2, label="All GSP-Phot (incl. K/M dwarf bias)")

    g_aud = phot_audit["gspphot_audit"]
    txt_box = (
        f"GSP-Phot Audit ($d < 300$ pc):\n"
        f"• K/M ($T_{{\\mathrm{{eff}}}}<4500$ K): $\\langle A_G\\rangle = {g_aud['km_dwarfs_d_lt_300_median_ag_mag']:.2f}$ mag\n"
        f"• F/G ($5200$–$7000$ K): $\\langle A_G\\rangle = {g_aud['fg_stars_d_lt_300_median_ag_mag']:.2f}$ mag\n"
        f"• Spurious K/M offset: $+{g_aud['spurious_ag_offset_km_minus_fg_mag']:.2f}$ mag\n"
        f"• Official $E(BP-RP)/A_G = {g_aud['empirical_ebpminrp_over_ag_median']:.3f}$"
    )
    ax2.text(0.04, 0.72, txt_box, transform=ax2.transAxes, fontsize=8.5, va="top",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.93))

    ax2.set_xlim(95, 605)
    ax2.set_ylim(-0.02, max(np.nanmax(df_tomo["ag_p84_teff4800"].values) * 1.18, 0.75))
    ax2.set_xlabel("Heliocentric Distance $d$ [pc]")
    ax2.set_ylabel(r"GSP-Phot Extinction $A_G$ [mag]")
    ax2.set_title(r"(b) Extinction Tomography & $T_{\mathrm{eff}}$–$A_G$ Audit", fontweight="bold", pad=8)
    leg2 = ax2.legend(loc="upper right", frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=8.3)
    leg2.set_zorder(20)
    ax2.grid(True, ls=":", alpha=0.35)

    fig.tight_layout()
    save_iop_fig(fig, "Fig1_vela_volumetric_tomography")


# ==============================================================================
# FIGURA 2: Diagrama HR Corregido en la Cáscara de Vela + Isocronas MIST v1.2
# ==============================================================================
def make_fig2_hr_mist(df_stars, df_mist, phot_audit):
    sh = df_stars[df_stars["in_vela_shell"]].copy()
    clean = sh[sh["has_gspphot"]].copy()

    fig, ax = plt.subplots(figsize=(8.2, 6.8))

    # Población general limpia con GSP-Phot oficial
    field = clean[~(clean["is_OB_clean"] | clean["is_earlyA_clean"] | clean["is_PMS_candidate"])]
    ax.scatter(
        field["bp_rp_0"], field["M_G_0"],
        c="#8C969E", s=7, alpha=0.32, edgecolors="none", rasterized=True,
        label=f"Field stars (GSP-Phot clean, $N={len(field)}$)"
    )

    # Candidatas PMS jóvenes (10-32 Myr)
    pms = clean[clean["is_PMS_candidate"]]
    if len(pms) > 0:
        ax.scatter(
            pms["bp_rp_0"], pms["M_G_0"],
            c=PALETTE["orange"], s=24, alpha=0.88, edgecolors="black", linewidths=0.35, zorder=4,
            label=f"Young PMS candidates (10–32 Myr, $N={len(pms)}$)"
        )

    # Estrellas A tempranas (0.05 <= (BP-RP)_0 < 0.35, M_G,0 < 2.5)
    ea = clean[clean["is_earlyA_clean"]]
    if len(ea) > 0:
        ax.scatter(
            ea["bp_rp_0"], ea["M_G_0"],
            c=PALETTE["skyblue"], marker="^", s=42, edgecolors="#003366", linewidths=0.5, zorder=6,
            label=f"Early-A ($0.05 \\leq (BP-RP)_0 < 0.35$, $N={len(ea)}$)"
        )

    # Candidatas OB estrictas con GSP-Phot oficial
    ob_c = clean[clean["is_OB_clean"]]
    if len(ob_c) > 0:
        ax.scatter(
            ob_c["bp_rp_0"], ob_c["M_G_0"],
            c=PALETTE["blue"], marker="D", s=54, edgecolors="black", linewidths=0.6, zorder=7,
            label=f"Strict OB ($(BP-RP)_0 < 0.05, M_{{G,0}} < 1$, $N={len(ob_c)}$)"
        )

    # Capa aparte: Candidatas OB y A temprana recuperadas sin GSP-Phot (interpolación 3D k-NN)
    ob_rec = sh[sh["is_OB_recovered_no_gsp"]]
    if len(ob_rec) > 0:
        ax.scatter(
            ob_rec["bp_rp_0_recovered"], ob_rec["M_G_0_recovered"],
            facecolors="none", edgecolors=PALETTE["vermilion"], marker="o", s=78, linewidths=1.5, zorder=8,
            label=f"Recovered OB lacking GSP-Phot (3D $A_G$, $N={len(ob_rec)}$)"
        )
    ea_rec = sh[sh["is_earlyA_recovered_no_gsp"]]
    if len(ea_rec) > 0:
        ax.scatter(
            ea_rec["bp_rp_0_recovered"], ea_rec["M_G_0_recovered"],
            facecolors="none", edgecolors=PALETTE["purple"], marker="s", s=52, linewidths=1.2, zorder=7,
            label=f"Recovered Early-A lacking GSP-Phot ($N={len(ea_rec)}$)"
        )

    # Superponer las 5 isocronas teóricas oficiales MIST v1.2
    iso_handles = plot_mist_isochrones(ax, df_mist, lw=1.65)

    # Línea de referencia que muestra la frontera v2 ((BP-RP)_0 = 0.60, contaminación tipo F)
    ax.axvline(0.60, color="#666666", ls="--", lw=0.9, alpha=0.65)
    ax.text(0.62, -1.7, "Prototype v2 cut\n$(BP-RP)_0 < 0.60$\n(F-star turnoff)", fontsize=8.0, color="#555555", va="top")

    # Vector de extinción empírico para A_G = 0.5 mag (ubicado en zona despejada lejos de la leyenda)
    r_emp = phot_audit["gspphot_audit"]["empirical_ebpminrp_over_ag_median"]
    ax.annotate(
        "", xy=(1.45 + 0.5 * r_emp, 1.8 + 0.5), xytext=(1.45, 1.8),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.4)
    )
    ax.text(1.40, 1.62, r"Reddening $A_G = 0.5$ mag", fontsize=8.5)

    ax.set_xlim(-0.55, 2.95)
    ax.set_ylim(11.8, -3.5)
    ax.set_xlabel(r"Intrinsic Color $(G_{\mathrm{BP}} - G_{\mathrm{RP}})_0$ [mag]")
    ax.set_ylabel(r"Absolute Magnitude $M_{G,0}$ [mag]")
    ax.set_title("Dereddened HR Diagram in the Vela Shell (215–359 pc) with Official MIST v1.2 Isochrones", pad=9)
    ax.grid(True, ls=":", alpha=0.32)

    # Dos leyendas limpias: poblaciones observadas (abajo izq) e isocronas MIST (arriba der)
    h_obs, l_obs = ax.get_legend_handles_labels()
    leg1 = ax.legend(h_obs, l_obs, loc="lower left", frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=8.0)
    ax.add_artist(leg1)
    ax.legend(handles=iso_handles, loc="upper right", title="MIST v1.2 ([Fe/H]=0.0)", title_fontsize=8.5,
              frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=8.2)

    fig.tight_layout()
    save_iop_fig(fig, "Fig2_vela_hr_mist_isochrones")


# ==============================================================================
# FIGURA 3: Clustering Cinemático 5D (3 paneles: Galáctico + Velocidades + HR)
# ==============================================================================
def make_fig3_clustering_5d(df_stars, df_fermi, df_mist, clust_audit, dl_audit):
    # Mostramos el volumen extendido 200-450 pc donde se resuelven tanto los grupos de la cáscara
    # como las subestructuras jóvenes detrás del remanente (Trumpler 10 / Vela OB2 / UPK)
    ext = df_stars[df_stars["in_extended_shell"]].copy()
    valid_groups = clust_audit["v3_extended_200_450pc"]["primary_hdbscan_mcs15_valid_groups"]
    col_grp = "cluster_valid_ext"

    # Si hubiera menos de 2 grupos en ext, usa shell (respaldo defensivo)
    if len(valid_groups) == 0:
        ext = df_stars[df_stars["in_vela_shell"]].copy()
        valid_groups = clust_audit["v3_shell_215_359pc"]["primary_hdbscan_mcs15_valid_groups"]
        col_grp = "cluster_valid_shell"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.4))

    noise = ext[ext[col_grp] < 0]
    ax1.scatter(noise["l"], noise["b"], c="#D0D5D9", s=4, alpha=0.35, edgecolors="none", rasterized=True, label="Field stars")
    ax2.scatter(noise["v_l_kms"], noise["v_b_kms"], c="#D0D5D9", s=4, alpha=0.30, edgecolors="none", rasterized=True, label="Galactic disk field")

    clean_noise = noise[noise["has_gspphot"]]
    ax3.scatter(clean_noise["bp_rp_0"], clean_noise["M_G_0"], c="#D5D9DC", s=4, alpha=0.25, edgecolors="none", rasterized=True)

    # Graficar cada grupo cinemáticamente validado
    for idx_g, g in enumerate(valid_groups):
        cid = g["cluster_id"]
        col = CLUSTER_COLORS[idx_g % len(CLUSTER_COLORS)]
        sub = ext[ext[col_grp] == cid]
        vz_tag = f" ({g['vizier_match']['name']})" if g["vizier_match"] else ""
        lbl = f"G{idx_g+1}{vz_tag}: $d={g['d_med_pc']:.0f}$ pc ($N={g['n_stars']}$)"
        short_lbl = f"G{idx_g+1}{vz_tag}\n($\\sigma_{{v,2D}}={g['sigma_v2d_mad_kms']:.1f}$ km/s)"

        ax1.scatter(sub["l"], sub["b"], c=col, s=22, edgecolors="black", linewidths=0.35, alpha=0.92, zorder=6, label=lbl)
        ax2.scatter(sub["v_l_kms"], sub["v_b_kms"], c=col, s=22, edgecolors="black", linewidths=0.35, alpha=0.92, zorder=6, label=short_lbl)

        sub_clean = sub[sub["has_gspphot"]]
        if len(sub_clean) > 0:
            ax3.scatter(sub_clean["bp_rp_0"], sub_clean["M_G_0"], c=col, s=26, edgecolors="black",
                        linewidths=0.4, alpha=0.95, zorder=7, label=f"G{idx_g+1}{vz_tag}")
        sub_rec = sub[(~sub["has_gspphot"]) & (sub["is_OB_recovered_no_gsp"] | sub["is_earlyA_recovered_no_gsp"])]
        if len(sub_rec) > 0:
            ax3.scatter(sub_rec["bp_rp_0_recovered"], sub_rec["M_G_0_recovered"], facecolors="none",
                        edgecolors=col, marker="o", s=50, linewidths=1.3, zorder=8)

    # Fuentes Fermi-LAT 4FGL-DR4 en coordenadas Galácticas (l, b) SIN etiquetas solapadas
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    col_ra = "ra" if "ra" in df_fermi.columns else "raj2000"
    col_dec = "dec" if "dec" in df_fermi.columns else "dej2000"
    col_nm = "name" if "name" in df_fermi.columns else df_fermi.columns[0]
    col_as = "assoc_name" if "assoc_name" in df_fermi.columns else col_nm

    c_f = SkyCoord(df_fermi[col_ra].astype(float).values * u.deg,
                   df_fermi[col_dec].astype(float).values * u.deg, frame="icrs").galactic
    df_f = df_fermi.copy()
    df_f["l_gal"] = c_f.l.deg
    df_f["b_gal"] = c_f.b.deg

    # Fuentes secundarias como diamantes discretos sin texto para evitar saturación
    ax1.scatter(df_f["l_gal"], df_f["b_gal"], marker="+", c="#666666", s=34, linewidths=0.9, alpha=0.75,
                zorder=5, label=f"Other 4FGL-DR4 ($N={len(df_f)}$)")

    # Etiquetar únicamente las 5 fuentes astrofísicas principales con offsets repulsivos calibrados
    notable_offsets = [
        ("J0835.3-4510", "PSR J0835$-$4510\n(4FGL)", (-36, 18), "*", "#FFD700", 170),
        ("J0834.3-4542e", "Vela X (PWN)", (-42, -22), "D", "#D55E00", 58),
        ("J0830.5-4451", "SNR G263.9$-$03.3", (12, 16), "s", "#E69F00", 46),
        ("J0851.9-4620e", "Vela Jr.\n(RX J0852)", (-46, -20), "D", "#CC79A7", 54),
        ("J0822.1-4253e", "Puppis A", (10, -16), "D", "#009E73", 54),
    ]
    for key_sub, txt_lbl, xy_off, mk, mcol, msz in notable_offsets:
        m_row = df_f[df_f["_nombre_limpio"].str.contains(key_sub, regex=False)]
        if len(m_row) > 0:
            r0 = m_row.iloc[0]
            ax1.scatter([r0["l_gal"]], [r0["b_gal"]], marker=mk, c=mcol, s=msz, edgecolors="black",
                        linewidths=0.8, zorder=9)
            ax1.annotate(
                txt_lbl, xy=(r0["l_gal"], r0["b_gal"]), xytext=xy_off, textcoords="offset points",
                fontsize=7.7, fontweight="bold" if "PSR" in txt_lbl else "normal",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#999999", alpha=0.88),
                arrowprops=dict(arrowstyle="-", color="#444444", lw=0.7), zorder=10
            )

    ax1.invert_xaxis()  # Convención astronómica: longitud galáctica crece hacia la izquierda
    ax1.set_xlabel(r"Galactic Longitude $l$ [deg]")
    ax1.set_ylabel(r"Galactic Latitude $b$ [deg]")
    ax1.set_title("(a) Galactic Sky Map & 4FGL-DR4", fontweight="bold", pad=8)
    leg3a = ax1.legend(loc="lower left", frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=7.5)
    leg3a.set_zorder(20)
    ax1.grid(True, ls=":", alpha=0.32)

    # Panel (b): Zoom limpio en velocidades tangenciales lineales (v_l, v_b)
    ax2.set_xlim(-64, 20)
    ax2.set_ylim(-36, 22)
    ax2.set_xlabel(r"Tangential Velocity $v_l$ [km s$^{-1}$]")
    ax2.set_ylabel(r"Tangential Velocity $v_b$ [km s$^{-1}$]")
    ax2.set_title("(b) 5D Linear Tangential Kinematics", fontweight="bold", pad=8)
    leg3b = ax2.legend(loc="lower left", frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=7.6)
    leg3b.set_zorder(20)
    ax2.grid(True, ls=":", alpha=0.32)

    # Panel (c): Coherencia evolutiva HR de los miembros sobre MIST v1.2
    iso_h = plot_mist_isochrones(ax3, df_mist, lw=1.35, alpha_lines=0.85)
    ax3.set_xlim(-0.45, 2.75)
    ax3.set_ylim(11.2, -3.2)
    ax3.set_xlabel(r"Intrinsic Color $(G_{\mathrm{BP}} - G_{\mathrm{RP}})_0$ [mag]")
    ax3.set_ylabel(r"Absolute Magnitude $M_{G,0}$ [mag]")
    ax3.set_title("(c) Cluster HR Coherence (MIST v1.2)", fontweight="bold", pad=8)
    leg3c = ax3.legend(handles=iso_h[:5], loc="upper right", frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=7.6)
    leg3c.set_zorder(20)
    ax3.grid(True, ls=":", alpha=0.32)

    fig.tight_layout()
    save_iop_fig(fig, "Fig3_vela_kinematic_clustering_5d")


# ==============================================================================
# FIGURA 4: Traceback VLBI (0-25 kyr) + Posteriores Monte Carlo Gamma (N=10^4)
# ==============================================================================
def make_fig4_traceback_and_mc(df_shell_tb, tb_mc_audit):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8))

    tb = tb_mc_audit["vlbi_traceback"]
    mc = tb_mc_audit["monte_carlo_gamma"]

    # Panel (a): Mapa de Traceback VLBI en torno a PSR J0835-4510 (en arcmin)
    # Zoom de [-50, +50] arcmin centrado en el púlsar para máxima legibilidad de la traza de 25 kyr
    zoom_deg = 50.0 / 60.0
    sub = df_shell_tb[(df_shell_tb["dx_deg"].abs() <= zoom_deg) & (df_shell_tb["dy_deg"].abs() <= zoom_deg)].copy()
    low_v = sub[~sub["is_high_velocity_30kms"]]
    hv = sub[sub["is_high_velocity_30kms"]]
    oba_sub = sub[sub["is_OB_any"] | sub["is_earlyA_clean"] | sub["is_earlyA_recovered_no_gsp"]]

    ax1.scatter(low_v["dx_deg"] * 60.0, low_v["dy_deg"] * 60.0, c="#D5D9DC", s=7, alpha=0.45,
                edgecolors="none", label="Vela shell field stars")

    if len(oba_sub) > 0:
        ax1.scatter(oba_sub["dx_deg"] * 60.0, oba_sub["dy_deg"] * 60.0, facecolors="none",
                    edgecolors=PALETTE["blue"], marker="D", s=52, linewidths=1.3, zorder=5,
                    label=f"OB / Early-A in zoom ($N={len(oba_sub)}$)")

    if len(hv) > 0:
        ax1.scatter(hv["dx_deg"] * 60.0, hv["dy_deg"] * 60.0, c=PALETTE["vermilion"], marker="^",
                    s=38, edgecolors="black", linewidths=0.4, zorder=6,
                    label=r"High-velocity ($v_{\mathrm{pec,2D}} > 30$ km s$^{-1}$)")
        # Flechas mostrando posición pasada hace 11.3 kyr de las estrellas de alta velocidad en el zoom
        tau_ref = 11.3
        past_hv_x = hv["dx_deg"].values * 60.0 - (hv["pmra"].values * tau_ref) / 60.0
        past_hv_y = hv["dy_deg"].values * 60.0 - (hv["pmdec"].values * tau_ref) / 60.0
        for x0, y0, xp, yp in zip(hv["dx_deg"].values * 60.0, hv["dy_deg"].values * 60.0, past_hv_x, past_hv_y):
            ax1.plot([x0, xp], [y0, yp], color=PALETTE["vermilion"], lw=0.75, ls=":", alpha=0.65, zorder=4)

    # Trayectoria pasada VLBI de PSR J0835-4510 (0 a 25 kyr)
    trk = tb["pulsar_past_track"]
    tau_arr = np.array(trk["tau_kyr"])
    dx_arcmin = np.array(trk["dx_deg"]) * 60.0
    dy_arcmin = np.array(trk["dy_deg"]) * 60.0

    ax1.plot(dx_arcmin, dy_arcmin, color=PALETTE["black"], lw=2.0, zorder=8, label="PSR VLBI past track (0–25 kyr)")
    m_win = (tau_arr >= 10.0) & (tau_arr <= 25.0)
    ax1.plot(dx_arcmin[m_win], dy_arcmin[m_win], color=PALETTE["green"], lw=4.2, alpha=0.85, zorder=9,
             label="SN birth window (10–25 kyr)")

    # Marcadores en t = 0 y tau_c = 11.3 kyr
    ax1.scatter([0.0], [0.0], marker="*", c="#FFD700", s=210, edgecolors="black", linewidths=0.9,
                zorder=11, label="PSR J0835$-$4510 (present)")
    bx, by = tb["birth_offset_at_11p3kyr_arcmin"]
    ax1.scatter([bx], [by], marker="o", c=PALETTE["green"], s=75, edgecolors="black", linewidths=0.9,
                zorder=11, label=r"Birth site at $\tau_c = 11.3$ kyr")
    ax1.add_patch(Circle((bx, by), 5.0, fill=False, edgecolor=PALETTE["green"], ls="--", lw=1.1, zorder=10))

    ax1.set_xlim(zoom_deg * 60.0, -zoom_deg * 60.0)  # RA crece a la izquierda
    ax1.set_ylim(-zoom_deg * 60.0, zoom_deg * 60.0)
    ax1.set_xlabel(r"$\Delta \alpha \cos\delta$ [arcmin]")
    ax1.set_ylabel(r"$\Delta \delta$ [arcmin]")
    ax1.set_title("(a) VLBI Kinematic Traceback (0–25 kyr)", fontweight="bold", pad=8)
    leg4a = ax1.legend(loc="lower left", frameon=True, framealpha=0.97, edgecolor="#BBBBBB", fontsize=7.7)
    leg4a.set_zorder(25)
    ax1.grid(True, ls=":", alpha=0.32)

    # Panel (b): Distribuciones posteriores Monte Carlo (N=10^4) de log10(F_{gamma,iso}) y r_{3D}
    # reemplazando la curva determinista tautológica 1/r^2 de v2
    post_dict = mc["posteriors_for_plotting"]
    items = list(post_dict.values())[:9]  # Top vecinas + OB/A cercanas
    y_pos = np.arange(len(items))

    samples_list = [np.array(it["log10_F_samples_2500"]) for it in items]
    parts = ax2.violinplot(samples_list, positions=y_pos, orientation="horizontal", widths=0.66,
                           showmeans=False, showextrema=False, showmedians=False)
    for ii, pc in enumerate(parts["bodies"]):
        is_young = items[ii]["is_OB"] or items[ii]["is_earlyA"]
        pc.set_facecolor(PALETTE["skyblue"] if is_young else PALETTE["blue"])
        pc.set_edgecolor("black")
        pc.set_linewidth(0.5)
        pc.set_alpha(0.45)

    y_labels = []
    for ii, it in enumerate(items):
        s_arr = samples_list[ii]
        p16, p50, p84, p95 = np.percentile(s_arr, [16, 50, 84, 95])
        # Intervalo P16-P84 grueso + mediana + tope P95
        ax2.plot([p16, p84], [ii, ii], color=PALETTE["navy"], lw=3.2, zorder=6)
        ax2.scatter([p50], [ii], color="white", edgecolors=PALETTE["navy"], s=36, linewidths=1.4, zorder=7)
        ax2.scatter([p95], [ii], color=PALETTE["green"], marker="|", s=90, linewidths=1.8, zorder=7)

        # Comparación contra el valor puntual ingenuo de v2 (que ignoraba +/-18 pc de Vela)
        f_v2_pt = dl_eflux_from_item(it, mc)
        ax2.scatter([np.log10(f_v2_pt)], [ii], marker="s", facecolors="none", edgecolors=PALETTE["vermilion"],
                    s=46, linewidths=1.4, zorder=8)

        tag_sp = " [OB]" if it["is_OB"] else (" [Early-A]" if it["is_earlyA"] else "")
        sid_short = str(it["source_id"])[-6:]
        y_labels.append(f"...{sid_short}{tag_sp}\n$\\tilde{{r}}_{{3\\mathrm{{D}}}}={it['r3d_p50_pc']:.1f}$ pc")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=8.3)
    ax2.set_ylim(len(items) + 1.35, -0.75)  # Espacio inferior limpio para la leyenda sin cubrir el último violín
    ax2.set_xlabel(r"Incident Isotropic Gamma-Ray Flux $\log_{10} F_{\gamma,\mathrm{iso}}$ [erg cm$^{-2}$ s$^{-1}$]")
    ax2.set_title(r"(b) Monte Carlo Posteriors ($N = 10^4$, $\sigma_{d,\mathrm{PSR}}=\pm18$ pc)", fontweight="bold", pad=8)

    leg_h = [
        Patch(facecolor=PALETTE["blue"], edgecolor="black", alpha=0.45, label="MC posterior PDF ($N=10^4$)"),
        Line2D([0], [0], color=PALETTE["navy"], lw=3.2, marker="o", mfc="white", mec=PALETTE["navy"],
               label="MC median & [P16, P84]"),
        Line2D([0], [0], color=PALETTE["green"], lw=0, marker="|", ms=10, mew=1.8, label="95th percentile upper limit (P95)"),
        Line2D([0], [0], color=PALETTE["vermilion"], lw=0, marker="s", mfc="none", ms=7, mew=1.4,
               label=r"Prototype v2 point est. ($\sigma_{d,\mathrm{PSR}}=0$)"),
    ]
    leg4b = ax2.legend(handles=leg_h, loc="lower right", ncol=2, frameon=True, framealpha=0.97, edgecolor="#BBBBBB", fontsize=7.6)
    leg4b.set_zorder(25)
    ax2.grid(True, ls=":", alpha=0.32)

    fig.tight_layout()
    save_iop_fig(fig, "Fig4_vela_traceback_and_mc_gamma")


def dl_eflux_from_item(it, mc):
    # Reconstruye F_v2 = F_earth * (287 / max(r3d_point_v2, 0.5))^2 con el flujo oficial
    top_v2 = mc["v2_closest_star_audit"]
    f0 = top_v2["F_gamma_v2_point_erg_cm2_s"] * (max(top_v2["r3d_v2_point_pc"], 0.5) / 287.0) ** 2
    return f0 * (287.0 / max(it["r3d_point_v2_pc"], 0.5)) ** 2


# ==============================================================================
# FIGURA 5: Auditoría Gaia DR4 (si disponible) O Calibración 5D k-distance vs Percolación v2
# ==============================================================================
def make_fig5_dr4_or_kdistance(dl_audit, clust_audit):
    dr4 = dl_audit.get("gaia_dr4", {})
    if dr4.get("dr4_available", False) and (DATA_DIR / "vela_gaia_dr4_shell.parquet").exists():
        df_dr3 = pd.read_parquet(DATA_DIR / "vela_gaia_dr3_100_600pc.parquet")
        df_dr4 = pd.read_parquet(DATA_DIR / "vela_gaia_dr4_shell.parquet")
        m = pd.merge(df_dr3, df_dr4, on="source_id", suffixes=("_dr3", "_dr4"))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
        ax1.scatter(m["phot_g_mean_mag_dr3"], m["parallax_error_dr3"], s=5, alpha=0.35, c=PALETTE["vermilion"], label="Gaia DR3 (34 months)")
        ax1.scatter(m["phot_g_mean_mag_dr3"], m["parallax_error_dr4"], s=5, alpha=0.35, c=PALETTE["blue"], label="Gaia DR4 (66 months)")
        ax1.set_yscale("log")
        ax1.set_xlabel(r"$G$ Magnitude [mag]")
        ax1.set_ylabel(r"Parallax Uncertainty $\sigma_\varpi$ [mas]")
        ax1.text(0.03, 0.95, "(a) Parallax Precision Improvement", transform=ax1.transAxes, fontweight="bold", va="top")
        ax1.legend()
        ax1.grid(True, ls=":", alpha=0.32)

        sig_pm3 = np.hypot(m["pmra_error_dr3"], m["pmdec_error_dr3"])
        sig_pm4 = np.hypot(m["pmra_error_dr4"], m["pmdec_error_dr4"])
        ax2.hist(sig_pm4 / sig_pm3, bins=45, range=(0, 1.2), color=PALETTE["blue"], alpha=0.75, edgecolor="black")
        ax2.set_xlabel(r"Proper-Motion Uncertainty Ratio $\sigma_{\mu,\mathrm{DR4}} / \sigma_{\mu,\mathrm{DR3}}$")
        ax2.set_ylabel("Number of Stars")
        ax2.text(0.03, 0.95, "(b) 66-Month Proper-Motion Scaling", transform=ax2.transAxes, fontweight="bold", va="top")
        ax2.grid(True, ls=":", alpha=0.32)

        fig.tight_layout()
        save_iop_fig(fig, "Fig5_gaia_dr4_audit")
        return "Fig5_gaia_dr4_audit"

    # Caso real auditado: DR4 no accesible en ESA TAP -> Curvas 5D k-distance + transición de percolación v2 vs v3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    dk12 = np.array(clust_audit["kdistance_sorted_shell_k12_subsampled"])
    pct_rank = np.linspace(0.0, 100.0, len(dk12))
    eps_cal = clust_audit["v3_shell_215_359pc"]["dbscan_calibrated_eps"]
    eps_elbow = clust_audit["v3_shell_215_359pc"]["kdistance_percolation_elbows"]["12"]

    ax1.plot(pct_rank, dk12, color=PALETTE["navy"], lw=2.0, label=r"Sorted 5D $k$-distance ($k = 12$, RobustScaler)")
    ax1.axhline(eps_cal, color=PALETTE["green"], ls="--", lw=1.6,
                label=f"v3 calibrated cluster regime ($\\epsilon_{{\\mathrm{{cal}}}} = {eps_cal:.3f}$)")
    ax1.axhline(eps_elbow, color=PALETTE["orange"], ls="-.", lw=1.4,
                label=f"Disk-halo inflection ($\\epsilon = {eps_elbow:.3f}$)")
    ax1.axhline(0.65, color=PALETTE["vermilion"], ls=":", lw=1.7,
                label=r"Prototype v2 $\epsilon = 0.65$ (disk percolation)")
    ax1.axhspan(0.0, eps_cal, color=PALETTE["green"], alpha=0.10)

    ax1.set_xlim(0, 100)
    ax1.set_ylim(0.15, min(float(np.percentile(dk12, 99)) * 1.05, 1.45))
    ax1.set_xlabel("Rank Percentile of Vela Shell Stars [%]")
    ax1.set_ylabel(r"5D $12$-Nearest-Neighbor Distance $d_{12}$")
    ax1.set_title(r"(a) 5D $k$-Distance Calibration Curve", fontweight="bold", pad=8)
    leg5a = ax1.legend(loc="upper left", frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=8.3)
    leg5a.set_zorder(20)
    ax1.grid(True, ls=":", alpha=0.32)

    # Panel (b): Transición de fase de percolación en función de epsilon (v2 vs v3)
    sw = pd.DataFrame(clust_audit["percolation_transition_curve"])
    ax2.plot(sw["eps"], sw["frac_largest_cluster_v2_std_ang"] * 100.0, "o--", color=PALETTE["vermilion"],
             ms=4.2, lw=1.5, label="Prototype v2 (StandardScaler, angular PMs)")
    ax2.plot(sw["eps"], sw["frac_largest_cluster_v3_robust5d"] * 100.0, "s-", color=PALETTE["blue"],
             ms=4.4, lw=1.7, label=r"Version v3 (RobustScaler, Galactic $X,Y,Z,v_l,v_b$)")

    v2_pct = clust_audit["v2_percolation_audit"]["percolation_fraction_pct"]
    ax2.axvline(0.65, color=PALETTE["vermilion"], ls=":", lw=1.5)
    ax2.axvline(eps_cal, color=PALETTE["green"], ls="--", lw=1.5)
    ax2.annotate(
        f"v2 percolation\n($\\epsilon=0.65$: {v2_pct:.1f}% of disk,\n$\\sigma_{{v,2\\mathrm{{D}}}} > 15$ km s$^{{-1}}$)",
        xy=(0.65, float(sw.loc[sw["eps"].sub(0.65).abs().idxmin(), "frac_largest_cluster_v2_std_ang"] * 100.0)),
        xytext=(0.66, 36.0),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PALETTE["vermilion"], alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.1),
        zorder=15,
    )
    ax2.annotate(
        f"v3 calibrated\n($\\epsilon={eps_cal:.3f}$:\nzero percolation)",
        xy=(eps_cal, float(sw.loc[sw["eps"].sub(eps_cal).abs().idxmin(), "frac_largest_cluster_v3_robust5d"] * 100.0)),
        xytext=(0.205, 27.0),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PALETTE["green"], alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.1),
        zorder=15,
    )

    ax2.set_xlim(0.18, 0.92)
    ax2.set_ylim(-2, 100)
    ax2.set_xlabel(r"DBSCAN Neighborhood Radius $\epsilon$ [dimensionless 5D]")
    ax2.set_ylabel("Largest Cluster Fraction $N_{\\max} / N_{\\mathrm{shell}}$ [%]")
    ax2.set_title("(b) Galactic Disk Percolation Phase Transition", fontweight="bold", pad=8)
    leg5b = ax2.legend(loc="lower right", frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=8.1)
    leg5b.set_zorder(20)
    ax2.grid(True, ls=":", alpha=0.32)

    fig.tight_layout()
    save_iop_fig(fig, "Fig5_dbscan_kdistance_calibration")
    return "Fig5_dbscan_kdistance_calibration"


def main():
    print("=" * 78)
    print("ETAPA 05 — GENERACIÓN DE FIGURAS VECTORIALES Y 300 DPI (ESTÁNDAR IOP PUBLISHING)")
    print("=" * 78)
    set_iop_style()

    with open(DATA_DIR / "download_audit.json", encoding="utf-8") as f:
        dl_audit = json.load(f)
    with open(DATA_DIR / "photometry_audit.json", encoding="utf-8") as f:
        phot_audit = json.load(f)
    with open(DATA_DIR / "clustering_audit.json", encoding="utf-8") as f:
        clust_audit = json.load(f)
    with open(DATA_DIR / "traceback_mc_audit.json", encoding="utf-8") as f:
        tb_mc_audit = json.load(f)

    df_tomo = pd.read_parquet(DATA_DIR / "vela_tomography_bins.parquet")
    df_stars = pd.read_parquet(DATA_DIR / "vela_gaia_dr3_clustered.parquet")
    df_mist = pd.read_parquet(DATA_DIR / "mist_v1.2_feh0.0_vela.parquet")
    df_fermi = pd.read_parquet(DATA_DIR / "vela_fermi_4fgl.parquet")
    df_shell_tb = pd.read_parquet(DATA_DIR / "vela_shell_traceback.parquet")

    make_fig1_tomography(df_tomo, phot_audit)
    make_fig2_hr_mist(df_stars, df_mist, phot_audit)
    make_fig3_clustering_5d(df_stars, df_fermi, df_mist, clust_audit, dl_audit)
    make_fig4_traceback_and_mc(df_shell_tb, tb_mc_audit)
    fig5_name = make_fig5_dr4_or_kdistance(dl_audit, clust_audit)

    print(f"\n[OK] Las 5 figuras IOP (PDF + PNG 300 dpi, incluyendo {fig5_name}) han sido generadas en {FIG_DIR}")


if __name__ == "__main__":
    main()
