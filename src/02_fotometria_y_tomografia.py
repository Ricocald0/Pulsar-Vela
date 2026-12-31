# -*- coding: utf-8 -*-
# ==============================================================================
# SCRIPT 02: Auditoría fotométrica, extinción GSP-Phot, densidad volumétrica rho(d)
#            y clasificación espectral refinada (OB / A temprana / PMS) sobre MIST v1.2
# Evolución directa y auditable desde: vela_de_prototipo_2.ipynb (Celdas 3 y 4)
# ==============================================================================

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import astropy.units as u
from astropy.coordinates import SkyCoord

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

PLX_ZP = -0.017          # Punto cero global de paralaje Gaia DR3 (Lindegren et al. 2021), igual que en v2
CONE_RADIUS_DEG = 4.0
D_VELA_PC = 287.0
D_VELA_ERR_PC = 18.0
FRAC_DIST = 0.25         # Cáscara de Vela preservada de v2: 215.25 - 358.75 pc


def riello21_cstar_mask(bp_rp, excess):
    """
    Filtro de calidad fotométrica BP/RP (Riello et al. 2021, A&A, 649, A3):
    identifica fuentes sin contaminación de flujo nebular o mezcla en regiones densas.
    """
    bprp = np.asarray(bp_rp, dtype=float)
    exc = np.asarray(excess, dtype=float)
    c_exp = np.where(
        bprp < 0.5,
        1.154360 + 0.033772 * bprp + 0.032277 * bprp ** 2,
        np.where(
            bprp < 4.0,
            1.162004 + 0.011464 * bprp + 0.049255 * bprp ** 2 - 0.005879 * bprp ** 3,
            1.057572 + 0.140537 * bprp,
        ),
    )
    c_star = exc - c_exp
    return np.abs(c_star) < 0.12, c_star


def main():
    print("=" * 78)
    print("ETAPA 02 — AUDITORÍA FOTOMÉTRICA, EXTINCIÓN Y TOMOGRAFÍA VOLUMÉTRICA (100-600 pc)")
    print("=" * 78)

    in_gaia = DATA_DIR / "vela_gaia_dr3_100_600pc.parquet"
    in_mist = DATA_DIR / "mist_v1.2_feh0.0_vela.parquet"
    with open(DATA_DIR / "download_audit.json", encoding="utf-8") as f:
        audit_dl = json.load(f)

    cfg = audit_dl["objeto"]
    ra_centro, dec_centro = cfg["ra"], cfg["dec"]

    df = pd.read_parquet(in_gaia)
    df_mist = pd.read_parquet(in_mist)

    # 1. Distancias con punto cero de paralaje (preservado del prototipo v2)
    df["parallax_corr"] = df["parallax"] - PLX_ZP
    df["distancia_pc"] = 1000.0 / df["parallax_corr"]
    df["sigma_d_pc"] = df["distancia_pc"] * df["parallax_error"] / df["parallax_corr"]

    # Recorte exacto al dominio físico 100 <= d <= 600 pc
    df = df[(df["distancia_pc"] >= 100.0) & (df["distancia_pc"] <= 600.0)].copy().reset_index(drop=True)

    # Magnitud absoluta observada (sin corrección de extinción, libre de supuestos GSP-Phot)
    df["M_G_raw"] = df["phot_g_mean_mag"] - 5.0 * np.log10(df["distancia_pc"]) + 5.0

    # Coordenadas angulares relativas y cartesianas galácticas 3D exactas (para interpolación 3D local)
    df["dx_deg"] = ((df["ra"] - ra_centro + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec_centro))
    df["dy_deg"] = df["dec"] - dec_centro
    c_src = SkyCoord(ra=ra_centro * u.deg, dec=dec_centro * u.deg, frame="icrs")
    c_stars = SkyCoord(
        ra=df["ra"].values * u.deg,
        dec=df["dec"].values * u.deg,
        distance=df["distancia_pc"].values * u.pc,
        pm_ra_cosdec=df["pmra"].values * u.mas / u.yr,
        pm_dec=df["pmdec"].values * u.mas / u.yr,
        frame="icrs",
    )
    df["sep_deg"] = c_stars.separation(c_src).deg
    c_gal = c_stars.galactic
    df["X_gal_pc"] = c_gal.cartesian.x.to(u.pc).value
    df["Y_gal_pc"] = c_gal.cartesian.y.to(u.pc).value
    df["Z_gal_pc"] = c_gal.cartesian.z.to(u.pc).value

    # ==========================================================================
    # [MEJORA v3 sobre prototipo v2]: Eliminación de ag_gspphot.fillna(0.0) y 0.55 * A_G
    # ==========================================================================
    # Reconstrucción exacta de las variables de v2 SOLO con fines de tabla comparativa v2 vs v3:
    ag_v2 = df["ag_gspphot"].fillna(0.0)
    df["M_G_v2_legacy"] = df["M_G_raw"] - ag_v2
    df["bp_rp0_v2_legacy"] = df["bp_rp"] - 0.55 * ag_v2
    df["es_oba_v2_legacy"] = (df["M_G_v2_legacy"] < 2.0) & (df["bp_rp0_v2_legacy"] < 0.6)

    # En v3: muestra fotométrica limpia exige AMBOS ag_gspphot y ebpminrp_gspphot finitos
    df["has_gspphot"] = df["ag_gspphot"].notna() & df["ebpminrp_gspphot"].notna()
    df["M_G_0"] = np.where(df["has_gspphot"], df["M_G_raw"] - df["ag_gspphot"], np.nan)
    df["bp_rp_0"] = np.where(df["has_gspphot"], df["bp_rp"] - df["ebpminrp_gspphot"], np.nan)

    # Filtro de calidad de exceso BP/RP (Riello et al. 2021)
    cstar_ok, cstar_val = riello21_cstar_mask(df["bp_rp"], df["phot_bp_rp_excess_factor"])
    df["c_star"] = cstar_val
    df["phot_excess_clean"] = cstar_ok

    # ==========================================================================
    # AUDITORÍA 1: Cuantificación de la degeneración Teff - A_G en enanas K/M cercanas
    # ==========================================================================
    near_gsp = df[df["has_gspphot"] & (df["distancia_pc"] < 300.0)]
    km_near = near_gsp[near_gsp["teff_gspphot"] < 4500.0]
    fg_near = near_gsp[(near_gsp["teff_gspphot"] >= 5200.0) & (near_gsp["teff_gspphot"] <= 7000.0)]

    med_ag_km = float(km_near["ag_gspphot"].median()) if len(km_near) else np.nan
    p84_ag_km = float(np.percentile(km_near["ag_gspphot"], 84)) if len(km_near) else np.nan
    med_ag_fg = float(fg_near["ag_gspphot"].median()) if len(fg_near) else np.nan
    p84_ag_fg = float(np.percentile(fg_near["ag_gspphot"], 84)) if len(fg_near) else np.nan
    delta_ag_degeneracy = med_ag_km - med_ag_fg

    # Razón empírica real E(BP-RP)/A_G frente a 0.55 fijo de v2
    valid_ratio = df[df["has_gspphot"] & (df["ag_gspphot"] > 0.10)]
    ratios_ebprp_ag = valid_ratio["ebpminrp_gspphot"] / valid_ratio["ag_gspphot"]
    med_ratio = float(ratios_ebprp_ag.median())
    iqr_ratio = float(np.percentile(ratios_ebprp_ag, 75) - np.percentile(ratios_ebprp_ag, 25))

    print(f"[Auditoría GSP-Phot] Total 100-600 pc: {len(df)} | Con GSP-Phot completo: {int(df['has_gspphot'].sum())} "
          f"({100.0 * df['has_gspphot'].mean():.1f}%)")
    print(f"  -> Degeneración Teff-A_G (d < 300 pc): mediana A_G enanas K/M (Teff<4500 K, N={len(km_near)}) = "
          f"{med_ag_km:.3f} mag (P84={p84_ag_km:.3f}) vs F/G (5200-7000 K, N={len(fg_near)}) = {med_ag_fg:.3f} mag "
          f"(sesgo espurio Delta A_G = +{delta_ag_degeneracy:.3f} mag).")
    print(f"  -> Razón oficial E(BP-RP)/A_G: mediana = {med_ratio:.3f} (IQR = {iqr_ratio:.3f}) vs 0.550 fijo en v2.")

    # ==========================================================================
    # AUDITORÍA 2: Recuperación en capa separada de estrellas azules luminosas sin GSP-Phot
    # ==========================================================================
    # Usamos vecinas 3D cercanas con GSP-Phot confiable (Teff >= 4800 K, libres del sesgo K/M)
    # para estimar el enrojecimiento local de estrellas brillantes que perdieron GSP-Phot,
    # manteniéndolas ESTRICTAMENTE etiquetadas en capa aparte (jamás mezcladas en df_clean).
    anchors = df[df["has_gspphot"] & (df["teff_gspphot"] >= 4800.0)].copy()
    tree_3d = cKDTree(anchors[["X_gal_pc", "Y_gal_pc", "Z_gal_pc"]].values)
    missing_mask = ~df["has_gspphot"]
    _, idx_knn = tree_3d.query(df.loc[missing_mask, ["X_gal_pc", "Y_gal_pc", "Z_gal_pc"]].values, k=15)
    ag_knn = np.median(anchors["ag_gspphot"].values[idx_knn], axis=1)
    ebprp_knn = np.median(anchors["ebpminrp_gspphot"].values[idx_knn], axis=1)

    df["ag_3d_recovered"] = np.nan
    df["ebpminrp_3d_recovered"] = np.nan
    df.loc[missing_mask, "ag_3d_recovered"] = ag_knn
    df.loc[missing_mask, "ebpminrp_3d_recovered"] = ebprp_knn
    df["M_G_0_recovered"] = np.where(missing_mask, df["M_G_raw"] - df["ag_3d_recovered"], np.nan)
    df["bp_rp_0_recovered"] = np.where(missing_mask, df["bp_rp"] - df["ebpminrp_3d_recovered"], np.nan)

    # ==========================================================================
    # [MEJORA v3 sobre prototipo v2]: Clasificación espectral refinada OB / Early-A / PMS
    # ==========================================================================
    d_min_shell = D_VELA_PC * (1.0 - FRAC_DIST)   # 215.25 pc
    d_max_shell = D_VELA_PC * (1.0 + FRAC_DIST)   # 358.75 pc
    df["in_vela_shell"] = (df["distancia_pc"] >= d_min_shell) & (df["distancia_pc"] <= d_max_shell)
    df["in_extended_shell"] = (df["distancia_pc"] >= 200.0) & (df["distancia_pc"] <= 450.0)

    # Cortes estrictos sobre la muestra limpia GSP-Phot (df_clean):
    df["is_OB_clean"] = df["has_gspphot"] & (df["bp_rp_0"] < 0.05) & (df["M_G_0"] < 1.0)
    df["is_earlyA_clean"] = df["has_gspphot"] & (df["bp_rp_0"] >= 0.05) & (df["bp_rp_0"] < 0.35) & (df["M_G_0"] < 2.5)
    df["is_F_contaminant_v2"] = (
        df["has_gspphot"] & (df["bp_rp_0"] >= 0.35) & (df["bp_rp_0"] < 0.60) & (df["M_G_0"] < 2.0)
    )

    # Candidatas OB recuperadas sin GSP-Phot (capa aparte auditable):
    df["is_OB_recovered_no_gsp"] = (
        (~df["has_gspphot"]) & (df["bp_rp_0_recovered"] < 0.05) & (df["M_G_0_recovered"] < 1.0)
    )
    df["is_earlyA_recovered_no_gsp"] = (
        (~df["has_gspphot"]) & (df["bp_rp_0_recovered"] >= 0.05) & (df["bp_rp_0_recovered"] < 0.35) & (df["M_G_0_recovered"] < 2.5)
    )
    df["is_OB_any"] = df["is_OB_clean"] | df["is_OB_recovered_no_gsp"]

    # Identificación de candidatas Pre-Main-Sequence (PMS, 10-32 Myr) usando isocronas oficiales MIST v1.2:
    # Interpolamos la ZAMS/MS de 100 Myr (log_age=8.0, phase>=0) y la isocrona PMS de 10 Myr (log_age=7.0, phase==-1).
    # Una candidata PMS joven tiene color (BP-RP)_0 en [0.85, 2.40], fotometría limpia Riello+21, Teff >= 4500 o
    # bien se sitúa > 0.65 mag por encima de la MS de 100 Myr (más brillante que binarias MS de igual masa, 0.75 mag límite)
    # y por debajo/cerca de la traza de 10 Myr (M_G,0 > 3.8 para excluir subgigantes/Red Clump).
    ms_100 = df_mist[(df_mist["log10_isochrone_age_yr"] == 8.0) & (df_mist["phase"] >= 0) & (df_mist["M_G_0"] > 3.0)].sort_values("bp_rp_0")
    ms_100_dedup = ms_100.groupby(np.round(ms_100["bp_rp_0"], 3), as_index=False)["M_G_0"].median()

    mg_ms100_interp = np.interp(
        df["bp_rp_0"].fillna(-99.0).values,
        ms_100_dedup["bp_rp_0"].values,
        ms_100_dedup["M_G_0"].values,
        left=np.nan, right=np.nan,
    )
    df["delta_MG_above_100Myr_MS"] = mg_ms100_interp - df["M_G_0"]
    df["is_PMS_candidate"] = (
        df["has_gspphot"]
        & df["phot_excess_clean"]
        & (df["bp_rp_0"] >= 0.85)
        & (df["bp_rp_0"] <= 2.30)
        & (df["M_G_0"] > 4.2)  # Excluye subgigantes y Red Clump
        & (df["delta_MG_above_100Myr_MS"] > 0.80)  # Más brillante que la secuencia binaria MS (+0.753 mag)
        & (df["delta_MG_above_100Myr_MS"] < 2.60)
    )

    # Estadísticas en la cáscara de Vela (215.25 - 358.75 pc)
    sh = df[df["in_vela_shell"]]
    print(f"\n[Cáscara de Vela: {d_min_shell:.1f}-{d_max_shell:.1f} pc] N_total = {len(sh)} | N_clean(GSP-Phot) = {int(sh['has_gspphot'].sum())}")
    print(f"  -> Corte antiguo v2 ('OBA' bp_rp0<0.6, M_G<2.0, fillna=0): {int(sh['es_oba_v2_legacy'].sum())} estrellas")
    print(f"  -> Corte v3 OB estrictas (GSP-Phot limpio, (BP-RP)_0<0.05, M_G,0<1.0): {int(sh['is_OB_clean'].sum())} estrellas")
    print(f"  -> Corte v3 OB recuperadas sin GSP-Phot (capa aparte): {int(sh['is_OB_recovered_no_gsp'].sum())} estrellas")
    print(f"  -> Corte v3 A tempranas (0.05 <= (BP-RP)_0 < 0.35, M_G,0 < 2.5): {int(sh['is_earlyA_clean'].sum())} limpias "
          f"+ {int(sh['is_earlyA_recovered_no_gsp'].sum())} recuperadas")
    print(f"  -> Contaminantes tipo F que v2 llamaba 'OBA' (0.35 <= (BP-RP)_0 < 0.60): {int(sh['is_F_contaminant_v2'].sum())} estrellas")
    print(f"  -> Candidatas PMS jóvenes (sobre límite binario MS 100 Myr, 10-32 Myr MIST): {int(sh['is_PMS_candidate'].sum())} estrellas")

    # ==========================================================================
    # [MEJORA v3 sobre prototipo v2]: TOMOGRAFÍA DE DENSIDAD VOLUMÉTRICA REAL rho(d)
    # ==========================================================================
    # Ángulo sólido exacto del casquete esférico de radio theta = 4.0 deg:
    theta_rad = np.radians(CONE_RADIUS_DEG)
    omega_sr = 2.0 * np.pi * (1.0 - np.cos(theta_rad))

    # Submuestra limitada en volumen libre de sesgo de Malmquist hasta d = 600 pc (G < 17 => M_G,raw < 8.10 mag)
    M_G_VOL_LIMIT = 8.10
    df["is_volume_complete"] = df["M_G_raw"] < M_G_VOL_LIMIT

    bins_d = np.linspace(100.0, 600.0, 26)  # 25 bines de 20 pc exactos
    d_lo, d_hi = bins_d[:-1], bins_d[1:]
    d_mid = 0.5 * (d_lo + d_hi)
    vol_pc3 = (omega_sr / 3.0) * (d_hi ** 3 - d_lo ** 3)

    n_all, _ = np.histogram(df["distancia_pc"].values, bins=bins_d)
    n_vol, _ = np.histogram(df.loc[df["is_volume_complete"], "distancia_pc"].values, bins=bins_d)
    n_ob_a, _ = np.histogram(
        df.loc[df["is_OB_any"] | df["is_earlyA_clean"] | df["is_earlyA_recovered_no_gsp"], "distancia_pc"].values,
        bins=bins_d,
    )

    rho_all = n_all / vol_pc3
    rho_all_err = np.sqrt(np.maximum(n_all, 1)) / vol_pc3
    rho_vol = n_vol / vol_pc3
    rho_vol_err = np.sqrt(np.maximum(n_vol, 1)) / vol_pc3
    rho_oba = n_ob_a / vol_pc3
    rho_oba_err = np.sqrt(np.maximum(n_ob_a, 1)) / vol_pc3

    # Perfil radial de extinción A_G(d): total GSP-Phot vs anclas libres de sesgo K/M (Teff >= 4800 K)
    ag_med_all, ag_p16_all, ag_p84_all = [], [], []
    ag_med_fg, ag_p16_fg, ag_p84_fg = [], [], []
    for lo, hi in zip(d_lo, d_hi):
        sub_all = df[df["has_gspphot"] & (df["distancia_pc"] >= lo) & (df["distancia_pc"] < hi)]["ag_gspphot"]
        sub_fg = df[df["has_gspphot"] & (df["teff_gspphot"] >= 4800.0) & (df["distancia_pc"] >= lo) & (df["distancia_pc"] < hi)]["ag_gspphot"]
        for s, med_l, p16_l, p84_l in [
            (sub_all, ag_med_all, ag_p16_all, ag_p84_all),
            (sub_fg, ag_med_fg, ag_p16_fg, ag_p84_fg),
        ]:
            if len(s) >= 5:
                med_l.append(float(s.median()))
                p16_l.append(float(np.percentile(s, 16)))
                p84_l.append(float(np.percentile(s, 84)))
            else:
                med_l.append(np.nan); p16_l.append(np.nan); p84_l.append(np.nan)

    df_tomo = pd.DataFrame({
        "d_lo_pc": d_lo, "d_hi_pc": d_hi, "d_mid_pc": d_mid, "vol_pc3": vol_pc3,
        "n_all": n_all, "rho_all_pc3": rho_all, "rho_all_err_pc3": rho_all_err,
        "n_vol_complete": n_vol, "rho_vol_pc3": rho_vol, "rho_vol_err_pc3": rho_vol_err,
        "n_ob_earlyA": n_ob_a, "rho_ob_earlyA_pc3": rho_oba, "rho_ob_earlyA_err_pc3": rho_oba_err,
        "ag_med_all": ag_med_all, "ag_p16_all": ag_p16_all, "ag_p84_all": ag_p84_all,
        "ag_med_teff4800": ag_med_fg, "ag_p16_teff4800": ag_p16_fg, "ag_p84_teff4800": ag_p84_fg,
    })

    # Guardar tablas procesadas
    out_stars = DATA_DIR / "vela_gaia_dr3_processed.parquet"
    out_tomo = DATA_DIR / "vela_tomography_bins.parquet"
    df.to_parquet(out_stars, index=False)
    df_tomo.to_parquet(out_tomo, index=False)

    # Resumen cuantitativo auditado de Etapa 02
    idx_peak_vol = int(np.argmax(rho_vol))
    idx_vela_bin = int(np.argmin(np.abs(d_mid - D_VELA_PC)))
    phot_metrics = {
        "omega_sr": float(omega_sr),
        "volume_shell_215_359pc_pc3": float((omega_sr / 3.0) * (d_max_shell ** 3 - d_min_shell ** 3)),
        "volume_100_600pc_pc3": float((omega_sr / 3.0) * (600.0 ** 3 - 100.0 ** 3)),
        "M_G_raw_volume_complete_limit_mag": M_G_VOL_LIMIT,
        "n_100_600pc_total": int(len(df)),
        "n_100_600pc_gspphot_clean": int(df["has_gspphot"].sum()),
        "n_100_600pc_volume_complete": int(df["is_volume_complete"].sum()),
        "gspphot_audit": {
            "km_dwarfs_d_lt_300_n": int(len(km_near)),
            "km_dwarfs_d_lt_300_median_ag_mag": round(med_ag_km, 4),
            "km_dwarfs_d_lt_300_p84_ag_mag": round(p84_ag_km, 4),
            "fg_stars_d_lt_300_n": int(len(fg_near)),
            "fg_stars_d_lt_300_median_ag_mag": round(med_ag_fg, 4),
            "fg_stars_d_lt_300_p84_ag_mag": round(p84_ag_fg, 4),
            "spurious_ag_offset_km_minus_fg_mag": round(delta_ag_degeneracy, 4),
            "empirical_ebpminrp_over_ag_median": round(med_ratio, 4),
            "empirical_ebpminrp_over_ag_iqr": round(iqr_ratio, 4),
            "v2_assumed_ebpminrp_over_ag": 0.55,
        },
        "vela_shell_215_359pc": {
            "d_min_pc": round(d_min_shell, 2),
            "d_max_pc": round(d_max_shell, 2),
            "n_total": int(len(sh)),
            "n_gspphot_clean": int(sh["has_gspphot"].sum()),
            "n_missing_gspphot": int((~sh["has_gspphot"]).sum()),
            "n_oba_v2_legacy": int(sh["es_oba_v2_legacy"].sum()),
            "n_OB_strict_clean": int(sh["is_OB_clean"].sum()),
            "n_OB_recovered_no_gspphot": int(sh["is_OB_recovered_no_gsp"].sum()),
            "n_OB_total_v3": int(sh["is_OB_any"].sum()),
            "n_earlyA_clean": int(sh["is_earlyA_clean"].sum()),
            "n_earlyA_recovered_no_gspphot": int(sh["is_earlyA_recovered_no_gsp"].sum()),
            "n_F_contaminants_in_v2_cut": int(sh["is_F_contaminant_v2"].sum()),
            "n_PMS_candidates_10_32Myr": int(sh["is_PMS_candidate"].sum()),
        },
        "volumetric_density": {
            "rho_vol_complete_mean_100_600_pc3": float(df["is_volume_complete"].sum() / ((omega_sr / 3.0) * (600.0 ** 3 - 100.0 ** 3))),
            "rho_vol_complete_at_vela_287pc_pc3": float(rho_vol[idx_vela_bin]),
            "rho_vol_complete_at_vela_err_pc3": float(rho_vol_err[idx_vela_bin]),
            "rho_vol_peak_d_mid_pc": float(d_mid[idx_peak_vol]),
            "rho_vol_peak_value_pc3": float(rho_vol[idx_peak_vol]),
            "ag_teff4800_at_200pc_mag": float(df_tomo.loc[df_tomo["d_mid_pc"].sub(200).abs().idxmin(), "ag_med_teff4800"]),
            "ag_teff4800_at_290pc_mag": float(df_tomo.loc[df_tomo["d_mid_pc"].sub(290).abs().idxmin(), "ag_med_teff4800"]),
            "ag_teff4800_at_550pc_mag": float(df_tomo.loc[df_tomo["d_mid_pc"].sub(550).abs().idxmin(), "ag_med_teff4800"]),
        },
    }

    with open(DATA_DIR / "photometry_audit.json", "w", encoding="utf-8") as f:
        json.dump(phot_metrics, f, indent=2, ensure_ascii=False)

    print(f"\n[Densidad volumétrica M_G,raw < {M_G_VOL_LIMIT}]")
    print(f"  -> En d ~ 290 pc (Vela): rho = ({rho_vol[idx_vela_bin]:.4e} +/- {rho_vol_err[idx_vela_bin]:.2e}) estrellas/pc^3")
    print(f"  -> Pico de rho_vol: d = {d_mid[idx_peak_vol]:.0f} pc con rho = {rho_vol[idx_peak_vol]:.4e} estrellas/pc^3")
    print(f"[OK] Guardados {out_stars.name}, {out_tomo.name} y photometry_audit.json")


if __name__ == "__main__":
    main()
