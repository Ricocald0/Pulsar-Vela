# -*- coding: utf-8 -*-
# ==============================================================================
# SCRIPT 04: Propagación Monte Carlo (N=10,000) de irradiación gamma 3D y
#            Traceback cinemático VLBI (0-25 kyr, N=5,000) para búsqueda de
#            compañeras fugitivas (runaway stars) de PSR J0835-4510
# Evolución directa y auditable desde: vela_de_prototipo_2.ipynb (Celda 8)
# ==============================================================================

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

S_SOL_ERG_CM2_S = 1.361e6       # Constante bolométrica solar a 1 AU [erg cm^-2 s^-1]
K_V = 4.740470463533349         # km/s por (mas/yr * kpc)


def calcular_velocidad_peculiar_local(df_shell):
    """
    Ajusta el flujo medio de rotación galáctica + movimiento solar reflejo <v_l(d)>, <v_b(d)>
    mediante regresión lineal robusta (mediana por bines radiales) en la cáscara de Vela,
    y devuelve (v_l_pec, v_b_pec, v_pec_2d) en km/s respecto al estándar local co-rotante.
    """
    d = df_shell["distancia_pc"].values
    vl = df_shell["v_l_kms"].values
    vb = df_shell["v_b_kms"].values

    bins = np.linspace(d.min(), d.max(), 9)
    b_mid, vl_med, vb_med = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d >= lo) & (d <= hi)
        if m.sum() >= 10:
            b_mid.append(0.5 * (lo + hi))
            vl_med.append(np.median(vl[m]))
            vb_med.append(np.median(vb[m]))

    coef_vl = np.polyfit(b_mid, vl_med, 1)
    coef_vb = np.polyfit(b_mid, vb_med, 1)
    vl_disk = np.polyval(coef_vl, d)
    vb_disk = np.polyval(coef_vb, d)

    vl_pec = vl - vl_disk
    vb_pec = vb - vb_disk
    v_pec_2d = np.hypot(vl_pec, vb_pec)
    return vl_pec, vb_pec, v_pec_2d, coef_vl.tolist(), coef_vb.tolist()


def main():
    print("=" * 78)
    print("ETAPA 04 — MONTE CARLO GAMMA (N=10,000) Y TRACEBACK VLBI / RUNAWAYS (N=5,000)")
    print("=" * 78)

    df = pd.read_parquet(DATA_DIR / "vela_gaia_dr3_clustered.parquet")
    with open(DATA_DIR / "download_audit.json", encoding="utf-8") as f:
        audit_dl = json.load(f)

    cfg = audit_dl["objeto"]
    fermi = audit_dl["fermi_4fgl"]

    ra0, dec0 = cfg["ra"], cfg["dec"]
    d0, sig_d0 = cfg["d_pc"], cfg["d_err_pc"]                 # 287.0 +/- 18.0 pc (Dodson+2003 VLBI)
    pmra_psr, sig_pmra_psr = cfg["pmra_vlbi"], cfg["pmra_err_vlbi"]     # -49.68 +/- 0.06 mas/yr
    pmdec_psr, sig_pmdec_psr = cfg["pmdec_vlbi"], cfg["pmdec_err_vlbi"] # +29.90 +/- 0.10 mas/yr
    tau_c_kyr = cfg["edad_yr"] / 1000.0                      # 11.3 kyr
    r_cerca_pc = cfg["radio_cercano_pc"]                     # 15.0 pc

    eflux_0 = fermi["energy_flux_erg_cm2_s"]
    eflux_err = fermi["energy_flux_err_erg_cm2_s"] if fermi["energy_flux_err_erg_cm2_s"] is not None else 0.01 * eflux_0

    # ==========================================================================
    # 4.1 PROPAGACIÓN MONTE CARLO (N = 10,000) DE r_3D Y F_{gamma,iso}
    # ==========================================================================
    # [MEJORA v3 sobre prototipo v2]:
    # En v2 se tomaba d_Vela = 287.0 pc fijo para declarar "resueltas" distancias 3D de 1.59 pc,
    # ignorando sigma(d_Vela) = +/-18 pc. Aquí propagamos conjuntamente d_Vela ~ N(287, 18^2),
    # paralaje_i ~ N(plx_corr_i, plx_err_i^2) y F_gamma ~ N(F_4FGL, sigma_F^2).
    c_psr_3d = SkyCoord(ra=ra0 * u.deg, dec=dec0 * u.deg, distance=d0 * u.pc, frame="icrs")
    c_all_3d = SkyCoord(
        ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg,
        distance=df["distancia_pc"].values * u.pc, frame="icrs"
    )
    df["r3d_point_v2_pc"] = c_all_3d.separation_3d(c_psr_3d).to(u.pc).value
    df["r_proj_at_287_pc"] = d0 * np.radians(df["sep_deg"].values)
    df["flujo_gamma_point_v2"] = eflux_0 * (d0 / np.maximum(df["r3d_point_v2_pc"].values, 0.5)) ** 2

    # Selección amplia de vecinas candidatas en el tubo proyectado r_proj <= 15 pc
    # y |d - 287| <= 45 pc (~2.5 sigma_Vela), que contiene las 299 estrellas tipo v2 más vecinas compatibles a +/-2 sigma
    mask_tube = (df["r_proj_at_287_pc"] <= r_cerca_pc) & (np.abs(df["distancia_pc"] - d0) <= 45.0)
    df_neighbors = df[mask_tube].copy().reset_index(drop=True)
    n_v2_naive_15pc = int((df["r3d_point_v2_pc"] <= r_cerca_pc).sum())

    N_MC_GAMMA = 10_000
    rng = np.random.default_rng(2027)

    # Muestras del púlsar (1, N_MC)
    d_vela_mc = np.clip(rng.normal(d0, sig_d0, size=(1, N_MC_GAMMA)), 80.0, 600.0)
    f_earth_mc = np.clip(rng.normal(eflux_0, eflux_err, size=(1, N_MC_GAMMA)), 1e-12, None)

    # Muestras de las estrellas vecinas (N_stars, N_MC)
    plx_mean = df_neighbors["parallax_corr"].values[:, None]
    plx_sig = df_neighbors["parallax_error"].values[:, None]
    cos_theta = np.cos(np.radians(df_neighbors["sep_deg"].values))[:, None]

    plx_mc = np.clip(rng.normal(plx_mean, plx_sig, size=(len(df_neighbors), N_MC_GAMMA)), 0.5, None)
    d_star_mc = 1000.0 / plx_mc

    # Separación Euclídea 3D exacta en cada realización Monte Carlo
    r3d_sq = np.maximum(d_star_mc ** 2 + d_vela_mc ** 2 - 2.0 * d_star_mc * d_vela_mc * cos_theta, 1e-6)
    r3d_mc = np.sqrt(r3d_sq)
    f_iso_mc = f_earth_mc * (d_vela_mc / r3d_mc) ** 2

    df_neighbors["r3d_p05_pc"] = np.percentile(r3d_mc, 5, axis=1)
    df_neighbors["r3d_p16_pc"] = np.percentile(r3d_mc, 16, axis=1)
    df_neighbors["r3d_p50_pc"] = np.percentile(r3d_mc, 50, axis=1)
    df_neighbors["r3d_p84_pc"] = np.percentile(r3d_mc, 84, axis=1)
    df_neighbors["prob_r3d_le_15pc"] = np.mean(r3d_mc <= 15.0, axis=1)
    df_neighbors["prob_r3d_le_5pc"] = np.mean(r3d_mc <= 5.0, axis=1)

    df_neighbors["F_gamma_iso_p16"] = np.percentile(f_iso_mc, 16, axis=1)
    df_neighbors["F_gamma_iso_p50"] = np.percentile(f_iso_mc, 50, axis=1)
    df_neighbors["F_gamma_iso_p84"] = np.percentile(f_iso_mc, 84, axis=1)
    df_neighbors["F_gamma_iso_p95"] = np.percentile(f_iso_mc, 95, axis=1)
    df_neighbors["log10_F_iso_p50"] = np.log10(df_neighbors["F_gamma_iso_p50"])
    df_neighbors["log10_F_iso_p95"] = np.log10(df_neighbors["F_gamma_iso_p95"])

    df_neighbors = df_neighbors.sort_values("r3d_p50_pc").reset_index(drop=True)
    df_neighbors.to_parquet(DATA_DIR / "vela_mc_gamma_neighbors.parquet", index=False)

    # Guardamos también las muestras MC completas de las Top 8 vecinas + OB/A en r_proj<=15 pc para Fig 4b
    idx_top8 = list(range(min(8, len(df_neighbors))))
    idx_oba = df_neighbors.index[df_neighbors["is_OB_any"] | df_neighbors["is_earlyA_clean"] | df_neighbors["is_earlyA_recovered_no_gsp"]].tolist()
    idx_keep = sorted(set(idx_top8 + idx_oba))
    mc_posteriors_sample = {}
    # Submuestreo de 2,500 realizaciones para violines/histogramas exactos y livianos
    for ii in idx_keep:
        sid = str(int(df_neighbors.loc[ii, "source_id"]))
        mc_posteriors_sample[sid] = {
            "source_id": int(sid),
            "is_OB": bool(df_neighbors.loc[ii, "is_OB_any"]),
            "is_earlyA": bool(df_neighbors.loc[ii, "is_earlyA_clean"] | df_neighbors.loc[ii, "is_earlyA_recovered_no_gsp"]),
            "r_proj_pc": round(float(df_neighbors.loc[ii, "r_proj_at_287_pc"]), 3),
            "r3d_point_v2_pc": round(float(df_neighbors.loc[ii, "r3d_point_v2_pc"]), 3),
            "r3d_p50_pc": round(float(df_neighbors.loc[ii, "r3d_p50_pc"]), 3),
            "r3d_p16_p84_pc": [round(float(df_neighbors.loc[ii, "r3d_p16_pc"]), 3), round(float(df_neighbors.loc[ii, "r3d_p84_pc"]), 3)],
            "r3d_p05_pc": round(float(df_neighbors.loc[ii, "r3d_p05_pc"]), 3),
            "F_iso_p50": float(df_neighbors.loc[ii, "F_gamma_iso_p50"]),
            "F_iso_p95": float(df_neighbors.loc[ii, "F_gamma_iso_p95"]),
            "r3d_samples_2500": np.round(r3d_mc[ii, :2500], 3).tolist(),
            "log10_F_samples_2500": np.round(np.log10(f_iso_mc[ii, :2500]), 4).tolist(),
        }

    # Auditamos específicamente la estrella #1 de v2 (source_id 5521963178157923200 si está en la muestra)
    v2_star_id = 5521963178157923200
    row_v2_top = df_neighbors[df_neighbors["source_id"] == v2_star_id]
    if len(row_v2_top) == 0:
        row_v2_top = df_neighbors.sort_values("r3d_point_v2_pc").head(1)
    r_top = row_v2_top.iloc[0]

    print(f"[Monte Carlo Gamma — N_MC = {N_MC_GAMMA}]")
    print(f"  -> Candidatas en tubo proyectado (r_proj<=15 pc, |Delta d|<=45 pc): {len(df_neighbors)} "
          f"(conteo puntual ingenuo v2 r3d<=15 pc: {n_v2_naive_15pc})")
    print(f"  -> Estrella más cercana en estimación puntual v2 (source_id {int(r_top['source_id'])}):")
    print(f"     v2 puntual: r_3D = {r_top['r3d_point_v2_pc']:.2f} pc, F_gamma = {r_top['flujo_gamma_point_v2']:.2e} erg/cm2/s")
    print(f"     v3 Monte Carlo: r_3D mediana = {r_top['r3d_p50_pc']:.2f} pc [P16={r_top['r3d_p16_pc']:.2f}, P84={r_top['r3d_p84_pc']:.2f}, P5={r_top['r3d_p05_pc']:.2f}] pc")
    print(f"     v3 F_gamma,iso: P50 = {r_top['F_gamma_iso_p50']:.2e} erg/cm2/s | Límite superior P95 = {r_top['F_gamma_iso_p95']:.2e} erg/cm2/s "
          f"({r_top['F_gamma_iso_p95'] / S_SOL_ERG_CM2_S:.2e} S_sol)")

    # ==========================================================================
    # 4.2 TRACEBACK CINEMÁTICO VLBI (0 - 25 kyr) Y BÚSQUEDA DE ESTRELLAS RUNAWAY
    # ==========================================================================
    sh = df[df["in_vela_shell"]].copy().reset_index(drop=True)
    vl_pec, vb_pec, v_pec_2d, coef_vl, coef_vb = calcular_velocidad_peculiar_local(sh)
    sh["v_l_pec_kms"] = vl_pec
    sh["v_b_pec_kms"] = vb_pec
    sh["v_pec_2d_kms"] = v_pec_2d
    sh["is_high_velocity_30kms"] = sh["v_pec_2d_kms"] > 30.0

    # Velocidad transversal y peculiar del púlsar PSR J0835-4510 a d0 = 287 +/- 18 pc
    c_psr_icrs = SkyCoord(
        ra=ra0 * u.deg, dec=dec0 * u.deg, distance=d0 * u.pc,
        pm_ra_cosdec=pmra_psr * u.mas / u.yr, pm_dec=pmdec_psr * u.mas / u.yr, frame="icrs"
    )
    c_psr_gal = c_psr_icrs.galactic
    vl_psr = float(K_V * c_psr_gal.pm_l_cosb.to(u.mas / u.yr).value * (d0 / 1000.0))
    vb_psr = float(K_V * c_psr_gal.pm_b.to(u.mas / u.yr).value * (d0 / 1000.0))
    vtan_psr = float(np.hypot(vl_psr, vb_psr))
    vtan_psr_err = float(vtan_psr * (sig_d0 / d0))
    vpec_psr = float(np.hypot(vl_psr - np.polyval(coef_vl, d0), vb_psr - np.polyval(coef_vb, d0)))

    # Trayectoria pasada del púlsar para t_lookback en [0, 25] kyr
    tau_grid_kyr = np.linspace(0.0, 25.0, 251)
    cos_dec0 = np.cos(np.radians(dec0))
    # En coordenadas plano tangente local centradas en la posición actual del púlsar (dx_deg = Delta_alpha * cos(dec0), dy_deg = Delta_dec):
    # En t_lookback = tau [kyr] hacia el pasado: pos(tau) = pos(0) - mu * tau
    # Nota: 1 mas/yr * 1 kyr = 1 arcsec = 1/3600 deg
    psr_dx_deg_past = -(pmra_psr * tau_grid_kyr) / 3600.0
    psr_dy_deg_past = -(pmdec_psr * tau_grid_kyr) / 3600.0
    psr_ra_past = ra0 + psr_dx_deg_past / cos_dec0
    psr_dec_past = dec0 + psr_dy_deg_past

    # Cálculo analítico exacto de máximo acercamiento retrospectivo (tau_min, theta_min) en [0, 25] kyr para toda la cáscara
    dx0_arcsec = sh["dx_deg"].values * 3600.0
    dy0_arcsec = sh["dy_deg"].values * 3600.0
    # Movimiento relativo (estrella menos púlsar) en arcsec/kyr (= mas/yr)
    dmu_x = sh["pmra"].values - pmra_psr
    dmu_y = sh["pmdec"].values - pmdec_psr
    dmu_sq = np.maximum(dmu_x ** 2 + dmu_y ** 2, 1e-9)

    # r_rel(tau) = r_rel(0) - dmu * tau  =>  d/dtau |r_rel|^2 = 0 en tau* = (r_rel(0) . dmu) / |dmu|^2
    tau_star_kyr = (dx0_arcsec * dmu_x + dy0_arcsec * dmu_y) / dmu_sq
    tau_min_kyr = np.clip(tau_star_kyr, 0.0, 25.0)
    rx_min_arcsec = dx0_arcsec - dmu_x * tau_min_kyr
    ry_min_arcsec = dy0_arcsec - dmu_y * tau_min_kyr
    theta_min_arcmin = np.hypot(rx_min_arcsec, ry_min_arcsec) / 60.0

    # También evaluamos la separación específica en la ventana de edad de la supernova [10, 25] kyr
    tau_sn_kyr = np.clip(tau_star_kyr, 10.0, 25.0)
    theta_sn_window_arcmin = np.hypot(dx0_arcsec - dmu_x * tau_sn_kyr, dy0_arcsec - dmu_y * tau_sn_kyr) / 60.0

    sh["tau_min_0_25_kyr"] = tau_min_kyr
    sh["theta_min_0_25_arcmin"] = theta_min_arcmin
    sh["tau_sn_10_25_kyr"] = tau_sn_kyr
    sh["theta_min_10_25_arcmin"] = theta_sn_window_arcmin

    # Monte Carlo (N = 5,000) sobre las candidatas de menor acercamiento angular en [10, 25] kyr
    # o de alta velocidad cercanas al sitio de nacimiento (theta_min_10_25 < 30 arcmin)
    cand_mask = (sh["theta_min_10_25_arcmin"] < 25.0) | (sh["is_high_velocity_30kms"] & (sh["theta_min_10_25_arcmin"] < 60.0))
    df_cand = sh[cand_mask].copy().sort_values("theta_min_10_25_arcmin").reset_index(drop=True)

    N_MC_TB = 5_000
    rng_tb = np.random.default_rng(202704)
    pmra_psr_mc = rng_tb.normal(pmra_psr, sig_pmra_psr, size=(1, N_MC_TB))
    pmdec_psr_mc = rng_tb.normal(pmdec_psr, sig_pmdec_psr, size=(1, N_MC_TB))
    d_psr_mc = np.clip(rng_tb.normal(d0, sig_d0, size=(1, N_MC_TB)), 80.0, 600.0)

    if len(df_cand) > 0:
        pmra_s_mc = rng_tb.normal(df_cand["pmra"].values[:, None], df_cand["pmra_error"].values[:, None])
        pmdec_s_mc = rng_tb.normal(df_cand["pmdec"].values[:, None], df_cand["pmdec_error"].values[:, None])
        plx_s_mc = np.clip(rng_tb.normal(df_cand["parallax_corr"].values[:, None], df_cand["parallax_error"].values[:, None]), 0.5, None)
        d_s_mc = 1000.0 / plx_s_mc

        dx0_c = (df_cand["dx_deg"].values * 3600.0)[:, None]
        dy0_c = (df_cand["dy_deg"].values * 3600.0)[:, None]
        dmux_mc = pmra_s_mc - pmra_psr_mc
        dmuy_mc = pmdec_s_mc - pmdec_psr_mc
        dmusq_mc = np.maximum(dmux_mc ** 2 + dmuy_mc ** 2, 1e-9)

        tau_mc = np.clip((dx0_c * dmux_mc + dy0_c * dmuy_mc) / dmusq_mc, 10.0, 25.0)
        th_rad_mc = np.radians(np.hypot(dx0_c - dmux_mc * tau_mc, dy0_c - dmuy_mc * tau_mc) / 3600.0)
        th_arcmin_mc = np.degrees(th_rad_mc) * 60.0
        r3d_min_mc = np.sqrt(np.maximum(d_s_mc ** 2 + d_psr_mc ** 2 - 2.0 * d_s_mc * d_psr_mc * np.cos(th_rad_mc), 1e-6))

        df_cand["mc_tau_p50_kyr"] = np.percentile(tau_mc, 50, axis=1)
        df_cand["mc_tau_p16_kyr"] = np.percentile(tau_mc, 16, axis=1)
        df_cand["mc_tau_p84_kyr"] = np.percentile(tau_mc, 84, axis=1)
        df_cand["mc_theta_p50_arcmin"] = np.percentile(th_arcmin_mc, 50, axis=1)
        df_cand["mc_theta_p16_arcmin"] = np.percentile(th_arcmin_mc, 16, axis=1)
        df_cand["mc_theta_p84_arcmin"] = np.percentile(th_arcmin_mc, 84, axis=1)
        df_cand["mc_r3d_min_p50_pc"] = np.percentile(r3d_min_mc, 50, axis=1)
        df_cand["mc_r3d_min_p05_pc"] = np.percentile(r3d_min_mc, 5, axis=1)
        df_cand["prob_coincident_birth_theta3arcmin_r5pc"] = np.mean((th_arcmin_mc < 3.0) & (r3d_min_mc < 5.0), axis=1)

    # Criterio estricto de compañera runaway de nacimiento:
    # v_pec_2d > 30 km/s + acercamiento en [10, 25] kyr con theta_p50 < 5 arcmin + P(theta<3', r3D<5 pc) > 0.05
    if len(df_cand) > 0:
        runaway_matches = df_cand[
            df_cand["is_high_velocity_30kms"]
            & (df_cand["mc_theta_p50_arcmin"] < 5.0)
            & (df_cand["prob_coincident_birth_theta3arcmin_r5pc"] > 0.05)
        ]
        oba_birth_matches = df_cand[
            (df_cand["is_OB_any"] | df_cand["is_earlyA_clean"] | df_cand["is_earlyA_recovered_no_gsp"])
            & (df_cand["mc_theta_p50_arcmin"] < 10.0)
        ]
    else:
        runaway_matches = pd.DataFrame()
        oba_birth_matches = pd.DataFrame()

    n_hv_shell = int(sh["is_high_velocity_30kms"].sum())
    n_hv_ob = int((sh["is_high_velocity_30kms"] & sh["is_OB_any"]).sum())
    n_hv_earlyA = int((sh["is_high_velocity_30kms"] & (sh["is_earlyA_clean"] | sh["is_earlyA_recovered_no_gsp"])).sum())

    print(f"\n[Traceback Cinemático VLBI (0-25 kyr) y Estrellas de Alta Velocidad]")
    print(f"  -> PSR J0835-4510: v_tan = {vtan_psr:.1f} +/- {vtan_psr_err:.1f} km/s (v_pec,2D = {vpec_psr:.1f} km/s respecto al disco local)")
    print(f"  -> Sitio de nacimiento a tau_c = {tau_c_kyr:.1f} kyr: Delta_alpha*cos(dec) = {-(pmra_psr * tau_c_kyr) / 60.0:+.2f} arcmin, "
          f"Delta_dec = {-(pmdec_psr * tau_c_kyr) / 60.0:+.2f} arcmin")
    print(f"  -> Estrellas con v_pec,2D > 30 km/s en la cáscara (215-359 pc): {n_hv_shell} de {len(sh)} "
          f"(OB fugitivas: {n_hv_ob}, A tempranas fugitivas: {n_hv_earlyA})")
    print(f"  -> Compañeras fugitivas confirmadas del evento de supernova (v_pec>30 km/s, theta<5', P_birth>5%): {len(runaway_matches)}")
    if len(df_cand) > 0:
        print("  -> Top 5 acercamientos angulares en ventana [10, 25] kyr (cualquier velocidad):")
        cols_tb = ["source_id", "distancia_pc", "M_G_raw", "v_pec_2d_kms", "is_OB_any",
                   "mc_tau_p50_kyr", "mc_theta_p50_arcmin", "mc_r3d_min_p50_pc", "prob_coincident_birth_theta3arcmin_r5pc"]
        print(df_cand[cols_tb].head(5).to_string(index=False))

    sh.to_parquet(DATA_DIR / "vela_shell_traceback.parquet", index=False)
    df_cand.to_parquet(DATA_DIR / "vela_traceback_candidates.parquet", index=False)

    # Guardamos también las top estrellas de alta velocidad (v_pec > 30 km/s) para tablas/figuras
    top_hv = sh[sh["is_high_velocity_30kms"]].sort_values("v_pec_2d_kms", ascending=False).head(15)

    tb_mc_audit = {
        "monte_carlo_gamma": {
            "n_mc_realizations": N_MC_GAMMA,
            "n_candidates_projected_tube_15pc": int(len(df_neighbors)),
            "n_v2_naive_point_15pc": n_v2_naive_15pc,
            "n_prob_r3d_le_15pc_gt_50pct": int((df_neighbors["prob_r3d_le_15pc"] >= 0.50).sum()),
            "n_OB_in_projected_tube_15pc": int(df_neighbors["is_OB_any"].sum()),
            "n_earlyA_in_projected_tube_15pc": int((df_neighbors["is_earlyA_clean"] | df_neighbors["is_earlyA_recovered_no_gsp"]).sum()),
            "v2_closest_star_audit": {
                "source_id": int(r_top["source_id"]),
                "ra_deg": round(float(r_top["ra"]), 5),
                "dec_deg": round(float(r_top["dec"]), 5),
                "sep_arcmin": round(float(r_top["sep_deg"] * 60.0), 2),
                "r_proj_at_287_pc": round(float(r_top["r_proj_at_287_pc"]), 3),
                "d_star_pc": round(float(r_top["distancia_pc"]), 2),
                "sigma_d_star_pc": round(float(r_top["sigma_d_pc"]), 2),
                "r3d_v2_point_pc": round(float(r_top["r3d_point_v2_pc"]), 3),
                "F_gamma_v2_point_erg_cm2_s": float(r_top["flujo_gamma_point_v2"]),
                "r3d_v3_mc_p50_pc": round(float(r_top["r3d_p50_pc"]), 3),
                "r3d_v3_mc_p16_p84_pc": [round(float(r_top["r3d_p16_pc"]), 3), round(float(r_top["r3d_p84_pc"]), 3)],
                "r3d_v3_mc_p05_pc": round(float(r_top["r3d_p05_pc"]), 3),
                "prob_r3d_le_5pc": round(float(r_top["prob_r3d_le_5pc"]), 4),
                "prob_r3d_le_15pc": round(float(r_top["prob_r3d_le_15pc"]), 4),
                "F_gamma_iso_mc_p50_erg_cm2_s": float(r_top["F_gamma_iso_p50"]),
                "F_gamma_iso_mc_p16_p84_erg_cm2_s": [float(r_top["F_gamma_iso_p16"]), float(r_top["F_gamma_iso_p84"])],
                "F_gamma_iso_mc_p95_upper_erg_cm2_s": float(r_top["F_gamma_iso_p95"]),
                "F_gamma_iso_p95_over_S_sol": float(r_top["F_gamma_iso_p95"] / S_SOL_ERG_CM2_S),
            },
            "top10_neighbors_mc": df_neighbors[[
                "source_id", "ra", "dec", "distancia_pc", "sigma_d_pc", "M_G_raw",
                "is_OB_any", "is_earlyA_clean", "r_proj_at_287_pc", "r3d_point_v2_pc",
                "r3d_p05_pc", "r3d_p16_pc", "r3d_p50_pc", "r3d_p84_pc", "prob_r3d_le_15pc",
                "F_gamma_iso_p50", "F_gamma_iso_p95"
            ]].head(10).to_dict(orient="records"),
            "posteriors_for_plotting": mc_posteriors_sample,
        },
        "vlbi_traceback": {
            "n_mc_realizations": N_MC_TB,
            "psr_vlbi_pmra_masyr": pmra_psr,
            "psr_vlbi_pmdec_masyr": pmdec_psr,
            "psr_v_tan_kms": round(vtan_psr, 2),
            "psr_v_tan_err_kms": round(vtan_psr_err, 2),
            "psr_v_pec_2d_kms": round(vpec_psr, 2),
            "birth_offset_at_11p3kyr_arcmin": [
                round(float(-(pmra_psr * tau_c_kyr) / 60.0), 3),
                round(float(-(pmdec_psr * tau_c_kyr) / 60.0), 3),
            ],
            "birth_coords_at_11p3kyr_icrs_deg": [
                round(float(ra0 - (pmra_psr * tau_c_kyr) / (3600.0 * cos_dec0)), 5),
                round(float(dec0 - (pmdec_psr * tau_c_kyr) / 3600.0), 5),
            ],
            "pulsar_past_track": {
                "tau_kyr": tau_grid_kyr[::5].round(2).tolist(),
                "dx_deg": psr_dx_deg_past[::5].round(5).tolist(),
                "dy_deg": psr_dy_deg_past[::5].round(5).tolist(),
                "ra_deg": psr_ra_past[::5].round(5).tolist(),
                "dec_deg": psr_dec_past[::5].round(5).tolist(),
            },
            "n_shell_evaluated": int(len(sh)),
            "n_high_velocity_gt_30kms": n_hv_shell,
            "n_high_velocity_OB": n_hv_ob,
            "n_high_velocity_earlyA": n_hv_earlyA,
            "n_confirmed_runaway_companions": int(len(runaway_matches)),
            "n_oba_near_birth_site": int(len(oba_birth_matches)),
            "observational_upper_limit_G_mag": float(cfg["g_max"]),
            "observational_upper_limit_M_G_raw_at_287pc": round(float(cfg["g_max"] - 5.0 * np.log10(d0) + 5.0), 2),
            "top_closest_approach_10_25kyr": df_cand[[
                "source_id", "ra", "dec", "distancia_pc", "sigma_d_pc", "M_G_raw",
                "pmra", "pmdec", "v_pec_2d_kms", "is_high_velocity_30kms", "is_OB_any",
                "mc_tau_p50_kyr", "mc_tau_p16_kyr", "mc_tau_p84_kyr",
                "mc_theta_p50_arcmin", "mc_theta_p16_arcmin", "mc_theta_p84_arcmin",
                "mc_r3d_min_p50_pc", "prob_coincident_birth_theta3arcmin_r5pc"
            ]].head(10).to_dict(orient="records") if len(df_cand) > 0 else [],
            "top_high_velocity_stars": top_hv[[
                "source_id", "ra", "dec", "distancia_pc", "M_G_raw", "bp_rp",
                "v_pec_2d_kms", "is_OB_any", "theta_min_10_25_arcmin", "tau_sn_10_25_kyr"
            ]].head(10).to_dict(orient="records"),
        },
    }

    with open(DATA_DIR / "traceback_mc_audit.json", "w", encoding="utf-8") as f:
        json.dump(tb_mc_audit, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Guardados vela_mc_gamma_neighbors.parquet, vela_shell_traceback.parquet y traceback_mc_audit.json")


if __name__ == "__main__":
    main()
