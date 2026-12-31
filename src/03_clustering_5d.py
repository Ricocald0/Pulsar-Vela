# -*- coding: utf-8 -*-
# ==============================================================================
# SCRIPT 03: Clustering cinemático 5D riguroso (X, Y, Z, v_l, v_b) con RobustScaler,
#            HDBSCAN + DBSCAN calibrado por curvas k-distance, auditoría de percolación v2
#            y cruce contra catálogos VizieR (Hunt & Reffert 2023; Cantat-Gaudin+ 2020)
# Evolución directa y auditable desde: vela_de_prototipo_2.ipynb (Celdas 5 y 7)
# ==============================================================================

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
import astropy.units as u
from astropy.coordinates import SkyCoord
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.preprocessing import StandardScaler, RobustScaler

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

K_V = 4.740470463533349  # km/s por (mas/yr * kpc)


def mad_sigma(arr):
    """Estimador robusto de dispersión equivalente a 1-sigma gaussiano: 1.4826 * MAD."""
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return np.nan
    med = np.median(a)
    return float(1.4826 * np.median(np.abs(a - med)))


def consultar_cumulos_vizier(ra_centro, dec_centro, radio_deg=4.8):
    """
    Consulta en vivo el espejo oficial de VizieR en Harvard CfA (vizier.cfa.harvard.edu/viz-bin/asu-tsv)
    para los catálogos de referencia de cúmulos abiertos con Gaia DR3/EDR3:
      - Hunt & Reffert (2023), A&A, 673, A114  -> J/A+A/673/A114/clusters
      - Cantat-Gaudin et al. (2020), A&A, 640, A1 -> J/A+A/640/A1/table1
    """
    endpoints = [
        (
            "Hunt+2023",
            "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
            {
                "-source": "J/A+A/673/A114/clusters",
                "-c": f"{ra_centro:.6f} {dec_centro:+.6f}",
                "-c.rd": f"{radio_deg}",
                "-out.max": "500",
                "-out": "Name,Type,RA_ICRS,DE_ICRS,Plx,pmRA,pmDE,dist50,logAge50,N",
            },
        ),
        (
            "Cantat-Gaudin+2020",
            "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
            {
                "-source": "J/A+A/640/A1/table1",
                "-c": f"{ra_centro:.6f} {dec_centro:+.6f}",
                "-c.rd": f"{radio_deg}",
                "-out.max": "500",
                "-out": "Cluster,RA_ICRS,DE_ICRS,plx,pmRA*,pmDE,DistPc,AgeNN,Nstars",
            },
        ),
    ]
    hallados = []
    for autor, base_url, params in endpoints:
        try:
            r = requests.get(base_url, params=params, timeout=30)
            if r.status_code != 200:
                print(f"[VizieR CfA] {autor}: HTTP {r.status_code}")
                continue
            data_lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            if len(data_lines) < 4:
                continue
            header = [h.strip() for h in data_lines[0].split("\t")]
            # Saltar fila de unidades y fila de guiones '---'
            rows_raw = [ln.split("\t") for ln in data_lines[1:] if not set(ln.replace("\t", "").strip()) <= {"-"} and "deg" not in ln]
            dfc = pd.DataFrame(rows_raw, columns=header)
            print(f"[VizieR CfA] {autor}: {len(dfc)} cúmulos recuperados en r <= {radio_deg} deg.")

            for _, row in dfc.iterrows():
                def fval(col_opts):
                    for c in col_opts:
                        if c in dfc.columns and str(row[c]).strip() not in ("", "nan", "None"):
                            try:
                                return float(str(row[c]).strip())
                            except ValueError:
                                pass
                    return np.nan

                nm = str(row["Name" if "Name" in dfc.columns else "Cluster"]).strip()
                otype = str(row["Type"]).strip() if "Type" in dfc.columns else "o"
                ra_v = fval(["RA_ICRS", "RAJ2000"])
                de_v = fval(["DE_ICRS", "DEJ2000"])
                plx_v = fval(["Plx", "plx"])
                pmra_v = fval(["pmRA", "pmRA*"])
                pmde_v = fval(["pmDE"])
                d_v = fval(["dist50", "DistPc"])
                if not np.isfinite(d_v) and np.isfinite(plx_v) and plx_v > 0.05:
                    d_v = 1000.0 / plx_v
                age_v = fval(["logAge50", "AgeNN"])
                n_v = fval(["N", "Nstars"])
                if np.isfinite(ra_v) and np.isfinite(de_v):
                    hallados.append({
                        "catalog": autor,
                        "name": nm,
                        "obj_type": otype,
                        "ra_deg": ra_v,
                        "dec_deg": de_v,
                        "plx_mas": plx_v,
                        "dist_pc": d_v,
                        "pmra_masyr": pmra_v,
                        "pmdec_masyr": pmde_v,
                        "log_age_yr": age_v,
                        "n_cat": int(n_v) if np.isfinite(n_v) else None,
                    })
        except Exception as e:
            print(f"[VizieR CfA] Aviso en {autor}: {type(e).__name__}: {e}")

    df_viz = pd.DataFrame(hallados)
    if len(df_viz) > 0:
        c0 = SkyCoord(ra=ra_centro * u.deg, dec=dec_centro * u.deg, frame="icrs")
        df_viz["sep_from_vela_deg"] = SkyCoord(
            df_viz["ra_deg"].values * u.deg, df_viz["dec_deg"].values * u.deg, frame="icrs"
        ).separation(c0).deg
        df_viz = df_viz.sort_values(["dist_pc", "sep_from_vela_deg"]).reset_index(drop=True)
    return df_viz


def calcular_curva_kdistance(X_scaled, ks=(12, 15, 20)):
    """Calcula distancias ordenadas al k-ésimo vecino en 5D y detecta el codo geométrico (curvatura máxima)."""
    tree = cKDTree(X_scaled)
    max_k = max(ks) + 1
    dists, _ = tree.query(X_scaled, k=max_k)
    curvas = {}
    elbows = {}
    n = len(X_scaled)
    x_norm = np.linspace(0.0, 1.0, n)

    for k in ks:
        dk = np.sort(dists[:, k])  # índice k es el k-ésimo vecino excluyendo el propio punto (índice 0)
        # Distancia perpendicular máxima a la cuerda entre P10 y P99 (evita extremos singulares)
        i0, i1 = int(0.10 * n), int(0.985 * n)
        x_sub = x_norm[i0:i1]
        y_sub = dk[i0:i1]
        y_norm = (y_sub - y_sub[0]) / max(y_sub[-1] - y_sub[0], 1e-9)
        x_rel = (x_sub - x_sub[0]) / max(x_sub[-1] - x_sub[0], 1e-9)
        # En una curva convexa creciente, el codo maximiza (x_rel - y_norm)
        idx_elbow = i0 + int(np.argmax(x_rel - y_norm))
        curvas[str(k)] = dk.tolist()
        elbows[str(k)] = float(dk[idx_elbow])
    return curvas, elbows


def caracterizar_grupos(df_sub, col_label, d_fuente, sig_d_fuente, coord_fermi, df_vizier, tag_run):
    """
    Evalúa cada grupo detectado con métricas físicas rigurosas:
      - N, fracción OB, fracción OB+A temprana, fracción PMS
      - Distancia mediana y dispersión física MAD (1.4826*MAD), corrigiendo std/sqrt(N) de v2
      - Dispersión interna de velocidades tangenciales 2D sigma_{v,2D} (MAD y std) en km/s
      - Cruce en 5D (posición, distancia, movimiento propio) contra Hunt+2023 y Cantat-Gaudin+2020
    """
    grupos = []
    labels = sorted([int(c) for c in df_sub[col_label].unique() if c >= 0])
    for cid in labels:
        est = df_sub[df_sub[col_label] == cid]
        n_est = int(len(est))
        ra_m = float(est["ra"].median())
        dec_m = float(est["dec"].median())
        l_m = float(est["l"].median())
        b_m = float(est["b"].median())

        d_med = float(est["distancia_pc"].median())
        d_mad = float(np.median(np.abs(est["distancia_pc"].values - d_med)))
        d_sigma_mad = float(1.4826 * d_mad)
        d_std = float(est["distancia_pc"].std(ddof=1)) if n_est > 1 else 0.0

        pmra_med = float(est["pmra"].median())
        pmdec_med = float(est["pmdec"].median())
        vl_med = float(est["v_l_kms"].median())
        vb_med = float(est["v_b_kms"].median())

        sig_vl_mad = mad_sigma(est["v_l_kms"].values)
        sig_vb_mad = mad_sigma(est["v_b_kms"].values)
        sig_v2d_mad = float(np.hypot(sig_vl_mad, sig_vb_mad))
        sig_v2d_std = float(np.hypot(est["v_l_kms"].std(ddof=1), est["v_b_kms"].std(ddof=1))) if n_est > 1 else 0.0

        # Separación proyectada y 3D respecto a 4FGL J0835.3-4510 / PSR J0835-4510
        c_grp = SkyCoord(ra=ra_m * u.deg, dec=dec_m * u.deg, frame="icrs")
        sep_ang_deg = float(coord_fermi.separation(c_grp).deg)
        sep_proj_pc = float(d_med * np.radians(sep_ang_deg))
        delta_d_pc = float(d_med - d_fuente)
        c_grp_3d = SkyCoord(ra=ra_m * u.deg, dec=dec_m * u.deg, distance=d_med * u.pc, frame="icrs")
        c_psr_3d = SkyCoord(ra=coord_fermi.ra, dec=coord_fermi.dec, distance=d_fuente * u.pc, frame="icrs")
        sep_3d_pc = float(c_grp_3d.separation_3d(c_psr_3d).to(u.pc).value)
        sig_tot_d = float(np.hypot(d_sigma_mad, sig_d_fuente))
        n_sigma_d = abs(delta_d_pc) / sig_tot_d if sig_tot_d > 0 else np.nan

        n_ob = int(est["is_OB_any"].sum())
        n_earlyA = int((est["is_earlyA_clean"] | est["is_earlyA_recovered_no_gsp"]).sum())
        n_pms = int(est["is_PMS_candidate"].sum())
        n_oba_v2 = int(est["es_oba_v2_legacy"].sum())

        # Validación física: un cúmulo abierto o sub-asociación co-móvil real tiene sigma_{v,2D} < 6.0 km/s
        # y espesor físico coherente (sigma_{d,MAD} < 35 pc), frente a >10 km/s del disco galáctico de campo.
        is_kinematically_coherent = (sig_v2d_mad < 6.0) and (d_sigma_mad < 35.0)

        # Cruce con catálogos VizieR (Hunt+2023 / Cantat-Gaudin+2020)
        best_match = None
        if len(df_vizier) > 0:
            c_vz = SkyCoord(df_vizier["ra_deg"].values * u.deg, df_vizier["dec_deg"].values * u.deg, frame="icrs")
            d_ang_vz = c_grp.separation(c_vz).deg
            d_pm_vz = np.hypot(df_vizier["pmra_masyr"].values - pmra_med, df_vizier["pmdec_masyr"].values - pmdec_med)
            d_dist_vz = np.abs(df_vizier["dist_pc"].values - d_med)
            ok_vz = ((d_ang_vz < 1.2) & (d_pm_vz < 2.5) & (d_dist_vz < 60.0)) | (
                (d_ang_vz < 2.6) & (d_pm_vz < 1.3) & (d_dist_vz < 25.0)
            )
            if np.any(ok_vz):
                cand_idx = np.where(ok_vz)[0]
                # Prioriza Hunt+2023 (más reciente con Gaia DR3) y menor diferencia cinemática+angular
                cat_bonus = np.where(df_vizier["catalog"].values[cand_idx] == "Hunt+2023", -0.15, 0.0)
                score = d_ang_vz[cand_idx] + 0.5 * d_pm_vz[cand_idx] + 0.01 * d_dist_vz[cand_idx] + cat_bonus
                best_i = cand_idx[int(np.argmin(score))]
                r_m = df_vizier.iloc[best_i]
                best_match = {
                    "catalog": r_m["catalog"],
                    "name": r_m["name"],
                    "sep_deg": round(float(d_ang_vz[best_i]), 3),
                    "delta_pm_masyr": round(float(d_pm_vz[best_i]), 3),
                    "cat_dist_pc": round(float(r_m["dist_pc"]), 1) if np.isfinite(r_m["dist_pc"]) else None,
                    "cat_log_age_yr": round(float(r_m["log_age_yr"]), 2) if np.isfinite(r_m["log_age_yr"]) else None,
                }

        grupos.append({
            "run": tag_run,
            "cluster_id": cid,
            "n_stars": n_est,
            "ra_med_deg": round(ra_m, 4),
            "dec_med_deg": round(dec_m, 4),
            "l_med_deg": round(l_m, 4),
            "b_med_deg": round(b_m, 4),
            "d_med_pc": round(d_med, 2),
            "d_mad_pc": round(d_mad, 2),
            "d_sigma_mad_pc": round(d_sigma_mad, 2),
            "d_std_pc": round(d_std, 2),
            "pmra_med_masyr": round(pmra_med, 3),
            "pmdec_med_masyr": round(pmdec_med, 3),
            "vl_med_kms": round(vl_med, 2),
            "vb_med_kms": round(vb_med, 2),
            "sigma_v2d_mad_kms": round(sig_v2d_mad, 2),
            "sigma_v2d_std_kms": round(sig_v2d_std, 2),
            "n_OB": n_ob,
            "n_earlyA": n_earlyA,
            "n_PMS": n_pms,
            "frac_OB_earlyA": round((n_ob + n_earlyA) / n_est, 4),
            "frac_oba_v2_def": round(n_oba_v2 / n_est, 4),
            "sep_ang_vela_deg": round(sep_ang_deg, 3),
            "sep_proj_vela_pc": round(sep_proj_pc, 2),
            "delta_d_vela_pc": round(delta_d_pc, 2),
            "sep_3d_vela_pc": round(sep_3d_pc, 2),
            "compatibility_sigma": round(float(n_sigma_d), 2),
            "kinematically_valid": bool(is_kinematically_coherent),
            "vizier_match": best_match,
        })
    return grupos


def main():
    print("=" * 78)
    print("ETAPA 03 — CLUSTERING CINEMÁTICO 5D RIGUROSO Y CRUCE CON CATÁLOGOS VIZIER")
    print("=" * 78)

    df = pd.read_parquet(DATA_DIR / "vela_gaia_dr3_processed.parquet")
    with open(DATA_DIR / "download_audit.json", encoding="utf-8") as f:
        audit_dl = json.load(f)

    cfg = audit_dl["objeto"]
    fermi_meta = audit_dl["fermi_4fgl"]
    ra_centro, dec_centro = cfg["ra"], cfg["dec"]
    d_fuente, sig_d_fuente = cfg["d_pc"], cfg["d_err_pc"]
    coord_fermi = SkyCoord(ra=fermi_meta["target_ra_deg"] * u.deg, dec=fermi_meta["target_dec_deg"] * u.deg, frame="icrs")

    # ==========================================================================
    # [MEJORA v3 sobre prototipo v2]: Transformación astrométrica exacta a (X, Y, Z, v_l, v_b)
    # ==========================================================================
    c_icrs = SkyCoord(
        ra=df["ra"].values * u.deg,
        dec=df["dec"].values * u.deg,
        distance=df["distancia_pc"].values * u.pc,
        pm_ra_cosdec=df["pmra"].values * u.mas / u.yr,
        pm_dec=df["pmdec"].values * u.mas / u.yr,
        frame="icrs",
    )
    c_gal = c_icrs.galactic
    df["X_gal_pc"] = c_gal.cartesian.x.to(u.pc).value
    df["Y_gal_pc"] = c_gal.cartesian.y.to(u.pc).value
    df["Z_gal_pc"] = c_gal.cartesian.z.to(u.pc).value
    df["pm_l_cosb"] = c_gal.pm_l_cosb.to(u.mas / u.yr).value
    df["pm_b"] = c_gal.pm_b.to(u.mas / u.yr).value
    df["v_l_kms"] = K_V * df["pm_l_cosb"] * (df["distancia_pc"] / 1000.0)
    df["v_b_kms"] = K_V * df["pm_b"] * (df["distancia_pc"] / 1000.0)
    df["v_tan_kms"] = np.hypot(df["v_l_kms"], df["v_b_kms"])

    # También calculamos (x_pc, y_pc) del plano tangente de v2 SOLO para auditar la distorsión y replicar v2
    df["x_pc_v2"] = df["distancia_pc"] * np.radians(df["dx_deg"])
    df["y_pc_v2"] = df["distancia_pc"] * np.radians(df["dy_deg"])

    # Consulta catálogos publicados de cúmulos en VizieR (Hunt+2023 y Cantat-Gaudin+2020 en r <= 6.0 deg para cubrir coronas de Vela OB2)
    df_vizier = consultar_cumulos_vizier(ra_centro, dec_centro, radio_deg=6.0)
    if len(df_vizier) > 0:
        df_vizier.to_parquet(DATA_DIR / "vela_vizier_known_clusters.parquet", index=False)
        sub_vz_500 = df_vizier[df_vizier["dist_pc"] <= 550.0]
        print(f"  -> Cúmulos publicados (d <= 550 pc, r <= 4.5 deg): {len(sub_vz_500)}")
        if len(sub_vz_500) > 0:
            print(sub_vz_500[["catalog", "name", "dist_pc", "pmra_masyr", "pmdec_masyr", "sep_from_vela_deg", "n_cat"]].to_string(index=False))

    features_v2 = ["x_pc_v2", "y_pc_v2", "distancia_pc", "pmra", "pmdec"]
    features_v3 = ["X_gal_pc", "Y_gal_pc", "Z_gal_pc", "v_l_kms", "v_b_kms"]

    # ==========================================================================
    # 3.1 AUDITORÍA DIRECTA DE LA PERCOLACIÓN DEL PROTOTIPO v2 EN LA CÁSCARA (215-359 pc)
    # ==========================================================================
    sh = df[df["in_vela_shell"]].copy().reset_index(drop=True)
    X_v2_std = StandardScaler().fit_transform(sh[features_v2].values)
    sh["cluster_v2_legacy"] = DBSCAN(eps=0.65, min_samples=12).fit_predict(X_v2_std)
    grupos_v2 = caracterizar_grupos(sh, "cluster_v2_legacy", d_fuente, sig_d_fuente, coord_fermi, df_vizier, "v2_legacy_eps0.65")

    n_perc_v2 = int((sh["cluster_v2_legacy"] == 0).sum()) if (sh["cluster_v2_legacy"] == 0).any() else int((sh["cluster_v2_legacy"] >= 0).sum())
    frac_perc_v2 = 100.0 * (sh["cluster_v2_legacy"] >= 0).mean()
    print(f"\n[Auditoría v2 en cáscara 215-359 pc (N={len(sh)})]")
    print(f"  -> StandardScaler + DBSCAN(eps=0.65, min_samples=12): {len(grupos_v2)} grupos, "
          f"agrupadas = {int((sh['cluster_v2_legacy'] >= 0).sum())} ({frac_perc_v2:.1f}% de la muestra = percolación del disco).")
    for g in grupos_v2:
        print(f"     Clúster v2 #{g['cluster_id']}: N={g['n_stars']}, d={g['d_med_pc']} pc (sigma_MAD={g['d_sigma_mad_pc']} pc), "
              f"sigma_v2D_MAD={g['sigma_v2D_mad_kms'] if 'sigma_v2D_mad_kms' in g else g['sigma_v2d_mad_kms']} km/s "
              f"(std={g['sigma_v2d_std_kms']} km/s)")

    # ==========================================================================
    # 3.2 CLUSTERING v3 EN LA CÁSCARA DE VELA (215 - 359 pc): RobustScaler + HDBSCAN & DBSCAN k-dist
    # ==========================================================================
    X_sh_rob = RobustScaler().fit_transform(sh[features_v3].values)
    k_curves_sh, k_elbows_sh = calcular_curva_kdistance(X_sh_rob, ks=(12, 15, 20))
    # Nota: En una población dominada en >90% por campo galáctico suave, el codo superior de la curva k-distance
    # global marca la transición campo-halo (~0.5-0.6), donde empieza la percolación; los cúmulos físicos reales
    # viven en la cola densa sub-percolación (percentil 3-8% de d_k, eps ~ 0.25-0.38 en espacio RobustScaler).
    dk12_sh = np.array(k_curves_sh["12"])
    eps_cal_sh = float(np.clip(np.percentile(dk12_sh, 5.0), 0.22, 0.38))

    print(f"\n[Cáscara Vela 215-359 pc — Espacio 5D Galáctico + RobustScaler]")
    print(f"  -> Codo global k=12 (inicio percolación disco): eps_percol = {k_elbows_sh['12']:.3f} | "
          f" Régimen sub-percolación de cúmulos reales (P5 de d_12): eps_cal = {eps_cal_sh:.3f}")

    # Barrido sistemático HDBSCAN en {12, 15, 20, 25}
    hdb_sweep_shell = []
    for mcs in (12, 15, 20, 25):
        hdb = HDBSCAN(min_cluster_size=mcs, min_samples=10, cluster_selection_method="leaf", copy=True)
        labs = hdb.fit_predict(X_sh_rob)
        sh[f"_tmp_hdb_{mcs}"] = labs
        grs = caracterizar_grupos(sh, f"_tmp_hdb_{mcs}", d_fuente, sig_d_fuente, coord_fermi, df_vizier, f"shell_hdbscan_mcs{mcs}")
        n_val = sum(1 for g in grs if g["kinematically_valid"])
        hdb_sweep_shell.append({
            "min_cluster_size": mcs,
            "n_clusters_raw": len(grs),
            "n_clusters_kinematically_valid": n_val,
            "n_grouped_total": int((labs >= 0).sum()),
            "groups": grs,
        })
        print(f"  -> HDBSCAN(min_cluster_size={mcs}, leaf): {len(grs)} grupos ({n_val} cinemáticamente coherentes, "
              f"{int((labs >= 0).sum())} estrellas agrupadas)")

    # Selección primaria en cáscara: HDBSCAN min_cluster_size=15 (estándar robusto) + DBSCAN calibrado eps_cal_sh
    sh["cluster_hdbscan_shell"] = sh["_tmp_hdb_15"]
    sh["cluster_dbscan_cal_shell"] = DBSCAN(eps=eps_cal_sh, min_samples=12).fit_predict(X_sh_rob)
    grupos_db_cal_sh = caracterizar_grupos(
        sh, "cluster_dbscan_cal_shell", d_fuente, sig_d_fuente, coord_fermi, df_vizier, f"shell_dbscan_eps{eps_cal_sh:.3f}"
    )
    print(f"  -> DBSCAN calibrado (eps={eps_cal_sh:.3f}, min_samples=12): {len(grupos_db_cal_sh)} grupos "
          f"({sum(1 for g in grupos_db_cal_sh if g['kinematically_valid'])} coherentes, "
          f"{int((sh['cluster_dbscan_cal_shell'] >= 0).sum())} estrellas)")

    # ==========================================================================
    # 3.3 CLUSTERING v3 EN EL VOLUMEN EXTENDIDO (200 - 450 pc): SEPARACIÓN DE ESTRUCTURAS DE FONDO
    # ==========================================================================
    ext = df[df["in_extended_shell"]].copy().reset_index(drop=True)
    X_ext_rob = RobustScaler().fit_transform(ext[features_v3].values)
    k_curves_ext, k_elbows_ext = calcular_curva_kdistance(X_ext_rob, ks=(12, 15, 20))
    dk12_ext = np.array(k_curves_ext["12"])
    eps_cal_ext = float(np.clip(np.percentile(dk12_ext, 4.0), 0.20, 0.35))

    print(f"\n[Volumen Extendido 200-450 pc (N={len(ext)}) — Separación de cúmulos detrás del remanente]")
    hdb_sweep_ext = []
    for mcs in (12, 15, 20, 25):
        hdb = HDBSCAN(min_cluster_size=mcs, min_samples=10, cluster_selection_method="leaf", copy=True)
        labs = hdb.fit_predict(X_ext_rob)
        ext[f"_tmp_hdb_{mcs}"] = labs
        grs = caracterizar_grupos(ext, f"_tmp_hdb_{mcs}", d_fuente, sig_d_fuente, coord_fermi, df_vizier, f"ext_hdbscan_mcs{mcs}")
        n_val = sum(1 for g in grs if g["kinematically_valid"])
        hdb_sweep_ext.append({
            "min_cluster_size": mcs,
            "n_clusters_raw": len(grs),
            "n_clusters_kinematically_valid": n_val,
            "n_grouped_total": int((labs >= 0).sum()),
            "groups": grs,
        })
        print(f"  -> HDBSCAN(min_cluster_size={mcs}, leaf): {len(grs)} grupos ({n_val} coherentes, "
              f"{int((labs >= 0).sum())} estrellas)")

    ext["cluster_hdbscan_ext"] = ext["_tmp_hdb_15"]
    ext["cluster_dbscan_cal_ext"] = DBSCAN(eps=eps_cal_ext, min_samples=12).fit_predict(X_ext_rob)
    grupos_hdb_ext15 = next(x["groups"] for x in hdb_sweep_ext if x["min_cluster_size"] == 15)
    grupos_hdb_sh15 = next(x["groups"] for x in hdb_sweep_shell if x["min_cluster_size"] == 15)
    grupos_db_cal_ext = caracterizar_grupos(
        ext, "cluster_dbscan_cal_ext", d_fuente, sig_d_fuente, coord_fermi, df_vizier, f"ext_dbscan_eps{eps_cal_ext:.3f}"
    )

    print("\n--- GRUPOS VALIDADOS EN CÁSCARA DE VELA (215-359 pc, HDBSCAN mcs=15) ---")
    for g in grupos_hdb_sh15:
        vm = f" => VizieR: {g['vizier_match']['name']} ({g['vizier_match']['catalog']})" if g["vizier_match"] else ""
        print(f"  Grupo S{g['cluster_id']}: N={g['n_stars']} | d={g['d_med_pc']} +/- {g['d_sigma_mad_pc']} pc | "
              f"sigma_v2D={g['sigma_v2d_mad_kms']} km/s | OB+A={g['n_OB']+g['n_earlyA']} | PMS={g['n_PMS']} | "
              f"valido={g['kinematically_valid']}{vm}")

    print("\n--- GRUPOS VALIDADOS EN VOLUMEN EXTENDIDO (200-450 pc, HDBSCAN mcs=15) ---")
    for g in grupos_hdb_ext15:
        vm = f" => VizieR: {g['vizier_match']['name']} ({g['vizier_match']['catalog']})" if g["vizier_match"] else ""
        print(f"  Grupo E{g['cluster_id']}: N={g['n_stars']} | d={g['d_med_pc']} +/- {g['d_sigma_mad_pc']} pc | "
              f"sigma_v2D={g['sigma_v2d_mad_kms']} km/s | OB+A={g['n_OB']+g['n_earlyA']} | PMS={g['n_PMS']} | "
              f"valido={g['kinematically_valid']}{vm}")

    # Propagar etiquetas primarias al DataFrame maestro y guardar
    map_v2 = sh.set_index("source_id")["cluster_v2_legacy"]
    map_sh_hdb = sh.set_index("source_id")["cluster_hdbscan_shell"]
    map_sh_db = sh.set_index("source_id")["cluster_dbscan_cal_shell"]
    map_ext_hdb = ext.set_index("source_id")["cluster_hdbscan_ext"]

    df["cluster_v2_legacy"] = df["source_id"].map(map_v2).fillna(-9).astype(int)
    df["cluster_hdbscan_shell"] = df["source_id"].map(map_sh_hdb).fillna(-9).astype(int)
    df["cluster_dbscan_cal_shell"] = df["source_id"].map(map_sh_db).fillna(-9).astype(int)
    df["cluster_hdbscan_ext"] = df["source_id"].map(map_ext_hdb).fillna(-9).astype(int)

    # Etiqueta limpia solo con grupos cinemáticamente validados (sigma_v2D_MAD < 6.0 km/s)
    valid_ids_sh = {g["cluster_id"] for g in grupos_hdb_sh15 if g["kinematically_valid"]}
    valid_ids_ext = {g["cluster_id"] for g in grupos_hdb_ext15 if g["kinematically_valid"]}
    df["cluster_valid_shell"] = np.where(df["cluster_hdbscan_shell"].isin(valid_ids_sh), df["cluster_hdbscan_shell"], -1)
    df["cluster_valid_ext"] = np.where(df["cluster_hdbscan_ext"].isin(valid_ids_ext), df["cluster_hdbscan_ext"], -1)

    df.to_parquet(DATA_DIR / "vela_gaia_dr3_clustered.parquet", index=False)

    # Barrido DBSCAN en espacio RobustScaler 5D para Fig 5 (diagnóstico percolación vs calibración)
    eps_grid = np.round(np.linspace(0.20, 0.90, 29), 3)
    sweep_curve = []
    for e_val in eps_grid:
        l_v3 = DBSCAN(eps=float(e_val), min_samples=12).fit_predict(X_sh_rob)
        l_v2 = DBSCAN(eps=float(e_val), min_samples=12).fit_predict(X_v2_std)
        max_c_v3 = max([int((l_v3 == c).sum()) for c in set(l_v3) - {-1}], default=0)
        max_c_v2 = max([int((l_v2 == c).sum()) for c in set(l_v2) - {-1}], default=0)
        sweep_curve.append({
            "eps": float(e_val),
            "frac_largest_cluster_v3_robust5d": round(max_c_v3 / len(sh), 4),
            "n_clusters_v3_robust5d": int(len(set(l_v3) - {-1})),
            "frac_largest_cluster_v2_std_ang": round(max_c_v2 / len(sh), 4),
            "n_clusters_v2_std_ang": int(len(set(l_v2) - {-1})),
        })

    clust_audit = {
        "n_shell_215_359pc": int(len(sh)),
        "n_extended_200_450pc": int(len(ext)),
        "v2_percolation_audit": {
            "features": features_v2,
            "scaler": "StandardScaler",
            "eps": 0.65,
            "min_samples": 12,
            "n_clusters": len(grupos_v2),
            "n_grouped": int((sh["cluster_v2_legacy"] >= 0).sum()),
            "percolation_fraction_pct": round(frac_perc_v2, 2),
            "groups": grupos_v2,
        },
        "v3_shell_215_359pc": {
            "features": features_v3,
            "scaler": "RobustScaler",
            "kdistance_percolation_elbows": k_elbows_sh,
            "dbscan_calibrated_eps": round(eps_cal_sh, 4),
            "dbscan_calibrated_groups": grupos_db_cal_sh,
            "hdbscan_sweep": hdb_sweep_shell,
            "primary_hdbscan_mcs15_valid_groups": [g for g in grupos_hdb_sh15 if g["kinematically_valid"]],
        },
        "v3_extended_200_450pc": {
            "kdistance_percolation_elbows": k_elbows_ext,
            "dbscan_calibrated_eps": round(eps_cal_ext, 4),
            "dbscan_calibrated_groups": grupos_db_cal_ext,
            "hdbscan_sweep": hdb_sweep_ext,
            "primary_hdbscan_mcs15_valid_groups": [g for g in grupos_hdb_ext15 if g["kinematically_valid"]],
        },
        "vizier_known_clusters_within_4p5deg": df_vizier.to_dict(orient="records") if len(df_vizier) > 0 else [],
        "percolation_transition_curve": sweep_curve,
        "kdistance_sorted_shell_k12_subsampled": np.interp(
            np.linspace(0, len(dk12_sh) - 1, 400), np.arange(len(dk12_sh)), dk12_sh
        ).round(4).tolist(),
    }

    with open(DATA_DIR / "clustering_audit.json", "w", encoding="utf-8") as f:
        json.dump(clust_audit, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Guardados vela_gaia_dr3_clustered.parquet y clustering_audit.json")


if __name__ == "__main__":
    main()
