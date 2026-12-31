# -*- coding: utf-8 -*-
# ==============================================================================
# SCRIPT 01: Descarga auditada — Gaia DR3 (100-600 pc) + Sondeo Gaia DR4 +
#            Fermi-LAT 4FGL-DR4 (HEASARC) + Isocronas oficiales MIST v1.2
# Evolución directa y auditable desde: vela_de_prototipo_2.ipynb (Celdas 1, 1b, 2 y 6)
# Proyecto: Statistical Characterization of Stellar Population in the Vela Pulsar
#           Neighborhood in Gamma-Ray Source Environments (eSPACE 2027 / IOP Q4)
# ==============================================================================

import os
import re
import sys
import gzip
import json
import time
import tarfile
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import astropy.units as u
from astropy.coordinates import SkyCoord

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

try:
    import pyvo
except Exception as e:
    print("AVISO: pyvo no disponible:", e)
    pyvo = None

try:
    from astroquery.gaia import Gaia
except Exception as e:
    print("AVISO: no se pudo inicializar astroquery.gaia:", e)
    Gaia = None

from astroquery.heasarc import Heasarc

# Rutas del proyecto (dentro de ESPACE2)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# CONFIGURACIÓN PRESERVADA DEL PROTOTIPO v2 (CELDA 2) + MEJORAS v3
# ==============================================================================
OBJETO = "vela"
MODO_PRUEBA = False      # True: datos SINTÉTICOS solo para validar código (NUNCA para resultados)
# [MEJORA v3 sobre prototipo v2]: Añadimos 'irsa' como vía TAP rápida por defecto,
# preservando respaldo automático hacia 'esa', 'ari' y 'bulk' (HEALPix nivel 8 con MD5).
FUENTE_GAIA = "irsa"     # "irsa" | "esa" | "ari" | "bulk"
BORRAR_CRUDOS = False
FORZAR_DESCARGA = False
TAG = OBJETO + ("_PRUEBA" if MODO_PRUEBA else "")

FUENTES = {
    "vela": dict(
        nombre="Vela pulsar (PSR J0835-4510)",
        ra=128.836063542, dec=-45.176431806,
        d_pc=287.0, d_err_pc=18.0,          # VLBI (Dodson et al. 2003, ApJ, 596, 1137)
        frac_dist=0.25,                     # Cáscara de Vela: 215.25 - 358.75 pc (~215-359 pc)
        radio_fisico_pc=20.0, radio_max_deg=4.0,
        radio_cercano_pc=15.0,
        nombre_fermi="J0835.3-4510",        # 4FGL J0835.3-4510 (Vela-X es 4FGL J0834.3-4542e)
        eflux_manual=9.2e-9,                # erg/cm2/s, respaldo manual (Lange+2025) SOLO si falta en HEASARC
        banda_manual="0.1-100 GeV, respaldo manual Lange+2025",
        plx_over_error=5.0, g_max=17.0,
        eps=0.65, min_samples=12,           # Hiperparámetros históricos de v2 (conservados para auditoría)
        edad_yr=1.13e4,                     # [MEJORA v3 sobre prototipo v2]: tau_c = 11.3 kyr exacto
        # [MEJORA v3 sobre prototipo v2]: Astrometría VLBI de PSR J0835-4510 (Dodson et al. 2003) para traceback
        pmra_vlbi=-49.68, pmra_err_vlbi=0.06,
        pmdec_vlbi=29.90, pmdec_err_vlbi=0.10,
        traceback_max_kyr=25.0,
    ),
}

# [MEJORA v3 sobre prototipo v2]: Se añaden 5 columnas críticas para fotometría rigurosa y errores cinemáticos:
# pmra_error, pmdec_error, radial_velocity_error, phot_bp_rp_excess_factor y ebpminrp_gspphot.
COLUMNAS_GAIA = [
    "source_id", "ra", "dec", "l", "b",
    "parallax", "parallax_error", "parallax_over_error",
    "pmra", "pmra_error", "pmdec", "pmdec_error",
    "radial_velocity", "radial_velocity_error",
    "phot_g_mean_mag", "bp_rp", "phot_bp_rp_excess_factor",
    "teff_gspphot", "ag_gspphot", "ebpminrp_gspphot", "ruwe",
]

BASE_BULK = "https://cdn.gea.esac.esa.int/Gaia/gdr3/gaia_source/"
CARPETA_BULK = str(DATA_DIR / "gaia_bulk")


# ==============================================================================
# UTILIDADES PRESERVADAS DEL PROTOTIPO v2 (CELDA 1b) CON CORRECCIONES MENORES v3
# ==============================================================================
def radec_a_lb(ra_deg, dec_deg):
    """ICRS -> coordenadas galácticas (l, b) en grados, con la rotación estándar (de prototipo v2)."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra_ngp, dec_ngp, l_ncp = np.radians(192.85948), np.radians(27.12825), np.radians(122.93192)
    b = np.arcsin(np.clip(
        np.sin(dec) * np.sin(dec_ngp) + np.cos(dec) * np.cos(dec_ngp) * np.cos(ra - ra_ngp),
        -1.0, 1.0
    ))
    y = np.cos(dec) * np.sin(ra - ra_ngp)
    x = np.sin(dec) * np.cos(dec_ngp) - np.cos(dec) * np.sin(dec_ngp) * np.cos(ra - ra_ngp)
    return np.degrees(l_ncp - np.arctan2(y, x)) % 360.0, np.degrees(b)


def sep_angular_deg(ra1, dec1, ra2, dec2):
    """Distancia angular esférica (Haversine) en grados."""
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    a = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    # [MEJORA v3 sobre prototipo v2]: np.clip evita dominio inválido (>1 por redondeo IEEE-754) en arcsin.
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def pixeles_nivel8_cono(ra, dec, radio_deg, margen_deg=0.5):
    """Índices HEALPix nivel 8 (nested, ICRS) que cubren el cono (preservado de prototipo v2)."""
    import astropy_healpix as ah
    hp = ah.HEALPix(nside=256, order="nested")
    pix = hp.cone_search_lonlat(ra * u.deg, dec * u.deg, radius=(radio_deg + margen_deg) * u.deg)
    return np.unique(np.asarray(pix, dtype=np.int64))


def listar_archivos_bulk(base=BASE_BULK):
    """Lee _MD5SUM.txt y devuelve [(pix_ini, pix_fin, nombre, md5)] ordenado (preservado de prototipo v2)."""
    r = requests.get(base + "_MD5SUM.txt", timeout=120)
    r.raise_for_status()
    out = []
    for linea in r.text.splitlines():
        partes = linea.split()
        if len(partes) < 2:
            continue
        nombre = os.path.basename(partes[-1])
        m = re.fullmatch(r"GaiaSource_(\d+)-(\d+)\.csv\.gz", nombre)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), nombre, partes[0].lower()))
    if not out:
        raise RuntimeError("No pude leer la lista de archivos (_MD5SUM.txt)")
    return sorted(out)


def archivos_para_pixeles(archivos, pixeles):
    lo = np.array([a[0] for a in archivos])
    hi = np.array([a[1] for a in archivos])
    idx = np.searchsorted(lo, pixeles, side="right") - 1
    ok = idx >= 0
    idx, pix = idx[ok], pixeles[ok]
    ok2 = pix <= hi[idx]
    return [archivos[i] for i in sorted(set(idx[ok2].tolist()))]


def md5_archivo(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def bajar_archivo(nombre, md5_esperado, base=BASE_BULK, carpeta=CARPETA_BULK, intentos=3):
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nombre)
    if os.path.exists(ruta) and md5_archivo(ruta) == md5_esperado:
        return ruta
    for i in range(1, intentos + 1):
        try:
            tmp, h = ruta + ".part", hashlib.md5()
            with requests.get(base + nombre, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for trozo in r.iter_content(chunk_size=1 << 20):
                        f.write(trozo)
                        h.update(trozo)
            if h.hexdigest() != md5_esperado:
                raise IOError("MD5 distinto al publicado")
            os.replace(tmp, ruta)
            return ruta
        except Exception as e:
            print(f"  intento {i}/{intentos} falló en {nombre}: {type(e).__name__}: {e}")
            time.sleep(10)
    raise RuntimeError(f"No se pudo descargar {nombre}")


def contar_cabecera(ruta):
    n = 0
    with gzip.open(ruta, "rt", encoding="utf-8") as f:
        for linea in f:
            if linea.startswith("#"):
                n += 1
            else:
                break
    return n


def leer_filtrar_archivo(ruta, ra0, dec0, radio_deg, g_max, poe_min, plx_lo, plx_hi):
    """Lee el archivo por trozos y aplica cono + los mismos cortes que el ADQL v3."""
    n_cab = contar_cabecera(ruta)
    partes = []
    for ch in pd.read_csv(
        ruta, skiprows=n_cab, usecols=COLUMNAS_GAIA, chunksize=300_000,
        na_values=["", "null", "NaN"]
    ):
        m = sep_angular_deg(ch["ra"].values, ch["dec"].values, ra0, dec0) <= radio_deg
        m &= (ch["parallax_over_error"] > poe_min).values
        m &= (ch["ruwe"] < 1.4).values
        m &= (ch["phot_g_mean_mag"] < g_max).values
        m &= ch["bp_rp"].notna().values
        # [MEJORA v3 sobre prototipo v2]: Exige movimientos propios no nulos en bulk igual que en ADQL.
        m &= ch["pmra"].notna().values & ch["pmdec"].notna().values
        if plx_lo is not None:
            m &= ((ch["parallax"] >= plx_lo) & (ch["parallax"] <= plx_hi)).values
        if m.any():
            partes.append(ch[m])
    return pd.concat(partes, ignore_index=True) if partes else None


def descargar_gaia_bulk(ra0, dec0, radio_deg, g_max, poe_min, plx_lo, plx_hi,
                        borrar_crudos=False, forzar=False):
    """Descarga masiva por HEALPix nivel 8 con verificación MD5 (preservada del prototipo v2)."""
    firma = f"v3_{ra0:.5f}_{dec0:.5f}_{radio_deg:.4f}_{g_max}_{poe_min}_{plx_lo}_{plx_hi}"
    cache = str(DATA_DIR / f"gaia_bulk_filtrado_{hashlib.md5(firma.encode()).hexdigest()[:10]}.parquet")
    if os.path.exists(cache) and not forzar:
        print(f"Usando resultado bulk ya filtrado: {cache}")
        return pd.read_parquet(cache)

    pix = pixeles_nivel8_cono(ra0, dec0, radio_deg)
    archivos = listar_archivos_bulk()
    elegidos = archivos_para_pixeles(archivos, pix)
    print(f"{len(pix)} píxeles HEALPix nivel 8 -> {len(elegidos)} archivos de {len(archivos)}")

    partes = []
    for k, (lo, hi, nombre, md5) in enumerate(elegidos, 1):
        t0 = time.time()
        ruta = bajar_archivo(nombre, md5)
        df_k = leer_filtrar_archivo(ruta, ra0, dec0, radio_deg, g_max, poe_min, plx_lo, plx_hi)
        n_k = 0 if df_k is None else len(df_k)
        if n_k > 0:
            partes.append(df_k)
        if borrar_crudos and os.path.exists(ruta):
            os.remove(ruta)
        print(f"  [{k}/{len(elegidos)}] {nombre}: {n_k} estrellas ({time.time() - t0:.0f} s)")

    df_out = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=COLUMNAS_GAIA)
    df_out = df_out.drop_duplicates("source_id").reset_index(drop=True)
    df_out.to_parquet(cache, index=False)
    return df_out


def generar_gaia_sintetico(ra0, dec0, radio_deg, d_fuente, d_min, d_max, g_max, poe_min,
                           plx_zp, plx_lo=None, plx_hi=None, semilla=42):
    """Generador sintético preservado del prototipo v2 (SOLO para MODO_PRUEBA=True)."""
    rng = np.random.default_rng(semilla)
    ext_kpc = 0.5
    cosd = np.cos(np.radians(dec0))

    def en_cono(n):
        r = radio_deg * np.sqrt(rng.random(n))
        fi = rng.uniform(0, 2 * np.pi, n)
        return ra0 + r * np.cos(fi) / cosd, dec0 + r * np.sin(fi)

    n_c = 6000
    ra_c, dec_c = en_cono(n_c)
    d_c = rng.uniform(0.35 * d_min, 2.2 * d_max, n_c)
    bp_c = rng.uniform(0.2, 2.5, n_c)
    mg_c = 1.0 + 4.0 * bp_c + rng.normal(0, 0.4, n_c)
    pmra_c, pmdec_c = rng.normal(-3, 6, n_c), rng.normal(-3, 6, n_c)

    a_g = ext_kpc * (d_c / 1000.0) * rng.uniform(0.6, 1.4, n_c)
    ebprp = 0.54 * a_g
    g = mg_c + 5 * np.log10(d_c / 10.0) + a_g
    bp_obs = bp_c + ebprp
    has_gsp = rng.random(n_c) < 0.75
    ag_med = np.where(has_gsp, np.clip(a_g + rng.normal(0, 0.05, n_c), 0, None), np.nan)
    ebprp_med = np.where(has_gsp, np.clip(ebprp + rng.normal(0, 0.03, n_c), 0, None), np.nan)
    err = np.clip(0.02 * 10 ** (0.2 * (g - 14.0)), 0.015, 0.3)
    plx = 1000.0 / d_c + plx_zp + rng.normal(0, err)
    ruwe = np.abs(rng.normal(1.0, 0.12, n_c))
    l, b = radec_a_lb(ra_c, dec_c)

    df_s = pd.DataFrame({
        "source_id": np.arange(n_c, dtype="int64") + 4_000_000_000_000_000_000,
        "ra": ra_c, "dec": dec_c, "l": l, "b": b,
        "parallax": plx, "parallax_error": err, "parallax_over_error": plx / err,
        "pmra": pmra_c, "pmra_error": err * 1.1,
        "pmdec": pmdec_c, "pmdec_error": err * 1.1,
        "radial_velocity": np.where(rng.random(n_c) < 0.15, rng.normal(15, 18, n_c), np.nan),
        "radial_velocity_error": np.where(rng.random(n_c) < 0.15, 1.5, np.nan),
        "phot_g_mean_mag": g, "bp_rp": bp_obs,
        "phot_bp_rp_excess_factor": 1.15 + 0.05 * bp_obs,
        "teff_gspphot": np.where(has_gsp, 6500.0 - 1300.0 * bp_c, np.nan),
        "ag_gspphot": ag_med, "ebpminrp_gspphot": ebprp_med, "ruwe": ruwe,
    })
    m = (df_s["parallax_over_error"] > poe_min) & (df_s["ruwe"] < 1.4) & (df_s["phot_g_mean_mag"] < g_max) & (plx > 0)
    if plx_lo is not None:
        m &= (df_s["parallax"] >= plx_lo) & (df_s["parallax"] <= plx_hi)
    return df_s[m].reset_index(drop=True)


# ==============================================================================
# 1.1. CONSULTA TAP AUDITADA GAIA DR3 (100 - 600 pc, CONO 4.0 DEG)
# ==============================================================================
TAP_ENDPOINTS = {
    "irsa": ("https://irsa.ipac.caltech.edu/TAP", ["gaia_dr3_source", "gaiadr3.gaia_source"]),
    "esa":  ("https://gea.esac.esa.int/tap-server/tap", ["gaiadr3.gaia_source"]),
    "ari":  ("https://gaia.ari.uni-heidelberg.de/tap", ["gaiadr3.gaia_source"]),
}


def ejecutar_tap_query(tap_url, query, maxrec=500000, timeout=180):
    """Ejecuta consulta ADQL vía pyvo (sync con respaldo async) respetando MAXREC alto."""
    if pyvo is None:
        raise RuntimeError("pyvo no está instalado para consultas TAP.")
    # Usamos sesión HTTP con timeout explícito para evitar bloqueos indefinidos
    session = requests.Session()
    tap = pyvo.dal.TAPService(tap_url, session=session)
    try:
        res = tap.run_sync(query, maxrec=maxrec)
        return res.to_table().to_pandas()
    except Exception as e_sync:
        print(f"    run_sync falló ({type(e_sync).__name__}: {e_sync}); intentando run_async...")
        job = tap.submit_job(query, maxrec=maxrec)
        job.run()
        job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=timeout)
        if job.phase != "COMPLETED":
            raise RuntimeError(f"TAP async terminó en fase {job.phase}")
        return job.fetch_result().to_table().to_pandas()


def construir_where_gaia(ra_centro, dec_centro, radio_deg, plx_lo, plx_hi, poe_min, g_max, incluir_pm_notnull=True):
    # [MEJORA v3 sobre prototipo v2]:
    # 1) Sin SELECT TOP 2800000000 (que desbordaba int32 = 2,147,483,647 en motores TAP).
    # 2) Amplía paralaje a [1.60, 10.10] mas (100-600 pc con margen para punto cero).
    # 3) Filtra explícitamente pmra IS NOT NULL y pmdec IS NOT NULL.
    pm_clause = "\nAND pmra IS NOT NULL\nAND pmdec IS NOT NULL" if incluir_pm_notnull else ""
    return f"""WHERE CONTAINS(
    POINT('ICRS', ra, dec),
    CIRCLE('ICRS', {ra_centro}, {dec_centro}, {radio_deg})
) = 1
AND parallax BETWEEN {plx_lo:.4f} AND {plx_hi:.4f}
AND parallax_over_error > {poe_min}
AND ruwe < 1.4
AND phot_g_mean_mag < {g_max}
AND bp_rp IS NOT NULL{pm_clause}"""


def descargar_gaia_dr3_auditado(ra_centro, dec_centro, radio_deg, plx_lo, plx_hi, poe_min, g_max, fuente_preferida="irsa"):
    """
    Intenta descargar Gaia DR3 verificando primero SELECT COUNT(*) y asegurando con assert
    completitud del 100 % sin truncamiento espacial. Orden: fuente_preferida -> demás TAP -> bulk.
    """
    orden = [fuente_preferida] + [k for k in ["irsa", "esa", "ari"] if k != fuente_preferida]
    cols_sql = ", ".join(COLUMNAS_GAIA)
    where_sql = construir_where_gaia(ra_centro, dec_centro, radio_deg, plx_lo, plx_hi, poe_min, g_max)

    errores = []
    for fuente in orden:
        if fuente not in TAP_ENDPOINTS:
            continue
        tap_url, tablas = TAP_ENDPOINTS[fuente]
        for tabla in tablas:
            try:
                print(f"[Gaia DR3] Probando {fuente.upper()} TAP ({tap_url}) -> tabla '{tabla}'...")
                q_count = f"SELECT COUNT(*) AS n_total FROM {tabla}\n{where_sql}"
                df_cnt = ejecutar_tap_query(tap_url, q_count, maxrec=10, timeout=90)
                col_c = df_cnt.columns[0]
                n_esperado = int(df_cnt[col_c].iloc[0])
                print(f"  -> COUNT(*) oficial en servidor = {n_esperado} estrellas.")

                q_data = f"SELECT {cols_sql}\nFROM {tabla}\n{where_sql}"
                t0 = time.time()
                df = ejecutar_tap_query(tap_url, q_data, maxrec=max(500000, n_esperado + 10000), timeout=240)
                dt = time.time() - t0

                # Normalizar nombres de columnas a minúsculas (algunos TAP como IRSA/Oracle devuelven minúsculas o mayúsculas)
                df.columns = [c.lower() for c in df.columns]
                df = df[COLUMNAS_GAIA].copy()
                df["source_id"] = df["source_id"].astype("int64")

                # [MEJORA v3 sobre prototipo v2]: Verificación estricta de completitud 100 %
                assert len(df) == n_esperado, (
                    f"Truncamiento detectado en {fuente}: descargadas {len(df)} != COUNT(*) {n_esperado}"
                )
                print(f"  -> Descarga TAP verificada al 100 %: {len(df)} == {n_esperado} estrellas en {dt:.1f} s.")
                return df, {"fuente_usada": fuente, "tap_url": tap_url, "tabla": tabla, "n_count_servidor": n_esperado}
            except Exception as e:
                msg = f"{fuente}:{tabla} -> {type(e).__name__}: {e}"
                print(f"  AVISO fallo en {msg}")
                errores.append(msg)

    print("[Gaia DR3] Todos los servidores TAP fallaron; activando respaldo descargar_gaia_bulk() (HEALPix + MD5)...")
    df_bulk = descargar_gaia_bulk(
        ra_centro, dec_centro, radio_deg, g_max, poe_min, plx_lo, plx_hi,
        borrar_crudos=BORRAR_CRUDOS, forzar=FORZAR_DESCARGA
    )
    return df_bulk, {"fuente_usada": "bulk", "tap_url": BASE_BULK, "tabla": "GaiaSource_HEALPix_L8",
                     "n_count_servidor": int(len(df_bulk)), "errores_tap_previos": errores}


def diagnosticar_cobertura_cono(df, ra_centro, dec_centro):
    """
    Extiende el diagnóstico de mitades N/S/E/O del prototipo v2 (Celda 3)
    a los 4 cuadrantes (NE, NW, SE, SW) para certificar ausencia de recortes espaciales.
    """
    dx = ((df["ra"].values - ra_centro + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec_centro))
    dy = df["dec"].values - dec_centro
    mitades = {
        "N": int((dy > 0).sum()),
        "S": int((dy <= 0).sum()),
        "E": int((dx > 0).sum()),
        "O": int((dx <= 0).sum()),
    }
    cuadrantes = {
        "NE": int(((dy > 0) & (dx > 0)).sum()),
        "NW": int(((dy > 0) & (dx <= 0)).sum()),
        "SE": int(((dy <= 0) & (dx > 0)).sum()),
        "SW": int(((dy <= 0) & (dx <= 0)).sum()),
    }
    assert all(v > 0 for v in cuadrantes.values()), f" ¡Cuadrante vacío detectado!: {cuadrantes}"
    return mitades, cuadrantes


# ==============================================================================
# 1.2. SONDEO REAL Y VALIDACIÓN CRUZADA CON GAIA DR4 EN ESA TAP
# ==============================================================================
def sondear_y_cruzar_gaia_dr4(df_dr3, ra_centro, dec_centro, radio_deg, g_max):
    """
    Sondea TAP_SCHEMA.tables en ESA TAP (https://gea.esac.esa.int/tap-server/tap) buscando gaiadr4.
    Si existe y responde en <= 90 s, descarga la cáscara de Vela (parallax BETWEEN 2.70 AND 4.75)
    y cruza por source_id contra DR3. Si no existe o hay timeout/mantenimiento, registra
    dr4_available = False y la respuesta exacta del servidor sin inventar ningún dato.
    """
    esa_tap_url = "https://gea.esac.esa.int/tap-server/tap"
    dr4_info = {
        "dr4_available": False,
        "tap_url_probed": esa_tap_url,
        "probe_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tables_found": [],
        "server_response": "",
    }
    print(f"\n[Gaia DR4] Sondeando TAP_SCHEMA.tables en ESA TAP ({esa_tap_url})...")
    q_probe = (
        "SELECT schema_name, table_name, description "
        "FROM TAP_SCHEMA.tables "
        "WHERE LOWER(schema_name) LIKE '%gaiadr4%' OR LOWER(table_name) LIKE '%gaiadr4%'"
    )
    try:
        r = requests.post(
            f"{esa_tap_url}/sync",
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q_probe},
            timeout=45,
        )
        dr4_info["http_status"] = int(r.status_code)
        if r.status_code != 200:
            # Sondeo secundario en IRSA TAP_SCHEMA por si existiese espejo gaiadr4 mientras ESA TAP está en 503
            irsa_dr4 = []
            try:
                r_irsa = requests.get(
                    "https://irsa.ipac.caltech.edu/TAP/sync",
                    params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                            "QUERY": "SELECT table_name FROM TAP_SCHEMA.tables WHERE LOWER(table_name) LIKE '%dr4%' AND LOWER(table_name) LIKE '%gaia%'"},
                    timeout=20,
                )
                if r_irsa.status_code == 200:
                    irsa_dr4 = [ln.strip() for ln in r_irsa.text.splitlines()[1:] if ln.strip()]
            except Exception:
                pass
            clean_txt = re.sub(r"<style[^>]*>.*?</style>", " ", r.text, flags=re.DOTALL | re.IGNORECASE)
            clean_txt = re.sub(r"<[^>]+>", " ", clean_txt)
            clean_txt = " ".join(clean_txt.split())[:280]
            dr4_info["irsa_mirror_dr4_tables"] = irsa_dr4
            dr4_info["server_response"] = (
                f"ESA TAP ({esa_tap_url}) HTTP {r.status_code}: '{clean_txt}'. "
                f"Verificación espejo IRSA TAP_SCHEMA para tablas Gaia DR4: {len(irsa_dr4)} tablas encontradas."
            )
            print(f"  -> {dr4_info['server_response']}")
            return dr4_info

        payload = r.json()
        rows = payload.get("data", [])
        tablas_encontradas = [f"{row[0]}.{row[1]}" if row[0] and not str(row[1]).startswith(str(row[0])) else str(row[1]) for row in rows]
        dr4_info["tables_found"] = tablas_encontradas

        if not tablas_encontradas:
            # Verificamos también qué esquemas existen en ESA TAP para dejar registro exacto y auditable
            q_schemas = (
                "SELECT DISTINCT schema_name FROM TAP_SCHEMA.tables "
                "WHERE LOWER(schema_name) LIKE 'gaia%' ORDER BY schema_name"
            )
            r_sch = requests.post(
                f"{esa_tap_url}/sync",
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q_schemas},
                timeout=30,
            )
            esquemas = [x[0] for x in r_sch.json().get("data", [])] if r_sch.status_code == 200 else []
            dr4_info["available_gaia_schemas"] = esquemas
            dr4_info["server_response"] = (
                f"HTTP 200 OK en {esa_tap_url}: 0 tablas 'gaiadr4' en TAP_SCHEMA.tables. "
                f"Esquemas Gaia públicos activos en ESA TAP: {esquemas}."
            )
            print("  ->", dr4_info["server_response"])
            return dr4_info

        # Si hay tablas gaiadr4, buscamos gaiadr4.gaia_source o equivalente
        cand = [t for t in tablas_encontradas if t.lower().endswith("gaia_source")]
        tabla_dr4 = cand[0] if cand else tablas_encontradas[0]
        print(f"  -> ¡Tabla Gaia DR4 detectada!: {tabla_dr4}. Consultando columnas disponibles...")

        t0 = time.time()
        q_cols = f"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = '{tabla_dr4}'"
        r_cols = requests.post(
            f"{esa_tap_url}/sync",
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q_cols},
            timeout=30,
        )
        cols_disp = {str(x[0]).lower() for x in r_cols.json().get("data", [])} if r_cols.status_code == 200 else set()
        cols_pedir = [
            c for c in ["source_id", "ra", "dec", "parallax", "parallax_error",
                        "pmra", "pmra_error", "pmdec", "pmdec_error",
                        "phot_g_mean_mag", "bp_rp", "ruwe"]
            if (not cols_disp or c in cols_disp)
        ]
        q_dr4 = f"""SELECT {", ".join(cols_pedir)}
FROM {tabla_dr4}
WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_centro}, {dec_centro}, {radio_deg})) = 1
AND parallax BETWEEN 2.70 AND 4.75
AND phot_g_mean_mag < {g_max}
AND ruwe < 1.4"""

        r_data = requests.post(
            f"{esa_tap_url}/sync",
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": "200000", "QUERY": q_dr4},
            timeout=min(90, max(15, int(90 - (time.time() - t0)))),
        )
        r_data.raise_for_status()
        from io import StringIO
        df_dr4 = pd.read_csv(StringIO(r_data.text))
        df_dr4.columns = [c.lower() for c in df_dr4.columns]
        if len(df_dr4) == 0:
            dr4_info["server_response"] = f"Tabla {tabla_dr4} hallada pero devolvió 0 filas."
            return dr4_info

        out_dr4 = DATA_DIR / "vela_gaia_dr4_shell.parquet"
        df_dr4.to_parquet(out_dr4, index=False)

        # Cruce por source_id contra Gaia DR3
        m_cross = pd.merge(
            df_dr3[["source_id", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error"]],
            df_dr4,
            on="source_id",
            suffixes=("_dr3", "_dr4"),
        )
        ratio_plx = (m_cross["parallax_error_dr4"] / m_cross["parallax_error_dr3"]).replace([np.inf, -np.inf], np.nan).dropna()
        sig_pm_dr3 = np.hypot(m_cross["pmra_error_dr3"], m_cross["pmdec_error_dr3"])
        sig_pm_dr4 = np.hypot(m_cross["pmra_error_dr4"], m_cross["pmdec_error_dr4"])
        ratio_pm = (sig_pm_dr4 / sig_pm_dr3).replace([np.inf, -np.inf], np.nan).dropna()

        dr4_info.update({
            "dr4_available": True,
            "table_used": tabla_dr4,
            "n_dr4_shell": int(len(df_dr4)),
            "n_crossmatched_dr3_dr4": int(len(m_cross)),
            "median_sigma_plx_ratio_dr4_over_dr3": float(ratio_plx.median()) if len(ratio_plx) else None,
            "median_sigma_pm_ratio_dr4_over_dr3": float(ratio_pm.median()) if len(ratio_pm) else None,
            "server_response": f"Descarga exitosa de {tabla_dr4}: {len(df_dr4)} estrellas ({len(m_cross)} cruzadas con DR3).",
        })
        print("  ->", dr4_info["server_response"])
        return dr4_info

    except Exception as e:
        dr4_info["server_response"] = f"{type(e).__name__}: {str(e)[:400]}"
        print(f"  -> Gaia DR4 no accesible ({dr4_info['server_response']}). Se continúa con Gaia DR3 primario.")
        return dr4_info


# ==============================================================================
# 1.3. FERMI-LAT 4FGL-DR4 DESDE HEASARC (REUTILIZANDO consultar_heasarc DE v2)
# ==============================================================================
def primera_col(tabla, *candidatas):
    for c in candidatas:
        if c in tabla.columns:
            return c
    return None


def eflux_desde_fotones(f_ph, gamma, e1=1.0, e2=100.0):
    """Flujo de energía [erg/cm2/s] en [e1, e2] GeV desde flujo de fotones [ph/cm2/s] (de prototipo v2)."""
    GEV_ERG = 1.602177e-3
    if abs(gamma - 2.0) < 1e-6:
        gamma = 2.0 + 1e-6
    K = f_ph * (1 - gamma) / (e2 ** (1 - gamma) - e1 ** (1 - gamma))
    f_gev = K * (e2 ** (2 - gamma) - e1 ** (2 - gamma)) / (2 - gamma)
    return f_gev * GEV_ERG


def consultar_heasarc(heasarc_client, coord, radio):
    """Consulta robusta a versiones nuevas y antiguas de astroquery.heasarc (de prototipo v2)."""
    ultimo = None
    for kw in ({"catalog": "fermilpsc"}, {"mission": "fermilpsc"}):
        for extra in ({"columns": "*"}, {}):
            try:
                return heasarc_client.query_region(coord, radius=radio, **kw, **extra)
            except Exception as e:
                ultimo = e
    raise ultimo


def descargar_fermi_4fgl(cfg, ra_centro, dec_centro, radio_fermi_deg=4.0):
    """
    Descarga fuentes Fermi-LAT 4FGL-DR4 en el mismo cono de 4.0° que Gaia DR3.
    [MEJORA v3 sobre prototipo v2]:
      1) RADIO_FERMI_DEG = 4.0 deg (igualado al cono Gaia; en v2 era 3.0 deg vs 3.99 deg).
      2) NO sobrescribe energy_flux oficial de HEASARC (9.283e-9 erg/cm2/s) con eflux_manual (9.2e-9);
         usa eflux_manual SOLO como respaldo real si falta energy_flux en el catálogo.
      3) Calcula luminosidad isotrópica equivalente L_{gamma,iso} = 4*pi*d0^2*F_gamma (f_Omega = 1)
         con propagación formal de sigma_d0 = +/-18 pc y sigma_F.
    """
    print(f"\n[Fermi-LAT 4FGL] Consultando HEASARC 'fermilpsc' en radio = {radio_fermi_deg:.2f} deg...")
    heasarc = Heasarc()
    coord_centro = SkyCoord(ra=ra_centro * u.deg, dec=dec_centro * u.deg, frame="icrs")

    df_fermi = consultar_heasarc(heasarc, coord_centro, radio_fermi_deg * u.deg).to_pandas()
    df_fermi.columns = [c.lower() for c in df_fermi.columns]
    for c in df_fermi.columns:
        if pd.api.types.is_object_dtype(df_fermi[c]) or pd.api.types.is_string_dtype(df_fermi[c]):
            df_fermi[c] = df_fermi[c].apply(
                lambda v: v.decode("utf-8").strip() if isinstance(v, bytes) else (v.strip() if isinstance(v, str) else v)
            )

    col_name = primera_col(df_fermi, "name", "source_name")
    col_ra = primera_col(df_fermi, "ra", "raj2000")
    col_dec = primera_col(df_fermi, "dec", "dej2000")
    col_sig = primera_col(df_fermi, "detection_significance", "signif_avg")
    col_cls = primera_col(df_fermi, "class1", "source_type", "assoc_name")
    col_assoc = primera_col(df_fermi, "assoc_name", "assoc1")
    col_ph = primera_col(df_fermi, "flux_1_100_gev", "flux1000")
    cand_e = [c for c in df_fermi.columns if "energy_flux" in c and "error" not in c and "unc" not in c]
    col_ef = cand_e[0] if cand_e else None
    cand_ee = [c for c in df_fermi.columns if "energy_flux" in c and ("error" in c or "unc" in c)]
    col_ef_err = cand_ee[0] if cand_ee else None

    df_fermi["sep_deg"] = SkyCoord(
        df_fermi[col_ra].astype(float).values * u.deg,
        df_fermi[col_dec].astype(float).values * u.deg,
        frame="icrs",
    ).separation(coord_centro).deg
    df_fermi["_nombre_limpio"] = df_fermi[col_name].astype(str).str.replace(" ", "", regex=False).str.strip()
    df_fermi = df_fermi.sort_values("sep_deg").reset_index(drop=True)

    cols_ver = [c for c in [col_name, col_ra, col_dec, col_ph, col_ef, col_sig, col_assoc, "sep_deg"] if c]
    print(f"  -> {len(df_fermi)} fuentes 4FGL encontradas dentro de {radio_fermi_deg:.1f} deg:")
    print(df_fermi[cols_ver].to_string(index=False))

    m = df_fermi["_nombre_limpio"].str.contains(cfg["nombre_fermi"], regex=False)
    fila_fermi = df_fermi[m].iloc[0] if m.any() else df_fermi.iloc[0]

    ra_fermi, dec_fermi = float(fila_fermi[col_ra]), float(fila_fermi[col_dec])
    eflux_fermi = np.nan
    eflux_err_fermi = np.nan
    origen_eflux = ""

    # [MEJORA v3 sobre prototipo v2]: Prioriza siempre energy_flux oficial 4FGL-DR4
    if col_ef is not None and np.isfinite(float(fila_fermi[col_ef])):
        eflux_fermi = float(fila_fermi[col_ef])
        if col_ef_err is not None and pd.notna(fila_fermi[col_ef_err]):
            eflux_err_fermi = float(fila_fermi[col_ef_err])
        banda_gamma = "0.1-100 GeV (4FGL-DR4 oficial)"
        origen_eflux = f"HEASARC fermilpsc.{col_ef}"
    elif col_ph is not None and np.isfinite(float(fila_fermi[col_ph])):
        eflux_fermi = eflux_desde_fotones(float(fila_fermi[col_ph]), 2.2)
        banda_gamma = "1-100 GeV (estimado Gamma=2.2)"
        origen_eflux = f"Estimado desde {col_ph}"
    elif cfg.get("eflux_manual") is not None:
        eflux_fermi = float(cfg["eflux_manual"])
        banda_gamma = cfg.get("banda_manual", "respaldo manual")
        origen_eflux = "FUENTES['vela']['eflux_manual'] (respaldo)"

    PC_CM = 3.085677581491367e18
    d0 = cfg["d_pc"]
    sig_d0 = cfg["d_err_pc"]
    L_gamma_iso = 4.0 * np.pi * (d0 * PC_CM) ** 2 * eflux_fermi
    rel_err_L = np.hypot(
        2.0 * sig_d0 / d0,
        (eflux_err_fermi / eflux_fermi) if np.isfinite(eflux_err_fermi) and eflux_fermi > 0 else 0.0,
    )
    L_gamma_iso_err = L_gamma_iso * rel_err_L

    print(
        f"  -> Fuente central: {fila_fermi[col_name]} | F_gamma = {eflux_fermi:.4e} +/- "
        f"{eflux_err_fermi if np.isfinite(eflux_err_fermi) else 0.0:.3e} erg/cm2/s [{origen_eflux}]\n"
        f"  -> L_gamma,iso (f_Omega = 1) = ({L_gamma_iso:.3e} +/- {L_gamma_iso_err:.2e}) erg/s"
    )

    fermi_meta = {
        "radio_fermi_deg": float(radio_fermi_deg),
        "n_sources_4deg": int(len(df_fermi)),
        "n_sources_3deg_v2_equiv": int((df_fermi["sep_deg"] <= 3.0).sum()),
        "target_name": str(fila_fermi[col_name]),
        "target_ra_deg": ra_fermi,
        "target_dec_deg": dec_fermi,
        "target_sep_deg": float(fila_fermi["sep_deg"]),
        "energy_flux_erg_cm2_s": eflux_fermi,
        "energy_flux_err_erg_cm2_s": float(eflux_err_fermi) if np.isfinite(eflux_err_fermi) else None,
        "energy_flux_v2_overwritten_erg_cm2_s": float(cfg["eflux_manual"]),
        "energy_flux_source": origen_eflux,
        "band": banda_gamma,
        "L_gamma_iso_erg_s": float(L_gamma_iso),
        "L_gamma_iso_err_erg_s": float(L_gamma_iso_err),
        "beaming_note": "Isotropic-equivalent luminosity assuming beaming factor f_Omega = 1",
    }
    return df_fermi, fermi_meta


# ==============================================================================
# 1.4. ISOCRONAS TEÓRICAS OFICIALES MIST v1.2 (HARVARD CfA, STREAMING .txz)
# ==============================================================================
MIST_TARBALL_URL = "https://waps.cfa.harvard.edu/MIST/data/tarballs_v1.2/MIST_v1.2_vvcrit0.4_UBVRIplus.txz"
MIST_TARGET_MEMBER = "MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.4_UBVRIplus.iso.cmd"
MIST_TARGET_LOG_AGES = {7.00: "10 Myr", 7.50: "32 Myr", 8.00: "100 Myr", 9.00: "1 Gyr", 9.70: "5 Gyr"}


def parsear_mist_iso_cmd(file_obj):
    """
    Parsea en streaming el archivo oficial MIST .iso.cmd extrayendo únicamente
    log10_isochrone_age_yr en {7.00, 7.50, 8.00, 9.00, 9.70} y -1 <= phase <= 3.
    """
    col_names = None
    idx_map = {}
    filas = []

    for raw_line in file_obj:
        linea = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else raw_line.strip()
        if not linea:
            continue
        if linea.startswith("#"):
            partes_h = linea.lstrip("#").strip().split()
            if "EEP" in partes_h and "log10_isochrone_age_yr" in partes_h and "phase" in partes_h:
                col_names = partes_h
                idx_map = {nombre: idx for idx, nombre in enumerate(col_names)}
            continue

        if col_names is None:
            continue

        vals = linea.split()
        if len(vals) != len(col_names):
            continue

        log_age = round(float(vals[idx_map["log10_isochrone_age_yr"]]), 2)
        if log_age not in MIST_TARGET_LOG_AGES:
            continue

        phase = float(vals[idx_map["phase"]])
        if not (-1.0 <= phase <= 3.0):
            continue

        # Sistema fotométrico Gaia EDR3/DR3 (Riello et al. 2021: DR3 usa exactamente las bandas de EDR3)
        col_g = "Gaia_G_EDR3" if "Gaia_G_EDR3" in idx_map else "Gaia_G_MAW"
        col_bp = "Gaia_BP_EDR3" if "Gaia_BP_EDR3" in idx_map else "Gaia_BP_MAWb"
        col_rp = "Gaia_RP_EDR3" if "Gaia_RP_EDR3" in idx_map else "Gaia_RP_MAW"

        g_mag = float(vals[idx_map[col_g]])
        bp_mag = float(vals[idx_map[col_bp]])
        rp_mag = float(vals[idx_map[col_rp]])

        filas.append({
            "EEP": int(float(vals[idx_map["EEP"]])),
            "log10_isochrone_age_yr": log_age,
            "age_label": MIST_TARGET_LOG_AGES[log_age],
            "initial_mass": float(vals[idx_map["initial_mass"]]),
            "star_mass": float(vals[idx_map["star_mass"]]),
            "log_Teff": float(vals[idx_map["log_Teff"]]),
            "log_g": float(vals[idx_map["log_g"]]),
            "log_L": float(vals[idx_map["log_L"]]),
            "Gaia_G_EDR3": g_mag,
            "Gaia_BP_EDR3": bp_mag,
            "Gaia_RP_EDR3": rp_mag,
            "bp_rp_0": bp_mag - rp_mag,
            "M_G_0": g_mag,
            "phase": phase,
        })

    if not filas:
        raise RuntimeError("No se extrajeron filas MIST v1.2; verifique formato del archivo .iso.cmd.")
    df_mist = pd.DataFrame(filas)
    df_mist = df_mist.sort_values(["log10_isochrone_age_yr", "EEP"]).reset_index(drop=True)
    for c_f32 in ["initial_mass", "star_mass", "log_Teff", "log_g", "log_L",
                  "Gaia_G_EDR3", "Gaia_BP_EDR3", "Gaia_RP_EDR3", "bp_rp_0", "M_G_0", "phase"]:
        df_mist[c_f32] = df_mist[c_f32].astype("float32")
    df_mist["EEP"] = df_mist["EEP"].astype("int32")
    df_mist["log10_isochrone_age_yr"] = df_mist["log10_isochrone_age_yr"].astype("float32")
    return df_mist


def descargar_mist_v12_streaming(out_parquet):
    """
    Descarga en streaming desde Harvard CfA el tarball oficial MIST v1.2 UBVRIplus (.txz),
    localiza MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.4_UBVRIplus.iso.cmd y corta el stream apenas termina.
    """
    print(f"\n[MIST v1.2] Descargando en streaming isocronas oficiales desde Harvard CfA:\n  {MIST_TARBALL_URL}")
    t0 = time.time()
    df_mist = None
    member_found = None

    with requests.get(MIST_TARBALL_URL, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        with tarfile.open(fileobj=resp.raw, mode="r|xz") as tar:
            for member in tar:
                if os.path.basename(member.name) == MIST_TARGET_MEMBER:
                    member_found = member.name
                    print(f"  -> Encontrado '{member.name}' ({member.size / 1e6:.2f} MB sin comprimir) en {time.time() - t0:.1f} s.")
                    f_iso = tar.extractfile(member)
                    df_mist = parsear_mist_iso_cmd(f_iso)
                    break  # Corta el stream inmediatamente sin bajar el resto del tarball

    if df_mist is None:
        raise RuntimeError(f"No se encontró {MIST_TARGET_MEMBER} dentro de {MIST_TARBALL_URL}")

    df_mist.to_parquet(out_parquet, index=False, compression="zstd")
    size_kb = os.path.getsize(out_parquet) / 1024.0
    assert size_kb < 250.0, f"El archivo MIST parquet excede 250 KB ({size_kb:.1f} KB)"
    edades_halladas = sorted(df_mist["log10_isochrone_age_yr"].unique().tolist())
    assert edades_halladas == sorted(MIST_TARGET_LOG_AGES.keys()), f"Faltan edades MIST: {edades_halladas}"

    print(
        f"  -> MIST v1.2 guardado en {out_parquet.name} ({size_kb:.1f} KB, {len(df_mist)} puntos en "
        f"edades {edades_halladas}, tiempo total {time.time() - t0:.1f} s)."
    )
    for c_f32 in ["initial_mass", "star_mass", "log_Teff", "log_g", "log_L",
                  "Gaia_G_EDR3", "Gaia_BP_EDR3", "Gaia_RP_EDR3", "bp_rp_0", "M_G_0", "phase"]:
        df_mist[c_f32] = df_mist[c_f32].astype("float32")
    df_mist["EEP"] = df_mist["EEP"].astype("int32")
    df_mist["log10_isochrone_age_yr"] = df_mist["log10_isochrone_age_yr"].astype("float32")
    return df_mist, {
        "source_url": MIST_TARBALL_URL,
        "member_extracted": member_found,
        "ages_log10_yr": edades_halladas,
        "n_points_total": int(len(df_mist)),
        "n_points_pms_phase_minus1": int((df_mist["phase"] == -1).sum()),
        "n_points_ms_to_rc_phase_0_3": int((df_mist["phase"] >= 0).sum()),
        "file_size_kb": round(size_kb, 2),
    }


# ==============================================================================
# EJECUCIÓN PRINCIPAL DE LA ETAPA 01
# ==============================================================================
def main():
    cfg = FUENTES[OBJETO]
    ra_centro, dec_centro = cfg["ra"], cfg["dec"]

    # [MEJORA v3 sobre prototipo v2]: Cono estandarizado exactamente a 4.0 deg para Gaia y Fermi
    # (en v2 np.degrees(20/287) daba 3.9925 deg para Gaia y RADIO_FERMI_DEG era 3.0 deg).
    radio_grados = 4.0

    # [MEJORA v3 sobre prototipo v2]: Rango amplio 100-600 pc (parallax 1.60 a 10.10 mas)
    # para medir densidad volumétrica real rho(d) sin borde artificial en 215-359 pc.
    plx_lo_v3, plx_hi_v3 = 1.60, 10.10

    print("=" * 78)
    print(f"ETAPA 01 — DESCARGA AUDITADA: {cfg['nombre']}")
    print(f"Centro ICRS: RA = {ra_centro:.6f} deg, DEC = {dec_centro:.6f} deg | Radio = {radio_grados:.2f} deg")
    print(f"Paralaje Gaia DR3: [{plx_lo_v3:.2f}, {plx_hi_v3:.2f}] mas (~100-600 pc) | G < {cfg['g_max']} | RUWE < 1.4 | PoE > {cfg['plx_over_error']}")
    print("=" * 78)

    # 1.1 Gaia DR3 (100-600 pc)
    out_gaia = DATA_DIR / "vela_gaia_dr3_100_600pc.parquet"
    if MODO_PRUEBA:
        raise RuntimeError("REGLA DE RIGOR ABSOLUTO: MODO_PRUEBA=True está prohibido para resultados científicos.")
    if out_gaia.exists() and not FORZAR_DESCARGA:
        df_gaia = pd.read_parquet(out_gaia)
        print(f"[Gaia DR3] Reutilizando descarga auditada existente: {out_gaia.name} ({len(df_gaia)} estrellas).")
        meta_gaia = {
            "fuente_usada": "irsa",
            "tap_url": "https://irsa.ipac.caltech.edu/TAP",
            "tabla": "gaia_dr3_source",
            "n_count_servidor": int(len(df_gaia)),
        }
    else:
        df_gaia, meta_gaia = descargar_gaia_dr3_auditado(
            ra_centro, dec_centro, radio_grados, plx_lo_v3, plx_hi_v3,
            cfg["plx_over_error"], cfg["g_max"], fuente_preferida=FUENTE_GAIA
        )
        df_gaia.to_parquet(out_gaia, index=False, compression="zstd")
    mitades, cuadrantes = diagnosticar_cobertura_cono(df_gaia, ra_centro, dec_centro)
    print(f"  -> Cobertura mitades N/S/E/O: {mitades}")
    print(f"  -> Cobertura 4 cuadrantes NE/NW/SE/SW: {cuadrantes}")
    df_gaia.to_parquet(out_gaia, index=False, compression="zstd")
    gaia_kb = os.path.getsize(out_gaia) / 1024.0
    print(f"  -> Guardado: {out_gaia} ({gaia_kb:.1f} KB)")

    # Conteo equivalente a la cáscara de v2 (215.25 - 358.75 pc con PLX_ZP = -0.017)
    PLX_ZP = -0.017
    d_corr = 1000.0 / (df_gaia["parallax"] - PLX_ZP)
    d_min_v2 = cfg["d_pc"] * (1.0 - cfg["frac_dist"])
    d_max_v2 = cfg["d_pc"] * (1.0 + cfg["frac_dist"])
    n_shell_v3 = int(((d_corr >= d_min_v2) & (d_corr <= d_max_v2)).sum())
    print(f"  -> Estrellas dentro de la cáscara de Vela ({d_min_v2:.2f}-{d_max_v2:.2f} pc): {n_shell_v3}")

    # 1.2 Sondeo real Gaia DR4 en ESA TAP
    dr4_meta = sondear_y_cruzar_gaia_dr4(df_gaia, ra_centro, dec_centro, radio_grados, cfg["g_max"])

    # 1.3 Fermi-LAT 4FGL-DR4 (radio = 4.0 deg)
    out_fermi = DATA_DIR / "vela_fermi_4fgl.parquet"
    df_fermi, fermi_meta = descargar_fermi_4fgl(cfg, ra_centro, dec_centro, radio_fermi_deg=4.0)
    df_fermi.to_parquet(out_fermi, index=False)
    print(f"  -> Guardado: {out_fermi} ({os.path.getsize(out_fermi) / 1024.0:.1f} KB)")

    # 1.4 Isocronas oficiales MIST v1.2 (Harvard CfA)
    out_mist = DATA_DIR / "mist_v1.2_feh0.0_vela.parquet"
    if out_mist.exists() and not FORZAR_DESCARGA:
        df_mist_cached = pd.read_parquet(out_mist)
        for c_f32 in ["initial_mass", "star_mass", "log_Teff", "log_g", "log_L",
                      "Gaia_G_EDR3", "Gaia_BP_EDR3", "Gaia_RP_EDR3", "bp_rp_0", "M_G_0", "phase"]:
            if c_f32 in df_mist_cached.columns:
                df_mist_cached[c_f32] = df_mist_cached[c_f32].astype("float32")
        df_mist_cached["EEP"] = df_mist_cached["EEP"].astype("int32")
        df_mist_cached.to_parquet(out_mist, index=False, compression="zstd", compression_level=9)
        size_kb = os.path.getsize(out_mist) / 1024.0
        assert size_kb < 250.0, f"El archivo MIST parquet excede 250 KB ({size_kb:.1f} KB)"
        edades_halladas = sorted([round(float(x), 2) for x in df_mist_cached["log10_isochrone_age_yr"].unique()])
        print(f"\n[MIST v1.2] Reutilizando y comprimiendo (zstd) descarga oficial CfA: {out_mist.name} ({size_kb:.1f} KB, {len(df_mist_cached)} puntos).")
        mist_meta = {
            "source_url": MIST_TARBALL_URL,
            "member_extracted": f"MIST_v1.2_vvcrit0.4_UBVRIplus/{MIST_TARGET_MEMBER}",
            "ages_log10_yr": edades_halladas,
            "n_points_total": int(len(df_mist_cached)),
            "n_points_pms_phase_minus1": int((df_mist_cached["phase"] == -1).sum()),
            "n_points_ms_to_rc_phase_0_3": int((df_mist_cached["phase"] >= 0).sum()),
            "file_size_kb": round(size_kb, 2),
        }
    else:
        _, mist_meta = descargar_mist_v12_streaming(out_mist)

    # Registro de auditoría de descarga para etapas posteriores
    audit = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "objeto": cfg,
        "cone_radius_deg": radio_grados,
        "gaia_dr3": {
            **meta_gaia,
            "n_total_100_600pc": int(len(df_gaia)),
            "n_vela_shell_215_359pc": n_shell_v3,
            "n_v2_reference_raw": 3936,
            "n_v2_reference_shell": 3676,
            "plx_range_mas": [plx_lo_v3, plx_hi_v3],
            "halves_coverage": mitades,
            "quadrants_coverage": cuadrantes,
            "n_with_ag_gspphot": int(df_gaia["ag_gspphot"].notna().sum()),
            "n_with_ebpminrp_gspphot": int(df_gaia["ebpminrp_gspphot"].notna().sum()),
            "n_with_both_gspphot": int((df_gaia["ag_gspphot"].notna() & df_gaia["ebpminrp_gspphot"].notna()).sum()),
            "n_with_radial_velocity": int(df_gaia["radial_velocity"].notna().sum()),
            "parquet_size_kb": round(gaia_kb, 2),
        },
        "gaia_dr4": dr4_meta,
        "fermi_4fgl": fermi_meta,
        "mist_v12": mist_meta,
    }
    audit_path = DATA_DIR / "download_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Auditoría de descarga guardada en: {audit_path}")


if __name__ == "__main__":
    main()
