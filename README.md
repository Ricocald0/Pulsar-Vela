# Statistical Characterization of Stellar Population in the Vela Pulsar Neighborhood in Gamma-Ray Source Environments

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BayronValle/espace2027-vela-pulsar/blob/main/VELA_eSPACE2027_validacion.ipynb)

**Authors:** José García (Universidad Técnica de Manabí, UTM), Bayron Antonio Valle Jumbo (ESPOCH), Mauro Rodriguez (UTM), Ernesto Camacho (Pontificia Universidad Católica de Chile, PUC Chile)

---

## Overview

Reproducible astrophysics validation package (Version 3 — IOP Publishing standard) characterizing the 3D stellar tomography, evolutionary age composition, 5D Galactic phase-space kinematics, Monte Carlo $\gamma$-ray irradiation, and VLBI kinematic traceback around the **Vela Pulsar (`PSR J0835-4510`, $d_0 = 287.0 \pm 18.0\text{ pc}$)** within a $4.0^\circ$ cone covering **4FGL J0835.3-4510**, **Vela X (`4FGL J0834.3-4542e`)**, and **SNR G263.9-03.3**.

### Key Audited Findings
- **100% Verified Gaia DR3 Sample (`100–600 pc`, $r \le 4.0^\circ$):** `18,557` stars (`3,686` inside the `215–359 pc` Vela shell), symmetric across all four sky quadrants (`NE`, `NW`, `SE`, `SW`).
- **Official Extinction & MIST v1.2 Evolutionary Decomposition:** Uses official `ebpminrp_gspphot` reddenings and 5 solar-metallicity MIST v1.2 isochrones (`10 Myr` to `5 Gyr` including PMS tracks), identifying `17` OB candidates (`10` GSP-Phot clean + `7` 3D-recovered lacking GSP-Phot), `27` Early-A stars, and `44` young PMS candidates while quantifying the $+0.42\text{ mag}$ K/M-dwarf GSP-Phot $T_{\text{eff}}\text{--}A_G$ bias.
- **5D Galactic Phase-Space Clustering:** Eliminates the 51.8% Galactic disk percolation of uncalibrated tangent-plane DBSCAN by transforming to $(X, Y, Z, v_l, v_b)$ with `RobustScaler`, HDBSCAN, and *k-distance* calibration, cross-matched against Hunt & Reffert (2023) and Cantat-Gaudin et al. (2020).
- **Monte Carlo $\gamma$-Ray Irradiation ($N = 10^4$) & VLBI Traceback ($0\text{--}25\text{ kyr}$):** Incorporates $\sigma_{d,\text{PSR}} = \pm 18\text{ pc}$ with official Fermi-LAT 4FGL-DR4 fluxes (`25` sources in $4.0^\circ$; $F_\gamma = 9.283e-09\text{ erg cm}^{-2}\text{ s}^{-1}$), yielding posterior $\tilde{r}_{3D} = 12.5\text{ pc}$ ($F_{\gamma,\text{iso,P95}} < 1.98e-04\text{ erg cm}^{-2}\text{ s}^{-1}$) for the closest star and confirming `0` unbound luminous runaway companions down to $G < 17.0\text{ mag}$.

---

## Repository Contents (`data/` total: `1.88 MB` < 15 MB)

- `VELA_eSPACE2027_validacion.ipynb` — Self-contained validation notebook executable in 1 click on Google Colab (`USAR_DATOS_CACHEADOS = True` loads cached parquets from GitHub; set `USAR_DATOS_CACHEADOS = False` to re-query IRSA/ESA TAP, HEASARC, and Harvard CfA MIST live).
- `data/vela_gaia_dr3_100_600pc.parquet` — Audited Gaia DR3 cone (`100–600 pc`, $r \le 4.0^\circ$, 21 astrometric/photometric columns).
- `data/vela_fermi_4fgl.parquet` — Fermi-LAT 4FGL-DR4 sources within $4.0^\circ$ from HEASARC (`fermilpsc`).
- `data/mist_v1.2_feh0.0_vela.parquet` — Official MIST v1.2 solar-metallicity isochrones (`10, 32, 100 Myr, 1, 5 Gyr`, $-1 \le \text{phase} \le 3$).
- `data/vela_vizier_known_clusters.parquet` — Published open clusters within $4.5^\circ$ from Hunt & Reffert (2023) and Cantat-Gaudin et al. (2020).

---

## Summary of Improvements (Prototype v2 → Version v3)

1. **ADQL & Spatial Completeness:** Removed 32-bit overflowing `TOP 2800000000`, added `SELECT COUNT(*)` verification, expanded radial coverage to `100–600 pc`, and unified Gaia/Fermi cones at `4.00°`.
2. **Photometry & Volumetric Density:** Replaced `ag_gspphot.fillna(0)` and `0.55 * A_G` with official `ebpminrp_gspphot`, coherent $(G_{BP}-G_{RP})_0$ vs $M_{G,0}$ axes, official MIST v1.2 tracks, and Malmquist-free volumetric density $\rho(d)$.
3. **5D Kinematics:** Replaced tangent-plane coordinates, angular proper motions, and `StandardScaler` (`eps=0.65`) with 3D Galactic Cartesian coordinates, linear tangential velocities $(v_l, v_b)$, `RobustScaler`, and HDBSCAN / *k-distance* calibration.
4. **Probabilistic Gamma Flux & VLBI Traceback:** Replaced static point-distance $1/r^2$ estimates with $10^4$-trial Monte Carlo propagation of $\pm 18\text{ pc}$ VLBI uncertainty and $5,000$-trial VLBI traceback ($0\text{--}25\text{ kyr}$).
