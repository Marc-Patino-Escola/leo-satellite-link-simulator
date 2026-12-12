# LEO Satellite Link Simulator

> **Status:** Work in Progress (Active development)

A Python-based simulator for Low Earth Orbit (LEO) satellite communications, modeling real satellite passes over the Universitat Autònoma de Barcelona (UAB), Doppler shift, S-band link budget, and QPSK BER performance using public CelesTrak TLE data and SGP4 propagation.

## Project Roadmap

- [x] **Orbit & Pass Detection:** Load live ISS TLE data from CelesTrak and detect passes over UAB (10° elevation mask).
- [x] **Pass Geometry & Doppler:** Compute slant range, elevation, azimuth, radial velocity, and Doppler shift at 2.2 GHz.
- [x] **S-Band Link Budget:** Compute FSPL, $C/N_0$, $E_b/N_0$, and link margin across the pass, validated with `pytest` unit tests.
- [ ] **QPSK BER & Capacity:** Estimate theoretical BER and usable downlink data volume per pass.
- [ ] **Sensitivity Analysis:** Evaluate trade-offs across frequency bands, EIRP, ground-station $G/T$, and elevation mask.
- [ ] **Documentation & Report:** Final technical report and full results summary.

## Preliminary Results (ISS Pass over UAB — 2.2 GHz)

### Pass Geometry & Doppler Shift
![Geometry and Doppler](results/best_pass_doppler.png)

### S-Band Link Budget
![Link Budget](results/best_pass_link_budget.png)

## Quick Start

```bash
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/orbits.py
python src/link_budget.py
python -m pytest