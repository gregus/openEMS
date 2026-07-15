"""
Periodic (Bloch / unit-cell) boundary conditions — scan-angle sweep helper.

Demonstrates the openEMS periodic boundary added for infinite-array (e.g. TCDA)
analysis via the real-valued sine-cosine method. A single unit cell is simulated
with periodic side walls; the inter-element Bloch phase sets the scan state.

Sine-cosine is a single-frequency (CW) method: the Bloch phase is frequency
independent per run, so wideband / wide-scan characterization is a sweep of one
run per (frequency, scan angle). Runs are independent and embarrassingly parallel.

Status / limitations (v1):
  * Scalar engine only (periodic BC forces EngineType_Basic).
  * beta = 0 (broadside / periodic) is validated to machine precision.
  * Oblique (beta != 0) runs stably, but absorbing top boundaries (PML/MUR) are
    applied to the real grid only; a correct open-top oblique scan additionally
    needs those extensions made dual-grid. Closed (PEC/periodic) cells are fine.
"""

import numpy as np

C0 = 299792458.0  # speed of light [m/s]


def bloch_phase(theta, phi, freq, period_x, period_y):
    """Return the per-axis Bloch phase (radians) for a scan direction.

    :param theta: scan angle from broadside (z) in radians
    :param phi:   azimuth in radians
    :param freq:  frequency in Hz
    :param period_x, period_y: unit-cell period along x, y in meters
    :returns: (beta_x, beta_y) phase shift across one period, radians
    """
    k0 = 2 * np.pi * freq / C0
    kx = k0 * np.sin(theta) * np.cos(phi)
    ky = k0 * np.sin(theta) * np.sin(phi)
    return kx * period_x, ky * period_y


def set_unit_cell(FDTD, top_bc='PML_8'):
    """Set x/y periodic (UNIT_CELL) side walls; z uses the given boundary."""
    FDTD.SetBoundaryCond(['UNIT_CELL', 'UNIT_CELL',
                          'UNIT_CELL', 'UNIT_CELL',
                          top_bc, top_bc])


def sweep_example(build_cell, freqs, thetas, phi, period_x, period_y, sim_base):
    """Skeleton sweep over frequency x scan angle.

    ``build_cell(FDTD, CSX)`` must construct the unit-cell geometry, feed port,
    and processing on the passed objects. This helper only wires the periodic
    boundary + Bloch phase for each run.
    """
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    results = []
    for f in freqs:
        for th in thetas:
            bx, by = bloch_phase(th, phi, f, period_x, period_y)
            FDTD = openEMS(NrTS=30000, EndCriteria=1e-4)
            FDTD.SetSinusExcite(f)  # CW excitation at the run frequency
            FDTD.SetBoundaryCond(['UNIT_CELL', 'UNIT_CELL',
                                  'UNIT_CELL', 'UNIT_CELL', 'PML_8', 'PML_8'],
                                 unit_cell_phase=[bx, by, 0.0])
            CSX = ContinuousStructure()
            FDTD.SetCSX(CSX)
            build_cell(FDTD, CSX)
            sim_path = f"{sim_base}/f{f:.3e}_th{np.degrees(th):.0f}"
            FDTD.Run(sim_path, cleanup=True)
            results.append((f, th, sim_path))
    return results


if __name__ == '__main__':
    # phase helper demo
    for th_deg in (0, 30, 45, 60):
        bx, by = bloch_phase(np.radians(th_deg), 0.0, 10e9, 15e-3, 15e-3)
        print(f"theta={th_deg:2d} deg  ->  beta_x={bx:+.4f} rad  beta_y={by:+.4f} rad")
