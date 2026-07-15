# -*- coding: utf-8 -*-
"""
 Periodic (Bloch / UNIT_CELL) Boundary Dispersion Test

 Quantitative validation of the sine-cosine Bloch-periodic boundary: an empty
 cubic cell (edge L), fully periodic, with Bloch phase beta applied on the x
 axis only, has exact analytic eigenfrequencies for the y/z-uniform modes:

     f_m = (c0/L) * |beta/(2*pi) + m|,   m integer

 Below c0/L only m=0 and m=-1 are in band, so the spectrum of an E-field probe
 shows two sharp peaks whose positions depend only on beta. The FFT peak
 positions are compared against theory for each tested beta.

 Pass criteria:
   worst-case peak deviation < 0.5%
   (residual error is ordinary FDTD numerical dispersion, ~0.2% at the upper
    band edge with 15-22 cells per wavelength)

 Note: each case is run in a separate process (FDTD.Run changes the working
 directory and only supports one run per process).

 (c) 2026 openEMS contributors
"""

import os, sys, subprocess, tempfile
import numpy as np

C0 = 299792458.0
L = 0.02            # cell edge [m]
N = 20              # mesh cells per axis (1 mm)
NRTS = 60000
BETAS = [1.2, 3.0]  # 3.0 gives a closely-spaced peak pair -> stringent test
TOL = 0.5e-2

def run_case(sim_path, beta):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    FDTD = openEMS(NrTS=NRTS, EndCriteria=0)
    FDTD.SetGaussExcite(7e9, 7e9)
    FDTD.SetBoundaryCond(['UNIT_CELL']*6, unit_cell_phase=[beta, 0.0, 0.0])

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    grid = CSX.GetGrid()
    grid.SetDeltaUnit(1e-3)
    for ax in 'xyz':
        grid.AddLine(ax, np.linspace(0, N, N+1))

    exc = CSX.AddExcitation('excite', 0, [0, 0, 1])
    exc.AddBox([5, 7, 8], [5, 7, 10])

    prb = CSX.AddProbe('et', 2)
    prb.AddPoint([13, 4, 15])

    FDTD.Run(sim_path, cleanup=False, verbose=0)

def analyze(sim_path, beta):
    data = np.loadtxt(os.path.join(sim_path, 'et'), comments='%')
    t, ez = data[:, 0], data[:, 3]
    dt = t[1] - t[0]
    sig = ez[2000:] * np.hanning(len(ez) - 2000)
    nfft = 1 << (int(np.ceil(np.log2(len(sig)))) + 2)
    spec = np.abs(np.fft.rfft(sig, nfft))
    freq = np.fft.rfftfreq(nfft, dt)
    band = (freq > 0.3e9) & (freq < 14.2e9)
    f_b, s_b = freq[band], spec[band]

    pk = (s_b[1:-1] > s_b[:-2]) & (s_b[1:-1] > s_b[2:])
    idx = np.where(pk)[0] + 1
    assert len(idx) >= 2, "fewer than 2 spectral peaks found"
    strongest = idx[np.argsort(s_b[idx])[::-1][:2]]
    f_pk = np.sort(f_b[strongest])

    f_th = np.sort([C0/L * (beta/(2*np.pi)), C0/L * (1 - beta/(2*np.pi))])
    return f_th, f_pk

if __name__ == '__main__':
    if '--child' in sys.argv:
        run_case(sys.argv[2], float(sys.argv[3]))
        sys.exit(0)

    root = tempfile.mkdtemp(prefix='Bloch_Dispersion_')
    worst = 0.0
    for beta in BETAS:
        sim_path = os.path.join(root, 'beta_%.3f' % beta)
        subprocess.run([sys.executable, os.path.abspath(__file__),
                        '--child', sim_path, repr(beta)], check=True, cwd=root)
        f_th, f_pk = analyze(sim_path, beta)
        for ft, fp in zip(f_th, f_pk):
            err = abs(fp - ft)/ft
            worst = max(worst, err)
            print("beta=%.1f  f_theory=%8.4f GHz  f_fdtd=%8.4f GHz  err=%.3f%%"
                  % (beta, ft/1e9, fp/1e9, err*100))

    print("worst-case deviation: %.3f%%" % (worst*100))
    assert worst < TOL, "FAILED: Bloch dispersion deviation exceeds %.2f%%" % (TOL*100)
    print("PASSED")
