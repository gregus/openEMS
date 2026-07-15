# -*- coding: utf-8 -*-
"""
 Oblique-Incidence Slab Reflection Test (Bloch-periodic boundaries)

 Quantitative validation of the Bloch-phase-consistent plane-wave source and
 the sine-cosine periodic boundary at oblique incidence: a plane wave with
 fixed transverse wavenumber kx = beta/Lx reflects off a dielectric slab; the
 measured |R(f)| is compared to the analytic TE Fresnel/slab result at
 constant kx (the incidence angle varies with frequency, sin(theta)=kx/k0):

     kz1 = sqrt(k0^2 - kx^2),  kz2 = sqrt(eps_r*k0^2 - kx^2)
     r12 = (kz1 - kz2)/(kz1 + kz2)
     R   = r12*(1 - exp(-2j*kz2*d)) / (1 - r12^2*exp(-2j*kz2*d))

 The source is a coincident pair of weighted sheet excitations: cos(kx*x)
 into grid A and -sin(kx*x) into grid B (property attribute
 SineCosineGrid="B"). Two runs (vacuum reference, slab) give the incident and
 reflected waves by subtraction at an observation point.

 Geometry note: generous slab-to-PML spacing is used. Guided/evanescent
 fields running parallel to and touching the UPML cause slow late-time growth
 -- a pre-existing openEMS UPML limitation (reproducible in vanilla openEMS
 without periodic boundaries); at oblique beta the guided slab-mode tails are
 long, so keep the PML far from the structure.

 Pass criteria:
   max abs |R| error < 0.05, mean < 0.02  over 6.5-13 GHz
   (residual error is ordinary FDTD discretization/dispersion error -- the
    beta=0 normal-incidence control shows the same error floor)

 (c) 2026 openEMS contributors
"""

import os, sys, subprocess, tempfile
import numpy as np

C0 = 299792458.0
BETA = 2.0
LX_MM = 20            # unit cell period [mm]
KX_MM = BETA/LX_MM    # rad/mm
KX = KX_MM*1e3        # rad/m
EPS_R = 4.0
D_MM = 5.0            # slab thickness [mm]
NRTS = 20000
F0, FC = 9e9, 4e9
BAND = (6.5e9, 13e9)  # f_light = c*kx/2pi = 4.77 GHz; keep margin above

def run_case(sim_path, with_slab):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    FDTD = openEMS(NrTS=NRTS, EndCriteria=0)
    FDTD.SetGaussExcite(F0, FC)
    FDTD.SetBoundaryCond(['UNIT_CELL', 'UNIT_CELL', 'PEC', 'PEC', 'PML_8', 'PML_8'],
                         unit_cell_phase=[BETA, 0.0, 0.0])

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    g = CSX.GetGrid()
    g.SetDeltaUnit(1e-3)
    g.AddLine('x', np.linspace(0, LX_MM, LX_MM+1))
    g.AddLine('y', np.linspace(0, 2, 3))
    g.AddLine('z', np.linspace(0, 100, 101))

    # Bloch-consistent sheet source at z=85: Ey, phase profile exp(-j*kx*x)
    excA = CSX.AddExcitation('excA', 0, [0, 1, 0])
    excA.SetWeightFunction(['0', 'cos(%f*x)' % KX_MM, '0'])
    excA.AddBox([0, 0, 85], [LX_MM, 2, 85])
    excB = CSX.AddExcitation('excB', 0, [0, 1, 0])
    excB.SetWeightFunction(['0', '-sin(%f*x)' % KX_MM, '0'])
    excB.AddAttribute('SineCosineGrid', 'B')
    excB.AddBox([0, 0, 85], [LX_MM, 2, 85])

    if with_slab:
        slab = CSX.AddMaterial('slab', epsilon=EPS_R)
        slab.AddBox([0, 0, 35], [LX_MM, 2, 35+D_MM])

    prb = CSX.AddProbe('et', 2)
    prb.AddPoint([10, 1, 70])

    FDTD.Run(sim_path, cleanup=False, verbose=0)

def load_ey(sim_path):
    data = np.loadtxt(os.path.join(sim_path, 'et'), comments='%')
    return data[:, 0], data[:, 2]

def analytic_R(f):
    k0 = 2*np.pi*f/C0
    kz1 = np.sqrt(k0**2 - KX**2 + 0j)
    kz2 = np.sqrt(EPS_R*k0**2 - KX**2 + 0j)
    r12 = (kz1 - kz2)/(kz1 + kz2)
    ph = np.exp(-2j*kz2*(D_MM*1e-3))
    return np.abs(r12*(1 - ph)/(1 - r12**2*ph))

if __name__ == '__main__':
    if '--child' in sys.argv:
        run_case(sys.argv[2], sys.argv[3] == 'slab')
        sys.exit(0)

    root = tempfile.mkdtemp(prefix='Bloch_Slab_Reflection_')
    for case in ['ref', 'slab']:
        sp = os.path.join(root, case)
        subprocess.run([sys.executable, os.path.abspath(__file__), '--child', sp, case],
                       check=True, cwd=root)

    t, ey_ref = load_ey(os.path.join(root, 'ref'))
    _, ey_slab = load_ey(os.path.join(root, 'slab'))
    dt = t[1] - t[0]
    n = min(len(ey_ref), len(ey_slab))
    inc = ey_ref[:n]
    refl = ey_slab[:n] - inc

    nfft = 1 << (int(np.ceil(np.log2(n))) + 2)
    F_inc = np.fft.rfft(inc, nfft)
    F_refl = np.fft.rfft(refl, nfft)
    freq = np.fft.rfftfreq(nfft, dt)
    band = (freq > BAND[0]) & (freq < BAND[1])

    R_num = np.abs(F_refl[band]/F_inc[band])
    R_th = analytic_R(freq[band])
    err = np.abs(R_num - R_th)

    for fq in np.arange(BAND[0], BAND[1]+1e8, 1e9):
        i = np.argmin(np.abs(freq[band]-fq))
        print("f=%5.1f GHz  |R|_fdtd=%.4f  |R|_theory=%.4f  err=%.4f"
              % (fq/1e9, R_num[i], R_th[i], err[i]))
    print("max |R| error: %.4f   mean: %.4f" % (err.max(), err.mean()))
    assert err.max() < 0.05 and err.mean() < 0.02, "FAILED: |R| deviates from analytic result"
    print("PASSED")
