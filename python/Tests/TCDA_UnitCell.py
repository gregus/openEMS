# -*- coding: utf-8 -*-
"""
 TCDA Unit-Cell Scan Test (driven array, Bloch-periodic boundaries)

 A tightly-coupled-dipole-array (TCDA) style unit cell: an x-directed dipole
 strip over a PEC ground plane, capacitively coupled to its neighbors through
 the periodic x walls (1mm tip gap), driven by a center lumped port. Periodic
 (UNIT_CELL) walls with per-axis Bloch phase set the scan state; PML on top.

 Constant-beta runs: the scan angle varies with frequency, sin(theta) =
 beta/(k0*a). Driving/measuring on the cosine grid corresponds to cos(beta*m)
 element phasing -- the average of the +/-beta scans -- which equals the
 active impedance for this mirror-symmetric cell.

 Pass criterion (exact, zero free parameters): the active-resistance null
 where the ground-plane stub short-circuits the sheet must lie at

     f_null(beta) = (c0/2pi) * sqrt( (pi/h)^2 + (beta/a)^2 )

 for every run (broadside + E/H plane, theta up to 60 deg at 6 GHz), within
 0.5%. The scan dependence R_A(theta)/R_A(0) at 6 GHz is also printed against
 the ideal current-sheet-over-ground prediction

     R/R0 = Zw(theta)/eta * sin^2(k0 h cos(theta)) / sin^2(k0 h),
     Zw/eta = 1/cos(theta) (H-plane, TE) or cos(theta) (E-plane, TM)

 -- informational only: a real dipole matches the ideal sheet at small/medium
 angles and deviates at wide scan (most in the H-plane), as expected.

 (c) 2026 openEMS contributors
"""

import os, sys, subprocess, tempfile
import numpy as np

C0 = 299792458.0
A_MM = 15.0      # cell period x=y [mm]
H_MM = 18.0      # dipole height over ground [mm]
W_MM = 2.0       # strip width [mm]
GAP_TIP = 1.0    # total tip gap across the periodic wall [mm]
GAP_FEED = 1.0   # feed gap [mm]
R_PORT = 200.0
F0, FC = 7e9, 6e9
NRTS = 30000
F_REF = 6e9      # scan angles defined at this frequency
THETAS = [15, 30, 45, 60]
TOL_NULL = 0.5e-2

def run_case(sim_path, beta_x, beta_y):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    FDTD = openEMS(NrTS=NRTS, EndCriteria=1e-5)
    FDTD.SetGaussExcite(F0, FC)
    FDTD.SetBoundaryCond(['UNIT_CELL', 'UNIT_CELL', 'UNIT_CELL', 'UNIT_CELL', 'PEC', 'PML_8'],
                         unit_cell_phase=[beta_x, beta_y, 0.0])

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    g = CSX.GetGrid()
    g.SetDeltaUnit(1e-3)
    g.AddLine('x', np.arange(0, A_MM+0.25, 0.5))
    g.AddLine('y', np.arange(0, A_MM+0.25, 0.5))
    g.AddLine('z', np.concatenate([np.arange(0, 24.0, 0.5), np.arange(24.0, 60.1, 1.0)]))

    y0, y1 = (A_MM-W_MM)/2, (A_MM+W_MM)/2
    xa, xb = GAP_TIP/2, (A_MM-GAP_FEED)/2
    xc, xd = (A_MM+GAP_FEED)/2, A_MM-GAP_TIP/2

    pec = CSX.AddMetal('dipole')
    pec.AddBox([xa, y0, H_MM], [xb, y1, H_MM])
    pec.AddBox([xc, y0, H_MM], [xd, y1, H_MM])

    port = FDTD.AddLumpedPort(1, R_PORT, [xb, y0, H_MM], [xc, y1, H_MM], 'x', excite=1)

    FDTD.Run(sim_path, cleanup=False, verbose=0)

    f = np.linspace(1e9, 13e9, 601)
    port.CalcPort(sim_path, f, ref_impedance=R_PORT)
    np.savez(os.path.join(sim_path, 'result.npz'), f=f, Zin=port.uf_tot/port.if_tot,
             beta_x=beta_x, beta_y=beta_y)

if __name__ == '__main__':
    if '--child' in sys.argv:
        run_case(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
        sys.exit(0)

    root = tempfile.mkdtemp(prefix='TCDA_UnitCell_')
    k0a = 2*np.pi*F_REF/C0*(A_MM*1e-3)
    cases = [('b0', 0.0, 0.0)]
    for th in THETAS:
        b = float(k0a*np.sin(np.radians(th)))
        cases.append(('E%d' % th, b, 0.0))
        cases.append(('H%d' % th, 0.0, b))

    results = {}
    for name, bx, by in cases:
        sp = os.path.join(root, name)
        os.makedirs(sp, exist_ok=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), '--child', sp,
                        repr(bx), repr(by)], check=True, cwd=sp)
        d = np.load(os.path.join(sp, 'result.npz'))
        results[name] = (d['f'], d['Zin'], max(abs(bx), abs(by)))

    A, H = A_MM*1e-3, H_MM*1e-3
    print("\nground-plane null frequency per constant-beta run:")
    worst = 0.0
    for name, (f, Z, b) in results.items():
        f_th = C0/(2*np.pi)*np.sqrt((np.pi/H)**2 + (b/A)**2)
        win = (f > f_th-1.5e9) & (f < f_th+1.5e9)
        f_n = f[win][np.argmin(Z.real[win])]
        err = abs(f_n-f_th)/f_th
        worst = max(worst, err)
        print("  %-4s beta=%.3f  fdtd=%7.3f GHz  theory=%7.3f GHz  err=%.2f%%"
              % (name, b, f_n/1e9, f_th/1e9, err*100))

    print("\nR_A(theta)/R_A(0) at %.0f GHz vs ideal current sheet over ground (informational):"
          % (F_REF/1e9))
    i6 = np.argmin(abs(results['b0'][0]-F_REF))
    R0 = results['b0'][1].real[i6]
    k0 = 2*np.pi*F_REF/C0
    for plane in 'EH':
        for th in THETAS:
            f, Z, b = results['%s%d' % (plane, th)]
            ct = np.cos(np.radians(th))
            zw = (1.0/ct) if plane == 'H' else ct
            pred = zw*np.sin(k0*H*ct)**2/np.sin(k0*H)**2
            print("  %s-plane %2d deg:  fdtd %6.3f   sheet-theory %6.3f"
                  % (plane, th, Z.real[i6]/R0, pred))

    print("\nworst null-frequency error: %.2f%%" % (worst*100))
    assert worst < TOL_NULL, "FAILED: ground-null frequency deviates from theory"
    print("PASSED")
