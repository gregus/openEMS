# -*- coding: utf-8 -*-
"""
 TCDA unit-cell scan-sweep workflow: active VSWR vs frequency and scan angle.

 The design deliverable for a tightly-coupled-dipole-array unit cell using the
 Bloch-periodic (UNIT_CELL) boundaries: constant-beta broadband runs on a grid
 of Bloch phases (E- and H-plane), interpolated to constant-angle surfaces
 VSWR(f, theta), with and without a WAIM dielectric superstrate. A series feed
 inductance + real reference impedance (the circuit role of the TCDA balun)
 are optimized at broadside over the design band.

 Each constant-beta run is a broadband cut on which the scan angle varies with
 frequency, sin(theta) = beta/(k0*a); the constant-angle surface is assembled
 by interpolating over beta at each frequency. Driving/measuring on the cosine
 grid corresponds to cos(beta*m) element phasing, which equals the active
 impedance for this mirror-symmetric cell.

 Cell: a=15mm period, x-directed dipole strip at h=18mm over PEC ground,
 1mm capacitive tip gaps through the periodic x walls, center lumped port.
 WAIM: eps_r=2.2, 6mm, directly on the element plane.

 Run:  python TCDA_Scan_Sweep.py <workdir>          (sweep: 46 runs, ~15-25 min)
       python TCDA_Scan_Sweep.py <workdir> --plot   (surfaces + PNG + summary)

 (c) 2026 openEMS contributors
"""

import os, sys, subprocess, itertools, time
import numpy as np

C0 = 299792458.0
A_MM = 15.0        # cell period x=y [mm]
H_MM = 18.0        # dipole height over ground [mm]
W_MM = 2.0         # strip width [mm]
GAP_TIP = 1.0      # total tip gap across the periodic wall [mm]
GAP_FEED = 1.0     # feed gap [mm]
R_PORT = 200.0
F0, FC = 7e9, 6e9  # 1..13 GHz excitation
NRTS = 30000
WAIM_EPS, WAIM_T = 2.2, 6.0
BETAS = [round(0.2*i, 1) for i in range(0, 12)]     # 0.0 .. 2.2
N_PARALLEL = 4
F_LO, F_HI = 2e9, 8e9        # display band
F_M_LO, F_M_HI = 4e9, 7e9    # matching design band: above the deeply capacitive
                             # low end, below the c/2h = 8.33 GHz ground null
THETAS = np.arange(0, 61, 2)


def run_case(sim_path, beta_x, beta_y, waim_eps=0.0, waim_t=0.0):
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

    if waim_eps > 1.0 and waim_t > 0.0:
        sup = CSX.AddMaterial('waim', epsilon=waim_eps)
        sup.AddBox([0, 0, H_MM], [A_MM, A_MM, H_MM+waim_t])

    port = FDTD.AddLumpedPort(1, R_PORT, [xb, y0, H_MM], [xc, y1, H_MM], 'x', excite=1)

    FDTD.Run(sim_path, cleanup=False, verbose=0)

    f = np.linspace(1e9, 13e9, 601)
    port.CalcPort(sim_path, f, ref_impedance=R_PORT)
    np.savez(os.path.join(sim_path, 'result.npz'), f=f, Zin=port.uf_tot/port.if_tot,
             beta_x=beta_x, beta_y=beta_y)


def case_list():
    cases = []
    for waim in [0, 1]:
        we, wt = (WAIM_EPS, WAIM_T) if waim else (0.0, 0.0)
        for b in BETAS:
            if b == 0.0:
                cases.append(('w%d_b0' % waim, 0.0, 0.0, we, wt))
                continue
            cases.append(('w%d_E_%.1f' % (waim, b), b, 0.0, we, wt))
            cases.append(('w%d_H_%.1f' % (waim, b), 0.0, b, we, wt))
    return cases


def sweep(root):
    cases = [c for c in case_list()
             if not os.path.exists(os.path.join(root, c[0], 'result.npz'))]
    print("%d runs to do" % len(cases), flush=True)

    def launch(c):
        name, bx, by, we, wt = c
        sp = os.path.join(root, name)
        os.makedirs(sp, exist_ok=True)
        log = open(os.path.join(sp, 'run.log'), 'w')
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), sp, '--child',
                              repr(bx), repr(by), repr(we), repr(wt)],
                             cwd=sp, stdout=log, stderr=log)
        return (name, p, log)

    it = iter(cases)
    running = [launch(c) for c in itertools.islice(it, N_PARALLEL)]
    done = 0
    while running:
        for entry in list(running):
            name, p, log = entry
            if p.poll() is None:
                continue
            running.remove(entry)
            log.close()
            done += 1
            print("[%2d] %s %s" % (done, name,
                  'ok' if p.returncode == 0 else 'FAIL rc=%d' % p.returncode), flush=True)
            nxt = next(it, None)
            if nxt:
                running.append(launch(nxt))
        time.sleep(1)
    print("sweep done")


def load_config(root, waim, plane):
    Zs, f = [], None
    for b in BETAS:
        name = 'w%d_b0' % waim if b == 0.0 else 'w%d_%s_%.1f' % (waim, plane, b)
        d = np.load(os.path.join(root, name, 'result.npz'))
        f = d['f']
        Zs.append(d['Zin'])
    return f, np.array(Zs)


def surface(f, Zb, thetas):
    a = A_MM*1e-3
    k0 = 2*np.pi*f/C0
    Z = np.full((len(thetas), len(f)), np.nan, complex)
    for i, th in enumerate(thetas):
        b_need = k0*a*np.sin(np.radians(th))
        for j in range(len(f)):
            if b_need[j] <= BETAS[-1]:
                Z[i, j] = np.interp(b_need[j], BETAS, Zb[:, j].real) \
                        + 1j*np.interp(b_need[j], BETAS, Zb[:, j].imag)
    return Z


def vswr(Z, zref):
    gm = np.clip(np.abs((Z - zref)/(Z + zref)), 0, 0.9999)
    return (1 + gm)/(1 - gm)


def best_match(f, Z0, band):
    """Series feed inductance + real reference minimizing worst broadside VSWR."""
    m = (f >= band[0]) & (f <= band[1])
    w = 2*np.pi*f[m]
    best = (np.inf, 0.0, 100.0)
    for L in np.arange(0.0, 12.01, 0.25)*1e-9:
        Zm = Z0[m] + 1j*w*L
        for zr in np.arange(20, 500, 5.0):
            v = vswr(Zm, zr).max()
            if v < best[0]:
                best = (v, L, zr)
    return best[1], best[2]


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = {}
    for waim in [0, 1]:
        f, Zb_E = load_config(root, waim, 'E')
        _, Zb_H = load_config(root, waim, 'H')
        L, zref = best_match(f, Zb_E[0], (F_M_LO, F_M_HI))
        jwL = 1j*2*np.pi*f*L
        results[waim] = dict(f=f, zref=zref, L=L,
                             E=surface(f, Zb_E, THETAS) + jwL[None, :],
                             H=surface(f, Zb_H, THETAS) + jwL[None, :])
        print("config %s: series L = %.2f nH, Zref = %.0f ohm"
              % ('WAIM' if waim else 'bare', L*1e9, zref))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    m = (results[0]['f'] >= F_LO) & (results[0]['f'] <= F_HI)
    fghz = results[0]['f'][m]/1e9
    lev = [1, 1.5, 2, 2.5, 3, 4, 5, 7, 10]
    for col, waim in enumerate([0, 1]):
        for row, plane in enumerate(['E', 'H']):
            ax = axes[row, col]
            V = vswr(results[waim][plane][:, m], results[waim]['zref'])
            pc = ax.contourf(fghz, THETAS, np.clip(V, 1, 10), levels=lev,
                             cmap='RdYlGn_r', extend='max')
            ax.contour(fghz, THETAS, V, levels=[3], colors='k', linewidths=1.5)
            ax.set_title('%s  --  %s-plane  (L=%.1fnH, Zref=%.0f$\\Omega$)'
                         % ('bare' if waim == 0 else 'WAIM $\\epsilon_r$=%.1f, %.0fmm'
                            % (WAIM_EPS, WAIM_T), plane,
                            results[waim]['L']*1e9, results[waim]['zref']), fontsize=10)
            if row == 1: ax.set_xlabel('frequency [GHz]')
            if col == 0: ax.set_ylabel('scan angle [deg]')
    fig.colorbar(pc, ax=axes, label='active VSWR (black line: VSWR=3)',
                 shrink=0.9, pad=0.02)
    fig.suptitle('TCDA unit cell: active VSWR vs frequency and scan angle '
                 '(a=%.0fmm, h=%.0fmm, coupled dipole over ground)'
                 % (A_MM, H_MM), fontsize=12)
    out = os.path.join(root, 'tcda_vswr_surface.png')
    fig.savefig(out, dpi=140, bbox_inches='tight')
    print("wrote", out)

    print("\ncommon VSWR<3 band over ALL angles in the scan volume (both planes):")
    for waim in [0, 1]:
        for th_max in [45, 60]:
            sel = THETAS <= th_max
            ok = np.ones(int(m.sum()), bool)
            for plane in ['E', 'H']:
                V = vswr(results[waim][plane][sel][:, m], results[waim]['zref'])
                ok &= np.all(V < 3, axis=0)
            tag = 'bare' if waim == 0 else 'WAIM'
            if not ok.any():
                print("  %-4s scan to %d deg: none" % (tag, th_max))
                continue
            idx = np.where(ok)[0]
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0]+1)
            best = max(runs, key=len)
            print("  %-4s scan to %d deg: %.2f - %.2f GHz  (%.2f:1)"
                  % (tag, th_max, fghz[best[0]], fghz[best[-1]],
                     fghz[best[-1]]/fghz[best[0]]))


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    if '--child' in sys.argv:
        i = sys.argv.index('--child')
        run_case(sys.argv[1], float(sys.argv[i+1]), float(sys.argv[i+2]),
                 float(sys.argv[i+3]), float(sys.argv[i+4]))
    elif '--plot' in sys.argv:
        plot(os.path.abspath(sys.argv[1]))
    else:
        sweep(os.path.abspath(sys.argv[1]))
