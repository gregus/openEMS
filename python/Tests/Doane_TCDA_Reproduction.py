#!/usr/bin/env python3
"""
Reproduction of the ideal-feed TCDA from J.P. Doane's dissertation
("Wideband Low-Profile Antenna Arrays...", OSU 2013, osu1366123876),
Section 5.1.1 / Fig. 5.7 / Table 5.1 / Fig. 5.9.

Geometry (all from Table 5.1 / Fig. 5.7, nothing tuned):
  cell dE=14mm (x, dipole axis / E-plane) x dH=28mm (y, H-plane)
  vertical PCB: thickness 0.5mm, eps=3.66, spanning ground to dipole top
  dipole arms: BOWTIES per Fig. 5.7 -- PEC sheets on opposite PCB faces,
    full height h_dip=7.6mm only over the wcap/2=2.1mm overlap regions at
    the cell edges (the coupling capacitors; parallel-plate check: 2.07pF
    vs Table 5.1's 2.0pF), tapering linearly to the center feed, symmetric
    about strip mid-height. Adjacent arms overlap wcap=4.2mm through the
    PCB at each cell-edge junction.
  feed: 100-ohm lumped port through the PCB across a 1x1mm tab overlap at
    mid-height (a full-height overlap adds ~0.5pF of shunt C and visibly
    compresses the upper band edge -- the "ideal gap source" must be modeled
    with minimal parasitics)
  superstrate: eps=1.7, z in [28.3, 50.0]mm; PEC ground at z=0; PML_8 top

Reference: Doane's HFSS curves digitized from Fig. 5.9's PDF vector paths
(Doane_Fig5_9_digitized.csv, see digitize_doane_fig59.py). Digitized HFSS
bands: broadside VSWR<=2 0.90-4.50 GHz (5.00:1 -- the text's "~5.5:1" is the
equivalent-CIRCUIT optimum, not HFSS), 45d H-plane VSWR<=2.5 1.00-4.30 GHz,
45d E-plane VSWR<=2.5 1.40-5.00 GHz.

Expected result (0.5mm mesh, nothing tuned), CROSS-CORROBORATED by an
independent Palace 0.17 FEM model (conformal tets, load-time-glued Floquet
periodicity; pipeline in the separate tcda-palace project):
  broadside: low edge ~0.95-0.98 GHz (HFSS 0.90; Palace 0.95); wideband
    VSWR < ~2.1 through ~4.9 GHz with a mid-band hump peaking ~2.0-2.1 near
    3.4-3.8 GHz (Palace 2.12 @ 3.75); recovery dip ~4.6-4.8 GHz.
    openEMS 0.98-3.26+3.57-4.98 (single 5.2:1 band at VSWR<=2.06) vs
    Palace 0.95-3.30 vs HFSS 0.90-4.50.
  45d: E-plane <=2.5 over 1.29-5.2 GHz (Palace 1.30-5.00); H-plane
    <=2.5 over 1.22-3.23 (Palace 1.55-3.00).
  bowl (0.9-3 GHz) mean |dVSWR| vs HFSS ~0.34 (Palace 0.21).
The two open solvers agree to ~0.1 VSWR at broadside and deviate from HFSS
in the SAME direction at all three scan states: the residual HFSS gap is a
remaining arm-detail ambiguity (apex/taper profile not dimensioned in the
dissertation), not solver error. Historical note: a RECTANGULAR-arm reading
gives a closer HFSS bowl (0.10) but a much narrower band (upper edge 3.69
vs 4.50 GHz); the bowtie is the geometry actually drawn in Fig. 5.7.

Constant-beta broadband runs; the constant-45deg line is interpolated over
beta at each frequency (sin45 = beta/(k0*d)).

Usage: Doane_TCDA_Reproduction.py <root>            run the sweep (14 runs)
       Doane_TCDA_Reproduction.py <root> --report   compare vs digitized HFSS
"""
import os, sys, subprocess, itertools, time
import numpy as np

C0 = 299792458.0
DE_MM, DH_MM = 14.0, 28.0
HSUB, HDIP = 28.3, 7.6
TPCB, EPS_PCB = 0.5, 3.66
HSUP, EPS_SUP = 21.7, 1.7
WCAP = 4.2
OVERLAP_FEED = 1.0
R_PORT = 100.0
F0, FC = 2.75e9, 2.25e9      # 0.5 .. 5 GHz
NRTS = 60000
N_PARALLEL = 4

BETAS_E = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.1]           # 45deg@5GHz needs 1.04
BETAS_H = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1]      # 45deg@5GHz needs 2.07

def run_case(sim_path, bx, by):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    FDTD = openEMS(NrTS=NRTS, EndCriteria=1e-5)
    FDTD.SetGaussExcite(F0, FC)
    FDTD.SetBoundaryCond(['UNIT_CELL']*4 + ['PEC', 'PML_8'],
                         unit_cell_phase=[bx, by, 0.0])

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    g = CSX.GetGrid()
    g.SetDeltaUnit(1e-3)

    yA, yB = DH_MM/2 - TPCB/2, DH_MM/2 + TPCB/2   # 13.75, 14.25
    z0, z1 = HSUB - HDIP, HSUB                    # 20.7, 28.3
    z_sup = HSUB + HSUP                           # 50.0

    g.AddLine('x', np.arange(0, DE_MM + 0.25, 0.5))
    g.AddLine('y', np.unique(np.concatenate([
        np.arange(0, 13.1, 1.0), [13.0, 13.75, 14.0, 14.25, 15.0],
        np.arange(15.0, DH_MM + 0.1, 1.0)])))
    g.AddLine('z', np.unique(np.concatenate([
        np.arange(0, 18.1, 1.0),
        np.linspace(18.0, z0, 6), np.linspace(z0, z1, 17), [24.0, 25.0],
        np.linspace(z1, z_sup, 23), np.arange(52.0, 110.1, 2.0)])))

    pcb = CSX.AddMaterial('pcb', epsilon=EPS_PCB)
    pcb.AddBox([0, yA, 0], [DE_MM, yB, z1], priority=2)
    sup = CSX.AddMaterial('superstrate', epsilon=EPS_SUP)
    sup.AddBox([0, 0, z1], [DE_MM, DH_MM, z_sup], priority=1)

    # arm L on face B, arm R on face A; center feed via a small 1x1mm tab overlap
    # at mid-height (shunt C ~0.065pF vs 0.49pF for a full-height overlap)
    xg0, xg1 = (DE_MM - OVERLAP_FEED)/2, (DE_MM + OVERLAP_FEED)/2  # 6.5, 7.5
    zt0, zt1 = 24.0, 25.0
    pec = CSX.AddMetal('arms')
    # BOWTIE main arms (Doane Fig 5.7): full height h_dip only over the
    # wcap/2 overlap regions at the cell edges, tapering linearly to the feed
    # tab, symmetric about strip mid-height.
    # CSXCAD polygon convention for norm_dir='y': points = [z_coords, x_coords]
    # (in-plane axes in cyclic order after the normal), elevation = y.
    # arm R (face A, y=13.75): (x,z) = (7.5,24),(11.9,20.7),(14,20.7),
    #                                  (14,28.3),(11.9,28.3),(7.5,25)
    pec.AddPolygon([[zt0, z0, z0, z1, z1, zt1],
                    [xg1, DE_MM-WCAP/2, DE_MM, DE_MM, DE_MM-WCAP/2, xg1]],
                   'y', yA, priority=10)                                     # R main (bowtie)
    # arm L (face B, y=14.25), mirror: (6.5,24),(2.1,20.7),(0,20.7),
    #                                  (0,28.3),(2.1,28.3),(6.5,25)
    pec.AddPolygon([[zt0, z0, z0, z1, z1, zt1],
                    [xg0, WCAP/2, 0.0, 0.0, WCAP/2, xg0]],
                   'y', yB, priority=10)                                     # L main (bowtie)
    pec.AddBox([DE_MM-WCAP/2, yB, z0], [DE_MM,       yB, z1], priority=10)  # L wrap tail
    pec.AddBox([0,           yA, z0], [WCAP/2,       yA, z1], priority=10)  # R wrap tail
    pec.AddBox([xg0, yB, zt0], [xg1, yB, zt1], priority=10)  # L feed tab
    pec.AddBox([xg0, yA, zt0], [xg1, yA, zt1], priority=10)  # R feed tab

    # ideal gap source through the PCB across the tab overlap only
    port = FDTD.AddLumpedPort(1, R_PORT, [xg0, yA, zt0], [xg1, yB, zt1], 'y', excite=1)

    FDTD.Run(sim_path, cleanup=False, verbose=0)

    f = np.linspace(0.4e9, 5.2e9, 601)
    port.CalcPort(sim_path, f, ref_impedance=R_PORT)
    np.savez(os.path.join(sim_path, 'result.npz'), f=f, Zin=port.uf_tot/port.if_tot)

def cases():
    out = [('b0', 0.0, 0.0)]
    out += [('E_%.1f' % b, b, 0.0) for b in BETAS_E if b > 0]
    out += [('H_%.1f' % b, 0.0, b) for b in BETAS_H if b > 0]
    return out

def sweep(root):
    todo = [c for c in cases()
            if not os.path.exists(os.path.join(root, 'runs', c[0], 'result.npz'))]
    print("%d runs to do" % len(todo), flush=True)
    def launch(c):
        sp = os.path.join(root, 'runs', c[0])
        os.makedirs(sp, exist_ok=True)
        log = open(os.path.join(sp, 'run.log'), 'w')
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), sp, '--child',
                              repr(c[1]), repr(c[2])], cwd=sp, stdout=log, stderr=log)
        return (c[0], p, log)
    it = iter(todo)
    running = [launch(c) for c in itertools.islice(it, N_PARALLEL)]
    done = 0
    while running:
        for e in list(running):
            name, p, log = e
            if p.poll() is None: continue
            running.remove(e); log.close(); done += 1
            print("[%d/%d] %s %s" % (done, len(todo), name,
                  'ok' if p.returncode == 0 else 'FAIL rc=%d' % p.returncode), flush=True)
            nxt = next(it, None)
            if nxt: running.append(launch(nxt))
        time.sleep(2)
    print("sweep done")

def vswr(Z, zr):
    gm = np.clip(np.abs((Z - zr)/(Z + zr)), 0, 0.9999)
    return (1 + gm)/(1 - gm)

def z_at_angle(root, plane, betas, d_mm, theta_deg):
    Zs, f = [], None
    for b in betas:
        name = 'b0' if b == 0.0 else '%s_%.1f' % (plane, b)
        dd = np.load(os.path.join(root, 'runs', name, 'result.npz'))
        f = dd['f']; Zs.append(dd['Zin'])
    Zb = np.array(Zs)
    k0 = 2*np.pi*f/C0
    bn = k0*(d_mm*1e-3)*np.sin(np.radians(theta_deg))
    Z = np.full(len(f), np.nan, complex)
    for j in range(len(f)):
        if bn[j] <= betas[-1]:
            Z[j] = np.interp(bn[j], betas, Zb[:, j].real) \
                 + 1j*np.interp(bn[j], betas, Zb[:, j].imag)
    return f, Z

def band(f, V, lim):
    ok = np.isfinite(V) & (V <= lim)
    if not ok.any(): return None
    idx = np.where(ok)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0]+1)
    best = max(runs, key=len)
    return f[best[0]], f[best[-1]]

def load_digitized():
    """Doane's Fig 5.9 curves (digitized from the PDF vector paths), keyed by name."""
    csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'Doane_Fig5_9_digitized.csv')
    out = {}
    for line in open(csv):
        if line.startswith('#') or line.startswith('curve'):
            continue
        name, fg, v = line.strip().split(',')
        out.setdefault(name, []).append((float(fg), float(v)))
    return {k: np.array(v) for k, v in out.items()}

def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    f, Z0 = z_at_angle(root, 'E', BETAS_E, DE_MM, 0.0)
    _, ZE = z_at_angle(root, 'E', BETAS_E, DE_MM, 45.0)
    _, ZH = z_at_angle(root, 'H', BETAS_H, DH_MM, 45.0)
    V0, VE, VH = vswr(Z0, R_PORT), vswr(ZE, R_PORT), vswr(ZH, R_PORT)
    dig = load_digitized()

    print("openEMS reproduction vs digitized HFSS curves (Doane diss. Fig 5.9):")
    cases = [('broadside', V0, 2.0, 'hfss_broadside'),
             ('45d H-pl ', VH, 2.5, 'hfss_H45'),
             ('45d E-pl ', VE, 2.5, 'hfss_E45')]
    worst_bowl = 0.0
    for label, V, lim, key in cases:
        b = band(f, V, lim)
        d = dig[key]
        idx = np.where(d[:, 1] <= lim)[0]
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0]+1)
        db = max(runs, key=len)
        # mean |dVSWR| over the 0.9-3 GHz bowl
        mm = (d[:, 0] >= 0.9) & (d[:, 0] <= 3.0)
        dv = np.mean(np.abs(np.interp(d[mm, 0]*1e9, f, V) - d[mm, 1]))
        worst_bowl = max(worst_bowl, dv)
        print("  %s VSWR<=%.1f: openEMS %.2f-%.2f GHz (%.2f:1)  HFSS %.2f-%.2f GHz (%.2f:1)"
              "  bowl mean|dVSWR|=%.2f"
              % (label, lim, b[0]/1e9, b[1]/1e9, b[1]/b[0],
                 d[db[0], 0], d[db[-1], 0], d[db[-1], 0]/d[db[0], 0], dv))

    m = (f >= 0.5e9) & (f <= 5e9)
    plt.figure(figsize=(9.5, 5.8))
    for (V, col, lab), key in zip([(V0, 'k', 'broadside'), (VH, 'r', '45$^\\circ$ H-plane'),
                                   (VE, 'b', '45$^\\circ$ E-plane')],
                                  ['hfss_broadside', 'hfss_H45', 'hfss_E45']):
        plt.plot(f[m]/1e9, V[m], col + '-', lw=2, label='openEMS ' + lab)
        plt.plot(dig[key][:, 0], dig[key][:, 1], col + '--o', ms=3, lw=1.2,
                 label='Doane HFSS ' + lab)
    plt.axhline(2.0, color='k', lw=0.6, ls=':')
    plt.axhline(2.5, color='k', lw=0.6, ls=':')
    plt.ylim(1, 4); plt.xlim(0.5, 5)
    plt.xlabel('Freq (GHz)'); plt.ylabel('active VSWR (Zref = 100 $\\Omega$)')
    plt.title('Ideal-feed TCDA of Doane diss. Table 5.1: openEMS Bloch-periodic vs '
              'digitized HFSS\n(geometry as published, nothing tuned)')
    plt.legend(fontsize=9, ncol=2); plt.grid(alpha=0.3)
    out = os.path.join(root, 'doane_repro_vswr.png')
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print("wrote", out)

    # Palace-corroborated expectations for the bowtie geometry (see docstring):
    # 1. bowl deviation vs HFSS ~0.34 per scan state (Palace: 0.21-0.56)
    assert worst_bowl < 0.50, \
        "FAILED: bowl-region deviation from published HFSS exceeds tolerance"
    # 2. broadside low band edge ~0.95-0.98 GHz (HFSS 0.90, Palace 0.95)
    lo = band(f, V0, 2.0)[0]
    assert 0.85e9 < lo < 1.10e9, \
        "FAILED: broadside low band edge %.2f GHz outside [0.85, 1.10]" % (lo/1e9)
    # 3. broadside wideband character: VSWR stays below ~2.1-2.2 hump level
    #    through 4.9 GHz (openEMS hump 2.02 @3.4, Palace 2.12 @3.75)
    mhump = (f >= 1.1e9) & (f <= 4.9e9)
    vmax = float(np.nanmax(V0[mhump]))
    assert vmax < 2.35, \
        "FAILED: broadside max VSWR %.2f over 1.1-4.9 GHz (expect hump <2.35)" % vmax
    print("PASSED (bowl mean|dVSWR| %.2f < 0.5; broadside low edge %.2f GHz; "
          "1.1-4.9 GHz max VSWR %.2f < 2.35)" % (worst_bowl, lo/1e9, vmax))

if __name__ == '__main__':
    if '--child' in sys.argv:
        run_case(sys.argv[1], float(sys.argv[3]), float(sys.argv[4]))
    elif '--report' in sys.argv:
        report(os.path.abspath(sys.argv[1]))
    else:
        sweep(os.path.abspath(sys.argv[1]))
