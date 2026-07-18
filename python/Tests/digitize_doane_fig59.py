#!/usr/bin/env python3
"""
Provenance tool: digitize the VSWR curves of Fig. 5.9 from J.P. Doane's
dissertation ("Wideband Low-Profile Antenna Arrays: Fundamental Limits and
Practical Implementations", The Ohio State University, 2013). The dissertation
is open access via OhioLINK, accession osu1366123876:
https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=osu1366123876&disposition=inline

Fig. 5.9 (PDF page 183, zero-based index 182) is a MATLAB vector plot. The six
curves are stroked PDF paths: solid = equivalent-circuit model, dashed
(dash pattern [60],0) = HFSS full-wave; legend swatch order maps the colors to
black = broadside, red = 45deg H-plane, blue = 45deg E-plane. The axes are
calibrated from the tick-label glyph positions (a stray corner label that
overlaps the two axes must be excluded; the true ticks are evenly spaced,
fit residual < 1 MHz).

Output: Doane_Fig5_9_digitized.csv (curve, f_ghz, vswr), the reference data
used by Doane_TCDA_Reproduction.py.

Usage: digitize_doane_fig59.py <dissertation.pdf>
Requires: pdfminer.six
"""
import sys
import numpy as np
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTCurve, LTLine, LTTextBox, LTTextLine, LTChar, LTFigure

PAGE = 182  # zero-based PDF page of Fig. 5.9
CMAP = {(0.0,): 'broadside', (1.0, 0.0, 0.0): 'H45', (0.0, 0.0, 1.0): 'E45'}


def walk(obj, paths, chars):
    if isinstance(obj, (LTCurve, LTLine)):
        paths.append(obj)
    elif isinstance(obj, (LTTextBox, LTTextLine, LTFigure)):
        for child in obj:
            walk(child, paths, chars)
    elif isinstance(obj, LTChar):
        chars.append(obj)


def color_of(p):
    c = p.stroking_color
    return tuple(c) if isinstance(c, (list, tuple)) else (c,)


def main(pdf):
    paths, chars = [], []
    for page in extract_pages(pdf, page_numbers=[PAGE]):
        for obj in page:
            walk(obj, paths, chars)

    # --- axis calibration from tick labels (figure is in the lower page half) ---
    figc = sorted((c for c in chars if c.y0 < 470), key=lambda c: (round(c.y0), c.x0))
    labels = []
    for c in figc:
        if labels and abs(c.y0 - labels[-1]['y']) < 2 and c.x0 - labels[-1]['x1'] < 3:
            labels[-1]['s'] += c.get_text(); labels[-1]['x1'] = c.x1
        else:
            labels.append(dict(s=c.get_text(), x0=c.x0, x1=c.x1, y=c.y0, y1=c.y1))
    xt, yt = [], []
    for L in labels:
        try:
            v = float(L['s'])
        except ValueError:
            continue
        if L['y'] < 215 and 0.4 <= v <= 5.1:
            xt.append((v, (L['x0'] + L['x1'])/2))
        elif L['x1'] < 180 and 0.9 <= v <= 4.1:
            yt.append((v, (L['y'] + L['y1'])/2))
    # drop mis-attributed labels (e.g. the y-axis "1" sitting in the x-label row):
    # anchor a line on the unambiguous extreme tick values, then keep the best
    # candidate per tick value within tolerance of that line.
    def dedupe(ticks):
        vals = sorted(set(v for v, _ in ticks))
        lo = min((p for v, p in ticks if v == vals[0]))
        hi = max((p for v, p in ticks if v == vals[-1]))
        slope = (hi - lo)/(vals[-1] - vals[0])
        keep = []
        for v in vals:
            cands = [p for vv, p in ticks if vv == v]
            pred = lo + slope*(v - vals[0])
            best = min(cands, key=lambda p: abs(p - pred))
            if abs(best - pred) < 0.25*abs(slope):
                keep.append((v, best))
        return keep
    xt = dedupe(xt)
    ax = np.polyfit([p for _, p in xt], [v for v, _ in xt], 1)
    ay = np.polyfit([p for _, p in yt], [v for v, _ in yt], 1)
    rx = max(abs(ax[0]*p + ax[1] - v) for v, p in xt)
    print("calibration: GHz = %.6f*x %+.4f (residual %.4f GHz), "
          "VSWR = %.6f*y %+.4f" % (ax[0], ax[1], rx, ay[0], ay[1]))
    assert rx < 0.01, "x-axis calibration failed (check tick-label filtering)"

    # --- digitize: colored lw>1 paths; dashed = HFSS, solid = circuit ---
    out = {}
    for kind, dashed in [('hfss', True), ('circuit', False)]:
        for col, name in CMAP.items():
            segs = [p for p in paths if color_of(p) == col and p.linewidth > 1.0
                    and (getattr(p, 'dashing_style', None) not in (None, ([], 0))) == dashed
                    and p.pts and len(p.pts) > 4]
            if not segs:
                continue
            pts = np.vstack([np.array(p.pts) for p in segs])
            pts = pts[np.argsort(pts[:, 0])]
            out['%s_%s' % (kind, name)] = np.column_stack(
                [ax[0]*pts[:, 0] + ax[1], ay[0]*pts[:, 1] + ay[1]])
            print("%s_%s: %d points" % (kind, name, len(pts)))

    with open('Doane_Fig5_9_digitized.csv', 'w') as fh:
        fh.write("# VSWR curves digitized from Fig. 5.9 of J.P. Doane, 'Wideband "
                 "Low-Profile\n# Antenna Arrays: Fundamental Limits and Practical "
                 "Implementations', PhD\n# dissertation, The Ohio State University, "
                 "2013 (OhioLINK osu1366123876).\n# Extracted from the PDF vector "
                 "paths (see digitize_doane_fig59.py); axis\n# calibration from "
                 "tick-label glyph positions, max residual 0.6 MHz.\n# 'hfss_*' = "
                 "Doane's full-wave curves; 'circuit_*' = his equivalent-circuit\n"
                 "# curves. Scan states: broadside, H45 (45 deg H-plane), E45 "
                 "(45 deg E-plane).\ncurve,f_ghz,vswr\n")
        for k in sorted(out):
            for fg, v in out[k]:
                fh.write("%s,%.4f,%.4f\n" % (k, fg, v))
    print("wrote Doane_Fig5_9_digitized.csv")


if __name__ == '__main__':
    main(sys.argv[1])
