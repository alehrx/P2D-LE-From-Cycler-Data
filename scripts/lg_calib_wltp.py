"""
lg_calib_wltp.py
================
First-cycle RMSE of the WLTP cycles of the LG M50T calibration cells of the drive-cycle experiment (E4A, E4D, E4F).
Their WLTP cycles take no part in the calibration (only their C/10 and GITT at 25 C do), so they are predictions
like those of the held-out cells; scored with the held-out spec of the drive-cycle cells. Cached in
runs/studies/<study>/calib_wltp_rmse.csv, same columns as heldout_val_rmse.csv.

    python scripts/lg_calib_wltp.py lgA lgB lgC
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
os.chdir(ROOT)
from srcs import identification as ident, study as S   # noqa: E402

CELLS = ['E4A', 'E4D', 'E4F']
REF = 'E4B'                 # the held-out drive-cycle cell whose test spec is used


def calib_wltp(name):
    st = S.load(os.path.join(ROOT, 'configs', name + '.json'))
    f = st.path('calib_wltp_rmse.csv')
    if os.path.exists(f):
        return pd.read_csv(f)
    em = st.em()
    g = st.load('dynamics.json')['groups']
    W = st.windows()
    spec = st.heldout_specs([REF])[0]
    specs = [{**spec, 'cell': c} for c in CELLS]
    rows = []
    for t in ident.prepare_tests(st.ds, specs, W, em.ocp):
        gg, q = ident.test_groups(t, g, em.ocp)
        V = ident.add_bias(em.simulate(gg, t['I'], t['dt'], T=t['T'], q_start=q), t, gg, q)[0].cpu().numpy()
        m = t['mask'] & np.isfinite(V)
        T = float(np.mean(t['T']) - 273.15)
        rows.append(dict(cell=t['cell'], T_C=T, T_group=st.nominal_T(t['cell']),
                         rmse_mV=1e3 * float(np.sqrt(np.mean((V - t['V'])[m] ** 2)))))
        print(name, rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f, index=False)
    return d


if __name__ == '__main__':
    for s in sys.argv[1:]:
        print(s, 'mean %.1f mV' % calib_wltp(s).rmse_mV.mean(), flush=True)
