"""Small mapping tests; no archived experiment outputs are modified."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import Bounds
from scipy.sparse import csc_matrix


SPEC = importlib.util.spec_from_file_location('heatmap_notice_tested', Path(__file__).with_name('notice.py'))
NOTICE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NOTICE)


def inputs():
    n = 4
    raw = pd.DataFrame(dict(
        tes_charge_mw_th=[.2, 0., .3, 0.],
        tes_discharge_mw_th=[0., .1, 0., .1],
        ess_charge_mw=[0., .1, 0., .2],
        ess_discharge_mw=[.1, 0., .2, 0.],
        tes_energy_start_mwh_th=[5., 5.1, 5.2, 5.3],
        tes_energy_end_mwh_th=[5.1, 5.2, 5.3, 5.4],
        ess_energy_start_mwh=[2., 2.1, 2.2, 2.3],
        ess_energy_end_mwh=[2.1, 2.2, 2.3, 2.4]))
    nv = 8*n+2
    low, high = np.zeros(nv), np.full(nv, 10.)
    ints = np.zeros(nv, dtype=np.uint8)
    for mode in (3*n+1, 7*n+2):
        ints[mode:mode+n] = 1
        high[mode:mode+n] = 1.
    return raw, dict(c=np.zeros(nv), integrality=ints,
                     bounds=Bounds(low, high),
                     constraints=SimpleNamespace(A=csc_matrix((8*n, nv))),
                     options={'test': True})


def intercept(raw, k, args):
    seen = {}
    def fake(c, **kwargs):
        seen.update(kwargs)
        return 'captured'
    with patch.object(NOTICE.kernel, 'milp', fake):
        with NOTICE.frozen_prefix(raw, k) as evidence:
            assert NOTICE.kernel.milp(**args) == 'captured'
        assert NOTICE.kernel.milp is fake
    return seen, evidence


def test_prefix_column_mapping_and_notice_boundary():
    raw, args = inputs()
    original_lo, original_hi = args['bounds'].lb.copy(), args['bounds'].ub.copy()
    seen, evidence = intercept(raw, 2, args)
    low, high = seen['bounds'].lb, seen['bounds'].ub
    for offset, col in ((0, 'tes_charge_mw_th'), (4, 'tes_discharge_mw_th'),
                        (17, 'ess_charge_mw'), (21, 'ess_discharge_mw')):
        np.testing.assert_array_equal(low[offset:offset+2], raw[col].to_numpy()[:2])
        np.testing.assert_array_equal(high[offset:offset+2], raw[col].to_numpy()[:2])
        assert low[offset+2] == 0. and high[offset+2] == 10.
    np.testing.assert_allclose(low[8:11], [5., 5.1, 5.2])
    np.testing.assert_allclose(high[25:28], [2., 2.1, 2.2])
    assert low[11] == 0. and high[11] == 10.
    assert low[28] == 0. and high[28] == 10.
    np.testing.assert_array_equal(args['bounds'].lb, original_lo)
    np.testing.assert_array_equal(args['bounds'].ub, original_hi)
    assert evidence['fixed_control_values'] == 8
    assert evidence['fixed_energy_values'] == 6
    assert evidence['solver_calls'] == 1
    assert evidence['maximum_bound_roundoff_clipping'] == 0.
    assert seen['constraints'] is args['constraints']
    assert seen['options'] is args['options']


def test_zero_prefix_keeps_all_controls_free():
    raw, args = inputs()
    seen, evidence = intercept(raw, 0, args)
    assert evidence['fixed_control_values'] == 0
    assert evidence['fixed_energy_values'] == 2
    for offset in (0, 4, 17, 21):
        np.testing.assert_array_equal(seen['bounds'].lb[offset:offset+4], np.zeros(4))
        np.testing.assert_array_equal(seen['bounds'].ub[offset:offset+4], np.full(4, 10.))
    assert seen['bounds'].lb[8] == seen['bounds'].ub[8] == 5.
    assert seen['bounds'].lb[25] == seen['bounds'].ub[25] == 2.


def test_full_prefix_freezes_terminal_states():
    raw, args = inputs()
    seen, evidence = intercept(raw, 4, args)
    assert not evidence['notice_bin_is_adjustable']
    assert seen['bounds'].lb[12] == seen['bounds'].ub[12] == 5.4
    assert seen['bounds'].lb[29] == seen['bounds'].ub[29] == 2.4


@pytest.mark.parametrize('bad', [-1, 5, 1.5, True])
def test_invalid_notice_indices(bad):
    raw, _ = inputs()
    with pytest.raises(ValueError, match='notice_index'):
        with NOTICE.frozen_prefix(raw, bad):
            pass


def test_conflicting_bound_is_not_relaxed():
    raw, args = inputs()
    args['bounds'].ub[0] = .1
    with pytest.raises(ValueError, match='conflicts'):
        intercept(raw, 2, args)
    assert args['bounds'].ub[0] == .1


def test_numerical_endpoint_clips_inward_only():
    raw, args = inputs()
    raw.loc[0, 'tes_energy_start_mwh_th'] = 5. + 2e-10
    args['bounds'].lb[8] = args['bounds'].ub[8] = 5.
    seen, evidence = intercept(raw, 1, args)
    assert seen['bounds'].lb[8] == seen['bounds'].ub[8] == 5.
    assert 0 < evidence['maximum_bound_roundoff_clipping'] < 1e-9


def test_invalid_baseline_states_or_controls():
    raw, _ = inputs()
    raw.loc[1, 'tes_energy_start_mwh_th'] = 6.
    with pytest.raises(ValueError, match='Discontinuous'):
        with NOTICE.frozen_prefix(raw, 2):
            pass
    raw, _ = inputs()
    raw.loc[0, 'tes_discharge_mw_th'] = .1
    with pytest.raises(ValueError, match='simultaneous'):
        with NOTICE.frozen_prefix(raw, 2):
            pass


def test_layout_mismatch_rejected():
    raw, args = inputs()
    args['c'] = np.zeros(1)
    with pytest.raises(RuntimeError, match='layout'):
        intercept(raw, 2, args)
