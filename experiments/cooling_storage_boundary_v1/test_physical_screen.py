import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_s = importlib.util.spec_from_file_location("_screen_test", Path(__file__).with_name("physical_screen.py"))
_mod = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_mod)
RadialHeadLowerBound = _mod.RadialHeadLowerBound


def toy():
    return SimpleNamespace(n=2, slack=0, vs=1.0, vmax=np.array([1.05,1.05]),
        ys=np.array([1/(.01+.02j)]), ysh=np.array([.01j]),
        f=np.array([0]), t=np.array([1]), aidc_bus=1,
        background_s=np.array([0j,0j]), sbase=10.)


def test_cut_bound_includes_only_half_end_shunt_before_series_losses():
    bound=RadialHeadLowerBound(toy())(np.array([1.]),np.array([7.]),np.array([2.]))[0]
    qb=.2-.005*1.05**2
    current2=(.7**2+qb**2)/1.05**2
    expected=10*math.hypot(.7+.01*current2,qb+.02*current2-.005)
    assert bound == pytest.approx(expected)


def test_nonmonotone_or_disabled_relaxations_rejected():
    nt=toy()
    nt.ys=-nt.ys
    with pytest.raises(ValueError,match="nonnegative"):
        RadialHeadLowerBound(nt)


def test_reversed_line_orientation_does_not_change_bound():
    x=toy()
    y=toy()
    y.f,y.t=y.t,y.f
    args=(np.array([1.]),np.array([7.]),np.array([2.]))
    np.testing.assert_allclose(RadialHeadLowerBound(x)(*args),RadialHeadLowerBound(y)(*args))
