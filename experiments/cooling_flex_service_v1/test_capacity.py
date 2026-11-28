import numpy as np
import pytest
from capacity import maximum_uniform_reduction


def setup_solver(lim,unresolved=False):
    def solve(d):
        if d>lim:
            return dict(status="time_limit" if unresolved else "infeasible",
                        feasible=False,solver={"status_code":1 if unresolved else 2})
        return dict(status="optimal",feasible=True,solver={"status_code":0},checks={"soc":True},
                    schedule={"pcc_mw":[5.,5.-d,5.-d,5.]})
    return solve


def service(cap,**kw):
    return maximum_uniform_reduction(np.full(4,5.),np.full(4,5.),[1,2],1.,[2.,2.,1.,2.],.25,cap,**kw)


def test_relaxed_upper_is_attainable():
    c,s=service(setup_solver(1.25))
    assert c["feasible_lower_mw"]==c["upper_mw"]==1.25 and c["instantaneous_binding_index"]==2
    assert min(s["schedule"]["pcc_mw"])==3.75


def test_energy_limited_solution_safely_bracketed_and_prior_request_reused():
    solve=setup_solver(.79108)
    c,_=service(solve,known_solutions={.5:solve(.5),0.:solve(0.)})
    assert c["feasible_lower_mw"]<=.79108<c["upper_mw"] and c["bracket_width_mw"]<=.0001


def test_unresolved_solver_is_not_proof_of_infeasibility():
    with pytest.raises(RuntimeError,match="Indeterminate"):
        service(setup_solver(.7,True))


def test_cannot_average_delivery_across_weak_slots():
    def bad(d):
        s=setup_solver(1.25)(d)
        if d: s["schedule"]["pcc_mw"][2]+=.01
        return s
    with pytest.raises(ValueError,match="every requested"):
        service(bad)
