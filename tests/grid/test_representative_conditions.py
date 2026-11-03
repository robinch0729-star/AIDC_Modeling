import copy
import pytest
from aidc.common.experiment_runner import load_experiment_module


def test_rating_changes_feasibility_not_power_flow_or_original():
    study=load_experiment_module('run_ieee33_representative_conditions_v1')
    rows=[dict(converged=True,feasible=True,head_s_mva=30.5,head_overloaded=False,
        under_voltage_buses=[],over_voltage_buses=[],overloaded_branches=[],min_voltage_pu=.96)]
    before=copy.deepcopy(rows)
    result=study.classify_head(rows,30.)
    assert rows==before and not result[0]['feasible'] and result[0]['head_overloaded']
    assert result[0]['head_s_mva']==30.5 and result[0]['min_voltage_pu']==.96
    result=study.classify_head(result,40.)
    assert result[0]['feasible']
    rows[0]['under_voltage_buses']=[18]
    assert not study.classify_head(rows,40.)[0]['feasible']


def test_unresolved_not_disguised_as_feasible():
    study=load_experiment_module('run_ieee33_representative_conditions_v1')
    rows=[dict(converged=False,feasible=False,failure='nonconvergence')]
    assert study.classify_head(rows,40.)==rows
    summary=study.summarize(rows,40.)
    assert summary['unresolved_intervals']==1 and summary['violation_intervals']==0
    with pytest.raises(ValueError): study.classify_head(rows,0)


def test_cap_excess_duration_energy_and_separate_windows():
    study=load_experiment_module('detail_ieee33_representative_conditions_v1')
    result=study.cap_excess([1,3,4,1,3],[2,2,2,2,2])
    assert result['intervals']==3
    assert result['duration_h']==pytest.approx(.25)
    assert result['energy_mwh']==pytest.approx(4/12)
    assert result['longest_window_h']==pytest.approx(2/12)
    assert len(result['windows'])==2
