import numpy as np
import pytest
import yaml

from aegisloop.mlp import GaussianMLP, Settings
from aegisloop.mlp_screen import PROTOCOL
from aegisloop.mlp_screen_review import group_masks, select


def candidate(name, crps=1., nll=2., coverage=.2, rmse=4., parameters=5282):
    return dict(candidate=name,crps_z=crps,nll_z=nll,transition_coverage=coverage,
                RMSE_kW=rmse,parameters=parameters)


def test_floor_rule_includes_limits_and_stops_on_failure():
    original = candidate("original")
    floor = candidate("F1",crps=1.05,nll=1.5,coverage=.2+.1)
    assert select("MT_131",[original,floor]) is floor
    for field, value in (("crps_z",1.051),("nll_z",1.501),("transition_coverage",.299),("RMSE_kW",np.inf)):
        assert select("MT_131",[original,floor | {field:value}]) is None


def test_capacity_preference_requires_all_three_conditions():
    original = candidate("original")
    small = candidate("C1",crps=1.009,parameters=2130)
    assert select("MT_161",[small,original]) is small
    for field,value in (("crps_z",1.011),("nll_z",2.01),("RMSE_kW",4.01)):
        assert select("MT_161",[original,small | {field:value}]) is original
    assert select("MT_161",[original,candidate("R2"),candidate("R1")])["candidate"]=="R1"


def test_exact_restart_and_sustained_zero_masks():
    history = np.zeros((4,48))
    history[1,-1] = 5
    history[2,0] = 2
    groups = group_masks(np.array([2,0,0,0]),history)
    assert groups["leaving_zero"].tolist()==[True,False,False,False]
    assert groups["entering_zero"].tolist()==[False,True,False,False]
    assert groups["last_six_zero"].tolist()==[True,False,True,True]
    assert not groups["all_48_inputs_zero"][2]


def test_protocol_is_single_factor_and_parameter_counts_match():
    candidates = yaml.safe_load(PROTOCOL.read_text())["candidates"]
    assert list(candidates)==["MT_131","MT_161"]
    for changes in candidates.values():
        for name,change in changes.items():
            assert len(change)==1
            model = GaussianMLP(Settings(**change))
            assert sum(p.numel() for p in model.parameters())==(2130 if name=="C1" else 5282)
