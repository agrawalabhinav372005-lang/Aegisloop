import numpy as np

from aegisloop.mlp_seed_review import METRICS, decision, safeguard, summarize
from aegisloop.mlp_seeds import SEEDS


def panel(name,crps,nll,coverage):
    return [dict(candidate=name,seed=s,crps_z=c,nll_z=nll,restart_coverage=coverage)
            for s,c in zip(SEEDS,crps)]


def test_safeguard_signed_nll_and_limits():
    old = dict(crps_z=1.,nll_z=-2.,restart_coverage=.2)
    new = dict(crps_z=1.05,nll_z=-2.5,restart_coverage=.2+.1)
    assert safeguard(old,new)
    assert not safeguard(old,new | {"nll_z":-2.49})


def test_restart_rule_checks_deployment_and_all_seeds():
    old = panel("original",[1.]*3,2.,.2)
    new = panel("F2",[1.]*3,1.,.4)
    assert decision("MT_131",old+new)=="F2"
    new[0]["restart_coverage"] = .25
    assert decision("MT_131",old+new)==""
    assert decision("MT_131",old+new[1:])==""


def test_decay_choice_pairs_seeds_with_exact_tie():
    a = panel("original",[1.,2.,3.],1.,.1)
    b = panel("R2",[1.,2.,3.],1.,.1)
    assert decision("MT_161",b+a)=="R2"
    b[-1]["crps_z"]+=.1
    assert decision("MT_161",a+b)=="original"
    a[1]["crps_z"]=np.nan
    assert decision("MT_161",a+b)=="R2"


def test_summary_preserves_individual_scores_and_sample_sd():
    rows = [dict(client="MT_313",candidate="original",partition="expert_validation",
                 seed=seed,**dict.fromkeys(METRICS,value)) for seed,value in zip(SEEDS,[1.,2.,3.])]
    result = summarize(rows[::-1])[0]
    assert [result[k] for k in ("seed7","seed21","seed42","mean","sample_sd","minimum","maximum")]==[1,2,3,2,1,1,3]
