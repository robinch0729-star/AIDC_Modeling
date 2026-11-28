"""Confirm when changing a frozen (equally optimal) baseline changes firm offers.

Check the old 32-MVA baseline and each 14h award against the new import caps
at every dispatch interval, with identical load, prices, network, and storage.
This is a feasibility witness, not a second 33-MVA service optimization.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]/'outputs'
OLD=ROOT/'workload_flex_114_v1'
NEW=ROOT/'workload_flex_33mva_v1'
TARGET='schedule_and_ac_5min.csv'

def data(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def inputs(old,new):
    for field in ('no_storage_pcc_mw','price_krw_per_kwh'):
        np.testing.assert_allclose(old[field],new[field],rtol=0,atol=1e-8)
    assert old.tariff_timestamp_kst.tolist()==new.tariff_timestamp_kst.tolist()

def readback():
    answer={}
    for sc in ('S1','S4'):
        prev=OLD/sc;now=NEW/sc
        ob=data(prev/'baseline/summary.json');nb=data(now/'baseline/summary.json')
        assert ob['all_passed'] and nb['all_passed'] and ob['head_mva']==32 and nb['head_mva']==33
        r32=pd.read_csv(prev/'baseline'/TARGET);r33=pd.read_csv(now/'baseline'/TARGET)
        e32=pd.read_csv(prev/'h14'/TARGET)
        inputs(r32,r33); inputs(e32,r33)
        c32=ob['statistics']['total_cost_krw_conditional'];c33=nb['statistics']['total_cost_krw_conditional']
        assert abs(c32-c33)<.001
        base_slack=float((r33.pcc_upper_mw-r32.pcc_reconstructed_mw).min())
        award_slack=float((r33.pcc_upper_mw-e32.pcc_reconstructed_mw).min())
        assert min(base_slack,award_slack)>0
        assert max(r32.head_s_mva.max(),e32.head_s_mva.max())<=32+1e-8
        for rel in ('h14','baseline'):
            assert data(prev/rel/'summary.json')['all_passed']
        old_event=data(prev/'h14/summary.json')['comparison'];new_event=data(now/'h14/summary.json')['comparison']
        answer[sc]=dict(cost_33_minus_32_krw=c33-c32,worst_abs_dispatch_difference_mw=float((r32.pcc_reconstructed_mw-r33.pcc_reconstructed_mw).abs().max()),
                        min_slack_33_cap_with_old_baseline_mw=base_slack,min_slack_33_cap_with_old_h14_schedule_mw=award_slack,
                        h14_32_baseline_award_mw=old_event['accepted_mw'],h14_33_baseline_award_mw=new_event['accepted_mw'],
                        h14_instantaneous_firm_ceiling_vs_old_mw=old_event['optimistic_firm_output_ceiling_mw'],
                        h14_instantaneous_firm_ceiling_vs_new_mw=new_event['optimistic_firm_output_ceiling_mw'])
    (NEW/'baseline_tie_witness.json').write_text(json.dumps(answer,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Verified equal-cost reference and archived-service feasibility at 33 MVA:',','.join(answer))

if __name__=='__main__': readback()
