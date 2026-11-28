"""Independently verify exported voluntary decisions without optimizing.

Recompute accounts, SOC dynamics, PCC P/Q, contract delivery and notification
prefix from CSV values. Validate all exported AC interval results; the runner
performed the AC solves, while this verifier independently checks their limits.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT

HERE = Path(__file__).resolve().parent
DT = 1 / 12
PORTS = ('ess_charge_mw', 'ess_discharge_mw', 'tes_charge_mw_th', 'tes_discharge_mw_th')
STATES = ('ess_energy_start_mwh', 'ess_energy_end_mwh',
          'tes_energy_start_mwh_th', 'tes_energy_end_mwh_th')


def close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def verify(out):
    setup, summary = read(out / 'setup.json'), read(out / 'summary.json')
    cfg = setup['config']
    raw = pd.read_csv(ROOT / cfg['baseline_dir'] / 'schedule_and_ac_5min.csv')
    table = pd.read_csv(out / 'comparison.csv')
    original = pd.read_csv(ROOT / cfg['reference_heatmap_dir'] / 'comparison.csv')
    caps = pd.read_csv(ROOT / setup['physical_cap_csv'])
    assert summary['experiment_completed'] and summary['all_inputs_unchanged']
    assert cfg['upstream_limit_mva'] == 32 and cfg['maximum_service_mw'] == 1
    assert cfg['duration_hours'] == 1 and len(raw) == len(caps) == 1438
    expected = {(h, p) for h in range(14, 20) for p in (0, 20, 30, 114, 150)}
    assert len(table) == 30 and not table.duplicated(['start_hour', 'reward_krw_per_kwh']).any()
    assert set(zip(table.start_hour, table.reward_krw_per_kwh)) == expected
    for p, digest in read(out / 'input_hashes.json').items():
        assert sha(ROOT / p) == digest, f'Changed input: {p}'
    for p, digest in read(out / 'output_manifest.json').items():
        assert sha(out / p) == digest, f'Changed output: {p}'

    times = pd.DatetimeIndex(pd.to_datetime(raw.tariff_timestamp_kst, utc=True)).tz_convert('Asia/Seoul')
    notice = pd.Timestamp(cfg['notice_timestamp_kst'])
    ni, = np.flatnonzero(times == notice)
    ni = int(ni)
    assert ni == setup['notice_index'] == summary['notice_index'] == 1025
    groups = pd.Series(np.arange(len(raw)), index=times).groupby(times.floor('15min'))
    all_blocks = [g.to_numpy() for _, g in groups if len(g) == 3]
    blocks = np.asarray([b for b in all_blocks if raw.tou_period.iloc[b[0]] != 'off_peak'])
    assert len(blocks) == 224 and len(all_blocks) == 478
    for block in blocks:
        assert len(set(raw.tou_period.iloc[block])) == 1
    wear, rate, floor = (cfg[k] for k in ('discharge_wear_krw_per_kwh',
        'demand_rate_krw_per_kw_month', 'effective_external_billing_floor_mw'))
    assert wear == 21 and rate == 9810 and floor == 0
    ec, tc = setup['storage']['ess'], setup['tes']
    coeff = setup['marginal_pcc_coefficients']
    ca, cb = coeff['increase_mwe_per_mwth'], coeff['reduction_mwe_per_mwth']
    assert ec['hourly_retention_fraction'] == tc['hourly_retention_fraction'] == 1
    # Recover the archived facility PF from baseline P/Q rather than impose a
    # new PF on net PCC import. ESS contributes active power but zero Q.
    tan_phi = np.asarray(raw.pcc_q_mvar / raw.facility_p_mw)
    close(tan_phi, np.full(len(raw), tan_phi[0]))
    close(tan_phi[0], np.tan(np.arccos(.98)))

    def costs(rows):
        purchase = 1000 * DT * np.dot(rows.pcc_reconstructed_mw, rows.price_krw_per_kwh)
        degradation = 1000 * DT * wear * rows.ess_discharge_mw.sum()
        peak = rows.pcc_reconstructed_mw.to_numpy()[blocks].mean(axis=1).max()
        basic = 1000 * rate * max(floor, peak)
        return dict(purchase=float(purchase), wear=float(degradation), basic=float(basic),
                    total=float(purchase + degradation + basic), peak=float(peak))

    old = costs(raw)
    close(old['total'], setup['baseline_statistics']['total_cost_krw_conditional'], .001)
    verified = []
    for exported in table.to_dict('records'):
        name = exported['case']
        s = read(out / name / 'summary.json')
        r, event, cert = s['comparison'], s['event'], s['certificate']
        for field in ('accepted_mw', 'revenue_krw', 'additional_total_krw', 'additional_net_profit_krw'):
            close(r[field], exported[field], 1e-6)
        assert s['all_passed'] and s['candidate_physical_audit']['passed']
        assert cert['continuous_quantity'] and cert['quantity_grid'] is None
        assert cert['absolute_gap_krw'] <= .02 and cert['primary_absolute_gap_krw'] <= .01
        assert cert['tie_quantity_absolute_gap_mw'] <= cert['tie_quantity_tolerance_mw'] <= 1e-6
        assert cert['maximum_constraint_violation'] <= 1e-8
        close(abs(cert['net_objective_excluding_constants_krw'] -
                  cert['global_lower_bound_excluding_constants_krw']), cert['absolute_gap_krw'], 2e-6)
        j, k = event['start_index'], event['end_index_exclusive']
        q, price = r['accepted_mw'], r['reward_krw_per_kwh']
        assert k - j == 12 and ni < j and 0 <= q <= 1 + 1e-7
        assert times[j] == pd.Timestamp(event['start_kst'])
        assert times[k-1] + pd.Timedelta(minutes=5) == pd.Timestamp(event['end_kst'])
        assert times[j].date().isoformat() == cfg['request_date_kst']
        assert times[j].hour == r['start_hour'] and times[j].minute == 0
        assert pd.Timestamp(event['notice_kst']) == notice
        rows = pd.read_csv(out / name / 'schedule_and_ac_5min.csv')
        assert len(rows) == 1438
        np.testing.assert_array_equal(rows.timestamp_utc, raw.timestamp_utc)
        np.testing.assert_array_equal(rows.tariff_timestamp_kst, raw.tariff_timestamp_kst)
        np.testing.assert_array_equal(rows.tou_period, raw.tou_period)
        close(rows.price_krw_per_kwh, raw.price_krw_per_kwh, 0)
        for c in PORTS + STATES + ('pcc_reconstructed_mw',):
            close(rows[c].iloc[:ni], raw[c].iloc[:ni])
        for device in ('ess', 'tes'):
            close(rows[f'{device}_soc_start'].iloc[ni], raw[f'{device}_soc_start'].iloc[ni])
            close([rows[f'{device}_soc_start'].iloc[0], rows[f'{device}_soc_end'].iloc[-1]], [.5, .5])

        pc, pd_, qc, qd = (rows[c].to_numpy() for c in PORTS)
        assert all(np.isfinite(a).all() and a.min() >= -1e-8 for a in (pc, pd_, qc, qd))
        assert max(np.max(pc * pd_), np.max(qc * qd)) <= 1e-10
        assert pc.max() <= ec['charge_limit_mw'] + 1e-7
        assert pd_.max() <= ec['discharge_limit_mw'] + 1e-7
        assert (qc <= caps.tes_max_charge_mw_th + 1e-7).all()
        assert (qd <= caps.tes_max_discharge_mw_th + 1e-7).all()
        ee = np.r_[.5 * ec['energy_capacity_mwh'], .5 * ec['energy_capacity_mwh'] +
                   np.cumsum(DT * (ec['charge_efficiency'] * pc - pd_ / ec['discharge_efficiency']))]
        loss = tc['capacity_loss_fraction_per_hour'] * tc['energy_capacity_mwh_th']
        te = np.r_[.5 * tc['energy_capacity_mwh_th'], .5 * tc['energy_capacity_mwh_th'] +
                   np.cumsum(DT * (tc['charge_efficiency'] * qc - qd / tc['discharge_efficiency'] - loss))]
        for device, energies, capacity, spec in (
                ('ess', ee, ec['energy_capacity_mwh'], ec),
                ('tes', te, tc['energy_capacity_mwh_th'], tc)):
            suffix = 'mwh' if device == 'ess' else 'mwh_th'
            close(rows[f'{device}_energy_start_{suffix}'], energies[:-1])
            close(rows[f'{device}_energy_end_{suffix}'], energies[1:])
            close(rows[f'{device}_soc_start'], energies[:-1] / capacity)
            close(rows[f'{device}_soc_end'], energies[1:] / capacity)
            assert energies.min() >= spec['min_soc'] * capacity - 1e-7
            assert energies.max() <= spec['max_soc'] * capacity + 1e-7
        facility = raw.no_storage_pcc_mw.to_numpy() + ca * qc - cb * qd
        pcc = facility + pc - pd_
        close(rows.facility_p_mw, facility)
        close(rows.pcc_reconstructed_mw, pcc)
        close(rows.pcc_q_mvar, facility * tan_phi)
        close(rows.ess_q_mvar, np.zeros(len(rows)))
        close(rows.pcc_upper_mw, caps.pcc_upper_mw)
        assert pcc.min() >= -1e-7 and (pcc <= caps.pcc_upper_mw + 1e-7).all()
        assert (rows.pcc_q_mvar >= caps.q_min_mvar - 1e-7).all()
        assert (rows.pcc_q_mvar <= caps.q_max_mvar + 1e-7).all()
        offset = tc['pump_mw_per_mw_th'] * (qc + qd) + qc - qd
        close(rows.min_chiller_10s_mw_th, caps.chiller_min_10s_mw_th + offset)
        close(rows.max_chiller_10s_mw_th, caps.chiller_max_10s_mw_th + offset)
        assert rows.min_chiller_10s_mw_th.min() >= -1e-7
        assert rows.max_chiller_10s_mw_th.max() <= setup['model']['plant']['chiller_capacity_mw_th'] + 1e-7
        assert np.isfinite(rows[['head_s_mva','min_voltage_pu','max_voltage_pu','max_line_loading_percent']]).all().all()
        assert rows.head_s_mva.max() <= 32 + 1e-7
        assert rows.min_voltage_pu.min() >= .95 - 1e-7
        assert rows.max_voltage_pu.max() <= 1.05 + 1e-7
        assert rows.max_line_loading_percent.max() <= 100 + 1e-7
        assert s['grid']['intervals'] == 1438 and s['grid']['violation_intervals'] == s['grid']['unresolved_intervals'] == 0

        reduction = raw.pcc_reconstructed_mw.to_numpy() - pcc
        assert reduction[j:k].min() >= q - 1e-7
        credit = q * 1000 * DT * (k - j)
        revenue = price * credit
        close(r['credited_kwh'], credit, .0001)
        close(r['revenue_krw'], revenue, .001)
        close(rows.service_revenue_krw.sum(), revenue, .001)
        close(r['minimum_reduction_mw'], reduction[j:k].min())
        close(r['actual_reduction_kwh'], reduction[j:k].sum() * DT * 1000, .0001)
        expected_credit = np.zeros(len(rows)); expected_credit[j:k] = q
        close(rows.credited_service_mw, expected_credit)
        ed = pd_ - raw.ess_discharge_mw.to_numpy()
        ec_saved = raw.ess_charge_mw.to_numpy() - pc
        td = cb * (qd - raw.tes_discharge_mw_th.to_numpy())
        tc_saved = ca * (raw.tes_charge_mw_th.to_numpy() - qc)
        close(ed + ec_saved + td + tc_saved, reduction)
        close(rows.additional_ess_contribution_mw, ed + ec_saved)
        close(rows.additional_tes_contribution_mw_at_pcc, td + tc_saved)
        now = costs(rows)
        for part in ('purchase', 'wear', 'basic', 'total'):
            close(now[part] - old[part], r[f'additional_{part}_krw'], .001)
        close(now['peak'], r['meter_peak_mw'])
        additional = now['total'] - old['total']
        profit = revenue - additional
        close(profit, r['additional_net_profit_krw'], .001)
        assert additional >= -.02 and profit >= -.02
        candidate = s['optimized_candidate']
        if s['selected_is_archived_baseline']:
            assert r['status'] == 'nonparticipation' and q == revenue == 0
            assert candidate['additional_net_profit_krw'] <= cfg['nonparticipation_tolerance_krw']
            for c in PORTS + STATES + ('pcc_reconstructed_mw',):
                # One extra CSV parse/export cycle may move the last binary bit.
                close(rows[c], raw[c], 1e-12)
            close(additional, 0, .001)
        else:
            assert r['status'] == 'participation' and profit > cfg['nonparticipation_tolerance_krw']
            close(q, cert['accepted_mw'])
            close(profit, candidate['additional_net_profit_krw'], .001)
            omitted = DT * 1000 * np.dot(rows.no_storage_pcc_mw, rows.price_krw_per_kwh) + floor * rate * 1000
            close(now['total'] - revenue - omitted, cert['net_objective_excluding_constants_krw'], .001)
        if price == 0:
            assert q == profit == 0 and s['selected_is_archived_baseline']
        old_candidates = original[(original.start_hour == r['start_hour']) & (original.status == 'optimal')]
        old_profits = price * old_candidates.request_mw * 1000 - old_candidates.additional_total_krw
        best_old = max(0., float(old_profits.max())) if len(old_profits) else 0.
        assert profit >= best_old - .03, (name, profit, best_old)
        verified.append(dict(case=name, accepted_mw=q, credited_kwh=credit, profit_krw=float(profit),
            previous_discrete_best_profit_krw=best_old, continuous_not_worse_than_discrete=True,
            ac_intervals_checked=1438, maximum_head_s_mva=float(rows.head_s_mva.max()),
            minimum_voltage_pu=float(rows.min_voltage_pu.min()),
            certificate_gap_krw=cert['absolute_gap_krw'], prefix_and_soc_passed=True))

    for hour, group in table.groupby('start_hour'):
        group = group.sort_values('reward_krw_per_kwh')
        assert (np.diff(group.accepted_mw) >= -1e-6).all(), hour
        assert (np.diff(group.additional_net_profit_krw) >= -.02).all(), hour
        # Optimal net profit is a convex, nondecreasing function of offered price.
        slopes = np.diff(group.additional_net_profit_krw) / np.diff(group.reward_krw_per_kwh)
        assert (np.diff(slopes) >= -.01).all(), (hour, slopes)
    result = dict(passed=True, case_count=len(verified), independent_accounts_and_storage_replay=True,
        previous_discrete_candidate_lower_bound_passed=True, monotone_quantity_and_profit=True,
        convex_profit_curve=True, frozen_baseline_and_notice_verified=True,
        ac_scope='All exported 1,438-bin AC metrics per case checked; no second power-flow run or optimization.',
        cases=verified)
    dump(out / 'independent_verification.json', result)
    print({k: v for k, v in result.items() if k != 'cases'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs' / HERE.name)
    verify(parser.parse_args().out.resolve())
