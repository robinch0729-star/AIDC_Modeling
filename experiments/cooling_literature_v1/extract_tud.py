"""Read-only TUD extraction for indirect comparison, without fitting a model.

Run with the bundled document-analysis Python. Original workbook is immutable.
The first 120 hourly labels are selected chronologically BEFORE running any
facility/grid scenario, not selected to produce a desired feasibility result.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/cooling_literature_v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    mapping_path = ROOT/'experiments/tud_measurement_boundary_v1/channel_map.json'
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    source = ROOT.parent/mapping['source_workbook']
    before = digest(source)
    assert before == mapping['expected_sha256'][mapping['source_workbook']]
    raw = pd.read_excel(source, sheet_name='Sheet1')
    times = pd.to_datetime(raw['time'])
    assert len(times) == 744 and not times.duplicated().any()
    assert (times.diff().dropna().dt.total_seconds() == 3600).all()
    definitions = [dict(zip(mapping['channel_fields'], row)) for row in mapping['channels']]
    selected = {}
    for group in ('it_kw', 'rack_loop_pumps_kw', 'ambient_temperature_c'):
        channels = [d for d in definitions if d['group'] == group]
        expected = {'it_kw':4, 'rack_loop_pumps_kw':8, 'ambient_temperature_c':1}[group]
        assert len(channels) == expected
        values = []
        for d in channels:
            series = pd.to_numeric(raw[d['channel']], errors='raise').to_numpy(float)
            assert np.isfinite(series).all()
            factor = .001 if d['raw_unit'] == 'watt' else 1.
            values.append(series*factor)
        selected[group] = np.sum(values, axis=0)
    frame = pd.DataFrame({'time_as_in_excel': times, **selected})
    ambient = selected['ambient_temperature_c']
    stats = {
        'source_workbook':str(source), 'source_sha256':before,
        'channel_map_sha256':digest(mapping_path), 'sheet':'Sheet1',
        'source_range':'A1:AN745', 'records':len(frame),
        'it_channels':4, 'pump_channels':8,
        'it_mean_kw':float(selected['it_kw'].mean()),
        'rack_loop_pumps_mean_kw':float(selected['rack_loop_pumps_kw'].mean()),
        'ratio_of_sample_means_pct':float(100*selected['rack_loop_pumps_kw'].mean()/selected['it_kw'].mean()),
        'ambient_all_month_c':dict(min=float(ambient.min()),mean=float(ambient.mean()),max=float(ambient.max())),
        'ambient_window':dict(start=str(times.iloc[0]), last_label=str(times.iloc[119]),
            hourly_labels=120, selection='First 120 consecutive hourly labels, chronological selection',
            min_c=float(ambient[:120].min()),mean_c=float(ambient[:120].mean()),max_c=float(ambient[:120].max())),
        'time_semantics':mapping['time_semantics'],
        'use':'Indirect pump-scale comparison and synthetic ambient-input scenario; no regression or calibration.',
        'limitations':[
            'Pump groups are functionally related but not identical hydraulic boundaries across facilities.',
            'A ratio of arithmetic sample means, not full cooling power, PUE, or an energy-meter ratio.',
            'Hourly labels are treated as held inputs only in the hypothetical scenario. No claim of 5-minute measurements.',
            'TUD March 2025 and Azure May 2024 are not simultaneous measurements.',
            'No TUD flow, differential pressure, rated efficiency or return temperature is inferred.'
        ]}
    assert digest(source) == before
    OUT.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUT/'tud_indirect_inputs_1h.csv',index=False,encoding='utf-8-sig')
    (OUT/'tud_indirect_source.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
