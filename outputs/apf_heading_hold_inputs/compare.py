"""Compare the completed heading-hold suite against the saved 15-degree baseline."""
from collections import Counter
import csv
import json
from pathlib import Path

baseline = Path('outputs/apf_ten_scenarios_15deg')
current = Path('outputs/apf_ten_scenarios_heading_hold')
old_rows = json.loads((baseline / 'summary.json').read_text())
new_rows = json.loads((current / 'summary.json').read_text())
assert len(old_rows) == len(new_rows) == 10, 'Both suites must be complete'
old_by_id = {r['id']: r for r in old_rows}
cases = []
for new in new_rows:
    case_id = new['id']
    old = old_by_id[case_id]
    old_meta = json.loads((baseline / case_id / 'apf.json').read_text())
    new_meta = json.loads((current / case_id / 'apf.json').read_text())
    assert old_meta['scenario'] == new_meta['scenario']
    assert old_meta['seed'] == new_meta['seed']
    assert all(new_meta['navigation'][key] == value for key, value in old_meta['navigation'].items())
    assert new_meta['navigation']['heading_hold'] is True
    with (current / case_id / 'apf.csv').open() as source:
        frames = list(csv.DictReader(source))
    cases.append(dict(
        id=case_id, name=new['name'], baseline=old['termination'],
        baseline_end_s=old['end_time_s'], heading_hold=new['termination'],
        heading_hold_end_s=new['end_time_s'], fall=new['fall'],
        footprint_overlap=new['footprint_overlap'],
        accepted_headings=max(int(r['anymal_heading_accept_count']) for r in frames),
        maximum_stable_seconds=max(float(r['anymal_heading_stable_seconds']) for r in frames),
        minimum_surface_clearance_m=new['minimum_surface_clearance_m'],
        baseline_fall_time_exceeded=bool(old['fall'] and new['end_time_s'] > old['end_time_s']),
    ))

report = dict(
    baseline_outcomes=dict(Counter(r['termination'] for r in old_rows)),
    heading_hold_outcomes=dict(Counter(r['termination'] for r in new_rows)),
    baseline_falls=sum(bool(r['fall']) for r in old_rows),
    heading_hold_falls=sum(bool(r['fall']) for r in new_rows),
    baseline_total_simulated_seconds=sum(r['end_time_s'] for r in old_rows),
    heading_hold_total_simulated_seconds=sum(r['end_time_s'] for r in new_rows),
    same_scenarios_seed_and_existing_navigation_settings=True,
    cases=cases,
)
(current / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
lines = [
    'Ten-case APF comparison: original 15-degree baseline vs heading hold',
    'Same scenarios, seed, and existing navigation settings.',
    'Heading hold: 3 deg error, 5 deg/s yaw rate, 0.25 s dwell, 5 s settle timeout after startup.',
    '',
    'Baseline: ' + str(report['baseline_outcomes']),
    'Heading hold: ' + str(report['heading_hold_outcomes']),
    '',
    'Case                     Baseline              Heading hold             End(s)  Accepted  Max dwell(s)',
]
for case in cases:
    lines.append('{id:24} {baseline:21} {heading_hold:24} {heading_hold_end_s:6.3f} {accepted_headings:9} {maximum_stable_seconds:13.3f}'.format(**case))
lines += ['', 'Interpretation: zero observed falls does not establish a fix when trials end early or fail to accept another heading.',
          'A footprint overlap is the circular-footprint collision criterion, not simulated inter-robot physical contact.']
(current / 'comparison.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
