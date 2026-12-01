"""Compare the 0.10 s dwell with 0.25 s dwell and the original APF suite."""
from collections import Counter
import csv
import json
from pathlib import Path

roots = {
    'original_apf': Path('outputs/apf_ten_scenarios_15deg'),
    'dwell_025': Path('outputs/apf_ten_scenarios_heading_hold'),
    'dwell_010': Path('outputs/apf_ten_scenarios_heading_hold_dwell010'),
}
summaries = {label: json.loads((root / 'summary.json').read_text()) for label, root in roots.items()}
assert all(len(rows) == 10 for rows in summaries.values()), 'All suites must be complete'
lookup = {label: {r['id']: r for r in rows} for label, rows in summaries.items()}
cases = []
for result in summaries['dwell_010']:
    case_id = result['id']
    old = json.loads((roots['dwell_025'] / case_id / 'apf.json').read_text())
    new = json.loads((roots['dwell_010'] / case_id / 'apf.json').read_text())
    for key in ('scenario', 'seed', 'frame_dt', 'control_dt', 'rl_config', 'policy_path'):
        assert old[key] == new[key], (case_id, key)
    changes = {key: [old['navigation'][key], value] for key, value in new['navigation'].items()
               if old['navigation'][key] != value}
    assert changes == {'heading_settle_seconds': [0.25, 0.10]}, changes
    with (roots['dwell_010'] / case_id / 'apf.csv').open() as source:
        frames = list(csv.DictReader(source))
    accepted = []
    for i, row in enumerate(frames):
        if i == 0 or row['anymal_heading_accept_count'] != frames[i-1]['anymal_heading_accept_count']:
            accepted.append(dict(time=float(row['time']), heading_radians=float(row['anymal_held_heading'])))
    cases.append(dict(id=case_id, name=result['name'],
                      outcomes={label: by_id[case_id]['termination'] for label, by_id in lookup.items()},
                      end_times_s={label: by_id[case_id]['end_time_s'] for label, by_id in lookup.items()},
                      accepted_headings=accepted,
                      minimum_surface_clearance_m=result['minimum_surface_clearance_m'],
                      final_goal_distance_m=result['anymal_final_goal_distance_m']))

report = dict(only_changed_parameter={'heading_settle_seconds': [0.25, 0.10]},
              outcomes={label: dict(Counter(r['termination'] for r in rows)) for label, rows in summaries.items()},
              total_simulated_seconds={label: sum(r['end_time_s'] for r in rows) for label, rows in summaries.items()},
              cases=cases)
output = roots['dwell_010']
(output / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
lines = ['Ten APF cases: shortened settling dwell',
         'Only changed setting: heading_settle_seconds 0.25 -> 0.10.',
         'Same scenarios, seed, policy, 15 deg turn limit, 3 deg error, 5 deg/s yaw rate and 5 s settle timeout.', '']
lines.extend(label + ': ' + str(counts) for label, counts in report['outcomes'].items())
lines += ['', 'Case                      Original APF          Dwell 0.25 s             Dwell 0.10 s             End(s)  Accepted']
for case in cases:
    lines.append('{:25} {:21} {:24} {:24} {:6.3f} {:9}'.format(
        case['id'], case['outcomes']['original_apf'], case['outcomes']['dwell_025'],
        case['outcomes']['dwell_010'], case['end_times_s']['dwell_010'], len(case['accepted_headings'])))
lines += ['', 'Each case is one deterministic seed-0 run. Timeout is not success; footprint overlap is an estimated planar collision criterion.']
(output / 'comparison.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
