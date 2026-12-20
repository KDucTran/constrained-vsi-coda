"""Decompose the independently validated delays after the alarm-limit refit.

Run python precision_first.py after precision.py. This reuses the first-wait
identity from first_wait.py on exactly the same observations as precision.py.
"""
import csv
import numpy as np
from precision import ROOT, CUTS, BLOCKS, TEST_SEED, N_FAULT, interval
import comparison as c
import first_wait
import json


def main():
    first_wait.N_FAULT = N_FAULT
    limits = json.loads((ROOT/'precision_limits.json').read_text())
    assert limits['Score'] == limits['First'] == limits['Trend']
    with (ROOT/'precision_blocks.csv').open() as stream:
        data = {(int(r['Block']),r['Policy']):r for r in csv.DictReader(stream)}
    out, means = [], []
    for block in range(BLOCKS):
        results = []
        for j,fault in enumerate(c.FAULTS,1):
            seed = TEST_SEED + 10*block + j
            saving = first_wait.first_saving(seed, fault, limits['Score'], CUTS[0], CUTS[2])
            score, startup, trend = (float(data[block,k][fault])
                                     for k in ('Score','First','Trend'))
            results.append([score-trend, saving, score-trend-saving,
                            score-startup, score-startup-saving, startup-trend])
            out.append([block, fault, *results[-1]])
        results.append(np.mean(results,axis=0))
        out.append([block, 'Mean_delay', *results[-1]])
        means.append(results)
    fields = ['Score_minus_trend', 'First_wait_saving', 'Later_score_minus_trend',
              'Score_minus_startup', 'Later_score_minus_startup', 'Startup_minus_trend']
    c.write_csv('precision_first_blocks.csv', ['Block','Scenario',*fields],out)
    summaries = [[scenario, name, *interval(x)]
                 for scenario,arr in zip((*c.FAULTS,'Mean_delay'),np.transpose(means, (1,2,0)))
                 for name,x in zip(fields,arr)]
    c.write_csv('precision_first_summary.csv',
                ['Scenario','Contrast','Mean','Low95','High95'], summaries)
    for row in summaries:
        print(*row)


if __name__ == '__main__':
    main()
