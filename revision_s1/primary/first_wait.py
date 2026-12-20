"""Decompose startup delays into the first follow-up and all later waits.

Place this file beside comparison.py, parameters.json and blocks.csv.
Run python first_wait.py. The replay uses the original first observations
including paths that signal immediately. On these paths h2 contributes zero.
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from comparison import (ACTIONS, BLOCKS, FAULTS, M, N_FAULT, TEST_SEED, W,
                        innovation, update)

ROOT = Path(__file__).resolve().parent


def first_saving(seed, fault, limit, score_cuts, trend_cuts):
    rng = np.random.default_rng(seed)
    first = np.full((M, N_FAULT), 4, dtype=int)
    raw = innovation(rng, fault, first)
    assert np.array_equal(raw[0], raw[2])
    _, q = update(np.zeros((3,N_FAULT,5)), raw[0])
    score = q.max(axis=0)/limit
    w_score = ACTIONS[np.searchsorted(score_cuts, score, side='right')]
    w_trend = ACTIONS[np.searchsorted(trend_cuts, score + W*score/4, side='right')]
    saved = np.where(score < 1., w_score - w_trend, 0)
    # Verify the threshold identity observation by observation.
    threshold = trend_cuts/(1+W/4)
    signed = ((score[:,None] < score_cuts).astype(int) -
              (score[:,None] < threshold).astype(int)) @ np.array([4,2,1])
    np.testing.assert_array_equal(saved, signed)
    return saved.mean()


def main():
    parameters = json.loads((ROOT/'parameters.json').read_text())
    limit = parameters['Score']['limit']
    assert all(parameters[k]['limit'] == limit for k in ('Trend','First'))
    cuts = [np.array(parameters[k]['values']) for k in ('Score','Trend')]
    with (ROOT/'blocks.csv').open() as stream:
        data = {(int(r['Block']),r['Policy']):r for r in csv.DictReader(stream)}
    out = []
    means = []
    for block in range(BLOCKS):
        results = []
        for j,fault in enumerate(FAULTS,1):
            seed = TEST_SEED + 10*block + j
            saving = first_saving(seed, fault, limit, *cuts)
            score, first, trend = (float(data[block,k][fault])
                                   for k in ('Score','First','Trend'))
            results.append([score-trend, saving, score-trend-saving,
                            score-first, score-first-saving, first-trend])
            out.append([block, fault, *results[-1]])
        results.append(np.mean(results,axis=0))
        out.append([block, 'Mean_delay', *results[-1]])
        means.append(results)
    fields = ['Score_minus_trend', 'First_wait_saving', 'Later_score_minus_trend',
              'Score_minus_startup', 'Later_score_minus_startup', 'Startup_minus_trend']
    with (ROOT/'first_wait_blocks.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Block','Scenario',*fields])
        writer.writerows(out)
    with (ROOT/'first_wait_summary.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Scenario','Contrast','Mean','Low95','High95'])
        for scenario, arr in zip((*FAULTS, 'Mean_delay'), np.transpose(means, (1,2,0))):
            for name, x in zip(fields, arr):
                half = t.ppf(.975,BLOCKS-1)*x.std(ddof=1)/np.sqrt(BLOCKS)
                writer.writerow([scenario, name, x.mean(), x.mean()-half, x.mean()+half])
                print(scenario,name,x.mean(),x.mean()-half,x.mean()+half)


if __name__ == '__main__':
    main()
