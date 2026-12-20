"""Compare a partial or complete replay with supplied full-run summaries."""
from pathlib import Path
import sys
import csv
import numpy as np

def load(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

def compare(expected,observed,skip):
    assert observed and len(observed)<=len(expected)
    count = 0
    for e,o in zip(expected,observed):
        assert e.keys()==o.keys()
        for key in o:
            if key in skip:
                assert o[key]==e[key]
            else:
                np.testing.assert_allclose(float(e[key]),float(o[key]),rtol=0.,atol=1.e-9,
                                           err_msg=f'Check {key} in {list(o.values())[:3]}')
                count += 1
    print(f'{len(observed)} rows, {count} numerical checks passed')

if __name__=='__main__':
    root = Path(__file__).resolve().parent
    other = Path(sys.argv[1]) if len(sys.argv)>1 else root/'replayed'
    ref = root/'results'
    rows = load(other,'blocks')
    assert len(rows)%12==0
    compare(load(ref,'blocks'),rows,['method'])
    if len(rows)==120:
        compare(load(ref,'summary'),load(other,'summary'),['method'])
        compare(load(ref,'contrasts'),load(other,'contrasts'),['baseline','subtract'])
