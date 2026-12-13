#!/usr/bin/env python3
"""Validate transcribed aggregate results without running model inference."""
import csv
from pathlib import Path
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP


def main():
    root=Path(__file__).resolve().parents[1]/'results'
    def read(name):
        with (root/name).open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    rows=read('full_metrics.csv')
    assert Counter(r['table'] for r in rows)=={'XIV':60,'XV':60,'XVI':20,'XVII':56,'XVIII':42,'XIX':20}
    keys={(r['table'],r['dataset'],r['target'],r['method']) for r in rows}
    assert len(keys)==258
    cols=['BLEU','chrF++','COMET_x100','XCOMET_x100']
    for r in rows:
        vals=[Decimal(r[k]) for k in cols]
        assert all(0<=v<=100 for v in vals), r
        assert (sum(vals)/4).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)==Decimal(r['Avg_from_displayed_metrics']),r
    u=[r for r in rows if (r['dataset'],r['target'],r['method'])==('UMMT','uy','Fusion-ICL')]
    assert len(u)==1 and [u[0][k] for k in cols]==['2.38','30.12','60.17','54.11'] and u[0]['Avg_from_displayed_metrics']=='36.70'
    main_rows, ctrl_rows=read('main_results.csv'),read('candidate_count_controls.csv')
    assert len(main_rows)==218 and len(ctrl_rows)==40 and main_rows+ctrl_rows==[r for r in rows if r['table'] not in ('XVI','XIX')]+[r for r in rows if r['table'] in ('XVI','XIX')]
    print('[PASS] 258 aggregate records, 1032 metric values, arithmetic and corrected Fusion-ICL row')


if __name__=='__main__':
    main()
