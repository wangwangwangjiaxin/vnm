import unittest
from collections import Counter
from scripts.revised_controls.shuffle_input_images import shuffled_images
from scripts.revised_controls.gate_variants import variant
from scripts.revised_controls.select_alternative import select


class RevisedControls(unittest.TestCase):
    def test_shuffle_preserves_text_and_images(self):
        rows=[dict(id=str(i),lang='bn',split='test',src_en=str(i),target='ref',image=f'{v}.jpg',image_id=v) for i,v in enumerate(['a','a','b','c'])]
        result=shuffled_images(rows,42)
        self.assertEqual(Counter(r['image_id'] for r in rows),Counter(r['image_id'] for r in result))
        for a,b in zip(rows,result):
            self.assertNotEqual(a['image_id'],b['image_id'])
            self.assertEqual((a['id'],a['src_en'],a['target']),(b['id'],b['src_en'],b['target']))
        self.assertEqual(result,shuffled_images(rows,42))
    def test_infeasible_shuffle(self):
        with self.assertRaises(ValueError):
            shuffled_images([{'id':'a','image':'a.jpg'}])
    def test_gate_variants(self):
        ts=dict(margin=.1,entropy=.5,tail=.5,overlap=.5,agreement=.5)
        features=dict(has_k=1,margin=.2,entropy=.2,tail=.6,overlap=.6,agreement=.6)
        rows=[dict(id='a',features=features,thresholds=ts,gate_on=True),dict(id='b',features=dict(features,margin=.01),thresholds=ts,gate_on=False)]
        self.assertEqual([r['gate_on'] for r in variant(rows,'full')],[True,False])
        self.assertEqual([r['gate_on'] for r in variant(rows,'leave-one-out','margin')],[True,True])
        self.assertEqual(sum(r['gate_on'] for r in variant(rows,'random',seed=42)),1)
        self.assertFalse(any(r['gate_on'] for r in variant(rows,'always-keep')))
        self.assertTrue(all(r['gate_on'] for r in variant(rows,'always-remove')))
    def test_alternative_pool(self):
        rows=[dict(id='a',gate_on=True),dict(id='b',gate_on=False)]
        candidates={'text':['t1','t2'],'fusion':['f1','f2'],'fusion_kw':['k1','k2']}
        scores=[dict(id=i,text=10,fusion=2,fusion_kw=1) for i in ('a','b')]
        self.assertEqual([r['picked'] for r in select(rows,candidates,'external',external=scores)],['fusion','text'])
        self.assertEqual([r['picked'] for r in select(rows,candidates,'fixed-fusion_kw')],['fusion_kw','fusion_kw'])
        self.assertNotEqual(select(rows,candidates,'random')[0]['picked'],'text')
