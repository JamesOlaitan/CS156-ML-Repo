"""Boundary conditions and consistency between review data and the soundtrack."""
import csv
import json
import unittest
from .score_moves import great_move, GREAT_GAP, SEARCH
from .calibration import ROOT, SCORES, positions, grid, BUDGETS


class TestRule(unittest.TestCase):
    def test_cutoff(self):
        self.assertFalse(great_move("e4","e4","d4",.2495))
        self.assertTrue(great_move("e4","e4","d4",.25))
        self.assertFalse(great_move("d4","e4","d4",.40))
        self.assertFalse(great_move("e4","e4","",None))
        self.assertFalse(great_move("e4","e4","d4",0.0))

    def test_transcription(self):
        pos={(r["game"],r["ply"]):b for r,b in positions()}
        self.assertEqual(len(pos),174)
        self.assertNotIn(("189258573984","19"),pos)
        self.assertNotIn(("189770687526","63"),pos)
        with SCORES.open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),len(BUDGETS)*len(pos))
        seen=set()
        for r in rows:
            k=r["game"],r["ply"]
            self.assertNotIn((*k,r["nodes"]),seen)
            seen.add((*k,r["nodes"]))
            b=pos[k]
            self.assertTrue(b.is_legal(b.parse_san(r["best"])))
            if r["second"]:
                self.assertNotEqual(r['best'],r['second'])
                self.assertTrue(b.is_legal(b.parse_san(r["second"])))
                self.assertAlmostEqual(float(r['gap']),float(r['top_score'])-float(r['second_score']))
            else:
                self.assertEqual(b.legal_moves.count(),1)

    def test_comparison(self):
        r=next(x for x in grid() if x['sample']=='all' and x['nodes']==SEARCH and x['cutoff']==GREAT_GAP)
        self.assertEqual((r['great'],r['found'],r['other_marked']),(9,7,8))

    def test_mix(self):
        rows=json.loads((ROOT/'149621891317_labels.json').read_text())
        self.assertEqual(len(rows),128)
        for r in rows:
            self.assertEqual(r['nodes'],SEARCH)
            self.assertFalse(r['error'] and r['great'])
            self.assertEqual(r['great'],great_move(r['san'],r['best'],r['second'],r['gap']) and not r['error'])
        self.assertEqual([r['san'] for r in rows if r['white'] and r['great']],['Qxd3'])
