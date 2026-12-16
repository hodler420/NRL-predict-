import math
import unittest
from try_scorers import load_projections, simulate_player, PRIOR_GAMES, SIMULATIONS

class TryScorerTests(unittest.TestCase):
    def test_monte_carlo_matches_posterior_probability(self):
        # P(N >= 1) for Gamma-Poisson has a closed form, independent of simulation code.
        tries,games,prior=12,20,.25
        expected=1-((games+PRIOR_GAMES)/(games+PRIOR_GAMES+1))**(tries+PRIOR_GAMES*prior)
        actual=simulate_player(tries,games,prior,123)
        self.assertLess(abs(actual['probability']-expected),.02)
        self.assertEqual(actual['simulations'],10000)
        self.assertEqual(actual['hits']/10000,actual['probability'])
        self.assertEqual(actual,simulate_player(tries,games,prior,123))
    def test_no_zero_certainty_and_small_sample_gate(self):
        self.assertGreater(simulate_player(0,20,.25,123)['probability'],0)
        with self.assertRaises(ValueError):simulate_player(1,4,.25,123)
    def test_source_and_transfer_integrity(self):
        r,meta=load_projections()
        self.assertEqual(len(r),18)
        self.assertTrue(all(r.values()))
        all_rows=[p for rows in r.values() for p in rows]
        self.assertEqual(len(all_rows),len({p['player'] for p in all_rows}))
        for p in all_rows:
            self.assertGreaterEqual(p['games'],5)
            self.assertTrue(0<=p['probability']<=1)
            self.assertEqual(p['season'],2026)
        self.assertIn('Jamayne Isaako',[p['player'] for p in r['Storm']])
        self.assertNotIn('Jamayne Isaako',[p['player'] for p in r['Dolphins']])
        self.assertIn('William Warbrick',[p['player'] for p in r['Warriors']])
        self.assertNotIn('Adam Reynolds',[p['player'] for p in all_rows])
        tj=next(p for p in all_rows if p['player']=='Thomas Jenkins')
        self.assertEqual((tj['games'],tj['tries']),(26,30))
        lg=next(p for p in all_rows if p['player']=='Luke Garner')
        self.assertEqual((lg['games'],lg['tries']),(18,3))
if __name__=='__main__':unittest.main()
