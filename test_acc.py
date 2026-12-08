import unittest
import numpy as np
from acc_env import Config,Simulation,target_gap,reward_terms

class Checks(unittest.TestCase):
    def test_headway(self):
        c=Config(fixed_gap=None);self.assertEqual(target_gap(10,c),20);self.assertEqual(target_gap(20,c),35)
    def test_reward_peak_continuity_and_risk(self):
        c=Config(fixed_gap=None);r=lambda e:reward_terms(20+e,10,10,0,0,c)[0]['tracking']
        self.assertAlmostEqual(r(-1e-6),r(1e-6));self.assertLess(r(-3),r(3))
        self.assertEqual(reward_terms(5,10,20,0,0,c)[0]['safety'],0)
        self.assertLess(reward_terms(5,20,10,0,0,c)[0]['safety'],0)
    def test_seed_and_integration(self):
        a,b=Simulation(),Simulation();np.testing.assert_equal(a.reset(7),b.reset(7))
        for _ in range(50):
            x=a.step([0.2]);y=b.step([0.2]);np.testing.assert_equal(x[0],y[0])
        s=Simulation();s.reset();s.ego=s.lead=15;s.accel=0;gap=s.gap;s.scenario='constant'
        s.step([0]);self.assertGreater(s.gap,gap)
    def test_boundaries_and_timeout(self):
        s=Simulation(Config(steps=1));s.reset();self.assertTrue(s.step([0])[3])
        s=Simulation();s.reset();s.gap=3;self.assertTrue(s.step([0])[2])
        s=Simulation();s.reset();s.gap=151;self.assertTrue(s.step([0])[4]['lost'])
    def test_speed_clamp_and_invalid_action(self):
        s=Simulation();s.reset();s.ego=0;s.step([-1]);self.assertEqual(s.ego,0)
        with self.assertRaises(ValueError):s.step([np.nan])

if __name__=='__main__':unittest.main()
