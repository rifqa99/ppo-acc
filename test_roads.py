import unittest
import numpy as np
from acc_env import Config, Simulation, ROADS

class RoadChecks(unittest.TestCase):
    def state(self, road):
        sim=Simulation(Config(road=road));sim.reset(77,'constant')
        sim.ego=sim.lead=15;sim.accel=sim.actuator=0
        return sim

    def test_coasting_grade(self):
        accelerations={r:self.state(r).step([0])[4]['acceleration'] for r in ('flat','uphill','downhill')}
        self.assertLess(accelerations['uphill'],accelerations['flat'])
        self.assertGreater(accelerations['downhill'],accelerations['flat'])

    def test_wet_braking_and_traction_limit(self):
        dry,wet=self.state('flat'),self.state('wet')
        for _ in range(10):
            d=dry.step([-1])[4];w=wet.step([-1])[4]
            self.assertLessEqual(abs(w['traction_acceleration']),w['friction']*wet.c.gravity+1e-9)
        self.assertGreater(wet.ego,dry.ego)

    def test_all_roads_finite_reproducible(self):
        for road in (*ROADS,'randomized'):
            a,b=Simulation(Config(road=road)),Simulation(Config(road=road))
            np.testing.assert_array_equal(a.reset(9),b.reset(9))
            for _ in range(25):
                x,y=a.step([0.1]),b.step([0.1])
                np.testing.assert_array_equal(x[0],y[0]);self.assertTrue(np.all(np.isfinite(x[0])))

    def test_collision_distinct_from_buffer(self):
        s=self.state('flat');s.gap=3
        info=s.step([0])[4]
        self.assertTrue(info['violation']);self.assertFalse(info['collision'])
        self.assertEqual(info['termination_cause'],'safety_gap')

    def test_rest_and_validation(self):
        s=self.state('flat');s.ego=0;s.step([0]);self.assertEqual(s.ego,0)
        for kwargs in ({'dt':0},{'friction':-1},{'road':'unknown'}):
            with self.assertRaises(ValueError):Config(**kwargs)

if __name__=='__main__':unittest.main()
