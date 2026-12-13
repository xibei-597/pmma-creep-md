"""Scientific checks: independent torsions, rigid motions and coordinate replay."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from kernels import (internal_coordinates, reconstruct, chord_decomposition,
                     internal_shapley, circular_difference, persistent_sector_events,
                     bonded_energies)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(190927)
        self.l = self.rng.uniform(1.45, 1.65, (7, 15))
        self.a = np.deg2rad(self.rng.uniform(100, 130, (7, 14)))
        self.p = self.rng.uniform(-np.pi, np.pi, (7, 13))
        self.x = reconstruct(self.l, self.a, self.p)

    def test_roundtrip_internal_coordinates(self):
        l, a, p = internal_coordinates(self.x)
        assert_allclose(l, self.l, atol=1e-13)
        assert_allclose(a, self.a, atol=1e-13)
        assert_allclose(circular_difference(p, self.p), 0, atol=1e-13)

    def test_independent_plane_normal_cosine(self):
        b = np.diff(self.x, axis=1)
        n1 = np.cross(b[:, :-2], b[:, 1:-1])
        n2 = np.cross(b[:, 1:-1], b[:, 2:])
        cosine = np.sum(n1 * n2, axis=-1) / np.linalg.norm(n1, axis=-1) / np.linalg.norm(n2, axis=-1)
        assert_allclose(cosine, np.cos(self.p), atol=1e-13)
        known = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0]], dtype=float)
        self.assertAlmostEqual(abs(internal_coordinates(known)[2][0]), np.pi)

    def test_rigid_motion_and_exact_decompositions(self):
        q, _ = np.linalg.qr(self.rng.normal(size=(3, 3)))
        q[:, -1] *= np.linalg.det(q)
        rotated = self.x @ q + [15, -7, 22]
        l, a, p = internal_coordinates(rotated)
        assert_allclose(l, self.l, atol=1e-12)
        assert_allclose(a, self.a, atol=1e-12)
        assert_allclose(circular_difference(p, self.p), 0, atol=1e-12)
        d = chord_decomposition(self.x, rotated)
        assert_allclose(d['delta_R_A'], 0, atol=1e-12)
        assert_allclose(d['length_R_A'], 0, atol=1e-12)
        assert_allclose(d['direction_R_A'], 0, atol=1e-12)
        after = self.x * [1.12, .94, 1.21] + [2, 3, 4]
        d = chord_decomposition(self.x, after)
        for suffix in ['R_A', 'abs_z_A']:
            assert_allclose(d['length_' + suffix] + d['direction_' + suffix], d['delta_' + suffix], atol=1e-12)

    def test_shapley_single_factor_and_efficiency(self):
        for j in range(3):
            new = [self.l.copy(), self.a.copy(), self.p.copy()]
            new[j] = new[j] * 1.01
            after = reconstruct(*new)
            contributions, delta = internal_shapley(self.x, after)
            assert_allclose(contributions.sum(axis=-1), delta, atol=1e-12)
            assert_allclose(contributions[:, [k for k in range(3) if k != j]], 0, atol=1e-11)
        after = self.x * [1.05, .95, 1.2]
        contributions, delta = internal_shapley(self.x, after)
        assert_allclose(contributions.sum(-1), delta, atol=1e-12)
        assert_allclose(delta, np.linalg.norm(after[:, -1] - after[:, 0], axis=-1) - np.linalg.norm(self.x[:, -1] - self.x[:, 0], axis=-1), atol=1e-11)

    def test_wrap_and_persistence(self):
        self.assertAlmostEqual(np.rad2deg(circular_difference(np.deg2rad(-170), np.deg2rad(170))), 20)
        phi = np.deg2rad(np.array([170, -175, 175, 55, 70, 65, 170, 60, 62, 63]))[:, None]
        events, _ = persistent_sector_events(phi)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['from_sector'], 2)
        self.assertEqual(events[0]['to_sector'], 1)
        self.assertEqual(events[0]['arrival_frame'], 3)
        self.assertEqual(events[0]['confirmation_frame'], 5)

    def test_energy_units(self):
        e = bonded_energies(np.array([1.629]), np.deg2rad(np.array([122.7])), np.array([np.pi]), [268, 1.529], [58.35, 112.7], [1.740, -.157, .279, 0])
        assert_allclose(e[0], 2.68)
        assert_allclose(e[1], 58.35 * np.deg2rad(10) ** 2)
        assert_allclose(e[2], 0, atol=1e-14)


if __name__ == '__main__':
    unittest.main(verbosity=2)
