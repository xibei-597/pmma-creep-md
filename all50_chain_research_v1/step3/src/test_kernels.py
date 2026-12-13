"""Small, independent scientific tests; run with ``python -B test_kernels.py``.

No trajectories, output files, pytest caches, or old-source bytecode are written.
The scalar plane-normal and spatial-roll oracles deliberately do not call any
production geometry/centering/FFT functions.  ``--oracles-only`` checks those
oracles while the production kernels are still being developed.

Geometry API: one frame (atoms, 3), 14 zero-based site atom indices in CONTRACT
order, and the zero-based backbone atom order.  Geometry arrays have no time
dimension until the caller stacks frames.  Extra returned fields are allowed.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
import numpy as np

KINDS = ("ester_root", "alpha_methyl", "ester_methyl", "ester_plane")
GEOMETRY_KEYS = KINDS + ("ester_carbonyl",
    "carbonyl_lab", "carbonyl_local", "backbone_tangent_lab",
    "backbone_angles", "backbone_dihedrals",
)
_KERNELS = None


def load_kernels():
    """Load the sibling file by path; never accidentally import old kernels."""
    global _KERNELS
    if _KERNELS is None:
        path = Path(__file__).with_name("kernels.py")
        if not path.is_file():
            raise FileNotFoundError(f"Production kernels are not available: {path}")
        spec = importlib.util.spec_from_file_location("step3_kernels_under_test", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        parent = str(path.parent)
        added = parent not in sys.path
        if added:
            sys.path.insert(0, parent)
        try:
            spec.loader.exec_module(module)
        finally:
            if added:
                sys.path.remove(parent)
        _KERNELS = module
    return _KERNELS


def wrapped_delta(a, b):
    """Modulo oracle, independent of the production atan2(sin, cos) path."""
    return (np.asarray(a) - np.asarray(b) + np.pi) % (2 * np.pi) - np.pi


def scalar_unit(v):
    v = np.asarray(v, dtype=float)
    length = math.sqrt(sum(float(c) ** 2 for c in v))
    if not math.isfinite(length) or length < 1e-10:
        raise ValueError("Undefined scalar direction")
    return v / length


def scalar_torsion(points):
    """Signed angle between consecutive bond-plane normals; trans = +/-pi."""
    p = np.asarray(points, dtype=float)
    b0, b1, b2 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    n0, n1 = scalar_unit(np.cross(b0, b1)), scalar_unit(np.cross(b1, b2))
    return math.atan2(float(np.dot(np.cross(n0, n1), scalar_unit(b1))),
                      float(np.dot(n0, n1)))


def scalar_geometry(coords, sites, backbone):
    """Slow independent oracle for a few synthetic atoms, not real trajectories."""
    x = np.asarray(coords, dtype=float)
    out = {key: [] for key in GEOMETRY_KEYS}
    for site in sites:
        p, q, f, ca, cc, oc, os_, cm, *hydrogens = map(int, site)
        out["ester_root"].append(scalar_torsion(x[[p, q, cc, os_]]))
        out["ester_carbonyl"].append(scalar_torsion(x[[p, q, cc, oc]]))
        out["ester_plane"].append(scalar_torsion(x[[q, cc, os_, cm]]))
        out["alpha_methyl"].append([scalar_torsion(x[[p, q, ca, h]]) for h in hydrogens[:3]])
        out["ester_methyl"].append([scalar_torsion(x[[cc, os_, cm, h]]) for h in hydrogens[3:]])
        before, after = scalar_unit(x[p] - x[q]), scalar_unit(x[f] - x[q])
        z = scalar_unit(after - before)
        y = scalar_unit(np.cross(before, after))
        xx = scalar_unit(np.cross(y, z))
        co = scalar_unit(x[oc] - x[cc])
        out["carbonyl_lab"].append(co)
        out["carbonyl_local"].append([float(np.dot(co, e)) for e in (xx, y, z)])
        out["backbone_tangent_lab"].append(z)
    for j in range(len(backbone) - 2):
        a, b, c = x[np.asarray(backbone)[j:j + 3]]
        cosine = float(np.dot(scalar_unit(a - b), scalar_unit(c - b)))
        out["backbone_angles"].append(math.acos(min(1., max(-1., cosine))))
    for j in range(len(backbone) - 3):
        out["backbone_dihedrals"].append(scalar_torsion(x[np.asarray(backbone)[j:j + 4]]))
    return {key: np.asarray(value) for key, value in out.items()}


def synthetic_geometry(seed=781):
    """Two sites sharing an eight-atom backbone, with fixed methyl H identities."""
    rng = np.random.default_rng(seed)
    coords = rng.normal(size=(30, 3))
    coords[:8] = np.cumsum(rng.normal(size=(8, 3)), axis=0)
    backbone = np.arange(8, dtype=np.int64)
    sites = np.array([[q - 1, q, q + 1, *range(8 + 11 * j, 19 + 11 * j)]
                      for j, q in enumerate((1, 5))], dtype=np.int64)
    for s in sites:
        for parent, center, hs in ((s[1], s[3], s[8:11]), (s[6], s[7], s[11:14])):
            axis = scalar_unit(coords[center] - coords[parent])
            radial = scalar_unit(np.cross(axis, np.array([.271, .913, -.422])))
            second = np.cross(axis, radial)
            for h, theta in zip(hs, np.arange(3) * 2 * np.pi / 3):
                coords[h] = coords[center] + .35 * axis + np.cos(theta) * radial + np.sin(theta) * second
    return coords, sites, backbone


def rotate_methyl(coords, site, kind, theta):
    result = coords.copy()
    parent, center, hs = ((site[1], site[3], site[8:11]) if kind == "alpha_methyl"
                          else (site[6], site[7], site[11:14]))
    axis = scalar_unit(coords[center] - coords[parent])
    for h in hs:
        v = coords[h] - coords[center]
        result[h] = coords[center] + (v * np.cos(theta) + np.cross(axis, v) * np.sin(theta)
                                      + axis * np.dot(axis, v) * (1 - np.cos(theta)))
    return result


def synthetic_signals(seed=712, frames=17):
    rng = np.random.default_rng(seed)
    d = {kind: rng.uniform(-np.pi, np.pi, (frames, 4, 3) if "methyl" in kind else (frames, 4))
         for kind in KINDS}
    d.update(backbone_dihedrals=rng.uniform(-np.pi, np.pi, (frames, 6)),
             backbone_angles=rng.uniform(0, np.pi, (frames, 7)),
             backbone_index_1based=np.array([2, 4, 6, 8]), times_ps=np.arange(frames) * 2.,
             q_atom_ids=np.array([4, 19, 34, 49]))
    return d


def scalar_signals(d, k):
    if not isinstance(k, (int, np.integer)) or not 0 < k < len(d["times_ps"]):
        raise ValueError("Activity interval must fit within the saved frames")
    result = {}
    for kind in KINDS:
        result[kind] = np.array([
            [np.mean([abs(float(wrapped_delta(b, a)))
                      for a, b in zip(np.atleast_1d(d[kind][i, j]),
                                      np.atleast_1d(d[kind][i + k, j]))])
             for j in range(len(d["q_atom_ids"]))]
            for i in range(len(d["times_ps"]) - k)])
    for key, source, reach in (("backbone_torsion", "backbone_dihedrals", 3),
                                ("backbone_angle", "backbone_angles", 2)):
        phi = d[source]
        values = []
        for i in range(len(d["times_ps"]) - k):
            row = []
            for pos in d["backbone_index_1based"]:
                starts = [j for j in range(phi.shape[1]) if j <= pos - 1 <= j + reach]
                row.append(sum(abs(float(wrapped_delta(phi[i + k, j], phi[i, j])))
                               for j in starts) / len(starts))
            values.append(row)
        result[key] = np.asarray(values)
    return result


def independent_residual(a):
    a = np.asarray(a, dtype=float)
    # Explicit row/column sums avoid sharing the production centering helper.
    return a - a.sum(0)[None, :] / len(a) - a.sum(1)[:, None] / a.shape[1] + a.sum() / a.size


def brute_shifted_reference(a, b):
    """Enumerate every circular site mismatch, without FFT."""
    a, b = independent_residual(a), independent_residual(b)
    denominator = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
    offsets = list(range(4, a.shape[1] - 3))
    if denominator <= 1e-12 or len(offsets) < 5:
        raise ValueError("Undefined mismatch reference")
    values = [float(np.sum(np.roll(a, shift, axis=1) * b) / denominator) for shift in offsets]
    return (float(np.sum(a * b) / denominator), float(np.quantile(values, .05)),
            float(np.quantile(values, .95)), len(offsets))


def lagged(a, b, shift):
    """Positive lag pairs side-group a(t) with backbone b(t+lag)."""
    if shift > 0:
        return a[:-shift], b[shift:]
    if shift < 0:
        return a[-shift:], b[:shift]
    return a, b


class OracleTests(unittest.TestCase):
    def test_signed_right_angle_and_planar_trans(self):
        for theta in (0., np.pi / 2, -np.pi / 2, np.pi):
            points = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, np.cos(theta), np.sin(theta)]]
            self.assertAlmostEqual(float(wrapped_delta(scalar_torsion(points), theta)), 0.)

    def test_boundary_oracle(self):
        self.assertAlmostEqual(float(np.rad2deg(wrapped_delta(np.deg2rad(-179), np.deg2rad(179)))), 2.)

    def test_oracle_fixed_hydrogen_symmetry(self):
        x, s, b = synthetic_geometry()
        before = scalar_geometry(x, s, b)
        for kind in ("alpha_methyl", "ester_methyl"):
            after = scalar_geometry(rotate_methyl(x, s[0], kind, 2 * np.pi / 3), s, b)
            delta = wrapped_delta(after[kind][0], before[kind][0])
            np.testing.assert_allclose(delta, 2 * np.pi / 3, atol=1e-12)
            np.testing.assert_allclose(np.cos(delta), -.5, atol=1e-12)
            np.testing.assert_allclose(np.cos(3 * delta), 1., atol=1e-12)

    def test_brute_reference_identity(self):
        rng = np.random.default_rng(762)
        a = rng.normal(size=(19, 17))
        zero, low, high, count = brute_shifted_reference(a, a)
        self.assertAlmostEqual(zero, 1.)
        self.assertEqual(count, 10)
        self.assertLess(low, high)


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernels = load_kernels()

    def assert_geometry(self, actual, expected, atol=3e-12):
        for key in GEOMETRY_KEYS:
            with self.subTest(key=key):
                self.assertIn(key, actual)
                self.assertEqual(np.shape(actual[key]), np.shape(expected[key]))
                self.assertTrue(np.isfinite(actual[key]).all())
                difference = (wrapped_delta(actual[key], expected[key]) if key in KINDS + ("ester_carbonyl", "backbone_dihedrals",)
                              else np.asarray(actual[key]) - expected[key])
                np.testing.assert_allclose(difference, 0., atol=atol, rtol=0)

    def test_geometry_against_independent_signed_normals(self):
        for seed in (781, 299, 101):
            x, s, b = synthetic_geometry(seed)
            before = x.copy()
            self.assert_geometry(self.kernels.geometry_chain(x, s, b), scalar_geometry(x, s, b))
            np.testing.assert_array_equal(x, before)

    def test_geometry_rigid_rotation_and_translation(self):
        x, s, b = synthetic_geometry()
        q, _ = np.linalg.qr(np.random.default_rng(41).normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        before = self.kernels.geometry_chain(x, s, b)
        after = self.kernels.geometry_chain(x @ q + [9., -17., 4.], s, b)
        expected = {key: value.copy() for key, value in before.items() if key in GEOMETRY_KEYS}
        for key in ("carbonyl_lab", "backbone_tangent_lab"):
            expected[key] = expected[key] @ q
        self.assert_geometry(after, expected)

    def test_reflection_reverses_signed_torsions(self):
        x, s, b = synthetic_geometry()
        before = self.kernels.geometry_chain(x, s, b)
        after = self.kernels.geometry_chain(x * [-1., 1., 1.], s, b)
        for key in KINDS + ("ester_carbonyl", "backbone_dihedrals",):
            np.testing.assert_allclose(wrapped_delta(after[key], -before[key]), 0., atol=3e-12)
        np.testing.assert_allclose(after["backbone_angles"], before["backbone_angles"], atol=3e-12)

    def test_methyl_120_degrees_preserves_c3_but_not_tagged_c1(self):
        x, s, b = synthetic_geometry()
        before = self.kernels.geometry_chain(x, s, b)
        for kind in ("alpha_methyl", "ester_methyl"):
            after = self.kernels.geometry_chain(rotate_methyl(x, s[0], kind, 2 * np.pi / 3), s, b)
            delta = wrapped_delta(after[kind][0], before[kind][0])
            np.testing.assert_allclose(delta, 2 * np.pi / 3, atol=3e-12)
            np.testing.assert_allclose(np.cos(delta), -.5, atol=3e-12)
            np.testing.assert_allclose(np.cos(3 * delta), 1., atol=3e-12)
            np.testing.assert_allclose(wrapped_delta(after[kind][1], before[kind][1]), 0., atol=3e-12)

    def test_fixed_hydrogen_column_order(self):
        x, s, b = synthetic_geometry()
        before = self.kernels.geometry_chain(x, s, b)
        exchanged = s.copy()
        exchanged[:, [8, 10]] = s[:, [10, 8]]
        exchanged[:, [11, 13]] = s[:, [13, 11]]
        after = self.kernels.geometry_chain(x, exchanged, b)
        for kind in ("alpha_methyl", "ester_methyl"):
            np.testing.assert_allclose(wrapped_delta(after[kind], before[kind][:, [2, 1, 0]]), 0., atol=3e-12)

    def test_extract_periodic_images_and_shifted_non_cubic_box(self):
        x, sites, backbone = synthetic_geometry()
        other = x + [5., -2., 3.]
        coords = np.vstack([x, other])
        site_ids = np.vstack([sites, sites + len(x)]) + 1
        identity = np.column_stack([np.arange(1, len(coords) + 1),
                                    np.repeat([1, 2], len(x)), np.ones(len(coords), dtype=int)])
        mapping = {"atom_identity": identity.astype(np.int32), "site_ids": site_ids,
                   "site_mol": np.array([1, 1, 2, 2]),
                   "site_backbone_index_1based": np.array([2, 6, 2, 6]),
                   "backbone_ids": np.vstack([backbone, backbone + len(x)]) + 1,
                   "heavy_ids": site_ids[:, [0, 1, 3, 4, 5, 6, 7]]}
        lengths = np.array([37., 41., 53.])
        lower = np.array([-11., 7., -19.])
        bounds = np.column_stack([lower, lower + lengths])
        wrapped = lower + (coords - lower) % lengths
        # Independent integer images on each atom must not change bonded geometry.
        images = np.random.default_rng(91).integers(-2, 3, size=coords.shape)
        raw = np.column_stack([identity, wrapped + images * lengths])
        before = raw.copy()
        actual = dict(self.kernels.extract_geometry(raw, bounds, mapping, [1, 2]))
        for chain in (1, 2):
            self.assert_geometry(actual[chain], scalar_geometry(x, sites, backbone), atol=2e-11)
        np.testing.assert_array_equal(raw, before)

    def test_signals_scalar_2ps_and_10ps_including_backbone_edges(self):
        d = synthetic_signals()
        for k in (1, 5):
            actual, expected = self.kernels.signals(d, k), scalar_signals(d, k)
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=2e-14, err_msg=key)

    def test_signal_shortest_angle_boundary_and_tagged_hydrogens(self):
        d = synthetic_signals(frames=2)
        for key in KINDS:
            d[key][0] = np.deg2rad(179.)
            d[key][1] = np.deg2rad(-179.)
        for key, value in self.kernels.signals(d, 1).items():
            if key in KINDS:
                np.testing.assert_allclose(np.rad2deg(value), 2., atol=1e-12)
        d["alpha_methyl"][0] = 0.
        d["alpha_methyl"][1] = np.deg2rad([120., -120., 0.])
        np.testing.assert_allclose(np.rad2deg(self.kernels.signals(d, 1)["alpha_methyl"]), 80., atol=1e-12)

    def test_fft_reference_equals_all_legal_brute_force_offsets(self):
        rng = np.random.default_rng(83)
        for sites in (12, 13, 30, 50, 51, 61):
            with self.subTest(sites=sites):
                a = rng.normal(size=(29, sites))
                b = .31 * a + rng.normal(size=a.shape)
                expected = brute_shifted_reference(a, b)
                actual = self.kernels.shifted_reference(a, b)
                np.testing.assert_allclose(actual[:3], expected[:3], atol=2e-13, rtol=0)
                self.assertEqual(actual[3], sites - 7)

    def test_reference_removes_time_and_site_offsets_and_accepts_views(self):
        rng = np.random.default_rng(93)
        a, b = rng.normal(size=(2, 37, 62))[:, :, ::2]
        expected = brute_shifted_reference(a, b)
        offsets = rng.normal(size=(37, 1)) * 4 + rng.normal(size=(1, 31)) * 3
        actual = self.kernels.shifted_reference(2 * a + offsets, 7 * b - offsets)
        np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=0)
        negative = self.kernels.shifted_reference(a, -b)
        np.testing.assert_allclose(negative, [-expected[0], -expected[2], -expected[1], expected[3]], atol=3e-13)

    def test_lag_positive_means_side_group_precedes_backbone(self):
        rng = np.random.default_rng(91)
        side = rng.normal(size=(90, 23))
        backbone = rng.normal(size=side.shape)
        backbone[4:] = side[:-4]
        lags = range(-8, 9)
        values = [self.kernels.shifted_reference(*lagged(side, backbone, lag))[0] for lag in lags]
        self.assertEqual(list(lags)[int(np.argmax(values))], 4)
        self.assertAlmostEqual(max(values), 1., places=13)
        reverse = self.kernels.shifted_reference(*lagged(backbone, side, -4))[0]
        self.assertAlmostEqual(reverse, 1., places=13)

    def test_reference_marks_undefined_constant_and_rejects_too_few_offsets(self):
        rng = np.random.default_rng(73)
        self.assertEqual(self.kernels.shifted_reference(np.ones((15, 20)), rng.normal(size=(15, 20))),
                         (None, None, None, 0))
        with self.assertRaises(ValueError):
            self.kernels.shifted_reference(rng.normal(size=(15, 11)), rng.normal(size=(15, 11)))

    def test_geometry_with_bounds_matches_direct_unwrapped_geometry(self):
        x, s, b = synthetic_geometry()
        lengths = np.array([37., 41., 53.])
        bounds = np.column_stack([[-11., 7., -19.], [-11., 7., -19.] + lengths])
        wrapped = bounds[:, 0] + (x - bounds[:, 0]) % lengths
        self.assert_geometry(self.kernels.geometry_chain(wrapped, s, b, bounds), scalar_geometry(x, s, b), atol=2e-11)

    def test_geometry_rejects_degenerate_bonds(self):
        x, s, b = synthetic_geometry()
        x[s[0, 4]] = x[s[0, 1]]
        with self.assertRaises(ValueError):
            self.kernels.geometry_chain(x, s, b)

    def test_stage_protocol_keeps_onset_in_diagnostic(self):
        times = np.arange(0., 412., 2.)
        cond = {"condition": "MD_373K_150MPa", "onset_ps": 398., "t23_ps": 352., "tc_ps": 410.}
        p = self.kernels.stage_protocol(times, cond)
        np.testing.assert_array_equal(p["main_mask"], times < 398.)
        self.assertEqual(int(p["main_mask"].sum()), 199)
        self.assertEqual(p["windows_ps"]["late_pre_onset"], [376., 396.])
        self.assertEqual(p["windows_ps"]["pre_acceleration"], [330., 350.])
        self.assertEqual(p["windows_ps"]["transition"], [398., 410.])
        for limits in p["correlation_windows_ps"].values():
            self.assertLess(limits[1], cond["onset_ps"])

    def test_stage_protocol_other_condition_uses_its_recorded_boundaries(self):
        times = np.arange(0., 206., 2.)
        cond = {"condition": "synthetic_other_condition", "onset_ps": 193., "t23_ps": 151., "tc_ps": 204.}
        p = self.kernels.stage_protocol(times, cond)
        self.assertEqual(p["windows_ps"]["baseline"], [20., 40.])
        self.assertEqual(p["windows_ps"]["pre_acceleration"], [130., 150.])
        self.assertEqual(p["windows_ps"]["late_pre_onset"], [172., 192.])
        self.assertEqual(p["windows_ps"]["transition"], [194., 204.])
        self.assertEqual(p["correlation_windows_ps"]["late"], [152., 192.])



if __name__ == "__main__":
    only_oracles = "--oracles-only" in sys.argv
    if only_oracles:
        sys.argv.remove("--oracles-only")
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(OracleTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(not result.wasSuccessful())
    unittest.main(verbosity=2)
