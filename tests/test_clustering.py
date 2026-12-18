"""src/inference/clustering: the Clusterer contract, every registered method,
the shared helpers and the label refiners."""

import unittest
import warnings

import numpy as np

from src.inference import (
    ClusterResult,
    available_methods,
    cluster_features_full,
    get_clusterer,
    nearest_centroid_labels,
)
from src.inference.clustering.base import (
    Clusterer,
    _l2_normalize,
    knn_graph,
    whitened_pca,
)
from src.inference.clustering.field_reliability import (
    field_reliability_refine,
    part_field_stats,
)
from src.inference.clustering.gmm import GMMClusterer
from src.inference.clustering.kmeans import _spherical_kmeans
from src.screw import fit_screw, moment_at_points, point_reductions, screw_residuals

FEATURE_METHODS = ("kmeans", "hdbscan")


def _adjusted_rand(a, b):
    """ARI without pulling sklearn.metrics into the test's import surface."""
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def anisotropic_blobs(n=600, seed=7):
    """Two long parallel blobs (x-std 5, y-std 0.5, 2 apart in y) -> features (2n, 2), labels (2n,)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], n)
    features = np.concatenate(
        [
            np.stack([rng.normal(0.0, 5.0, n), rng.normal(0.0, 0.5, n)], axis=1),
            np.stack([rng.normal(0.0, 5.0, n), rng.normal(2.0, 0.5, n)], axis=1),
        ]
    ).astype(np.float32)
    return features, labels


def two_screw_parts(n=600, seed=3):
    """Two separated slabs with weak features and clean screws (part 0 rotates
    about +z, part 1 slides along +x) -> (features (2n, 8), points (2n, 3),
    twists (2n, 6) origin-reduced, gt (2n,))."""
    rng = np.random.default_rng(seed)
    gt = np.repeat([0, 1], n)
    points = np.concatenate(
        [
            np.stack(
                [
                    rng.uniform(-1.0, -0.2, n),
                    rng.uniform(-0.5, 0.5, n),
                    rng.uniform(-0.5, 0.5, n),
                ],
                axis=1,
            ),
            np.stack(
                [
                    rng.uniform(0.2, 1.0, n),
                    rng.uniform(-0.5, 0.5, n),
                    rng.uniform(-0.5, 0.5, n),
                ],
                axis=1,
            ),
        ]
    ).astype(np.float32)
    centers = np.zeros((2, 8), dtype=np.float32)
    centers[0, 0] = 1.0
    centers[1, 1] = 1.0
    features = (2.0 * centers[gt] + rng.normal(0.0, 1.3, (2 * n, 8))).astype(np.float32)
    screws = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]], dtype=np.float32)
    twists = (screws[gt] + rng.normal(0.0, 0.03, (2 * n, 6))).astype(np.float32)
    return features, points, twists, gt


class NearestCentroidTest(unittest.TestCase):
    def test_nearest_centroid_labels_unchanged(self):
        """nearest_centroid_labels assigns each feature to its closest centroid."""
        centroids = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)
        features = np.array([[0.1, 0.0], [9.0, 11.0], [-1.0, 1.0]], dtype=np.float32)
        np.testing.assert_array_equal(
            nearest_centroid_labels(features, centroids), [0, 1, 0]
        )


class InterfaceConformanceTest(unittest.TestCase):
    """Every registered Clusterer honors the contract in base.py."""

    def setUp(self):
        self.features, self.points, self.twists, _ = two_screw_parts(n=120)

    def test_every_method_returns_a_valid_result(self):
        """Every method returns dense int64 labels, matching centroids and the info keys."""
        n_points = self.features.shape[0]
        for method in available_methods():
            with self.subTest(method=method), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = cluster_features_full(
                    self.features,
                    3,
                    method=method,
                    points=self.points,
                    twists=self.twists,
                )
                self.assertIsInstance(result, ClusterResult)
                self.assertEqual(result.labels.shape, (n_points,))
                self.assertEqual(result.labels.dtype, np.int64)
                unique = np.unique(result.labels)
                np.testing.assert_array_equal(unique, np.arange(unique.size))
                self.assertEqual(
                    result.centroids.shape, (unique.size, self.features.shape[1])
                )
                self.assertEqual(result.info["method"], method)
                self.assertEqual(result.info["n_clusters_requested"], 3)
                self.assertGreater(result.info["time_s"], 0.0)
                if result.responsibilities is not None:
                    self.assertEqual(result.responsibilities.shape[0], n_points)

    def test_registered_classes_subclass_the_interface(self):
        """Every registered name resolves to a Clusterer with a matching name."""
        for method in available_methods():
            clusterer = get_clusterer(method)
            self.assertIsInstance(clusterer, Clusterer)
            self.assertEqual(clusterer.name, method)

    def test_optional_inputs_are_ignored_by_feature_methods(self):
        """Feature-space methods give the same labels with or without geometry."""
        for method in FEATURE_METHODS:
            with self.subTest(method=method):
                with_geometry = cluster_features_full(
                    self.features,
                    3,
                    method=method,
                    points=self.points,
                    twists=self.twists,
                    random_state=0,
                ).labels
                without = cluster_features_full(
                    self.features, 3, method=method, random_state=0
                ).labels
                np.testing.assert_array_equal(with_geometry, without)


class SphericalKMeansTest(unittest.TestCase):
    def test_centroids_stay_on_the_unit_sphere(self):
        """Spherical k-means re-normalizes its centroids after the M-step."""
        rng = np.random.default_rng(0)
        features = rng.normal(size=(400, 12)).astype(np.float32)
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        _, centroids, _ = _spherical_kmeans(features, 4, random_state=0)
        np.testing.assert_allclose(
            np.linalg.norm(centroids, axis=1), np.ones(4), atol=1e-5
        )

    def test_normalized_path_selects_the_spherical_backend(self):
        """normalize=True reports the cosine objective, normalize=False sklearn's inertia."""
        rng = np.random.default_rng(1)
        features = rng.normal(size=(200, 6)).astype(np.float32)
        spherical = cluster_features_full(features, 3, method="kmeans", normalize=True)
        euclidean = cluster_features_full(features, 3, method="kmeans", normalize=False)
        self.assertIn("objective_cosine", spherical.info)
        self.assertIn("objective_inertia", euclidean.info)

    def test_recovers_directional_clusters(self):
        """Clusters that differ only in direction are recovered spherically, not Euclidean-ly."""
        rng = np.random.default_rng(5)
        directions = np.eye(3, dtype=np.float32)
        gt = np.repeat([0, 1, 2], 200)
        features = (directions[gt] + rng.normal(0, 0.12, (600, 3))).astype(np.float32)
        features *= rng.uniform(0.1, 20.0, (600, 1)).astype(np.float32)

        spherical = cluster_features_full(
            features, 3, normalize=True, method="kmeans"
        ).labels
        raw = cluster_features_full(
            features, 3, normalize=False, method="kmeans"
        ).labels
        self.assertGreater(_adjusted_rand(gt, spherical), 0.95)
        self.assertLess(_adjusted_rand(gt, raw), _adjusted_rand(gt, spherical))


class AnisotropicBlobsTest(unittest.TestCase):
    """Density/covariance models beat Voronoi partitions on elongated blobs."""

    def setUp(self):
        self.features, self.gt = anisotropic_blobs()

    def _ari(self, method, **kwargs):
        """ARI of a method against the blob labels, unnormalized."""
        labels = cluster_features_full(
            self.features, 2, normalize=False, method=method, **kwargs
        ).labels
        return _adjusted_rand(self.gt, labels)

    def test_centroid_methods_fail(self):
        """k-means splits the blobs along the wrong axis."""
        self.assertLess(self._ari("kmeans"), 0.2)

    def test_gmm_succeeds(self):
        """A full-covariance GMM separates the blobs (called directly: gmm is not dispatchable)."""
        result = GMMClusterer().fit_predict(
            self.features, 2, random_state=0, normalized=False
        )
        self.assertGreater(_adjusted_rand(self.gt, result.labels), 0.8)

    def test_hdbscan_succeeds_and_reports_its_own_k(self):
        """hdbscan separates the blobs and reports n_clusters_recovered and noise_fraction."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = cluster_features_full(
                self.features, 2, normalize=False, method="hdbscan"
            )
        self.assertGreater(_adjusted_rand(self.gt, result.labels), 0.8)
        self.assertIn("n_clusters_recovered", result.info)
        self.assertIn("noise_fraction", result.info)

    def test_hdbscan_leaves_no_noise_label(self):
        """hdbscan's -1 noise label is resolved before returning."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = cluster_features_full(
                self.features, 2, normalize=False, method="hdbscan"
            )
        self.assertGreaterEqual(int(result.labels.min()), 0)

    def test_gmm_returns_responsibilities_for_downstream_unaries(self):
        """GMM responsibilities are (N, K) and sum to one per point."""
        result = GMMClusterer().fit_predict(
            self.features, 2, random_state=0, normalized=False
        )
        self.assertIsNotNone(result.responsibilities)
        self.assertEqual(result.responsibilities.shape, (self.gt.size, 2))
        np.testing.assert_allclose(
            result.responsibilities.sum(axis=1), np.ones(self.gt.size), atol=1e-5
        )


class WhitenedPCATest(unittest.TestCase):
    def test_projection_has_unit_variance_per_axis(self):
        """whitened_pca returns (N, pca_dim) with unit variance per axis."""
        rng = np.random.default_rng(0)
        features = (
            rng.normal(size=(500, 10)) * np.array([9, 5, 3, 1, 1, 1, 1, 1, 1, 1])
        ).astype(np.float32)
        projected, info = whitened_pca(features, pca_dim=4)
        self.assertEqual(projected.shape, (500, 4))
        np.testing.assert_allclose(projected.std(axis=0), np.ones(4), atol=0.05)
        self.assertEqual(info["pca_dim"], 4)

    def test_hard_cap_bounds_the_dimension(self):
        """pca_max_dim caps the dimension even when pca_variance asks for more."""
        rng = np.random.default_rng(0)
        features = rng.normal(size=(300, 40)).astype(np.float32)  # isotropic
        _, info = whitened_pca(features, pca_variance=0.98, pca_max_dim=8)
        self.assertEqual(info["pca_dim"], 8)
        self.assertEqual(info["pca_input_dim"], 40)


class KnnGraphTest(unittest.TestCase):
    def test_edges_are_unique_ordered_and_symmetric(self):
        """knn_graph edges (E, 2) are unique, a < b, and number between kN/2 and kN."""
        rng = np.random.default_rng(0)
        points = rng.normal(size=(200, 3)).astype(np.float32)
        edges, info = knn_graph(points, k=5)
        self.assertTrue(np.all(edges[:, 0] < edges[:, 1]))
        self.assertEqual(np.unique(edges, axis=0).shape[0], edges.shape[0])
        self.assertEqual(info["n_edges"], edges.shape[0])
        self.assertGreaterEqual(edges.shape[0], 5 * 200 // 2)
        self.assertLessEqual(edges.shape[0], 5 * 200)

    def test_grid_neighbors_are_the_axis_neighbors(self):
        """On a unit grid with k=2 every edge has length 1."""
        grid = (
            np.stack(np.meshgrid(np.arange(4), np.arange(4), [0]), axis=-1)
            .reshape(-1, 3)
            .astype(np.float32)
        )
        edges, _ = knn_graph(grid, k=2)
        for a, b in edges:
            self.assertAlmostEqual(float(np.linalg.norm(grid[a] - grid[b])), 1.0)


def two_parts_one_clean_field_each(n=400, seed=11):
    """Part 0 (x < 0): clean omega, noisy moment; part 1 (x > 0): clean linear
    face, noisy omega -> points (2n, 3), twists (2n, 6) origin-reduced, gt (2n,)."""
    rng = np.random.default_rng(seed)
    pts0 = rng.uniform([-1.0, -0.5, -0.5], [-0.02, 0.5, 0.5], (n, 3))
    pts1 = rng.uniform([0.02, -0.5, -0.5], [1.0, 0.5, 0.5], (n, 3))
    points = np.concatenate([pts0, pts1]).astype(np.float32)
    gt = np.repeat([0, 1], n)

    twists = np.zeros((2 * n, 6), dtype=np.float32)
    twists[:n, :3] = [0.0, 0.0, 1.0]  # part 0: rotate about z...
    twists[:n, 3:] = rng.normal(0.0, 0.6, (n, 3))  # ...with a noisy moment
    twists[n:, 3:] = [1.0, 0.0, 0.0]  # part 1: slide along x...
    twists[n:, :3] = rng.normal(0.0, 0.6, (n, 3))  # ...with a noisy resultant
    return points, twists, gt


class FieldReliabilityTest(unittest.TestCase):
    def setUp(self):
        self.points, self.twists, self.gt = two_parts_one_clean_field_each()

    def test_alpha_identifies_the_clean_field_per_part(self):
        """alpha (the resultant's share) is high where omega is clean and low where it is noisy."""
        omega, moment = point_reductions(self.twists, self.points)
        _, _, _, alpha = part_field_stats(
            self.points, omega.astype(np.float64), moment.astype(np.float64), self.gt, 2
        )
        self.assertGreater(alpha[0], 0.7)
        self.assertLess(alpha[1], 0.3)

    def test_refine_fixes_a_mislabelled_boundary_stripe(self):
        """A stripe wrongly annexed by the neighbouring part is mostly returned."""
        labels = self.gt.copy()
        stripe = np.flatnonzero(
            (self.points[:, 0] > -0.15) & (self.points[:, 0] < -0.02)
        )
        labels[stripe] = 1  # part 1 wrongly annexed a stripe of part 0
        self.assertGreater(stripe.size, 10)
        refined, info = field_reliability_refine(labels, self.points, self.twists)
        wrong_before = int(np.count_nonzero(labels != self.gt))
        wrong_after = int(np.count_nonzero(refined != self.gt))
        self.assertLess(wrong_after, wrong_before * 0.2)
        self.assertGreater(info["moved_fraction"], 0.0)

    def test_noop_without_twists_and_on_correct_labels(self):
        """No twists -> skipped; correct labels -> almost nothing moves."""
        out, info = field_reliability_refine(self.gt, self.points, None)
        np.testing.assert_array_equal(out, self.gt)
        self.assertEqual(info["skipped"], "no twists")
        refined, _ = field_reliability_refine(self.gt, self.points, self.twists)
        wrong = int(np.count_nonzero(refined != self.gt))
        self.assertLess(wrong, self.gt.size * 0.02)

    def test_never_empties_a_label(self):
        """A part reduced to one point is not refined out of existence."""
        labels = self.gt.copy()
        keep = np.flatnonzero(self.gt == 0)[:1]
        labels[self.gt == 0] = 1
        labels[keep] = 0  # part 0 reduced to a single point
        refined, _ = field_reliability_refine(labels, self.points, self.twists)
        self.assertEqual(int(np.unique(refined).size), 2)

    def test_trace_records_every_sweep(self):
        """record_trace yields iters + 1 entries."""
        labels = self.gt.copy()
        labels[np.flatnonzero(self.gt == 0)[:40]] = 1
        _, info = field_reliability_refine(
            labels,
            self.points,
            self.twists,
            record_trace=True,
        )
        self.assertEqual(len(info["trace"]), info["iters"] + 1)


class FitScrewTest(unittest.TestCase):
    def test_recovers_an_exact_constant_screw(self):
        """fit_screw recovers the generating screw from a noise-free moment field."""
        rng = np.random.default_rng(0)
        points = rng.normal(size=(300, 3)).astype(np.float32)
        truth = np.array([0.3, -1.1, 0.7, 2.0, 0.5, -0.4], dtype=np.float32)
        twists = np.broadcast_to(truth, (300, 6)).astype(np.float32)
        moment = moment_at_points(twists, points)
        fitted = fit_screw(points, twists[:, :3], moment[:, 3:])
        np.testing.assert_allclose(fitted, truth, atol=1e-4)

    def test_residual_vanishes_on_the_generating_screw(self):
        """screw_residuals is zero for the generating screw and positive for the null one."""
        rng = np.random.default_rng(1)
        points = rng.normal(size=(50, 3)).astype(np.float32)
        truth = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        twists = np.broadcast_to(truth, (50, 6)).astype(np.float32)
        moment = moment_at_points(twists, points)
        residuals = screw_residuals(
            points, twists[:, :3], moment[:, 3:], np.stack([truth, truth * 0.0])
        )
        np.testing.assert_allclose(residuals[:, 0], 0.0, atol=1e-8)
        self.assertTrue(np.all(residuals[:, 1] > 0.0))

    def test_fit_beats_the_mean_on_a_point_reduced_residual(self):
        """Under noise the fitted screw scores a lower point-reduced residual than the mean twist."""
        rng = np.random.default_rng(2)
        points = rng.normal(size=(400, 3)).astype(np.float32)
        truth = np.array([0.2, 0.4, 1.0, -0.3, 0.1, 0.6], dtype=np.float32)
        twists = (
            np.broadcast_to(truth, (400, 6)) + rng.normal(0, 0.3, (400, 6))
        ).astype(np.float32)
        moment = moment_at_points(twists, points)
        omega, m = twists[:, :3], moment[:, 3:]

        fitted = fit_screw(points, omega, m)
        mean = twists.mean(axis=0)
        cost = screw_residuals(points, omega, m, np.stack([fitted, mean]))
        self.assertLess(cost[:, 0].sum(), cost[:, 1].sum())


class GeometryAwareTest(unittest.TestCase):
    """graph_cut and pearl must beat their own feature-space initializer."""

    @classmethod
    def setUpClass(cls):
        cls.features, cls.points, cls.twists, cls.gt = two_screw_parts()
        cls.gmm_labels = (
            GMMClusterer()
            .fit_predict(
                _l2_normalize(cls.features), 2, random_state=0, normalized=True
            )
            .labels
        )
        cls.gmm_ari = _adjusted_rand(cls.gt, cls.gmm_labels)

    def test_graph_cut_improves_on_the_gmm_it_starts_from(self):
        """graph_cut beats its GMM initializer by at least 0.2 ARI and moves points."""
        result = cluster_features_full(
            self.features,
            2,
            method="graph_cut",
            points=self.points,
            twists=self.twists,
            random_state=0,
        )
        self.assertGreater(_adjusted_rand(self.gt, result.labels), self.gmm_ari + 0.2)
        self.assertGreater(result.info["moved_fraction"], 0.0)

    def test_pearl_recovers_the_two_screws(self):
        """pearl recovers the two-screw segmentation almost exactly."""
        result = cluster_features_full(
            self.features,
            2,
            method="pearl",
            points=self.points,
            twists=self.twists,
            random_state=0,
        )
        self.assertGreater(_adjusted_rand(self.gt, result.labels), 0.95)

    def test_pearl_energy_is_monotonically_non_increasing(self):
        """pearl's energy trace never rises."""
        result = cluster_features_full(
            self.features,
            2,
            method="pearl",
            points=self.points,
            twists=self.twists,
            random_state=0,
        )
        trace = result.info["energy_trace"]
        self.assertGreater(len(trace), 1)
        for before, after in zip(trace, trace[1:]):
            self.assertLessEqual(after, before + 1e-6 * max(abs(before), 1.0))
        self.assertLess(trace[-1], trace[0])

    def test_pearl_label_costs_kill_redundant_models(self):
        """An over-segmented model pool is shrunk by the label cost."""
        result = cluster_features_full(
            self.features,
            2,
            method="pearl",
            points=self.points,
            twists=self.twists,
            random_state=0,
            oversegment=3,
        )
        self.assertEqual(result.info["n_models_proposed"], 6)
        self.assertLess(result.info["n_models_final"], 6)

    def test_graph_cut_lambda_zero_reproduces_the_gmm(self):
        """lambda_smooth=0 returns the GMM labels unchanged."""
        without = cluster_features_full(
            self.features,
            2,
            method="graph_cut",
            points=self.points,
            twists=self.twists,
            random_state=0,
            lambda_smooth=0.0,
        )
        np.testing.assert_array_equal(without.labels, self.gmm_labels)

    def test_graph_cut_runs_without_twists(self):
        """graph_cut works on points alone, with sigma_twist reported as None."""
        result = cluster_features_full(
            self.features, 2, method="graph_cut", points=self.points, random_state=0
        )
        self.assertIsNone(result.info["sigma_twist"])
        self.assertEqual(result.labels.shape, (self.gt.size,))


class RigidClustererTest(unittest.TestCase):
    """The screw prior at fixed K: PEARL's grouping without its model selection."""

    @classmethod
    def setUpClass(cls):
        cls.features, cls.points, cls.twists, cls.gt = two_screw_parts()
        cls.kmeans_ari = _adjusted_rand(
            cls.gt,
            cluster_features_full(
                cls.features, 2, method="kmeans", random_state=0
            ).labels,
        )

    def _fit(self, **kwargs):
        """Run rigid at K=2 on the two-screw fixture."""
        return cluster_features_full(
            self.features,
            2,
            method="rigid",
            points=self.points,
            twists=self.twists,
            random_state=0,
            **kwargs,
        )

    def test_beats_the_kmeans_it_starts_from(self):
        """rigid beats its k-means initializer by at least 0.2 ARI and moves points."""
        result = self._fit()
        self.assertGreater(
            _adjusted_rand(self.gt, result.labels), self.kmeans_ari + 0.2
        )
        self.assertGreater(result.info["moved_from_init"], 0.0)

    def test_recovers_the_two_screws(self):
        """rigid recovers the two-screw segmentation almost exactly."""
        self.assertGreater(_adjusted_rand(self.gt, self._fit().labels), 0.95)

    def test_k_is_honored_exactly(self):
        """rigid returns exactly the K it is asked for (unlike pearl's model selection)."""
        for k in (2, 3, 5):
            result = cluster_features_full(
                self.features,
                k,
                method="rigid",
                points=self.points,
                twists=self.twists,
                random_state=0,
            )
            self.assertEqual(result.n_recovered, k, f"K={k}")
            self.assertEqual(result.info["n_clusters_recovered"], k)

    def test_energy_is_non_increasing_when_nothing_is_reseeded(self):
        """With no reseeding the energy trace never rises."""
        result = self._fit()
        self.assertEqual(result.info["labels_reseeded"], 0)
        trace = result.info["energy_trace"]
        self.assertGreater(len(trace), 1)
        for before, after in zip(trace, trace[1:]):
            self.assertLessEqual(after, before + 1e-6 * max(abs(before), 1.0))
        self.assertLess(trace[-1], trace[0])

    def test_twist_weight_zero_drops_the_rigid_prior(self):
        """twist_weight=0 is accepted and keeps the same K."""
        with_prior = self._fit()
        without = self._fit(twist_weight=0.0)
        self.assertNotEqual(without.info["twist_weight"], 1.0)
        self.assertEqual(without.n_recovered, with_prior.n_recovered)

    def test_reports_one_screw_per_part(self):
        """info["part_screws"] is (K, 6) and finite."""
        screws = np.asarray(self._fit().info["part_screws"])
        self.assertEqual(screws.shape, (2, 6))
        self.assertTrue(np.isfinite(screws).all())


class SpatialCoherenceRefineTest(unittest.TestCase):
    """Dissolving disconnected fragments must fix strays and touch nothing else."""

    @classmethod
    def setUpClass(cls):
        cls.points, cls.gt, cls.normals = _two_boxes()

    def test_recovers_strays_and_is_a_noop_on_a_clean_labeling(self):
        """Stray points are recovered and a clean labeling is untouched."""
        from src.inference.clustering.refine import spatial_coherence_refine

        corrupted = _with_strays(self.gt, 60, seed=0)
        fixed, info = spatial_coherence_refine(corrupted, self.points)
        self.assertGreater((fixed == self.gt).mean(), (corrupted == self.gt).mean())
        self.assertGreater(info["fragments_dissolved"], 0)

        clean, clean_info = spatial_coherence_refine(self.gt.copy(), self.points)
        np.testing.assert_array_equal(clean, self.gt)
        self.assertEqual(clean_info["moved_fraction"], 0.0)

    def test_min_fragment_frac_zero_disables_it(self):
        """min_fragment_frac=0 dissolves nothing."""
        from src.inference.clustering.refine import spatial_coherence_refine

        corrupted = _with_strays(self.gt, 60, seed=1)
        same, info = spatial_coherence_refine(
            corrupted, self.points, min_fragment_frac=0.0
        )
        np.testing.assert_array_equal(same, corrupted)
        self.assertEqual(info["moved_fraction"], 0.0)


class SuperpointVoteRefineTest(unittest.TestCase):
    """The point-cloud stand-in for the baselines' mesh-component rule."""

    @classmethod
    def setUpClass(cls):
        cls.points, cls.gt, cls.normals = _two_boxes()

    def test_outvotes_strays(self):
        """Superpoint voting recovers stray points."""
        from src.inference.clustering.refine import superpoint_vote_refine

        corrupted = _with_strays(self.gt, 60, seed=2)
        fixed, info = superpoint_vote_refine(
            corrupted, self.points, normals=self.normals, n_superpoints=256
        )
        self.assertGreater((fixed == self.gt).mean(), (corrupted == self.gt).mean())
        self.assertGreater(info["moved_fraction"], 0.0)

    def test_is_a_noop_on_a_labeling_that_respects_the_superpoints(self):
        """A labeling constant on every superpoint is untouched."""
        from src.inference.clustering.refine import superpoint_vote_refine

        clean, info = superpoint_vote_refine(
            self.gt.copy(), self.points, normals=self.normals, n_superpoints=256
        )
        np.testing.assert_array_equal(clean, self.gt)
        self.assertEqual(info["moved_fraction"], 0.0)

    def test_min_purity_leaves_mixed_patches_alone(self):
        """An unreachable min_purity votes no superpoint."""
        from src.inference.clustering.refine import superpoint_vote_refine

        corrupted = _with_strays(self.gt, 60, seed=3)
        kept, info = superpoint_vote_refine(
            corrupted,
            self.points,
            normals=self.normals,
            n_superpoints=256,
            min_purity=1.01,
        )
        np.testing.assert_array_equal(kept, corrupted)
        self.assertEqual(info["superpoints_voted"], 0)

    def test_runs_without_normals(self):
        """geometric_superpoints works on points alone and says so in info."""
        from src.inference.clustering.refine import geometric_superpoints

        ids, info = geometric_superpoints(self.points, normals=None, n_superpoints=128)
        self.assertFalse(info["used_normals"])
        self.assertEqual(ids.shape, (self.points.shape[0],))
        self.assertLessEqual(info["n_superpoints"], 128)

    def test_never_exceeds_the_point_count(self):
        """n_superpoints is capped at the number of points."""
        from src.inference.clustering.refine import geometric_superpoints

        ids, info = geometric_superpoints(self.points[:10], n_superpoints=999)
        self.assertLessEqual(info["n_superpoints"], 10)
        self.assertEqual(ids.shape, (10,))


def _two_boxes(n=3000, seed=11):
    """Two separated boxes: points (2n, 3), gt (2n,) long, normals (2n, 3) facing +-x."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
    b = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32) + np.array(
        [1.4, 0.0, 0.0], dtype=np.float32
    )
    points = np.concatenate([a, b])
    gt = np.repeat([0, 1], n).astype(np.int64)
    normals = np.zeros_like(points)
    normals[:, 0] = np.where(gt == 0, -1.0, 1.0)
    return points, gt, normals


def _with_strays(labels, count, seed):
    """A copy of labels (N,) with ``count`` random points flipped to the other part."""
    rng = np.random.default_rng(seed)
    out = labels.copy()
    idx = rng.choice(out.size, count, replace=False)
    out[idx] = 1 - out[idx]
    return out


def two_slab_mesh(n_per=300, seed=17):
    """Two feature-distinct, separated slabs of two mesh atoms each -> points
    (4 n_per, 3), vertices (16, 3), faces (8, 3), face_indices, gt, features (4 n_per, 6)."""
    rng = np.random.default_rng(seed)
    verts, faces, pts, fidx, gt, feats = [], [], [], [], [], []
    centers = [(-1.0, 0), (-0.55, 0), (0.55, 1), (1.0, 1)]  # (x offset, slab id)
    for atom_id, (x0, slab) in enumerate(centers):
        base_v = len(verts)
        # One independent quad per atom, so each atom is its own mesh component.
        verts.extend(
            [
                [x0, -0.2, -0.2],
                [x0, 0.2, -0.2],
                [x0, 0.2, 0.2],
                [x0, -0.2, 0.2],
            ]
        )
        faces.append([base_v, base_v + 1, base_v + 2])
        faces.append([base_v, base_v + 2, base_v + 3])
        p = rng.uniform([x0 - 0.02, -0.2, -0.2], [x0 + 0.02, 0.2, 0.2], (n_per, 3))
        pts.append(p)
        fidx.append(np.full(n_per, 2 * atom_id, dtype=np.int64))
        gt.append(np.full(n_per, slab, dtype=np.int64))
        direction = np.zeros(6, dtype=np.float32)
        direction[slab] = 1.0
        feats.append(direction[None, :] + rng.normal(0, 0.05, (n_per, 6)))
    return (
        np.concatenate(pts).astype(np.float32),
        np.array(verts, dtype=np.float64),
        np.array(faces, dtype=np.int64),
        np.concatenate(fidx),
        np.concatenate(gt),
        np.concatenate(feats).astype(np.float32),
    )


class AtomGraphTest(unittest.TestCase):
    def setUp(self):
        (
            self.points,
            self.verts,
            self.faces,
            self.fidx,
            self.gt,
            self.features,
        ) = two_slab_mesh()
        self.seed_labels = np.repeat([0, 1], self.points.shape[0] // 2)

    def _run(self, **kwargs):
        """atom_graph_refine on the two-slab fixture from the half/half seed labels."""
        from src.inference.clustering.atom_graph import atom_graph_refine

        return atom_graph_refine(
            self.seed_labels,
            self.points,
            mesh_vertices=self.verts,
            mesh_faces=self.faces,
            face_indices=self.fidx,
            features=self.features,
            **kwargs,
        )

    def test_finds_one_atom_per_mesh_component(self):
        """Four mesh components give four atoms."""
        _, info = self._run()
        self.assertEqual(info["n_atoms"], 4)

    def test_recovers_the_two_slabs(self):
        """The refinement runs and recovers the slab labels."""
        labels, info = self._run()
        self.assertNotIn("skipped", info)
        self.assertGreater(_adjusted_rand(self.gt, labels), 0.99)

    def test_mean_pairwise_cosine_uses_unnormalized_atom_means(self):
        """An incoherent atom's mean feature has small norm, so its affinity is weak."""
        from src.inference.clustering.atom_graph import mesh_atoms

        _, atoms = mesh_atoms(self.points, self.faces, self.fidx)
        feats = self.features / np.linalg.norm(self.features, axis=1, keepdims=True)
        coherent = feats[atoms[0]].mean(axis=0)
        scrambled = feats.copy()
        rng = np.random.default_rng(0)
        scrambled[atoms[0]] = rng.normal(size=(atoms[0].size, feats.shape[1]))
        scrambled /= np.linalg.norm(scrambled, axis=1, keepdims=True)
        incoherent = scrambled[atoms[0]].mean(axis=0)
        self.assertGreater(np.linalg.norm(coherent), 0.9)
        self.assertLess(np.linalg.norm(incoherent), 0.3)

    def test_adjacency_is_a_nonempty_proximity_graph(self):
        """Separated atoms still get a non-empty adjacency that ranks near pairs above far ones."""
        from src.inference.clustering.atom_graph import atom_adjacency, mesh_atoms

        _, atoms = mesh_atoms(self.points, self.faces, self.fidx)
        adj, min_dist = atom_adjacency(self.points, atoms, n_neighbors=1)
        self.assertTrue(adj.any())
        # Atoms 0,1 (left slab) are 0.45 apart; 1,2 straddle the 1.1 gap.
        self.assertLess(min_dist[0, 1], min_dist[1, 2])
        self.assertTrue(adj[0, 1] and adj[2, 3])

    def test_position_term_blocks_a_long_range_merge(self):
        """Features that pair across the gap are overridden by the position term."""
        from src.inference.clustering.atom_graph import atom_graph_refine, mesh_atoms

        _, atoms = mesh_atoms(self.points, self.faces, self.fidx)
        crossed = self.features.copy()
        crossed[atoms[0]] = self.features[atoms[3]][: atoms[0].size]
        out, _ = atom_graph_refine(
            self.seed_labels,
            self.points,
            mesh_vertices=self.verts,
            mesh_faces=self.faces,
            face_indices=self.fidx,
            features=crossed,
            centroid_weight=2.0,
        )
        for part in np.unique(out):
            xs = self.points[out == part][:, 0]
            self.assertLess(xs.max() - xs.min(), 1.0, "part straddles the gap")

    def test_falls_back_when_atoms_are_fewer_than_k(self):
        """Fewer atoms than K skips the refinement and returns the seed labels."""
        seed = np.repeat(np.arange(8), self.points.shape[0] // 8)
        from src.inference.clustering.atom_graph import atom_graph_refine

        out, info = atom_graph_refine(
            seed,
            self.points,
            mesh_vertices=self.verts,
            mesh_faces=self.faces,
            face_indices=self.fidx,
            features=self.features,
        )
        self.assertIn("atoms <", info.get("skipped", ""))
        np.testing.assert_array_equal(out, seed)


if __name__ == "__main__":
    unittest.main()
