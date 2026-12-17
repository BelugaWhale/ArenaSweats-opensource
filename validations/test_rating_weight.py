import hashlib
import logging
import math
import os
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ranking_algorithm as ranking

LOGGER = logging.getLogger("test_rating_weight")

# SHA-256 of the unweighted outputs of process_game_ratings for the games built by
# random_game_results with seeds 0..59 in each format. The 2x8 digest predates rating_weight.
# The 3x6 digest was regenerated when solo GM+ grace was added and the repeated-teammate
# grace block removed, and again when GM+ players with a GM+ teammate and no
# repeated teammates got 2nd place protection.
UNWEIGHTED_RESULTS_SHA256 = {
    (3, 6): "c16251970ed3971971d6608681e494906f482ccc6a8a62aaf079f2aa241a388f",
    (2, 8): "a5642afc5ca5876995f2692364e5e0b10706378a2dc6411504c97378b1d0c996",
}


def arena_format(team_size, team_count):
    return {
        "name": f"{team_size}x{team_count}",
        "team_count": team_count,
        "team_size": team_size,
        "player_count": team_size * team_count,
        "placement_count": team_count,
        "tophalf_cutoff": team_count // 2,
    }


def format_constants(team_size):
    return {
        "IS_3X6": team_size == 3,
        "UNBALANCED_TEAM_MU_REDUCTION": 0.57 if team_size == 3 else 0.22,
        "UNBALANCED_PAIR_RATIO_ALPHA": 2.5 if team_size == 3 else 3.0,
    }


def random_game_results(team_size, team_count, seed, **kwargs):
    rng = random.Random(seed)
    model = ranking.instantiate_rating_model()
    player_count = team_size * team_count
    order = list(range(player_count))
    rng.shuffle(order)
    players = [(pid, index // team_size + 1) for index, pid in enumerate(order)]
    ratings = {pid: model.rating(mu=rng.uniform(15, 60), sigma=rng.uniform(2.5, 4.4)) for pid in range(player_count)}
    gm_set = {pid for pid in range(player_count) if ratings[pid].mu > 38}
    afk_pids = {pid for pid in range(player_count) if rng.random() < 0.1}
    afk_protected_pids = {pid for pid in range(player_count) if rng.random() < 0.1} - afk_pids
    repeated = {pid: {other for other in range(player_count) if rng.random() < 0.3} for pid in range(player_count)}
    return ranking.process_game_ratings(
        model, players, f"weight-{seed}", dict(ratings), LOGGER, gm_set,
        arena_format=arena_format(team_size, team_count),
        afk_pids=afk_pids,
        afk_protected_pids=afk_protected_pids,
        repeated_teammate_ids_by_pid=repeated,
        **kwargs,
    )


def results_digest(results):
    digest = hashlib.sha256()
    for success, updated, modifiers in results:
        digest.update(repr(success).encode())
        for pid in sorted(updated):
            digest.update(repr((pid, updated[pid].mu.hex(), updated[pid].sigma.hex(), sorted(modifiers[pid].items()))).encode())
    return digest.hexdigest()


class RatingWeightTests(unittest.TestCase):
    def run_game(self, team_size, team_count, ratings, players, gm_set=frozenset(), **kwargs):
        model = ranking.instantiate_rating_model()
        success, updated, modifiers = ranking.process_game_ratings(
            model, players, "weight-game", dict(ratings), LOGGER, set(gm_set),
            arena_format=arena_format(team_size, team_count),
            repeated_teammate_ids_by_pid={pid: set() for pid, _ in players},
            **kwargs,
        )
        self.assertTrue(success)
        return updated, modifiers

    def test_default_weight_matches_unweighted_results(self):
        for (team_size, team_count), expected in UNWEIGHTED_RESULTS_SHA256.items():
            with self.subTest(team_size=team_size), patch.multiple(ranking, **format_constants(team_size)):
                default_results = [random_game_results(team_size, team_count, seed) for seed in range(60)]
                explicit_results = [random_game_results(team_size, team_count, seed, rating_weight=1.0) for seed in range(60)]
                self.assertTrue(all(success for success, _, _ in default_results))
                self.assertEqual(results_digest(default_results), expected)
                self.assertEqual(results_digest(explicit_results), expected)

    def test_weight_outside_range_raises(self):
        model = ranking.instantiate_rating_model()
        for weight in [0.0, 0.99, 2.51, math.nan]:
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                ranking.process_game_ratings(model, [], "bad-weight", {}, LOGGER, set(), rating_weight=weight)

    def test_weight_scales_openskill_change(self):
        players = [(pid, pid // 2 + 1) for pid in range(16)]
        model = ranking.instantiate_rating_model()
        ratings = {pid: model.rating(mu=30, sigma=4) for pid, _ in players}
        with patch.multiple(ranking, **format_constants(2)):
            base, base_modifiers = self.run_game(2, 8, ratings, players)
            for weight in [2.0, 2.5]:
                weighted, weighted_modifiers = self.run_game(2, 8, ratings, players, rating_weight=weight)
                for pid, _ in players:
                    with self.subTest(weight=weight, pid=pid):
                        self.assertAlmostEqual(weighted[pid].mu - 30, weight * (base[pid].mu - 30), places=9)
                        self.assertAlmostEqual(weighted[pid].sigma - 4, weight * (base[pid].sigma - 4), places=9)
                        self.assertEqual(
                            weighted_modifiers[pid]["openskill_rating_change"],
                            int(ranking.calculate_rating(weighted[pid]) - ranking.calculate_rating(ratings[pid])),
                        )
                        self.assertEqual(weighted_modifiers[pid]["protection_net"], 0)
                        self.assertEqual(base_modifiers[pid]["protection_net"], 0)

    def test_weight_scales_grace_rerun_and_team_gap(self):
        players = [(pid, pid // 3 + 1) for pid in range(18)]
        model = ranking.instantiate_rating_model()
        mus = [55, 50, 30] + [32] * 15
        ratings = {pid: model.rating(mu=mus[pid], sigma=4) for pid, _ in players}
        with patch.multiple(ranking, **format_constants(3)):
            base, base_modifiers = self.run_game(3, 6, ratings, players, gm_set={0, 1})
            weighted, weighted_modifiers = self.run_game(3, 6, ratings, players, gm_set={0, 1}, rating_weight=2.0)
        self.assertGreater(base_modifiers[0]["unbalanced_reduction_pct"], 0)
        self.assertLess(base_modifiers[0]["gap_scale"], 1)
        self.assertGreater(base_modifiers[2]["unbalanced_grace_net"], 0)
        for pid in range(3):
            with self.subTest(pid=pid):
                self.assertAlmostEqual(weighted[pid].mu - mus[pid], 2 * (base[pid].mu - mus[pid]), places=9)
                self.assertEqual(
                    ranking.calculate_rating(weighted[pid]) - ranking.calculate_rating(ratings[pid]),
                    sum(weighted_modifiers[pid][key] for key in ["openskill_rating_change", "unbalanced_grace_net", "team_gap_net", "protection_net"]),
                )

    def test_protection_and_afk_clamp_weighted_change(self):
        players = [(pid, pid // 2 + 1) for pid in range(16)]
        model = ranking.instantiate_rating_model()
        ratings = {pid: model.rating(mu=50 if pid in (6, 7) else 30, sigma=4) for pid, _ in players}
        with patch.multiple(ranking, **format_constants(2)):
            weighted, modifiers = self.run_game(2, 8, ratings, players, afk_pids={0}, rating_weight=2.5)
        for pid in (0, 6, 7):
            self.assertEqual(weighted[pid].mu, ratings[pid].mu)
            self.assertEqual(weighted[pid].sigma, ratings[pid].sigma)
            self.assertEqual(modifiers[pid]["openskill_rating_change"] + modifiers[pid]["protection_net"], 0)
        self.assertEqual(modifiers[0]["afk_penalty_applied"], 1)
        self.assertLess(modifiers[6]["openskill_rating_change"], 0)


if __name__ == "__main__":
    unittest.main()
