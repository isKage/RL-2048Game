"""Config invariants, config validation and lookup-table parity tests."""

from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from src.post_decision import config, tables
from tests.post_decision import reference_step as ref
from src.reproduce.training import tables as reproduce_tables


TO_DICT_KEYS = {
    "method", "label", "runs", "games", "alpha", "alpha_v", "alpha_u", "epsilon",
    "gamma", "r_sto", "eval_games", "curve_eval_interval", "curve_eval_games",
    "save_every", "chunk_games", "train_seed", "eval_seed", "curve_eval_seed",
    "backend", "win_tile", "num_tuples", "num_values", "tuple_length", "total_weights",
}

EXPECTED_TUPLE_CELLS = (
    (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15),
    (0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
    (0, 1, 4, 5), (1, 2, 5, 6), (2, 3, 6, 7),
    (4, 5, 8, 9), (5, 6, 9, 10), (6, 7, 10, 11),
    (8, 9, 12, 13), (9, 10, 13, 14), (10, 11, 14, 15),
)

SHARED_TABLE_KEYS = (
    "row_left", "row_right", "empty_count", "row_adjacent_equal",
    "row_index", "square_index", "tuple_cells", "tuple_powers",
)


class ConfigInvariantTests(unittest.TestCase):
    """The two post_decision configs share protocol, network and seeds."""

    def test_both_methods_load_with_expected_protocol(self) -> None:
        self.assertEqual(config.METHODS, ("td_afterstate", "td_coupled_dual"))
        cfgs = config.all_configs()
        self.assertEqual(list(cfgs), list(config.METHODS))
        for method, cfg in cfgs.items():
            self.assertIsInstance(cfg, config.PostDecisionConfig)
            self.assertEqual(cfg.method, method)
            self.assertEqual(cfg.label, config.METHOD_LABELS[method])
            self.assertEqual(cfg.runs, 1)
            self.assertEqual(cfg.games, 25000)
            self.assertEqual(cfg.alpha, 0.0025)
            self.assertEqual(cfg.epsilon, 0.0)
            self.assertEqual(cfg.eval_games, 1000)
            self.assertEqual(cfg.curve_eval_interval, 2500)
            self.assertEqual(cfg.curve_eval_games, 200)
            self.assertEqual(cfg.save_every, 2500)
            self.assertEqual(cfg.chunk_games, 2500)
            self.assertEqual(cfg.backend, "numba")
            self.assertEqual(cfg.board_size, 4)
            self.assertEqual(cfg.initial_tiles, 2)
            self.assertAlmostEqual(cfg.spawn_two_prob, 0.9)
            self.assertAlmostEqual(cfg.spawn_four_prob, 0.1)
            self.assertEqual(cfg.win_tile, 2048)
            self.assertEqual(cfg.win_exponent, 11)

    def test_shared_seeds_are_equal_across_methods(self) -> None:
        afterstate = config.get_config("td_afterstate")
        coupled = config.get_config("td_coupled_dual")
        for attribute in ("train_seed", "eval_seed", "curve_eval_seed"):
            self.assertEqual(getattr(afterstate, attribute), getattr(coupled, attribute))
            self.assertGreater(getattr(afterstate, attribute), 0)
        self.assertNotEqual(afterstate.train_seed, afterstate.eval_seed)
        self.assertNotEqual(afterstate.eval_seed, afterstate.curve_eval_seed)

    def test_shared_network_topology(self) -> None:
        afterstate = config.get_config("td_afterstate")
        coupled = config.get_config("td_coupled_dual")
        for attribute in (
            "num_tuples", "tuple_length", "num_values", "tuple_weights", "total_weights",
            "position_weights", "max_exponent", "max_tile_representable", "tuple_cells",
        ):
            self.assertEqual(getattr(afterstate, attribute), getattr(coupled, attribute), attribute)
        cfg = afterstate
        self.assertEqual(cfg.num_tuples, 17)
        self.assertEqual(cfg.tuple_length, 4)
        self.assertEqual(cfg.num_values, 15)
        self.assertEqual(cfg.tuple_weights, 50625)
        self.assertEqual(cfg.total_weights, 860625)
        self.assertEqual(cfg.total_weights, cfg.num_tuples * cfg.tuple_weights)
        self.assertEqual(cfg.tuple_weights, cfg.num_values ** cfg.tuple_length)
        self.assertEqual(cfg.position_weights, (3375, 225, 15, 1))
        self.assertEqual(cfg.max_exponent, 14)
        self.assertEqual(cfg.max_tile_representable, 1 << cfg.max_exponent)
        self.assertEqual(len(cfg.tuple_cells), 17)
        self.assertEqual(tuple(cfg.tuple_cells), EXPECTED_TUPLE_CELLS)
        self.assertEqual(len(set(cfg.tuple_cells)), 17)
        self.assertTrue(all(len(row) == 4 and len(set(row)) == 4 for row in cfg.tuple_cells))
        self.assertTrue(all(0 <= cell < 16 for row in cfg.tuple_cells for cell in row))

    def test_eval_points_end_at_games(self) -> None:
        for method in config.METHODS:
            cfg = config.get_config(method)
            points = cfg.eval_points
            self.assertEqual(points[-1], cfg.games)
            self.assertEqual(points[0], cfg.curve_eval_interval)
            self.assertEqual(points, sorted(set(points)))
            self.assertEqual(
                points,
                list(range(cfg.curve_eval_interval, cfg.games, cfg.curve_eval_interval)) + [cfg.games],
            )
            self.assertEqual(len(points), 10)
            self.assertEqual(points[-1], 25000)
            self.assertEqual(points[:2], [2500, 5000])
            self.assertTrue(all(point % cfg.curve_eval_interval == 0 for point in points))

    def test_coupled_dual_has_two_equal_alphas_and_gamma_one(self) -> None:
        cfg = config.get_config("td_coupled_dual")
        self.assertTrue(cfg.is_coupled_dual)
        self.assertEqual(cfg.alpha_v, 0.0025)
        self.assertEqual(cfg.alpha_u, 0.0025)
        self.assertEqual(cfg.alpha_v, cfg.alpha)
        self.assertEqual(cfg.alpha_u, cfg.alpha)
        self.assertEqual(cfg.effective_alpha_v, 0.0025)
        self.assertEqual(cfg.effective_alpha_u, 0.0025)
        self.assertEqual(cfg.gamma, 1.0)
        self.assertEqual(cfg.r_sto, 0.0)
        raw = config.load_yaml_file(config.CONFIG_DIR / config.CONFIG_FILES["td_coupled_dual"])
        self.assertEqual(raw["algorithm"]["alpha_v"], 0.0025)
        self.assertEqual(raw["algorithm"]["alpha_u"], 0.0025)
        self.assertEqual(raw["algorithm"]["tables"], 2)

    def test_afterstate_uses_a_single_implicit_alpha_table(self) -> None:
        cfg = config.get_config("td_afterstate")
        self.assertFalse(cfg.is_coupled_dual)
        self.assertIsNone(cfg.alpha_v)
        self.assertIsNone(cfg.alpha_u)
        self.assertEqual(cfg.effective_alpha_v, cfg.alpha)
        self.assertEqual(cfg.effective_alpha_u, cfg.alpha)
        self.assertEqual(cfg.alpha, 0.0025)
        raw = config.load_yaml_file(config.CONFIG_DIR / config.CONFIG_FILES["td_afterstate"])
        self.assertEqual(raw["algorithm"]["tables"], 1)

    def test_to_dict_has_expected_keys_and_is_json_serialisable(self) -> None:
        for method in config.METHODS:
            cfg = config.get_config(method)
            payload = cfg.to_dict()
            self.assertEqual(set(payload), TO_DICT_KEYS)
            self.assertEqual(payload["method"], method)
            self.assertEqual(payload["alpha_v"], 0.0025)
            self.assertEqual(payload["alpha_u"], 0.0025)
            self.assertEqual(payload["total_weights"], 860625)
            self.assertEqual(payload["num_tuples"], 17)
            json.dumps(payload)

    def test_config_from_mapping_roundtrip_and_cache(self) -> None:
        for method in config.METHODS:
            data = config.load_yaml_file(config.CONFIG_DIR / config.CONFIG_FILES[method])
            built = config.config_from_mapping(data)
            cached = config.get_config(method)
            self.assertEqual(built, cached)
            self.assertIs(config.get_config(method), cached)

    def test_config_validation_rejects_invalid_values(self) -> None:
        coupled = config.load_yaml_file(config.CONFIG_DIR / config.CONFIG_FILES["td_coupled_dual"])
        afterstate = config.load_yaml_file(config.CONFIG_DIR / config.CONFIG_FILES["td_afterstate"])
        cases = [
            ("bad schema", coupled, lambda d: d.__setitem__("schema", "wrong/v1")),
            ("unknown method", coupled, lambda d: d.__setitem__("method", "td_state")),
            ("alpha != 0.0025", coupled, lambda d: d["experiment"].__setitem__("alpha", 0.01)),
            ("epsilon != 0", coupled, lambda d: d["experiment"].__setitem__("epsilon", 0.1)),
            ("games 0", coupled, lambda d: d["experiment"].__setitem__("games", 0)),
            ("eval interval 0", coupled, lambda d: d["experiment"].__setitem__("curve_eval_interval", 0)),
            ("save_every 0", coupled, lambda d: d["experiment"].__setitem__("save_every", 0)),
            ("16 tuples", coupled, lambda d: d["network"].__setitem__("num_tuples", 16)),
            ("bad tuple weights", coupled, lambda d: d["network"].__setitem__("tuple_weights", 50000)),
            ("bad total weights", coupled, lambda d: d["network"].__setitem__("total_weights", 1)),
            ("bad position weights", coupled, lambda d: d["network"].__setitem__("position_weights", [1, 1, 1, 1])),
            (
                "short tuple_cells",
                coupled,
                lambda d: d["network"].__setitem__("tuple_cells", d["network"]["tuple_cells"][:-1]),
            ),
            (
                "duplicate tuple_cells",
                coupled,
                lambda d: d["network"]["tuple_cells"].__setitem__(-1, list(d["network"]["tuple_cells"][0])),
            ),
            ("tuple cell out of range", coupled, lambda d: d["network"]["tuple_cells"][0].__setitem__(0, 16)),
            ("coupled gamma != 1", coupled, lambda d: d["algorithm"].__setitem__("gamma", 0.5)),
            ("coupled r_sto != 0", coupled, lambda d: d["algorithm"].__setitem__("r_sto", 0.1)),
            ("coupled alpha_v 0", coupled, lambda d: d["algorithm"].__setitem__("alpha_v", 0.0)),
            ("coupled alpha_u < 0", coupled, lambda d: d["algorithm"].__setitem__("alpha_u", -0.1)),
            ("afterstate wrong kind", afterstate, lambda d: d["algorithm"].__setitem__("kind", "coupled_dual_td")),
        ]
        for name, base, mutate in cases:
            with self.subTest(case=name):
                data = copy.deepcopy(base)
                mutate(data)
                with self.assertRaises(ValueError):
                    config.config_from_mapping(data)
        with self.assertRaises(ValueError):
            config.get_config("not_a_method")


class TableParityTests(unittest.TestCase):
    """post_decision lookup tables equal the reproduce ones (same 17x4-tuple net)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("td_afterstate")
        cls.coupled_cfg = config.get_config("td_coupled_dual")
        cls.tables = tables.build_tables(cls.cfg)
        cls.reproduce = reproduce_tables.get_tables()

    def test_tables_match_reproduce_values_and_dtypes(self) -> None:
        for key in SHARED_TABLE_KEYS:
            self.assertIn(key, self.tables)
            self.assertIn(key, self.reproduce)
            self.assertEqual(self.tables[key].dtype, self.reproduce[key].dtype, msg=key)
            self.assertEqual(self.tables[key].shape, self.reproduce[key].shape, msg=key)
            np.testing.assert_array_equal(self.tables[key], self.reproduce[key], err_msg=key)

    def test_table_shapes_and_dtypes(self) -> None:
        expected_shapes = {
            "row_left": (1 << 16,), "row_right": (1 << 16,), "empty_count": (1 << 16,),
            "row_adjacent_equal": (1 << 16,), "row_index": (1 << 16,),
            "square_index": (1 << 16,), "tuple_cells": (17, 4), "tuple_powers": (17, 4),
        }
        for key, shape in expected_shapes.items():
            self.assertEqual(self.tables[key].shape, shape, msg=key)
        self.assertEqual(self.tables["row_index"].dtype, np.int32)
        self.assertEqual(self.tables["square_index"].dtype, np.int32)
        self.assertEqual(self.tables["tuple_cells"].dtype, np.int64)
        self.assertEqual(self.tables["tuple_powers"].dtype, np.int64)
        self.assertEqual(self.tables["empty_count"].dtype, np.int32)
        self.assertEqual(self.tables["row_adjacent_equal"].dtype, np.bool_)
        for row in self.tables["tuple_powers"].tolist():
            self.assertEqual(row, [3375, 225, 15, 1])

    def test_tuple_cells_equal_config(self) -> None:
        np.testing.assert_array_equal(
            self.tables["tuple_cells"], np.asarray(self.cfg.tuple_cells, dtype=np.int64)
        )
        np.testing.assert_array_equal(
            self.tables["tuple_cells"].tolist(), [list(row) for row in self.cfg.tuple_cells]
        )

    def test_both_configs_build_identical_tables(self) -> None:
        other = tables.build_tables(self.coupled_cfg)
        for key in SHARED_TABLE_KEYS:
            np.testing.assert_array_equal(other[key], self.tables[key], err_msg=key)

    def test_get_tables_is_cached_and_table_kwargs_complete(self) -> None:
        self.assertIs(tables.get_tables(), tables.get_tables())
        np.testing.assert_array_equal(tables.get_tables()["row_index"], self.tables["row_index"])
        kwargs = tables.table_kwargs()
        self.assertEqual(set(kwargs), set(SHARED_TABLE_KEYS))
        for key, value in kwargs.items():
            self.assertEqual(value.dtype, self.tables[key].dtype, msg=key)

    def test_table_spot_checks(self) -> None:
        row_index = self.tables["row_index"]
        self.assertEqual(int(row_index[0]), 0)
        self.assertEqual(int(row_index[0x1111]), 3375 + 225 + 15 + 1)
        self.assertEqual(int(row_index[0x0001]), 3375)
        self.assertEqual(int(row_index[0xFFFF]), 14 * (3375 + 225 + 15 + 1))  # clamped at 14
        square_index = self.tables["square_index"]
        self.assertEqual(int(square_index[0]), 0)
        self.assertEqual(int(square_index[0x1111]), 3375 + 225 + 15 + 1)
        self.assertEqual(int(square_index[0xFFFF]), 14 * (3375 + 225 + 15 + 1))

    def test_flat_weight_helpers_roundtrip(self) -> None:
        cfg = self.cfg
        self.assertEqual(tables.LUT_W, cfg.tuple_weights)
        self.assertEqual(tables.NUM_TUPLES, cfg.num_tuples)
        zero = tables.zero_weights(cfg)
        self.assertEqual(zero.shape, (cfg.total_weights,))
        self.assertEqual(zero.dtype, np.float64)
        self.assertFalse(zero.any())
        v_zero, u_zero = tables.zero_dual_weights(cfg)
        self.assertEqual(v_zero.shape, (cfg.total_weights,))
        self.assertEqual(u_zero.shape, (cfg.total_weights,))
        self.assertFalse(v_zero.any() or u_zero.any())
        flat = np.arange(cfg.total_weights, dtype=np.float64)
        reshaped = tables.weights_from_flat(flat, cfg)
        self.assertEqual(reshaped.shape, (cfg.num_tuples, cfg.tuple_weights))
        self.assertTrue(np.array_equal(tables.flat_from_weights(reshaped), flat))

    def test_tuple_addresses_match_reference_on_sample_boards(self) -> None:
        from src.post_decision import kernels

        rng = np.random.default_rng(7)
        for _ in range(50):
            board = 0
            for cell in range(16):
                board |= int(rng.integers(0, 16)) << (4 * cell)
            kernel_addrs = np.empty(17, dtype=np.int64)
            kernels._fill_addrs(
                np.uint64(board),
                self.tables["row_index"],
                self.tables["square_index"],
                kernel_addrs,
            )
            self.assertEqual(ref.tuple_addresses(board, self.cfg), kernel_addrs.tolist())


if __name__ == "__main__":
    unittest.main()
