"""Protocol invariants, config validation and lookup-table alignment tests."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from src.stochastic_reward import config, tables
from tests.stochastic_reward import reference_step as ref


class ConfigProtocolTests(unittest.TestCase):
    def test_three_methods_are_configured(self) -> None:
        self.assertEqual(
            config.METHODS,
            ("pbrs_td_afterstate", "pbrs_coupled_dual", "asym_coupled_dual"),
        )
        for method in config.METHODS:
            cfg = config.get_config(method)
            self.assertEqual(cfg.method, method)
            self.assertEqual(cfg.games, 500000)
            self.assertEqual(cfg.runs, 1)
            self.assertAlmostEqual(cfg.alpha, 0.0025)
            self.assertEqual(cfg.epsilon, 0.0)
            self.assertEqual(cfg.gamma, 1.0)
            self.assertEqual(cfg.eval_games, 1000)
            self.assertEqual(cfg.curve_eval_interval, 25000)
            self.assertEqual(cfg.curve_eval_games, 200)
            self.assertEqual(cfg.save_every, 50000)
            self.assertEqual(cfg.train_seed, 20240614)
            self.assertEqual(cfg.eval_seed, 10240617)
            self.assertEqual(cfg.curve_eval_seed, 10240618)
            self.assertEqual(cfg.backend, "numba")
            self.assertEqual(cfg.num_tuples, 17)
            self.assertEqual(cfg.tuple_length, 4)
            self.assertEqual(cfg.num_values, 15)
            self.assertEqual(cfg.tuple_weights, 50625)
            self.assertEqual(cfg.total_weights, 860625)
            self.assertEqual(cfg.position_weights, (3375, 225, 15, 1))
            self.assertEqual(cfg.win_tile, 2048)
            self.assertEqual(cfg.win_exponent, 11)
            self.assertEqual(cfg.board_size, 4)

    def test_network_and_environment_are_identical_across_methods(self) -> None:
        cfgs = [config.get_config(m) for m in config.METHODS]
        for cfg in cfgs[1:]:
            self.assertEqual(cfg.tuple_cells, cfgs[0].tuple_cells)
            self.assertEqual(cfg.position_weights, cfgs[0].position_weights)
            self.assertEqual(cfg.max_exponent, cfgs[0].max_exponent)
            self.assertEqual(cfg.max_tile_representable, cfgs[0].max_tile_representable)
        self.assertEqual(len(set(cfgs[0].tuple_cells)), 17)

    def test_method_specific_hyperparameters(self) -> None:
        m1 = config.get_config("pbrs_td_afterstate")
        m2 = config.get_config("pbrs_coupled_dual")
        m3 = config.get_config("asym_coupled_dual")
        # method 1: one table, alpha only
        self.assertFalse(m1.is_coupled_dual)
        self.assertTrue(m1.is_pbrs)
        self.assertEqual(m1.eval_beta, 1.0)
        self.assertEqual((m1.w_eq, m1.w_near, m1.w_diff), (2.0, 1.0, 0.5))
        self.assertEqual(m1.beta, 1.0)
        # method 2: two tables, alpha_v = alpha_u = 0.0025, same potential
        self.assertTrue(m2.is_coupled_dual)
        self.assertTrue(m2.is_pbrs)
        self.assertEqual(m2.effective_alpha_v, 0.0025)
        self.assertEqual(m2.effective_alpha_u, 0.0025)
        self.assertEqual(m2.beta, 1.0)
        self.assertEqual(m2.eval_beta, 1.0)
        self.assertEqual((m2.w_eq, m2.w_near, m2.w_diff), (2.0, 1.0, 0.5))
        # method 3: two tables, asymmetric lambda, no potential beta
        self.assertTrue(m3.is_coupled_dual)
        self.assertFalse(m3.is_pbrs)
        self.assertEqual(m3.effective_alpha_v, 0.0025)
        self.assertEqual(m3.effective_alpha_u, 0.0025)
        self.assertEqual(m3.lambda_pos, 0.0)
        self.assertEqual(m3.lambda_neg, 0.15)
        self.assertEqual(m3.beta, 0.0)
        self.assertEqual(m3.eval_beta, 0.0)

    def test_eval_and_save_points(self) -> None:
        cfg = config.get_config("pbrs_td_afterstate")
        pts = cfg.eval_points
        self.assertEqual(len(pts), 20)
        self.assertEqual(pts[0], 25000)
        self.assertEqual(pts[-1], 500000)
        self.assertTrue(all(pts[i + 1] - pts[i] == 25000 for i in range(len(pts) - 1)))
        saves = cfg.save_points
        self.assertEqual(len(saves), 10)
        self.assertEqual(saves[0], 50000)
        self.assertEqual(saves[-1], 500000)
        self.assertEqual(config.latest_checkpoint_path("pbrs_td_afterstate").name,
                         "stochastic_reward_pbrs_td_afterstate.npz")
        self.assertIn("stochastic_reward", str(config.CHECKPOINT_DIR))
        self.assertIn("stochastic_reward", str(config.REPORT_DIR))

    def test_config_from_mapping_rejects_protocol_violations(self) -> None:
        from dataclasses import replace
        from src.stochastic_reward.config import config_from_mapping, load_yaml_file

        base = load_yaml_file(config.CONFIG_DIR / config.CONFIG_FILES["pbrs_td_afterstate"])
        bad_cases = []

        data = copy.deepcopy(base)
        data["experiment"]["alpha"] = 0.001
        bad_cases.append(data)

        data = copy.deepcopy(base)
        data["experiment"]["epsilon"] = 0.1
        bad_cases.append(data)

        data = copy.deepcopy(base)
        data["experiment"]["runs"] = 2
        bad_cases.append(data)

        data = copy.deepcopy(base)
        data["method"] = "bogus"
        bad_cases.append(data)

        data = copy.deepcopy(base)
        data["network"]["num_tuples"] = 16
        bad_cases.append(data)

        data = copy.deepcopy(base)
        data["algorithm"]["gamma"] = 0.99
        bad_cases.append(data)

        data = copy.deepcopy(base)
        data["algorithm"]["beta"] = -1.0
        bad_cases.append(data)

        for data in bad_cases:
            with self.assertRaises(ValueError):
                config_from_mapping(data)

    def test_to_dict_is_json_friendly(self) -> None:
        import json

        for method in config.METHODS:
            d = config.get_config(method).to_dict()
            json.dumps(d)
            self.assertEqual(d["method"], method)
            self.assertEqual(d["games"], 500000)
            self.assertEqual(d["runs"], 1)
            self.assertEqual(d["total_weights"], 860625)


class LookupTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("pbrs_td_afterstate")
        cls.tables = tables.get_tables(cls.cfg)

    def test_shapes_and_dtypes(self) -> None:
        t = self.tables
        for key in ("row_left", "row_right", "empty_count", "row_adjacent_equal",
                    "row_index", "square_index", "edge_phi"):
            self.assertEqual(t[key].shape, (1 << 16,), key)
        self.assertEqual(t["tuple_cells"].shape, (17, 4))
        self.assertEqual(t["tuple_powers"].shape, (17, 4))
        self.assertEqual(t["row_index"].dtype, np.int32)
        self.assertEqual(t["square_index"].dtype, np.int32)
        self.assertEqual(t["edge_phi"].dtype, np.float64)
        self.assertEqual(t["tuple_cells"].tolist(), [list(row) for row in self.cfg.tuple_cells])
        self.assertTrue(np.array_equal(t["tuple_powers"],
                                       np.tile(np.array(self.cfg.position_weights), (17, 1))))

    def test_table_kwargs_has_every_kernel_argument(self) -> None:
        kw = tables.table_kwargs(self.cfg)
        self.assertEqual(
            set(kw),
            {
                "row_left", "row_right", "empty_count", "row_index", "square_index",
                "row_adjacent_equal", "tuple_cells", "tuple_powers", "edge_phi",
            },
        )
        for key, value in kw.items():
            self.assertIs(value, self.tables[key], key)

    def test_n_tuple_addresses_match_reference(self) -> None:
        rng = np.random.default_rng(11)
        boards = [0, 0x11, 0x1111]
        for _ in range(40):
            board = 0
            for cell in range(16):
                board |= int(rng.integers(0, 16)) << (4 * cell)
            boards.append(board)
        for board in boards:
            addrs = np.empty(17, dtype=np.int64)
            from src.stochastic_reward import kernels

            kernels._fill_addrs(
                np.uint64(board), self.tables["row_index"], self.tables["square_index"], addrs
            )
            self.assertEqual(addrs.tolist(), ref.tuple_addresses(board, self.cfg),
                             msg=f"board={board:#x}")
            self.assertTrue(np.all((addrs >= 0) & (addrs < 50625)))

    def test_edge_phi_table_matches_direct_rows_and_columns(self) -> None:
        edge = self.tables["edge_phi"]
        self.assertAlmostEqual(float(edge[0x0011]), 2.0)  # [1, 1, 0, 0] -> one equal edge
        self.assertAlmostEqual(float(edge[0x0021]), 0.5)  # [1, 2, 0, 0] -> near edge
        self.assertAlmostEqual(float(edge[0x0031]), -1.0)  # [1, 3, 0, 0] -> diff 2
        for code in (0x0021, 0x1234, 0x4321, 0xFFFF):
            values = [(code >> (4 * i)) & 0xF for i in range(4)]
            self.assertAlmostEqual(
                float(edge[code]), ref._edge_term(values[0], values[1], self.cfg)
                + ref._edge_term(values[1], values[2], self.cfg)
                + ref._edge_term(values[2], values[3], self.cfg),
            )

    def test_zero_weights(self) -> None:
        u = tables.zero_weights(self.cfg)
        self.assertEqual(u.shape, (860625,))
        self.assertEqual(u.dtype, np.float64)
        self.assertTrue(np.all(u == 0.0))
        v, u2 = tables.zero_dual_weights(config.get_config("pbrs_coupled_dual"))
        self.assertEqual(v.shape, (860625,))
        self.assertTrue(np.all(v == 0.0) and np.all(u2 == 0.0))

    def test_weight_reshape_roundtrip(self) -> None:
        flat = np.arange(860625, dtype=np.float64)
        w = tables.weights_from_flat(flat, self.cfg)
        self.assertEqual(w.shape, (17, 50625))
        self.assertTrue(np.array_equal(tables.flat_from_weights(w), flat))


if __name__ == "__main__":
    unittest.main()
