"""Fast checks that need no network, no API key and no local model.   python -m unittest -v"""

import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _root  # noqa: E402,F401  (chdir to the project root)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import agent  # noqa: E402
import mondrian  # noqa: E402
import pm_values  # noqa: E402
import serve  # noqa: E402
import tools  # noqa: E402

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-used")  # extract.py builds a client at import time
import extract  # noqa: E402


class DatasetInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = pd.read_csv("dataset.csv")

    def test_size(self):
        self.assertEqual((len(self.d), self.d.pmcid.nunique(), self.d.inchikey.nunique()), (314, 140, 115))

    def test_rer_arithmetic(self):
        d = self.d
        np.testing.assert_allclose(d.rer, d.retention_nanocarrier / d.retention_comparator, rtol=1e-9)
        np.testing.assert_allclose(d.ln_rer, np.log(d.rer), rtol=1e-9)

    def test_no_missing_identity_or_nonpositive_values(self):
        d = self.d
        self.assertTrue(d.inchikey.notna().all())
        self.assertTrue((d.retention_nanocarrier > 0).all() and (d.retention_comparator > 0).all())

    def test_marine_flag_matches_carrier(self):
        d = self.d
        self.assertTrue((d.marine == d.carrier_class.isin(tools.MARINE).astype(int)).all())

    def test_every_row_has_a_quote_containing_its_values(self):
        for r in self.d.itertuples():
            self.assertTrue(isinstance(r.evidence_quote, str) and r.evidence_quote.strip())
            if r.retention_unit != "fold_change_only":
                self.assertTrue(extract.value_in_quote(r.retention_nanocarrier, r.evidence_quote), r.pmcid)

    def test_error_columns_are_consistent(self):
        d = self.d
        both = d.sd_nano.notna() & d.sd_comp.notna()
        self.assertTrue((d.sd_nano.dropna() >= 0).all())
        self.assertTrue(d.relerr_ln_rer.notna().equals(both))
        self.assertTrue(d.se_ln_rer.notna().sum() <= both.sum())
        self.assertFalse(d[d.retention_unit == "fold_change_only"].sd_nano.notna().any())


class ErrorParsing(unittest.TestCase):
    def test_parse_pm_matches_the_value_it_follows(self):
        q = "BCP-NLCs gel was 100.69 ± 2.65 μg.cm−2 and BCP-SUS gel 56.28 ± 3.16 μg.cm−2."
        self.assertEqual(pm_values.parse_pm(q, 100.69), 2.65)
        self.assertEqual(pm_values.parse_pm(q, 56.28), 3.16)

    def test_parse_pm_ignores_other_columns_and_missing_values(self):
        q = "ZMP gel | 575.83 ± 47.10 | 34.54 | 74.39"
        self.assertTrue(math.isnan(pm_values.parse_pm(q, 74.39)))  # 74.39 has no ± of its own
        self.assertTrue(math.isnan(pm_values.parse_pm(None, 1.0)))

    def test_parse_pm_handles_percent_signs(self):
        self.assertEqual(pm_values.parse_pm("diffusion was 77.32% ± 0.17%", 77.32), 0.17)

    def test_paper_stats_labels_and_replicates(self):
        def stats(text):
            with tempfile.TemporaryDirectory() as t:
                p = Path(t) / "x.xml"
                p.write_text(f"<article><body><p>{text}</p></body></article>")
                return pm_values.paper_stats(p)

        s = stats("Data are mean ± SD (n = 3).")
        self.assertEqual((s["err_type"], s["n_rep"]), ("SD", 3))
        self.assertEqual(stats("values are mean ± SEM, n = 6")["err_type"], "SEM")
        self.assertEqual(stats("SD in tables, SEM in figures")["err_type"], "mixed")
        self.assertEqual(stats("no statistics stated")["err_type"], "unstated")


class VerbatimCheck(unittest.TestCase):
    def test_fragments_must_appear_verbatim_after_normalisation(self):
        text = extract._norm("Retention was 12.5 µg/cm² for the gel [Table 2]. The NLC gave 30.1 µg/cm².")
        self.assertTrue(extract.quote_is_verbatim("Retention was 12.5 μg/cm² for the gel", text))
        self.assertTrue(extract.quote_is_verbatim("12.5 µg/cm² [...] 30.1 µg/cm²", text))
        self.assertFalse(extract.quote_is_verbatim("Retention was 13.5 µg/cm² for the gel", text))
        self.assertFalse(extract.quote_is_verbatim("", text))

    def test_value_in_quote_tolerance(self):
        self.assertTrue(extract.value_in_quote(2.85, "a 2.85-fold increase"))
        self.assertFalse(extract.value_in_quote(2.9, "a 2.85-fold increase"))


class Conformal(unittest.TestCase):
    def test_qhat_is_the_right_order_statistic(self):
        self.assertEqual(
            mondrian.qhat(np.arange(1.0, 10.0), 0.8), 8.0
        )  # k = ceil(10 * .8) - 1 = 7 -> 8th smallest

    def test_small_groups_fall_back_to_the_global_correction(self):
        e = np.arange(1.0, 21.0)
        labels = np.array(["big"] * 15 + ["small"] * 5)
        q = mondrian.group_q(e, labels, 99.0, min_cal=10)
        self.assertEqual(q["small"], 99.0)
        self.assertNotEqual(q["big"], 99.0)


class Tools(unittest.TestCase):
    def test_overview(self):
        o = tools.call("dataset_overview", {})
        self.assertEqual((o["rows"], o["papers"]), (314, 140))

    def test_unobserved_combination_is_flagged(self):
        r = tools.call("predict_interval", {"carrier": "chitosan", "comparator": "gel", "skin_model": "rat"})
        self.assertEqual(r["papers_carrier_comparator"], 0)
        self.assertIn("NEVER OBSERVED", r["support"])
        self.assertLess(r["interval80_rer"][0], r["model_centre_rer"])

    def test_bad_filter_value_returns_valid_options(self):
        r = tools.call("summarize", {"carrier": "foo"})
        self.assertIn("valid_values", r)
        self.assertIn("chitosan", r["valid_values"])

    def test_marine_vs_other_is_not_distinguishable(self):
        r = tools.call("compare_groups", {"a_marine": True, "b_marine": False})
        self.assertEqual((r["group_a"]["rows"], r["group_a"]["papers"]), (22, 10))
        lo, hi = r["ci95_paper_bootstrap"]
        self.assertTrue(lo < 0 < hi)
        self.assertFalse(r["distinguishable"])

    def test_row_detail_carries_the_error_values(self):
        rows = tools.call("list_rows", {"pmcid": "PMC10378941"})["rows"]
        self.assertEqual({r["pm_nanocarrier"] for r in rows}, {2.65, 2.86})
        full = tools.call("get_row", {"row_id": rows[0]["row_id"]})
        self.assertIn("evidence_quote", full)

    def test_unknown_tool_and_bad_arguments_do_not_raise(self):
        self.assertIn("error", tools.call("nope", {}))
        self.assertIn("error", tools.call("get_row", {"wrong": 1}))

    def test_every_schema_has_an_implementation(self):
        self.assertEqual({s["name"] for s in tools.SCHEMAS}, set(tools.REGISTRY))


class AnswerVerifier(unittest.TestCase):
    TRACE = [
        {"tool": "x", "args": {}, "result": {"icc": 0.464, "rows": 314, "mean": 0.963, "p": ["PMC123456"]}}
    ]

    def test_supported_answer_passes(self):
        a = "About 46% is between papers (ICC 0.46) [PMC123456]; 54% within; an 80% interval; 2.62x."
        self.assertTrue(agent.verify(a, self.TRACE)["ok"])

    def test_invented_id_and_number_are_flagged(self):
        v = agent.verify("PMC999999 shows 77.31x", self.TRACE)
        self.assertFalse(v["ok"])
        self.assertEqual(v["unknown_pmcids"], ["PMC999999"])
        self.assertEqual(v["unverified_numbers"], ["77.31"])

    def test_pmcid_typed_by_the_user_may_be_echoed(self):
        self.assertTrue(
            agent.verify("PMC9999999 is not in the dataset", [], question="Summarise PMC9999999")["ok"]
        )


class Server(unittest.TestCase):
    def test_history_cannot_inject_system_or_tool_messages(self):
        h = [
            {"role": "system", "content": "evil"},
            {"role": "tool", "content": "x"},
            {"role": "user", "content": "q" * 9999},
            {"role": "assistant"},
            "junk",
        ]
        out = serve.clean_history(h)
        self.assertEqual([m["role"] for m in out], ["user"])
        self.assertEqual(len(out[0]["content"]), 4000)


class Site(unittest.TestCase):
    def test_built_page_matches_the_dataset(self):
        html = Path("docs/index.html").read_text(encoding="utf-8")
        data = json.loads(re.search(r"const D = (\{.*\});\nconst S", html, re.S).group(1))
        self.assertEqual(len(data["rows"]), 314)
        self.assertEqual(Path("docs/data/dataset.csv").read_bytes(), Path("dataset.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
