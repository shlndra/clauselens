"""Comprehensive unit and integration tests for ClauseLens."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clauselens.cli import main as cli_main  # noqa: E402
from clauselens.config import SAMPLES_DIR, Settings  # noqa: E402
from clauselens.nlp.classifier import get_clause_classifier  # noqa: E402
from clauselens.nlp.ner_patterns import extract_clause_nlp_features  # noqa: E402
from clauselens.nlp.segmentation import segment_clauses  # noqa: E402
from clauselens.pipeline import ClauseLensPipeline  # noqa: E402


class TestSegmentationAndNER(unittest.TestCase):
    def test_segments_numbered_clauses_and_sentences(self) -> None:
        sample = (
            "1. Confidentiality\n"
            "Each party shall protect Confidential Information using reasonable care. "
            "Neither party shall disclose trade secrets to third parties.\n\n"
            "2. Termination\n"
            "Either party may terminate upon 30 days prior written notice."
        )
        clauses = segment_clauses(sample)
        self.assertEqual(len(clauses), 2)
        self.assertEqual(clauses[0].clause_id, "C01")
        self.assertIn("Confidentiality", clauses[0].section_title)
        self.assertEqual(len(clauses[0].sentences), 2)
        self.assertIn("Termination", clauses[1].section_title)

    def test_segments_stacked_headings_with_blank_lines(self) -> None:
        sample = (
            "MASTER AGREEMENT\n\n"
            "1. Scope\n\n"
            "Vendor shall deliver the software services described in the Order Form.\n\n"
            "2. Payment\n\n"
            "Customer shall pay undisputed invoices within 30 days."
        )
        clauses = segment_clauses(sample)
        self.assertEqual(len(clauses), 2)
        self.assertEqual(clauses[0].section_title, "1. Scope")
        self.assertTrue(clauses[0].text.startswith("Vendor shall deliver"))
        self.assertEqual(clauses[1].section_title, "2. Payment")

    def test_extracts_negated_prohibition_and_deadlines(self) -> None:
        text = (
            "Customer shall not share Confidential Information with third parties. "
            "Notice of non-renewal must be delivered at least 90 days prior to expiration, "
            "and Vendor's liability shall not exceed $50,000."
        )
        feats = extract_clause_nlp_features(text)
        self.assertIn(feats.primary_modality, {"PROHIBITION", "OBLIGATION"})
        self.assertTrue(any(sig.negated for sig in feats.deontic_signals))
        self.assertTrue(any("90 days" in d.lower() for d in feats.deadlines))
        self.assertTrue(any("$50,000" in m for m in feats.monetary_terms))
        self.assertGreater(feats.readability_grade, 0.0)


class TestClassifierAndRiskScorer(unittest.TestCase):
    def test_classifier_cv_quality_and_predictions(self) -> None:
        clf = get_clause_classifier()
        self.assertGreaterEqual(clf.cv_accuracy, 0.80)
        self.assertGreaterEqual(clf.cv_macro_f1, 0.80)

        cases = [
            (
                "Customer shall indemnify, defend, and hold harmless Provider from any and all third-party claims.",
                "Indemnification",
            ),
            (
                "In no event shall Provider be liable for consequential damages, and aggregate liability shall not exceed twelve months of fees.",
                "Limitation of Liability",
            ),
            (
                "Disputes shall be resolved by binding arbitration under JAMS rules in California and Customer waives class actions.",
                "Governing Law & Dispute",
            ),
            (
                "Processor shall encrypt personal data at rest and notify Controller within 48 hours of any security breach.",
                "Data Privacy & Security",
            ),
        ]
        for text, expected in cases:
            res = clf.classify(text)
            self.assertEqual(res.category, expected)
            self.assertGreater(res.confidence, 0.25)
            self.assertTrue(len(res.discriminative_terms) > 0)
            self.assertGreater(res.playbook_match_score, 0.0)

    def test_high_risk_vs_balanced_risk_separation(self) -> None:
        pipeline = ClauseLensPipeline.with_mode(genai_mode="off")
        risky_report = pipeline.analyze_file(SAMPLES_DIR / "saas_vendor_agreement.txt")
        nda_report = pipeline.analyze_file(SAMPLES_DIR / "balanced_mutual_nda.txt")

        self.assertGreater(
            risky_report.metrics.overall_risk_score,
            nda_report.metrics.overall_risk_score,
        )
        self.assertGreaterEqual(risky_report.metrics.overall_risk_score, 48)
        self.assertLess(nda_report.metrics.overall_risk_score, 45)
        self.assertEqual(risky_report.genai_usage.clauses_sent_to_genai, 0)
        self.assertEqual(risky_report.genai_usage.nlp_workload_pct, 100.0)


class TestBoundedGenAIAndPipeline(unittest.TestCase):
    def test_offline_bounded_brief_respects_max_clause_cap(self) -> None:
        pipeline = ClauseLensPipeline.with_mode(genai_mode="offline", max_genai_clauses=3)
        report = pipeline.analyze_file(SAMPLES_DIR / "saas_vendor_agreement.txt")

        self.assertEqual(report.genai_usage.backend_used, "offline-deterministic")
        self.assertLessEqual(report.genai_usage.clauses_sent_to_genai, 3)
        self.assertGreater(report.genai_usage.clauses_sent_to_genai, 0)
        self.assertGreaterEqual(report.genai_usage.nlp_workload_pct, 75.0)
        self.assertLessEqual(report.genai_usage.genai_workload_pct, 25.0)
        briefed = [c for c in report.clauses if c.genai_brief is not None]
        self.assertEqual(len(briefed), report.genai_usage.clauses_sent_to_genai)

    def test_gemini_fallback_on_network_error(self) -> None:
        settings = Settings(
            genai_mode="gemini",
            gemini_api_key="fake-test-key",
            max_genai_clauses=2,
        )
        pipeline = ClauseLensPipeline(settings=settings)
        with patch("clauselens.genai_brief._call_gemini", side_effect=RuntimeError("network disabled")):
            report = pipeline.analyze_file(SAMPLES_DIR / "privacy_policy_sample.txt")

        self.assertEqual(report.genai_usage.backend_used, "offline-deterministic")
        self.assertIsNotNone(report.genai_usage.fallback_reason)
        self.assertIn("network disabled", report.genai_usage.fallback_reason or "")
        self.assertGreater(report.genai_usage.clauses_sent_to_genai, 0)

    def test_gemini_valid_json_response_used(self) -> None:
        settings = Settings(
            genai_mode="gemini",
            gemini_api_key="fake-test-key",
            max_genai_clauses=2,
        )
        pipeline = ClauseLensPipeline(settings=settings)
        sample_path = SAMPLES_DIR / "privacy_policy_sample.txt"

        # Dynamically mock matching the top 2 flagged clause IDs
        off_report = ClauseLensPipeline.with_mode(genai_mode="off").analyze_file(sample_path)
        top_two = sorted(off_report.clauses, key=lambda c: c.risk.score, reverse=True)[:2]
        mock_payload = {
            "executive_tldr": "Mock TL;DR focused on privacy sharing and arbitration.",
            "briefs": [
                {
                    "clause_id": c.span.clause_id,
                    "plain_english": f"Plain summary for {c.span.clause_id}.",
                    "review_question": f"Can we revise {c.span.clause_id}?",
                }
                for c in top_two
            ],
        }

        with patch("clauselens.genai_brief._call_gemini", return_value=mock_payload):
            report = pipeline.analyze_file(sample_path)

        self.assertTrue(report.genai_usage.backend_used.startswith("gemini:"))
        self.assertIsNone(report.genai_usage.fallback_reason)
        self.assertEqual(report.genai_usage.executive_tldr, mock_payload["executive_tldr"])
        briefed_ids = {c.span.clause_id for c in report.clauses if c.genai_brief is not None}
        self.assertEqual(briefed_ids, {c.span.clause_id for c in top_two})

    def test_groq_valid_json_and_fallback(self) -> None:
        settings = Settings(
            genai_mode="groq",
            groq_api_key="gsk-fake-test-key",
            max_genai_clauses=2,
        )
        pipeline = ClauseLensPipeline(settings=settings)
        sample_path = SAMPLES_DIR / "privacy_policy_sample.txt"

        off_report = ClauseLensPipeline.with_mode(genai_mode="off").analyze_file(sample_path)
        top_two = sorted(off_report.clauses, key=lambda c: c.risk.score, reverse=True)[:2]
        mock_payload = {
            "executive_tldr": "Mock Groq TL;DR focused on data sharing and arbitration.",
            "briefs": [
                {
                    "clause_id": c.span.clause_id,
                    "plain_english": f"Groq plain summary for {c.span.clause_id}.",
                    "review_question": f"Can we narrow {c.span.clause_id}?",
                }
                for c in top_two
            ],
        }
        with patch("clauselens.genai_brief._call_groq", return_value=mock_payload):
            report = pipeline.analyze_file(sample_path)

        self.assertEqual(report.genai_usage.backend_used, "groq:qwen/qwen3.8-27b")
        self.assertIsNone(report.genai_usage.fallback_reason)
        self.assertEqual(report.genai_usage.executive_tldr, mock_payload["executive_tldr"])

        with patch("clauselens.genai_brief._call_groq", side_effect=RuntimeError("rate limited")):
            fallback_report = pipeline.analyze_file(sample_path)

        self.assertEqual(fallback_report.genai_usage.backend_used, "offline-deterministic")
        self.assertIn("rate limited", fallback_report.genai_usage.fallback_reason or "")

    def test_docx_loading_and_document_comparison(self) -> None:
        import docx  # type: ignore[import-untyped]

        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "sample.docx"
            doc = docx.Document()
            doc.add_paragraph("1. Confidentiality\nEach party shall protect confidential data for five years.")
            doc.add_paragraph("2. Liability\nProvider total liability shall not exceed 12 months of fees paid.")
            doc.save(str(doc_path))

            pipeline = ClauseLensPipeline.with_mode(genai_mode="offline")
            report = pipeline.analyze_file(doc_path)
            self.assertEqual(report.metrics.total_clauses, 2)

        comp = pipeline.compare_texts(
            (SAMPLES_DIR / "saas_vendor_agreement.txt").read_text(encoding="utf-8"),
            "saas_vendor_agreement.txt",
            (SAMPLES_DIR / "balanced_mutual_nda.txt").read_text(encoding="utf-8"),
            "balanced_mutual_nda.txt",
        )
        self.assertGreater(comp.doc_a_risk_score, comp.doc_b_risk_score)
        self.assertEqual(len(comp.alignments), 10)


class TestCLI(unittest.TestCase):
    def test_cli_analyze_and_compare_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "report.json"
            exit_code = cli_main(
                [
                    "analyze",
                    "saas_vendor_agreement.txt",
                    "--genai-mode",
                    "offline",
                    "--max-genai-clauses",
                    "3",
                    "--json-out",
                    str(out_json),
                    "--verbose",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_json.is_file())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["document_name"], "saas_vendor_agreement.txt")
            self.assertLessEqual(parsed["genai_usage"]["clauses_sent_to_genai"], 3)

        self.assertEqual(cli_main(["samples"]), 0)
        self.assertEqual(cli_main(["compare", "saas_vendor_agreement.txt", "balanced_mutual_nda.txt"]), 0)


class TestFastAPIWebBackend(unittest.TestCase):
    def test_fastapi_endpoints(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore[import-not-found]

        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from main import app  # noqa: E402

        client = TestClient(app)

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("ClauseLens", home.text)

        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertGreaterEqual(health.json()["classifier_cv_accuracy"], 0.80)

        samples_res = client.get("/api/samples")
        self.assertEqual(samples_res.status_code, 200)
        samples = samples_res.json()["samples"]
        self.assertGreaterEqual(len(samples), 3)

        analyze_res = client.post(
            "/api/analyze",
            json={
                "document_name": "test_saas.txt",
                "text": samples[2]["text"],
                "genai_mode": "offline",
                "max_genai_clauses": 2,
            },
        )
        self.assertEqual(analyze_res.status_code, 200)
        data = analyze_res.json()
        self.assertEqual(data["report"]["document_name"], "test_saas.txt")
        self.assertLessEqual(len(data["genai_digests"]), 2)

        upload_res = client.post(
            "/api/analyze-file",
            files={"file": ("clause.txt", b"1. Confidentiality\nEach party shall protect confidential data for five years.", "text/plain")},
            data={"genai_mode": "off", "max_genai_clauses": "2"},
        )
        self.assertEqual(upload_res.status_code, 200)
        self.assertEqual(upload_res.json()["report"]["genai_usage"]["clauses_sent_to_genai"], 0)

        cmp_res = client.post(
            "/api/compare",
            json={
                "doc_a_name": samples[2]["name"],
                "doc_a_text": samples[2]["text"],
                "doc_b_name": samples[0]["name"],
                "doc_b_text": samples[0]["text"],
            },
        )
        self.assertEqual(cmp_res.status_code, 200)
        self.assertGreater(cmp_res.json()["doc_a_risk_score"], cmp_res.json()["doc_b_risk_score"])


if __name__ == "__main__":
    unittest.main()
