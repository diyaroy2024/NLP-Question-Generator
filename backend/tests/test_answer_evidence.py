import unittest

from app.generator import _answer_and_evidence
from app.assessment import evidence_status, source_reference
from app.schemas import GeneratedQuestion, SourcePage


class AnswerEvidenceTests(unittest.TestCase):
    def test_descriptive_answer_is_built_from_relevant_source_sentences(self):
        sentences = [
            "Photosynthesis is the process by which green plants convert light energy into chemical energy.",
            "Chlorophyll is the green pigment that absorbs light energy for photosynthesis.",
            "The absorbed energy is used to convert carbon dioxide and water into glucose and oxygen.",
            "Plant roots absorb water from the soil.",
        ]
        answer, evidence = _answer_and_evidence(
            "Explain the role of chlorophyll in photosynthesis.",
            "chlorophyll",
            sentences[1],
            sentences,
            "descriptive",
        )
        self.assertTrue(answer)
        self.assertEqual(answer, evidence)
        self.assertIn(sentences[1], evidence)
        self.assertNotIn(sentences[3], evidence)

    def test_evidence_remains_verbatim_and_page_references_are_grounded(self):
        first = "Chlorophyll absorbs light energy for photosynthesis."
        second = "The absorbed energy helps convert water and carbon dioxide into glucose."
        evidence = f"{first} {second}"
        item = GeneratedQuestion(
            id="q1", type="descriptive", bloom="understand", difficulty="medium",
            marks=5, question="Explain the role of chlorophyll.", answer=evidence,
            sourceEvidence=evidence,
        )
        status, warning = evidence_status(item, evidence)
        self.assertEqual(status, "direct")
        self.assertIsNone(warning)
        reference = source_reference(
            evidence, evidence, "Biology.pdf",
            [SourcePage(page=2, text=first), SourcePage(page=3, text=second)],
        )
        self.assertEqual(reference, "Biology.pdf · PDF pages 2, 3")

    def test_non_descriptive_answer_is_not_rewritten(self):
        answer, evidence = _answer_and_evidence(
            "What is chlorophyll?", "chlorophyll", "Chlorophyll is a pigment.",
            ["Chlorophyll is a pigment."], "mcq",
        )
        self.assertEqual(answer, "chlorophyll")
        self.assertEqual(evidence, "Chlorophyll is a pigment.")


if __name__ == "__main__":
    unittest.main()
