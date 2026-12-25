import unittest

from app.assessment import (
    allocate_marks, analyze_paper, assess_question_quality,
    evidence_status, source_reference,
)
from app.schemas import DifficultyMix, GeneratedQuestion, PaperConfig, SourcePage
from app.nlp import human_style_fallback


def question(question_id, topic, difficulty="easy", marks=1):
    return GeneratedQuestion(
        id=question_id,
        type="mcq",
        bloom="remember",
        difficulty=difficulty,
        marks=marks,
        question=f"What is {topic}?",
        options=[topic, "Other", "Neither"],
        answer=topic,
        topic=topic,
    )


class AssessmentTests(unittest.TestCase):
    def test_coverage_identifies_missing_topics_and_percentage(self):
        config = PaperConfig(
            totalMarks=2,
            questionCount=1,
            bloomLevels=["remember"],
            types=["mcq"],
            difficultyMix=DifficultyMix(easy=100, medium=0, hard=0),
        )
        report = analyze_paper([question("q1", "Algebra")], config, {"Algebra": 1, "Geometry": 1})

        self.assertEqual(report["syllabusCoveragePercent"], 50.0)
        self.assertEqual(report["importantTopicsMissing"], ["Geometry"])

    def test_marks_are_allocated_to_requested_total(self):
        questions = [question("q1", "Algebra", "easy"), question("q2", "Geometry", "hard")]

        allocate_marks(questions, 10)

        self.assertEqual(sum(item.marks for item in questions), 10)
        self.assertGreater(questions[1].marks, questions[0].marks)

    def test_custom_marking_scheme_sets_each_question_value(self):
        questions = [question("q1", "Algebra"), question("q2", "Geometry"), question("q3", "Calculus")]

        allocate_marks(questions, 20, [10, 5, 5])

        self.assertEqual([item.marks for item in questions], [10, 5, 5])

    def test_config_derives_total_marks_from_each_question(self):
        config = PaperConfig(questionCount=3, marksPerQuestion=[10, 5, 5])

        self.assertEqual(config.totalMarks, 20)

    def test_config_rejects_mark_scheme_with_wrong_question_count(self):
        with self.assertRaises(ValueError):
            PaperConfig(questionCount=3, marksPerQuestion=[10, 5])

    def test_teacher_style_fallback_does_not_start_with_bloom_command(self):
        stem = human_style_fallback("NIST", "NIST is a widely recognized reference model.", "apply", "descriptive")

        self.assertIn("practical situation", stem)
        self.assertIn("Identify the relevant steps", stem)
        self.assertNotIn("Apply the concept", stem)

    def test_teacher_style_mcq_fallback_blanks_the_supported_answer(self):
        stem = human_style_fallback("NIST", "NIST is the reference model used by the team.", "remember", "mcq")

        self.assertEqual(stem, 'Complete the source-based statement: “_____ is the reference model used by the team.”')

    def test_source_verification_flags_missing_evidence(self):
        item = question("q1", "Photosynthesis")

        status, warning = evidence_status(item, "Cellular respiration releases energy from glucose.")

        self.assertEqual(status, "unsupported")
        self.assertIsNotNone(warning)

    def test_source_verification_marks_answer_found_in_evidence_direct(self):
        item = question("q1", "Photosynthesis")

        status, warning = evidence_status(item, "Photosynthesis converts light energy into chemical energy.")

        self.assertEqual(status, "direct")
        self.assertIsNone(warning)

    def test_source_reference_identifies_pdf_page(self):
        evidence = "Photosynthesis converts light energy into chemical energy."

        reference = source_reference(evidence, evidence, "Biology.pdf", [SourcePage(page=3, text=evidence)])

        self.assertEqual(reference, "Biology.pdf · PDF page 3")

    def test_source_reference_collects_multiple_grounded_pdf_pages(self):
        evidence = (
            "Photosynthesis captures light energy. "
            "Chlorophyll absorbs light for the process."
        )
        pages = [
            SourcePage(page=2, text="Photosynthesis captures light energy."),
            SourcePage(page=4, text="Chlorophyll absorbs light for the process."),
        ]

        reference = source_reference(evidence, evidence, "Biology.pdf", pages)

        self.assertEqual(reference, "Biology.pdf · PDF pages 2, 4")

    def test_source_reference_identifies_nearby_section_heading(self):
        source = "Unit 2: Plant Biology\n\nPhotosynthesis converts light energy into chemical energy."
        evidence = "Photosynthesis converts light energy into chemical energy."

        reference = source_reference(evidence, source)

        self.assertEqual(reference, "Section: Unit 2: Plant Biology")

    def test_source_verification_marks_partial_answer_as_partial(self):
        item = question("q1", "Photosynthesis")
        item.answer = "solar energy into glucose"

        status, warning = evidence_status(item, "The plant stores solar energy in glucose molecules.")

        self.assertEqual(status, "partial")
        self.assertIsNotNone(warning)

    def test_topic_overrepresentation_is_flagged(self):
        config = PaperConfig(
            totalMarks=3,
            questionCount=3,
            bloomLevels=["remember"],
            types=["mcq"],
            difficultyMix=DifficultyMix(easy=100, medium=0, hard=0),
        )
        questions = [question("q1", "Algebra"), question("q2", "Algebra"), question("q3", "Algebra")]

        report = analyze_paper(questions, config, {"Algebra": 1, "Geometry": 2})

        self.assertEqual([row["topic"] for row in report["overrepresentedTopics"]], ["Algebra"])

    def test_difficulty_and_blueprint_mismatches_are_reported(self):
        config = PaperConfig(
            totalMarks=10,
            bloomLevels=["remember", "analyze"],
            types=["mcq", "descriptive"],
            difficultyMix=DifficultyMix(easy=0, medium=0, hard=100),
        )
        item = question("q1", "Algebra", difficulty="easy", marks=1)

        report = analyze_paper([item], config, {"Algebra": 1})

        self.assertFalse(report["difficultyBalance"]["balanced"])
        self.assertFalse(report["blueprint"]["satisfied"])
        self.assertEqual(report["blueprint"]["actualTotalMarks"], 1)
        self.assertEqual(report["blueprint"]["requestedQuestionCount"], 10)
        self.assertEqual(report["blueprint"]["actualQuestionCount"], 1)
        self.assertFalse(report["blueprint"]["questionCountMatch"])
        self.assertEqual(report["blueprint"]["missingBloomLevels"], ["analyze"])
        self.assertEqual(report["blueprint"]["missingQuestionTypes"], ["descriptive"])

    def test_blueprint_is_satisfied_when_requested_settings_match(self):
        config = PaperConfig(
            totalMarks=2,
            questionCount=2,
            bloomLevels=["remember"],
            types=["mcq"],
            difficultyMix=DifficultyMix(easy=100, medium=0, hard=0),
        )
        report = analyze_paper([question("q1", "Algebra"), question("q2", "Algebra")], config, {"Algebra": 1})

        self.assertTrue(report["blueprint"]["satisfied"])
        self.assertTrue(report["difficultyBalance"]["balanced"])


    def test_ten_mark_recall_question_is_flagged(self):
        item = GeneratedQuestion(
            id="q10", type="descriptive", bloom="remember",
            difficulty="hard", marks=10, question="What is NIST?",
            answer="NIST is a standards organization.",
        )
        result = assess_question_quality(item)
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(any("recall" in issue.lower() for issue in result["issues"]))

    def test_ten_mark_analytical_descriptive_question_passes(self):
        item = GeneratedQuestion(
            id="q11", type="descriptive", bloom="analyze",
            difficulty="hard", marks=10,
            question=("Analyze the components of the NIST framework, compare their "
                      "roles, and justify how their interaction supports the overall process."),
            answer="Framework components and their roles.",
        )
        self.assertEqual(assess_question_quality(item)["status"], "pass")

    def test_mcq_above_two_marks_is_flagged(self):
        item = GeneratedQuestion(
            id="q12", type="mcq", bloom="remember", difficulty="medium",
            marks=5, question="Which option identifies the correct model?",
            options=["A", "B", "C", "D"], answer="A",
        )
        result = assess_question_quality(item)
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(any("MCQ" in issue for issue in result["issues"]))

    def test_one_mark_recall_question_is_acceptable(self):
        item = question("q13", "NIST", marks=1)
        self.assertEqual(assess_question_quality(item)["status"], "pass")

    def test_numbered_source_questions_are_rejected(self):
        item = GeneratedQuestion(
            id="bad1", type="mcq", bloom="understand", difficulty="easy", marks=1,
            question="Which term is identified in the source as 3. Discuss the key characteristics and advantages of Cloud Computing?",
            options=["Cloud", "Network", "Storage", "Database"], answer="Cloud",
        )
        result = assess_question_quality(item)
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(any("numbered source" in issue for issue in result["issues"]))

    def test_generic_role_template_is_rejected(self):
        item = GeneratedQuestion(
            id="bad2", type="descriptive", bloom="understand", difficulty="medium", marks=5,
            question="Explain the role of Hybrid Cloud and describe the specific functions or relationships stated in the source?",
            answer="Hybrid cloud combines environments.",
        )
        self.assertEqual(assess_question_quality(item)["status"], "needs_review")

    def test_mcq_with_missing_correct_option_is_rejected(self):
        item = GeneratedQuestion(
            id="bad3", type="mcq", bloom="remember", difficulty="easy", marks=1,
            question="Which term refers to the agreement?",
            options=["Platform", "Infrastructure", "Software", "Network"],
            answer="Service Level Agreement",
        )
        result = assess_question_quality(item)
        self.assertTrue(any("not present" in issue for issue in result["issues"]))

    def test_unsupported_evidence_prevents_quality_pass(self):
        item = GeneratedQuestion(
            id="bad4", type="descriptive", bloom="remember", difficulty="easy", marks=1,
            question="What is NIST?", answer="National standards body",
            evidenceStatus="unsupported",
        )
        self.assertEqual(assess_question_quality(item)["status"], "needs_review")

    def test_create_bloom_regex_matches_real_design_verbs(self):
        item = GeneratedQuestion(
            id="good1", type="descriptive", bloom="create", difficulty="hard", marks=5,
            question="Design a cloud deployment plan with components, security criteria, and implementation steps.",
            answer="A deployment plan.",
        )
        result = assess_question_quality(item)
        self.assertFalse(any("Bloom level is create" in issue for issue in result["issues"]))


if __name__ == "__main__":
    unittest.main()