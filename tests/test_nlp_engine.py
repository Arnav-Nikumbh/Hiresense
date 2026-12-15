import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from nlp_engine import ResumeParser  # noqa: E402


def years_of_experience(resume_text):
    return ResumeParser().parse(resume_text)["total_experience_years"]


class ExperienceYearsTest(unittest.TestCase):
    def test_degree_dates_are_not_counted_as_work_experience(self):
        resume = (
            "Asha Rao\n"
            "asha@example.com\n\n"
            "EDUCATION\n"
            "B.Tech in Computer Engineering, Pune Institute of Technology 2022 - 2026\n"
        )
        self.assertEqual(years_of_experience(resume), 0.0)

    def test_overlapping_jobs_are_counted_once(self):
        resume = (
            "WORK EXPERIENCE\n"
            "Backend Developer | Acme Corp Jan 2020 - Dec 2021\n"
            "- Built APIs\n"
            "Freelance Developer | Self Jan 2021 - Dec 2022\n"
            "- Built websites\n"
        )
        # Jan 2020 to Dec 2022 is 36 months, not 24 + 24.
        self.assertEqual(years_of_experience(resume), 3.0)

    def test_short_internship_counts_in_months(self):
        resume = (
            "WORK EXPERIENCE\n"
            "Software Intern | Acme Corp Jan 2023 - Jun 2023\n"
            "- Wrote tests\n"
        )
        self.assertEqual(years_of_experience(resume), 0.5)

    def test_plain_experience_header_is_recognised(self):
        resume = (
            "EXPERIENCE\n"
            "Backend Developer | Acme Corp Jan 2020 - Dec 2021\n"
            "- Built APIs\n\n"
            "EDUCATION\n"
            "B.Tech, Pune Institute of Technology 2016 - 2020\n"
        )
        self.assertEqual(years_of_experience(resume), 2.0)


def technical_skills(resume_text):
    return set(ResumeParser().parse(resume_text)["skills"]["all_technical_flat"])


class SkillDetectionTest(unittest.TestCase):
    def test_skills_written_with_symbols_are_detected(self):
        skills = technical_skills("SKILLS\nC++, C#, .NET, Node.js, Next.js\n")
        self.assertTrue({"c++", "c#", ".net", "nodejs", "nextjs"} <= skills, skills)

    def test_c_is_not_detected_inside_cpp_or_csharp(self):
        self.assertNotIn("c", technical_skills("SKILLS\nC++, C#\n"))

    def test_plain_c_in_a_skill_list_is_detected(self):
        self.assertIn("c", technical_skills("SKILLS\nC, Java, Python\n"))

    def test_everyday_words_are_not_skills(self):
        skills = technical_skills(
            "EXPERIENCE\n"
            "Intern | Acme Corp Jan 2023 - Jun 2023\n"
            "- Worked with the rest of the team to express ideas and go the extra mile\n"
            "- Helped the team excel in a less busy spring\n"
            "- Excel at meeting deadlines\n"
        )
        self.assertEqual(skills & {"rest", "express", "go", "excel", "less", "spring"}, set())

    def test_everyday_word_skills_count_in_a_skill_list(self):
        skills = technical_skills("SKILLS\nPython, Go, Rust, Excel\n")
        self.assertTrue({"go", "excel"} <= skills, skills)

    def test_capitalised_skill_names_count_mid_sentence(self):
        skills = technical_skills(
            "EXPERIENCE\n"
            "Intern | Acme Corp Jan 2023 - Jun 2023\n"
            "- Wrote backend services in Go and built reports in Excel\n"
        )
        self.assertTrue({"go", "excel"} <= skills, skills)

    def test_everyday_word_skills_count_in_technical_form(self):
        skills = technical_skills(
            "PROJECTS\n"
            "Task Tracker\n"
            "- Built REST APIs with Express.js and Spring Boot, later ported to Golang\n"
        )
        self.assertTrue({"rest", "express", "spring", "go"} <= skills, skills)


if __name__ == "__main__":
    unittest.main()
