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



if __name__ == "__main__":
    unittest.main()
