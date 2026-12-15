import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from nlp_engine import ResumeParser  # noqa: E402
from resume_scorer import ResumeScorer  # noqa: E402


def score(resume_text, job_description):
    return ResumeScorer().score(ResumeParser().parse(resume_text), job_description)


class JobDescriptionSkillsTest(unittest.TestCase):
    def test_symbol_skills_in_job_description_are_matched(self):
        result = score("SKILLS\nC++, C#, Python\n", "We are hiring a C++ and C# developer.")
        self.assertEqual(set(result["matched_skills"]), {"c++", "c#"})
        self.assertEqual(result["missing_skills"], [])

    def test_everyday_words_in_job_description_are_not_required_skills(self):
        result = score(
            "SKILLS\nPython\n",
            "Python developer who will go the extra mile and help the rest of the team.",
        )
        self.assertEqual(result["missing_skills"], [])


class KeywordRelevanceTest(unittest.TestCase):
    JOB = (
        "We are looking for a DevOps engineer who will work closely with the team to manage "
        "Kubernetes clusters, write Terraform modules and package services with Helm. "
        "You should communicate clearly and take ownership of your work."
    )

    def keyword_relevance(self, resume_text):
        return score(resume_text, self.JOB)["breakdown"]["keyword_relevance"]

    def test_specific_shared_terms_outweigh_generic_hiring_phrases(self):
        # Echoes the ad's boilerplate, but none of its technical requirements.
        generic = self.keyword_relevance(
            "SUMMARY\nLooking for an engineer role where I will work closely with the team, "
            "communicate clearly and take ownership of my work.\n"
        )
        # Shares the words that actually describe this job.
        specific = self.keyword_relevance(
            "SUMMARY\nManaged Kubernetes clusters, wrote Terraform modules and packaged "
            "services with Helm charts.\n"
        )
        self.assertGreater(specific, generic)


if __name__ == "__main__":
    unittest.main()
