"""Reviewer Agent: reviews and evaluates content produced by other agents.

Demonstrates quality assurance in a multi-agent pipeline.
"""
from __future__ import annotations

import json
from typing import Optional

from ...llm import DeepSeekClient
from ..models import AgentSkill, DataPart, Task, TaskState, text_artifact, text_message
from .base import BaseA2AAgent


class ReviewerAgent(BaseA2AAgent):
    """Agent that reviews content quality and provides structured feedback."""

    def __init__(self, base_url: str = "http://localhost:8005",
                 llm_client: Optional[DeepSeekClient] = None):
        super().__init__(
            name="Reviewer Agent",
            description="Reviews content quality, provides scoring and improvement suggestions.",
            version="1.0.0",
            base_url=base_url,
        )
        self.llm_client = llm_client

    def get_skills(self) -> list[AgentSkill]:
        return [
            AgentSkill(
                id="review-content",
                name="Content Review",
                description="Review text content for quality, structure, accuracy, and completeness. Returns scores and suggestions.",
                tags=["review", "quality-assurance", "evaluation"],
                examples=["Review this article", "Evaluate the quality of this text"],
            ),
        ]

    async def handle_task(self, task: Task) -> Task:
        content = task.history[0].text

        if self.llm_client:
            review_text = await self.llm_client.complete([
                {"role": "system", "content": "Review the supplied content. Return only valid JSON with keys overall_score (integer), dimension_scores (object), metrics (object), issues (array of severity/message objects), suggestions (array of strings), and verdict (excellent/good/needs_improvement)."},
                {"role": "user", "content": content},
            ], max_tokens=400)
            review = self._parse_review(review_text, content)
        else:
            review = self._review(content)

        reply = text_message(
            role="agent",
            text=f"Review complete. Overall score: {review['overall_score']}/100. "
                 f"Found {len(review['issues'])} issue(s) and {len(review['suggestions'])} suggestion(s).",
        )
        task.add_message(reply)

        # Structured data artifact
        from ..models import Artifact
        data_artifact = Artifact(
            name="review-results.json",
            description="Structured review results with scores and feedback",
            parts=[DataPart(data=review, mime_type="application/json")],
        )
        task.add_artifact(data_artifact)

        # Human-readable report
        report = self._format_report(review, content)
        task.add_artifact(text_artifact(
            name="review-report.md",
            text=report,
            description="Human-readable review report",
        ))

        task.transition(TaskState.COMPLETED, message=reply)
        return task

    def _parse_review(self, response: str, content: str) -> dict:
        """Parse JSON, allowing a Markdown code fence around the result."""
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        review = json.loads(cleaned)
        required = {"overall_score", "dimension_scores", "metrics", "issues", "suggestions", "verdict"}
        if not required.issubset(review):
            raise ValueError("DeepSeek review response is missing required fields")
        metrics = review["metrics"]
        metrics.setdefault("char_count", len(content))
        metrics.setdefault("word_count", len(content.split()))
        metrics.setdefault("sentence_count", max(1, content.count(".") + content.count("!") + content.count("?")))
        metrics.setdefault("avg_sentence_length", round(metrics["word_count"] / max(1, metrics["sentence_count"]), 1))
        metrics.setdefault("has_structure", any(h in content for h in ["# ", "## ", "### "]))
        return review

    def _review(self, content: str) -> dict:
        """Evaluate content across multiple dimensions."""
        length = len(content)
        sentences = content.count(".") + content.count("!") + content.count("?")
        has_structure = any(h in content for h in ["# ", "## ", "### "])
        has_code = "```" in content
        word_count = len(content.split())

        # Length score (ideal: 500-3000 chars)
        if 500 <= length <= 3000:
            length_score = 90
        elif 200 <= length < 500:
            length_score = 60 + (length - 200) // 10
        elif length > 3000:
            length_score = max(50, 90 - (length - 3000) // 100)
        else:
            length_score = 30

        # Structure score
        structure_score = 85 if has_structure else 40

        # Completeness score (heuristic)
        completeness_score = min(100, 40 + sentences * 5)

        # Readability score (heuristic based on avg sentence length)
        avg_sentence = word_count / max(1, sentences)
        if 10 <= avg_sentence <= 25:
            readability_score = 85
        elif avg_sentence < 10:
            readability_score = 70
        else:
            readability_score = max(40, 85 - (avg_sentence - 25) * 2)

        overall = int((length_score + structure_score + completeness_score + readability_score) / 4)

        issues = []
        if not has_structure:
            issues.append({"severity": "medium", "message": "No heading structure detected. Consider using Markdown headings for better readability."})
        if length < 300:
            issues.append({"severity": "high", "message": "Content is very short. May not cover the topic in sufficient depth."})
        if avg_sentence > 30:
            issues.append({"severity": "low", "message": "Average sentence length is high. Consider breaking long sentences for better readability."})

        suggestions = []
        if not has_code and "code" in content.lower():
            suggestions.append("Consider adding code examples to illustrate technical concepts.")
        if overall < 70:
            suggestions.append("Overall quality could be improved. Consider expanding on key points and adding structure.")
        suggestions.append("Add a conclusion section to summarize key takeaways.")

        return {
            "overall_score": overall,
            "dimension_scores": {
                "length": length_score,
                "structure": structure_score,
                "completeness": completeness_score,
                "readability": readability_score,
            },
            "metrics": {
                "char_count": length,
                "word_count": word_count,
                "sentence_count": sentences,
                "avg_sentence_length": round(avg_sentence, 1),
                "has_structure": has_structure,
            },
            "issues": issues,
            "suggestions": suggestions,
            "verdict": "excellent" if overall >= 85 else "good" if overall >= 70 else "needs_improvement",
        }

    def _format_report(self, review: dict, content: str) -> str:
        report = "# Content Review Report\n\n"
        report += f"## Overall Score: {review['overall_score']}/100 ({review['verdict'].upper()})\n\n"

        report += "### Dimension Scores\n\n"
        report += "| Dimension | Score |\n|-----------|-------|\n"
        for dim, score in review["dimension_scores"].items():
            report += f"| {dim.title()} | {score}/100 |\n"
        report += "\n"

        report += "### Metrics\n\n"
        m = review["metrics"]
        report += f"- Characters: {m['char_count']}\n"
        report += f"- Words: {m['word_count']}\n"
        report += f"- Sentences: {m['sentence_count']}\n"
        report += f"- Avg sentence length: {m['avg_sentence_length']} words\n"
        report += f"- Has structure: {'Yes' if m['has_structure'] else 'No'}\n\n"

        if review["issues"]:
            report += "### Issues Found\n\n"
            for i, issue in enumerate(review["issues"], 1):
                report += f"{i}. **[{issue['severity'].upper()}]** {issue['message']}\n"
            report += "\n"

        report += "### Suggestions\n\n"
        for i, s in enumerate(review["suggestions"], 1):
            report += f"{i}. {s}\n"

        return report
