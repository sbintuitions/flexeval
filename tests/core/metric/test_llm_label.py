from __future__ import annotations

import pytest

from flexeval import Jinja2PromptTemplate, LanguageModel
from flexeval.core.language_model.base import LMOutput
from flexeval.core.metric.llm_label import ChatLLMLabel, LLMLabel, parse_label_from_evaluator_output
from flexeval.core.metric.utils import extract_text_from_outputs


class EchoBackLanguageModel(LanguageModel):
    """Echo back the input as the output.

    Args:
        reasoning_text: If given, returned as the reasoning content of every output.
    """

    def __init__(self, reasoning_text: str | None = None) -> None:
        self.reasoning_text = reasoning_text

    def complete_text(
        self,
        text_list: list[str],
        stop_sequences: str | list[str] | None = None,
        max_new_tokens: int | None = None,
        **kwargs,
    ) -> list[LMOutput]:
        return [LMOutput(text=text, reasoning_text=self.reasoning_text, finish_reason="length") for text in text_list]

    def generate_chat_response(
        self,
        chat_messages_list: list[list[dict[str, str]]],
        **kwargs,
    ) -> list[LMOutput]:
        return [
            LMOutput(text=mes[-1]["content"], reasoning_text=self.reasoning_text, finish_reason="length")
            for mes in chat_messages_list
        ]


@pytest.mark.parametrize(
    ("evaluator_output", "label_names", "expected_label"),
    [
        ("The label is A.", ["A", "B", "C"], "A"),
        ("The label is Z.", ["A", "B", "C"], None),
        ("The grade is A+.", ["A+", "B"], "A+"),
        ("The grade is AAA.", ["A+", "B"], None),
        ("The grade is A+.", ["A", "A+"], "A+"),
        ("The language is C++.", ["C", "C++"], "C++"),
        ("The score is 1.0.", ["1.0", "0.0"], "1.0"),
        ("The score is 1X0.", ["1.0", "0.0"], None),
        ("The label is (A).", ["(A)", "(B)"], "(A)"),
        ("The label is A.", [], None),
    ],
)
def test_parse_label_from_evaluator_output(
    evaluator_output: str,
    label_names: list[str],
    expected_label: str | None,
) -> None:
    label = parse_label_from_evaluator_output(evaluator_output, label_names)
    assert label == expected_label


@pytest.mark.parametrize(
    ("lm_outputs", "extra_info_list", "expected_summary"),
    [
        (
            ["This is Good.", "This is Neutral.", "This is Bad.", "This is Great."],
            None,
            {
                "llm_score": 0.5,
                "num_failed_score_parses": 1,
                "llm_label_distribution": {"Good": 1 / 3, "Neutral": 1 / 3, "Bad": 1 / 3},
            },
        ),
        (
            ["This is Good.", "This is Neutral.", "This is Bad.", "This is Great."],
            [
                {"category": "category-0"},
                {"category": "category-0"},
                {"category": "category-1"},
                {"category": "category-2"},
            ],
            {
                "llm_score": 0.5,
                "llm_label_distribution": {"Good": 1 / 3, "Neutral": 1 / 3, "Bad": 1 / 3},
                "num_failed_score_parses": 1,
                "llm_score/category/category-0": 0.75,
                "llm_label_distribution/category/category-0": {"Good": 1 / 2, "Neutral": 1 / 2, "Bad": 0 / 2},
                "llm_score/category/category-1": 0.0,
                "llm_label_distribution/category/category-1": {"Good": 0 / 1, "Neutral": 0 / 1, "Bad": 1 / 1},
            },
        ),
    ],
    indirect=["lm_outputs"],
)
@pytest.mark.parametrize("metric_prefix", ["", "prefix"])
def test_llm_label(
    lm_outputs: list[str | LMOutput],
    extra_info_list: list[dict[str, str]] | None,
    expected_summary: dict[str, float | dict[str, float]],
    metric_prefix: str,
) -> None:
    metric = LLMLabel(
        language_model=EchoBackLanguageModel(),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
        category_key="category" if extra_info_list else None,
        metric_prefix=metric_prefix,
    )
    metric_output = metric.evaluate(
        lm_outputs=lm_outputs,
        extra_info_list=extra_info_list,
    )

    if metric_prefix:
        metric_prefix += "-"
    assert metric_output.summary == {f"{metric_prefix}{k}": v for k, v in expected_summary.items()}

    for lm_output, instance_detail in zip(extract_text_from_outputs(lm_outputs), metric_output.instance_details):
        assert instance_detail[f"{metric_prefix}llm_label_input"] == lm_output
        assert instance_detail[f"{metric_prefix}llm_label_output"] == lm_output


@pytest.mark.parametrize("metric_prefix", ["", "prefix"])
def test_llm_label_with_reasoning(metric_prefix: str) -> None:
    metric = LLMLabel(
        language_model=EchoBackLanguageModel(reasoning_text="reasoning"),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
        metric_prefix=metric_prefix,
        output_reasoning_text=True,
    )
    metric_output = metric.evaluate(
        lm_outputs=["This is Good."],
    )

    if metric_prefix:
        metric_prefix += "-"
    instance_detail = metric_output.instance_details[0]
    assert instance_detail[f"{metric_prefix}llm_label_reasoning_text"] == "reasoning"


def test_llm_label_without_reasoning() -> None:
    """Reasoning is not stored unless `output_reasoning_text` is enabled."""
    metric = LLMLabel(
        language_model=EchoBackLanguageModel(reasoning_text="reasoning"),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
    )
    metric_output = metric.evaluate(
        lm_outputs=["This is Good."],
    )

    assert "llm_label_reasoning_text" not in metric_output.instance_details[0]


@pytest.mark.parametrize(
    ("lm_outputs", "extra_info_list", "expected_summary"),
    [
        (
            ["This is Good.", "This is Neutral.", "This is Bad.", "This is Great."],
            None,
            {
                "llm_score": 0.5,
                "num_failed_score_parses": 1,
                "llm_label_distribution": {"Good": 1 / 3, "Neutral": 1 / 3, "Bad": 1 / 3},
            },
        ),
        (
            ["This is Good.", "This is Neutral.", "This is Bad.", "This is Great."],
            [
                {"category": "category-0"},
                {"category": "category-0"},
                {"category": "category-1"},
                {"category": "category-2"},
            ],
            {
                "llm_score": 0.5,
                "llm_label_distribution": {"Good": 1 / 3, "Neutral": 1 / 3, "Bad": 1 / 3},
                "num_failed_score_parses": 1,
                "llm_score/category/category-0": 0.75,
                "llm_label_distribution/category/category-0": {"Good": 1 / 2, "Neutral": 1 / 2, "Bad": 0 / 2},
                "llm_score/category/category-1": 0.0,
                "llm_label_distribution/category/category-1": {"Good": 0 / 1, "Neutral": 0 / 1, "Bad": 1 / 1},
            },
        ),
    ],
    indirect=["lm_outputs"],
)
@pytest.mark.parametrize("metric_prefix", ["", "prefix"])
def test_chat_llm_label(
    lm_outputs: list[str | LMOutput],
    extra_info_list: list[dict[str, str]] | None,
    expected_summary: dict[str, float | dict[str, float]],
    metric_prefix: str,
) -> None:
    metric = ChatLLMLabel(
        language_model=EchoBackLanguageModel(),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
        category_key="category" if extra_info_list else None,
        metric_prefix=metric_prefix,
    )
    metric_output = metric.evaluate(
        lm_outputs=lm_outputs,
        extra_info_list=extra_info_list,
    )

    if metric_prefix:
        metric_prefix += "-"
    assert metric_output.summary == {f"{metric_prefix}{k}": v for k, v in expected_summary.items()}

    for lm_output, instance_detail in zip(extract_text_from_outputs(lm_outputs), metric_output.instance_details):
        assert instance_detail[f"{metric_prefix}llm_label_input"] == [{"role": "user", "content": lm_output}]
        assert instance_detail[f"{metric_prefix}llm_label_output"] == lm_output


@pytest.mark.parametrize("metric_prefix", ["", "prefix"])
def test_chat_llm_label_with_reasoning(metric_prefix: str) -> None:
    metric = ChatLLMLabel(
        language_model=EchoBackLanguageModel(reasoning_text="reasoning"),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
        metric_prefix=metric_prefix,
        output_reasoning_text=True,
    )
    metric_output = metric.evaluate(
        lm_outputs=["This is Good."],
    )

    if metric_prefix:
        metric_prefix += "-"
    instance_detail = metric_output.instance_details[0]
    assert instance_detail[f"{metric_prefix}llm_label_reasoning_text"] == "reasoning"


def test_chat_llm_label_without_reasoning() -> None:
    """Reasoning is not stored unless `output_reasoning_text` is enabled."""
    metric = ChatLLMLabel(
        language_model=EchoBackLanguageModel(reasoning_text="reasoning"),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
    )
    metric_output = metric.evaluate(
        lm_outputs=["This is Good."],
    )

    assert "llm_label_reasoning_text" not in metric_output.instance_details[0]


def test_llm_label_reasoning() -> None:
    lm_outputs = [
        LMOutput(text="This label is Good.", reasoning_text="This label is Neutral."),
    ]
    metric_for_text_explicit = LLMLabel(
        language_model=EchoBackLanguageModel(),
        prompt_template=Jinja2PromptTemplate("{{ lm_output.text }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
    )
    metric_output_for_text_explicit = metric_for_text_explicit.evaluate(lm_outputs=lm_outputs)
    assert metric_output_for_text_explicit.summary["llm_score"] == 1.0

    metric_for_text_implicit = LLMLabel(
        language_model=EchoBackLanguageModel(),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
    )
    metric_output_for_text_implicit = metric_for_text_implicit.evaluate(lm_outputs=lm_outputs)
    assert metric_output_for_text_implicit.summary["llm_score"] == 1.0

    metric_for_reasoning = LLMLabel(
        language_model=EchoBackLanguageModel(),
        prompt_template=Jinja2PromptTemplate("{{ lm_output.reasoning_text }}"),
        label_names=["Good", "Neutral", "Bad"],
        label_points=[1.0, 0.5, 0.0],
    )
    metric_output_for_reasoning = metric_for_reasoning.evaluate(lm_outputs=lm_outputs)
    assert metric_output_for_reasoning.summary["llm_score"] == 0.5


@pytest.mark.parametrize("metric_class", [LLMLabel, ChatLLMLabel])
def test_llm_label_with_multiple_category_keys(metric_class: type[LLMLabel | ChatLLMLabel]) -> None:
    metric = metric_class(
        language_model=EchoBackLanguageModel(),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["Good", "Bad"],
        label_points=[1.0, 0.0],
        category_key=["category", "requires_knowledge"],
    )
    metric_output = metric.evaluate(
        lm_outputs=["This is Good.", "This is Good.", "This is Bad.", "This is Bad."],
        extra_info_list=[
            {"category": "category-0", "requires_knowledge": True},
            {"category": "category-0", "requires_knowledge": False},
            {"category": ["category-1", "category-2"], "requires_knowledge": False},
            {"category": "category-1"},
        ],
    )

    assert metric_output.summary == {
        "llm_score": 0.5,
        "llm_label_distribution": {"Good": 0.5, "Bad": 0.5},
        "num_failed_score_parses": 0,
        "llm_score/category/category-0": 1.0,
        "llm_label_distribution/category/category-0": {"Good": 1.0, "Bad": 0.0},
        "llm_score/category/category-1": 0.0,
        "llm_label_distribution/category/category-1": {"Good": 0.0, "Bad": 1.0},
        "llm_score/category/category-2": 0.0,
        "llm_label_distribution/category/category-2": {"Good": 0.0, "Bad": 1.0},
        "llm_score/requires_knowledge/True": 1.0,
        "llm_label_distribution/requires_knowledge/True": {"Good": 1.0, "Bad": 0.0},
        "llm_score/requires_knowledge/False": 0.5,
        "llm_label_distribution/requires_knowledge/False": {"Good": 0.5, "Bad": 0.5},
    }


@pytest.mark.parametrize("metric_class", [LLMLabel, ChatLLMLabel])
def test_llm_label_with_regex_metacharacters(metric_class: type[LLMLabel | ChatLLMLabel]) -> None:
    metric = metric_class(
        language_model=EchoBackLanguageModel(),
        prompt_template=Jinja2PromptTemplate("{{ lm_output }}"),
        label_names=["A+", "B", "C-"],
        label_points=[1.0, 0.5, 0.0],
    )
    metric_output = metric.evaluate(
        lm_outputs=["Grade is A+.", "Grade is B.", "Grade is C-."],
    )

    assert metric_output.summary == {
        "llm_score": 0.5,
        "llm_label_distribution": {"A+": 1 / 3, "B": 1 / 3, "C-": 1 / 3},
        "num_failed_score_parses": 0,
    }
    assert [detail["llm_label"] for detail in metric_output.instance_details] == ["A+", "B", "C-"]
