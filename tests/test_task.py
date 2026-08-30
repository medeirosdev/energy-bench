import json

import pytest

from energy_bench import Task, load_task, task_from_examples
from energy_bench.task import _build_examples, _subset_indices, prepare_task

MMLU_EX = {
    "id": "mmlu-1",
    "question": "What is 2 + 2?",
    "choices": ["3", "4", "5", "6"],
    "answer_idx": 1,
}
GSM8K_EX = {
    "id": "gsm8k-1",
    "question": "Half of 36?",
    "answer_full": "36 / 2 = 18\n#### 18",
    "answer_final": "18",
}
SUMM_EX = {"id": "cnndm-1", "document": "Long article text.", "reference": "short"}


# --- mmlu -----------------------------------------------------------------

def test_mmlu_render_lists_options_and_asks_for_a_letter():
    prompt = task_from_examples("mmlu", [MMLU_EX]).render(MMLU_EX)
    assert "A. 3" in prompt
    assert "B. 4" in prompt
    assert "D. 6" in prompt
    assert "letter" in prompt.lower()


@pytest.mark.parametrize(
    "output,expected",
    [
        ("B", 1.0),
        ("b", 1.0),
        ("The answer is B.", 1.0),
        ("A", 0.0),
        ("The answer is C", 0.0),
        ("no idea", 0.0),
        ("", 0.0),
    ],
)
def test_mmlu_score(output, expected):
    assert task_from_examples("mmlu", [MMLU_EX]).score(MMLU_EX, output) == expected


# --- gsm8k --------------------------------------------------------------

@pytest.mark.parametrize(
    "output,expected",
    [
        ("The answer is 18", 1.0),
        ("... therefore 18.", 1.0),
        ("first 1,800 then no, The answer is 18", 1.0),
        ("The answer is 19", 0.0),
        ("no digits at all", 0.0),
    ],
)
def test_gsm8k_score(output, expected):
    assert task_from_examples("gsm8k", [GSM8K_EX]).score(GSM8K_EX, output) == expected


def test_gsm8k_render_mentions_the_answer_format():
    prompt = task_from_examples("gsm8k", [GSM8K_EX]).render(GSM8K_EX)
    assert "Half of 36?" in prompt
    assert "The answer is" in prompt


# --- summarization ----------------------------------------------------

def test_summarization_render_and_absent_score():
    task = task_from_examples("summarization", [SUMM_EX])
    prompt = task.render(SUMM_EX)
    assert prompt.startswith("Summarize")
    assert "Long article text." in prompt
    assert task.score(SUMM_EX, "any summary") is None
    assert task.metric == "rougeL"


# --- construction & defaults ----------------------------------------

def test_unknown_builtin_task_raises_keyerror():
    with pytest.raises(KeyError):
        task_from_examples("translation", [])


def test_builtin_default_generation_caps():
    assert task_from_examples("mmlu", []).max_new_tokens == 32
    assert task_from_examples("gsm8k", []).max_new_tokens == 256
    assert task_from_examples("summarization", []).max_new_tokens == 256


def test_custom_task_via_direct_construction():
    task = Task(
        name="echo",
        examples=[{"x": "hi"}],
        render=lambda ex: ex["x"],
        score=lambda ex, out: float(out == ex["x"]),
        metric="accuracy",
        max_new_tokens=8,
    )
    assert task.render(task.examples[0]) == "hi"
    assert task.score({"x": "hi"}, "hi") == 1.0
    assert len(task) == 1


# --- head ------------------------------------------------------------

def test_head_truncates_and_passes_through():
    task = task_from_examples("mmlu", [MMLU_EX, MMLU_EX, MMLU_EX])
    assert len(task.head(2)) == 2
    assert len(task.head(99)) == 3
    assert task.head(0) is task
    assert task.head(None) is task


# --- serialization -------------------------------------------------

def test_save_load_round_trip(tmp_path):
    task = task_from_examples(
        "mmlu", [MMLU_EX], source="cais/mmlu:all:test", seed=42
    )
    path = tmp_path / "mmlu.json"
    task.save(path)

    raw = json.loads(path.read_text())
    assert raw == {
        "task": "mmlu",
        "source": "cais/mmlu:all:test",
        "seed": 42,
        "n": 1,
        "examples": [MMLU_EX],
    }

    back = load_task(path)
    assert back.name == "mmlu"
    assert back.examples == [MMLU_EX]
    assert back.max_new_tokens == 32
    assert back.score(MMLU_EX, "B") == 1.0


def test_load_task_with_limit(tmp_path):
    examples = [dict(MMLU_EX, id=f"mmlu-{i}") for i in range(3)]
    path = tmp_path / "m.json"
    task_from_examples("mmlu", examples).save(path)
    assert len(load_task(path, limit=2)) == 2
    assert len(load_task(path)) == 3


# --- subset selection --------------------------------------------

def test_subset_indices_is_deterministic_sorted_and_sized():
    a = _subset_indices(1000, 150, seed=42)
    b = _subset_indices(1000, 150, seed=42)
    c = _subset_indices(1000, 150, seed=7)
    assert a == b
    assert a != c
    assert a == sorted(a)
    assert len(a) == len(set(a)) == 150
    assert all(0 <= i < 1000 for i in a)


def test_subset_indices_selects_all_when_k_is_zero_or_large():
    assert _subset_indices(10, 0, seed=1) == list(range(10))
    assert _subset_indices(10, 50, seed=1) == list(range(10))


# --- dataset row -> example mapping ----------------------------

class _FakeDataset:
    def __init__(self, rows):
        self._rows = rows

    def __getitem__(self, i):
        return self._rows[i]

    def __len__(self):
        return len(self._rows)


def test_build_examples_mmlu():
    ds = _FakeDataset(
        [{"question": "q", "choices": ["a", "b", "c", "d"], "answer": 2}]
    )
    assert _build_examples("mmlu", ds, [0]) == [
        {
            "id": "mmlu-0",
            "question": "q",
            "choices": ["a", "b", "c", "d"],
            "answer_idx": 2,
        }
    ]


def test_build_examples_gsm8k_splits_final_answer():
    ds = _FakeDataset([{"question": "q", "answer": "work\n#### 42"}])
    got = _build_examples("gsm8k", ds, [0])[0]
    assert got["answer_final"] == "42"
    assert got["answer_full"] == "work\n#### 42"


def test_build_examples_summarization():
    ds = _FakeDataset([{"article": "A", "highlights": "H"}])
    assert _build_examples("summarization", ds, [0]) == [
        {"id": "cnndm-0", "document": "A", "reference": "H"}
    ]


# --- optional dependency ---------------------------------------

def test_prepare_task_reports_missing_datasets_dependency():
    try:
        import datasets  # noqa: F401
    except ModuleNotFoundError:
        with pytest.raises(ModuleNotFoundError, match="datasets"):
            prepare_task("mmlu", n=1)
    else:
        pytest.skip("datasets installed; missing-dependency path unreachable")


def test_prepare_task_rejects_unknown_task():
    with pytest.raises(KeyError):
        prepare_task("translation")
