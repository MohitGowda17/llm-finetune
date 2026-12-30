from src.data import split_rows
from src.metrics import normalize, exact_match, token_f1

ROWS = [{"question": f"question {i}?", "answer": f"answer {i}"} for i in range(500)]

def where(splits):
    return {r["question"]: name for name, rows in splits.items() for r in rows}

def test_split_is_stable_when_data_grows_and_is_reordered():
    old = where(split_rows(ROWS[:300], 42, 0.1, 0.15))
    new = where(split_rows(ROWS[::-1], 42, 0.1, 0.15))
    assert all(new[q] == s for q, s in old.items())

def test_duplicates_do_not_leak():
    rows = ROWS + [{"question": "  QUESTION 1? ", "answer": "answer 1"}]
    assert sum(map(len, split_rows(rows, 42, 0.1, 0.15).values())) == 500

def test_metrics_keep_kannada_vowel_signs():
    assert normalize("ಕನ್ನಡ ಭಾಷೆ.") == "ಕನ್ನಡ ಭಾಷೆ"
    assert exact_match("Paris.", "paris") == 1
    assert token_f1("", "x") == 0

def test_translations_stay_in_the_same_split():
    rows = [{"question": f"{p} {i}", "answer": "a", "group": f"g{i}"}
            for i in range(200) for p in ("what is", "ಏನು")]
    splits = split_rows(rows, 42, 0.1, 0.15)
    groups = [{r["group"] for r in part} for part in splits.values()]
    assert sum(map(len, groups)) == 200
    assert {r["lang"] for part in splits.values() for r in part} == {"en", "kn"}
