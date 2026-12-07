import numpy as np
import pandas as pd
import pytest

from template_evaluation import normalise, template_groups, group_folds, score_partition


def test_variable_template_fields():
    a = "Claim prize 123 at https://example.com/offer or contact joe@abc.com"
    b = "Claim prize 456 at https://example.org/other or contact ann@xyz.org"
    assert normalise(a) == normalise(b)
    groups = template_groups([a, b, "Lunch with the team tomorrow"])
    assert groups[0] == groups[1] != groups[2]


def test_near_duplicates_and_chunk_invariance():
    a = "Please verify your account by visiting the customer support page before the deadline"
    b = a + "."
    messages = [a, b, "Dinner is ready"]
    assert np.array_equal(template_groups(messages, chunk=1),
                          template_groups(messages, chunk=128))
    assert template_groups(messages)[0] == template_groups(messages)[1]
    assert template_groups(messages)[0] != template_groups(messages)[2]
    with pytest.raises(ValueError):
        template_groups(messages, similarity=0)


def test_grouped_training_and_threshold():
    frame = pd.DataFrame({
        "text": [f"{'meeting agenda' if label == 0 else 'claim cash prize'} {i}"
                 for label in (0, 1) for i in range(24)],
        "label": [0]*24+[1]*24})
    groups = np.arange(48)//2
    a, b = group_folds(frame, groups, 4, 42)[0]
    assert not set(groups[a]) & set(groups[b])
    train, test = frame.iloc[a], frame.iloc[b]
    cv = group_folds(train, groups[a], 3, 73)
    result, curve = score_partition(train, test, cv)
    assert 0 <= result["threshold"] <= 1
    assert sum(result[k] for k in ("true_negative","false_positive",
                                  "false_negative","true_positive")) == len(test)
    assert 0 <= result["average_precision"] <= 1
    assert len(curve[0]) == len(curve[1])
