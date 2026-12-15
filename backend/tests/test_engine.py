import pytest

import absa_engine as eng

CASES = [   # (review, aspect, acceptable labels)
    ("The battery is not good.", "battery", {"bad", "very bad"}),
    ("The battery is not bad at all.", "battery", {"good", "avg"}),
    ("I never had a bad battery.", "battery", {"good", "great"}),
    ("Battery life is not very good.", "battery", {"bad", "very bad"}),
    ("No battery problems at all.", "battery", {"good", "great"}),
    ("The screen is not perfect.", "display", {"avg", "bad"}),
    ("The camera isn’t good.", "camera", {"bad", "very bad"}),
    ("The camera isnt good", "camera", {"bad", "very bad"}),
    ("The phone never stopped working, love it.", "functionality", {"good", "great", "excellent"}),
    ("Hardly any lag, very fast.", "performance", {"good", "great"}),
    ("Battery doesn't last. Camera is good.", "battery", {"bad", "very bad"}),
    ("Camera is good but the battery is awful.", "battery", {"very bad", "bad"}),
    ("Camera is good but the battery is awful.", "camera", {"good", "great"}),
    ("Excellent screen, terrible speaker", "audio", {"very bad", "bad"}),
    ("Battery was great at first. Now the battery dies by noon.", "battery", {"bad", "very bad"}),
    ("Love the phone, battery is bad.", "battery", {"bad", "very bad"}),
    ("The battery did not last a day.", "battery", {"bad", "very bad"}),
    ("The screen did n't work after a week.", "display", {"bad", "very bad"}),   # detached PTB-style token
]


@pytest.mark.parametrize("review,aspect,ok", CASES)
def test_regression(review, aspect, ok):
    mentions = eng.explicit_aspect_clauses(review).get(aspect)
    assert mentions, f"aspect {aspect} not found in {review!r}"
    assert eng.score_aspect(aspect, mentions).label in ok


def test_mark_negation():
    assert eng.mark_negation("This isn't a good movie, but the acting is great.") == \
        "this is not not_a not_good not_movie but the acting is great"
