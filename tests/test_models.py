from agent_error.models import vectorizer


def test_tfidf_transform_never_fits_development_vocabulary():
    vec = vectorizer({"vectorizer": {"ngram_range": [1, 2], "min_df": 1}})
    vec.fit(["training words alpha", "training words beta"])
    original = dict(vec.vocabulary_)
    vec.transform(["validationonlyword"])
    assert "validationonlyword" not in vec.vocabulary_
    assert vec.vocabulary_ == original
