"""Verify sentence_to_bio_word now correctly separates punctuation."""
from src.data.preprocess_unified import sentence_to_bio_word, ID2LABEL

test_cases = [
    ("Great food, good service.", [{"from":6,"to":10,"polarity":"positive"},{"from":17,"to":24,"polarity":"negative"}]),
    ("The food was great.", [{"from":4,"to":8,"polarity":"positive"}]),
    ("Great food.", [{"from":6,"to":10,"polarity":"positive"}]),
    ("I love the sushi.", [{"from":11,"to":16,"polarity":"positive"}]),
    ("Great wine, great food.", [{"from":6,"to":10,"polarity":"positive"},{"from":18,"to":22,"polarity":"positive"}]),
]

for sent, aspects in test_cases:
    tokens, labels = sentence_to_bio_word(sent, aspects)
    pairs = [(t, ID2LABEL[l]) for t, l in zip(tokens, labels)]
    print(f"  {sent}")
    print(f"  → {pairs}")
    # Check no punct-only token has non-O label
    for t, l in zip(tokens, labels):
        if l != 0 and not any(c.isalnum() for c in t):
            print(f"  *** BUG: punct token '{t}' labeled {ID2LABEL[l]}")
    print()
