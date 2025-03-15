"""Metrics that had insufficient data (< 30 samples for any class in binary) for meaningful analysis."""
# TODO: Policy based auto-detection of exploratory metrics based on the ground-truth counts of the data (eg as reported in @descriptive_*.csv files)

EXPLORATORY_METRICS = {
    'bias-free-language',      # No cases of bias found in 543 exercises
    'contains-harmless-extra-info',    # 27 true
    'realistic-data-used',     # Only 1 case of unrealistic data (numerical only)
    'contains-misleading-extra-info', # 19 true cases
    'contains-relatable-extra-info', # 14 true cases
    'grounded-in-textbook', # 5 false cases
    'solution-not-in-problem', # 24 false cases
    'uses-standard-notation-concepts', # 2 false cases
    'asks-for-numerical-answer-only', # 15 false cases
    'uniform-option-style', # 16 false cases
    'bloom-level-of-exercise', 
    'exercise-difficulty-level',
    'expected-bloom-level',
    'expected-student-difficulty-level',
    'exercise-is-relevant-to-user-request',  # Only 7 cases not relevant
}