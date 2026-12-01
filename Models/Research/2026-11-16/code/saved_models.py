"""Load only this campaign's trusted local model bundles, including early script saves."""
import sys
import joblib
import experiment_runner as ex

def load(path):
    # Early research runs serialized custom classes while the runner was __main__.
    # Bind those known classes for backward compatibility. No model weights change.
    main=sys.modules['__main__']
    for cls in (ex.DirectProbabilities,ex.LegacyClassifier,ex.DixonColes):
        setattr(main,cls.__name__,cls)
    return joblib.load(path)
