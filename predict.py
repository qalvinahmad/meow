"""Predict the context of one recording: python predict.py path/to/meow.wav"""
import json
import sys


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from predict_service import CatMoodPredictor

    try:
        result = CatMoodPredictor().predict(sys.argv[1])
    except Exception as error:
        sys.exit(f"Could not read {sys.argv[1]}: {error}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
