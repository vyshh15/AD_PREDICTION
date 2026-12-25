"""Display actual saved model evaluation results."""

import pandas as pd

from modeling import RESULTS_DIR


def main() -> None:
    path = RESULTS_DIR / "model_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing evaluation results: {path}. Run 08_train_models.py."
        )
    print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    main()