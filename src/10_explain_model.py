"""Load the trained pipeline and print saved model metadata."""

from modeling import load_model


def main() -> None:
    artifact = load_model()
    print(f"Model: {artifact['model_name']}")
    print(f"Feature group: {artifact['feature_group']}")
    print(f"Features: {len(artifact['feature_names'])}")
    print(f"Created: {artifact['created_at']}")


if __name__ == "__main__":
    main()