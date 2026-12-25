import numpy as np
import pandas as pd
import joblib
import pytest
from io import BytesIO

from app import create_app
from src.adni_pipeline import (
    build_mci_cohort,
    clean_model_data,
    extract_features,
)
from src.modeling import (
    build_pipeline,
    evaluate_models,
    feature_groups,
    load_model,
    predict_from_artifact,
)


def test_build_mci_cohort_uses_fixed_horizon():
    frame = pd.DataFrame(
        [
            ["1", "bl", 0, "MCI"],
            ["1", "m24", 24, "DEMENTIA"],
            ["2", "bl", 0, "MCI"],
            ["2", "m24", 24, "MCI"],
            ["3", "bl", 0, "MCI"],
            ["3", "m36", 36, "MCI"],
            ["4", "bl", 0, "MCI"],
            ["4", "m36", 36, "DEMENTIA"],
            ["5", "bl", 0, "MCI"],
        ],
        columns=["RID", "VISCODE", "MONTH", "DIAGNOSIS_LABEL"],
    )
    cohort = build_mci_cohort(frame)
    assert cohort.set_index("RID")["TARGET"].to_dict() == {
        "1": 1,
        "2": 0,
        "3": 0,
    }


def test_extract_features_uses_only_index_visit():
    source = pd.DataFrame(
        [
            ["1", "bl", 0, "MCI", 60, "Male"],
            ["1", "m24", 24, "DEMENTIA", 62, "Male"],
        ],
        columns=[
            "RID",
            "VISCODE",
            "MONTH",
            "DIAGNOSIS_LABEL",
            "AGE",
            "PTGENDER",
        ],
    )
    cohort = pd.DataFrame(
        [{"RID": "1", "INDEX_VISIT": "bl", "TARGET": 1}]
    )
    result = extract_features(source, cohort)
    assert result.loc[0, "AGE"] == 60
    assert result.loc[0, "PTGENDER"] == "Male"
    assert "RID" in result.columns
    assert "RID" not in feature_groups(result)["clinical_demographic"]
    assert "DIAGNOSIS_LABEL" not in result.columns


def test_clean_model_data_removes_duplicate_participants():
    data = pd.DataFrame(
        [
            ["1", "bl", 0, 60],
            ["1", "bl", 1, 60],
            ["2", "bl", 1, 65],
        ],
        columns=["RID", "INDEX_VISIT", "TARGET", "AGE"],
    )
    cleaned = clean_model_data(data)
    assert cleaned["RID"].is_unique
    assert len(cleaned) == 2


def test_prediction_artifact_validation_and_probability():
    data = pd.DataFrame(
        {
            "AGE": [60, 65, 70, 75, 80, 85],
            "PTGENDER": ["Male", "Female"] * 3,
            "TARGET": [0, 1, 0, 1, 0, 1],
        }
    )
    features = ["AGE", "PTGENDER"]
    pipeline = build_pipeline(features, "LogisticRegression", "clinical_demographic")
    pipeline.fit(data[features], data["TARGET"])
    artifact = {
        "pipeline": pipeline,
        "feature_names": features,
        "feature_schema": {
            "AGE": "numeric",
            "PTGENDER": "categorical",
        },
        "model_name": "LogisticRegression",
        "feature_group": "clinical_demographic",
    }
    result = predict_from_artifact(
        artifact,
        {"AGE": "70", "PTGENDER": "Female"},
    )
    assert result["prediction"] in {0, 1}
    assert np.isclose(
        result["probability_progression"]
        + result["probability_non_progression"],
        1.0,
    )


def test_prediction_rejects_unknown_feature_and_loads_saved_artifact(tmp_path):
    data = pd.DataFrame(
        {
            "AGE": [60, 65, 70, 75],
            "TARGET": [0, 1, 0, 1],
        }
    )
    pipeline = build_pipeline(["AGE"], "LogisticRegression", "clinical_demographic")
    pipeline.fit(data[["AGE"]], data["TARGET"])
    artifact = {
        "pipeline": pipeline,
        "feature_names": ["AGE"],
        "feature_schema": {"AGE": "numeric"},
        "model_name": "LogisticRegression",
        "feature_group": "clinical_demographic",
    }
    with pytest.raises(ValueError, match="Unsupported input features"):
        predict_from_artifact(artifact, {"AGE": "70", "RID": "1"})

    path = tmp_path / "model.joblib"
    joblib.dump(artifact, path)
    loaded = load_model(path)
    assert loaded["feature_names"] == ["AGE"]


def test_evaluate_models_trains_requested_models():
    data = pd.DataFrame(
        {
            "RID": [str(index) for index in range(12)],
            "AGE": [60 + index for index in range(12)],
            "PTGENDER": ["Male", "Female"] * 6,
            "TARGET": [0, 1] * 6,
        }
    )
    fold_metrics, predictions, artifact = evaluate_models(
        data,
        n_splits=2,
        n_repeats=1,
    )
    assert set(fold_metrics["model"]) == {
        "DummyClassifier",
        "LogisticRegression",
        "RandomForest",
        "SVM",
        "GradientBoosting",
    }
    assert predictions["RID"].notna().all()
    assert artifact["pipeline"].predict(data[artifact["feature_names"]]).size == 12


def test_flask_pages_handle_missing_model_and_results(monkeypatch):
    import app as app_module

    def missing_model(_path=None):
        raise FileNotFoundError("No trained model")

    monkeypatch.setattr(app_module, "load_model", missing_model)
    monkeypatch.setattr(app_module, "_read_csv", lambda _name: None)
    client = create_app().test_client()
    home = client.get("/")
    assert home.status_code == 200
    assert b"Start Prediction" not in home.data
    assert b"Prediction Unavailable" in home.data
    assert b"MRI image" in home.data
    assert client.get("/prediction").status_code == 200
    assert b"MRI image" in client.get("/prediction").data
    performance = client.get("/performance")
    assert performance.status_code == 200
    assert b"Evaluation results are unavailable" in performance.data
    assert client.post("/api/predict", json={"AGE": "70"}).status_code == 503
    assert client.post("/api/predict/multimodal").status_code == 404


def test_clinical_prediction_validates_verified_schema(monkeypatch):
    import app as app_module

    data = pd.DataFrame(
        {
            "ABETA": [50.7, 100.0, 150.0, 200.0, 250.0, 374.0],
            "TAU": [17.7, 50.0, 80.0, 120.0, 170.0, 327.0],
            "PTAU": [9.4, 20.0, 30.0, 40.0, 60.0, 173.0],
            "PTEDUCAT": [6, 10, 12, 14, 16, 20],
            "APOE_GENOTYPE": ["2/2", "2/3", "3/3", "3/4", "4/4", "2/4"],
            "PTGENDER": ["Male", "Female"] * 3,
            "TARGET": [0, 1, 0, 1, 0, 1],
        }
    )
    features = [
        "ABETA",
        "TAU",
        "PTAU",
        "PTEDUCAT",
        "APOE_GENOTYPE",
        "PTGENDER",
    ]
    pipeline = build_pipeline(features, "LogisticRegression", "clinical_values")
    pipeline.fit(data[features], data["TARGET"])
    artifact = {
        "pipeline": pipeline,
        "feature_names": features,
        "feature_schema": {
            "ABETA": "numeric",
            "TAU": "numeric",
            "PTAU": "numeric",
            "PTEDUCAT": "numeric",
            "APOE_GENOTYPE": "categorical",
            "PTGENDER": "categorical",
        },
        "input_constraints": {
            "ABETA": {"type": "numeric", "min": 50.7, "max": 374.0},
            "TAU": {"type": "numeric", "min": 17.7, "max": 327.0},
            "PTAU": {"type": "numeric", "min": 9.4, "max": 173.0},
            "PTEDUCAT": {"type": "numeric", "min": 6.0, "max": 20.0},
            "APOE_GENOTYPE": {
                "type": "categorical",
                "options": ["2/2", "2/3", "2/4", "3/3", "3/4", "4/4"],
            },
            "PTGENDER": {
                "type": "categorical",
                "options": ["Female", "Male"],
            },
        },
        "model_name": "LogisticRegression",
        "feature_group": "clinical_values",
        "input_type": "clinical_values",
    }

    monkeypatch.setattr(
        app_module,
        "_model_status",
        lambda _path=app_module.CLINICAL_MODEL_PATH: (artifact, None),
    )
    client = create_app().test_client()
    valid = {
        "ABETA": "150",
        "TAU": "80",
        "PTAU": "30",
        "PTEDUCAT": "12",
        "APOE_GENOTYPE": "3/3",
        "PTGENDER": "Female",
    }
    assert client.post("/api/predict/clinical", json=valid).status_code == 200
    assert client.post("/api/predict/clinical", json={"ABETA": "150"}).status_code == 400
    invalid = dict(valid)
    invalid["PTEDUCAT"] = "21"
    assert client.post("/api/predict/clinical", json=invalid).status_code == 400


def test_performance_page_displays_only_reported_metrics():
    client = create_app().test_client()
    page = client.get("/performance")
    assert page.status_code == 200
    assert b"0.740" in page.data
    assert b"0.692" in page.data
    assert b"0.753" in page.data
    assert b"0.698" in page.data
    assert b"accuracy_mean" not in page.data
    assert b"model_comparison.csv" not in page.data


def test_mri_image_upload_does_not_generate_prediction():
    client = create_app().test_client()
    invalid = client.post(
        "/api/predict/mri",
        data={"mri_image": (BytesIO(b"bad"), "scan.txt")},
        content_type="multipart/form-data",
    )
    assert invalid.status_code == 400

    valid_type = client.post(
        "/api/predict/mri",
        data={"mri_image": (BytesIO(b"image"), "scan.png")},
        content_type="multipart/form-data",
    )
    assert valid_type.status_code == 503
    assert "MRI image prediction is unavailable" in valid_type.json["error"]
