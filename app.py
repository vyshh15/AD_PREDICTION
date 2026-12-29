"""Flask application for the ADNI MCI progression research project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.modeling import (
    CLINICAL_MODEL_PATH,
    CLINICAL_FEATURES,
    MRI_IMAGE_MODEL_PATH,
    RESULTS_DIR,
    load_model,
    predict_from_artifact,
)


ROOT = Path(__file__).resolve().parent
WARNING = "This is an experimental research estimate and is not a medical diagnosis."
MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
MRI_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".dcm",
    ".nii",
}


def _read_csv(name: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError):
        return None


def _model_status(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return load_model(path), None
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        EOFError,
        ModuleNotFoundError,
        ImportError,
        AttributeError,
    ) as exc:
        return None, str(exc)


def _clinical_model_status() -> tuple[dict[str, Any] | None, str | None]:
    artifact, error = _model_status(CLINICAL_MODEL_PATH)
    if artifact is None:
        return None, error
    required = {
        "pipeline",
        "feature_names",
        "feature_schema",
        "input_constraints",
        "model_name",
        "feature_group",
    }
    missing = required.difference(artifact)
    if missing:
        return None, f"{CLINICAL_MODEL_PATH} is missing keys: {sorted(missing)}"
    if artifact.get("input_type") != "clinical_values":
        return None, f"{CLINICAL_MODEL_PATH} is not a clinical-values artifact."
    if artifact["feature_names"] != CLINICAL_FEATURES:
        return None, f"{CLINICAL_MODEL_PATH} has an unexpected feature schema."
    if set(artifact["feature_schema"]) != set(CLINICAL_FEATURES):
        return None, f"{CLINICAL_MODEL_PATH} has an incomplete feature schema."
    if set(artifact["input_constraints"]) != set(CLINICAL_FEATURES):
        return None, f"{CLINICAL_MODEL_PATH} has incomplete input constraints."
    return artifact, None


def _mri_image_model_status() -> tuple[dict[str, Any] | None, str | None]:
    if not MRI_IMAGE_MODEL_PATH.exists():
        return None, f"Missing MRI image model file: {MRI_IMAGE_MODEL_PATH}"
    artifact, error = _model_status(MRI_IMAGE_MODEL_PATH)
    if artifact is None:
        return None, error
    required = {"pipeline", "model_name", "input_type"}
    missing = required.difference(artifact)
    if missing:
        return None, f"{MRI_IMAGE_MODEL_PATH} is missing keys: {sorted(missing)}"
    if artifact.get("input_type") != "mri_image":
        return None, f"{MRI_IMAGE_MODEL_PATH} is not an MRI image artifact."
    return artifact, None


def _reported_metrics(
    comparison: pd.DataFrame | None,
    feature_group: str,
) -> dict[str, float] | None:
    if comparison is None:
        return None
    required = {
        "feature_group",
        "model",
        "roc_auc_mean",
        "balanced_accuracy_mean",
    }
    if not required.issubset(comparison.columns):
        return None
    selected = comparison[
        (comparison["feature_group"] == feature_group)
        & (comparison["model"] == "LogisticRegression")
    ]
    if selected.empty:
        return None
    row = selected.iloc[0]
    try:
        return {
            "roc_auc": round(float(row["roc_auc_mean"]), 3),
            "balanced_accuracy": round(
                float(row["balanced_accuracy_mean"]),
                3,
            ),
        }
    except (TypeError, ValueError):
        return None


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(ROOT / "templates"),
        static_folder=str(ROOT / "static"),
    )

    @app.get("/")
    def home() -> str:
        clinical_artifact, clinical_error = _clinical_model_status()
        mri_artifact, mri_error = _mri_image_model_status()
        return render_template(
            "index.html",
            clinical_model_available=clinical_artifact is not None,
            clinical_model_error=clinical_error,
            mri_image_model_available=mri_artifact is not None,
            mri_image_model_error=mri_error,
            warning=WARNING,
        )

    @app.get("/prediction")
    def prediction() -> str:
        clinical_artifact, clinical_error = _clinical_model_status()
        mri_artifact, mri_error = _mri_image_model_status()
        schema: list[dict[str, Any]] = []
        labels = {
            "ABETA": "CSF ABETA",
            "TAU": "CSF TAU",
            "PTAU": "CSF PTAU",
            "PTEDUCAT": "Education",
            "APOE_GENOTYPE": "APOE genotype",
            "PTGENDER": "Gender",
        }
        if clinical_artifact is not None:
            constraints = clinical_artifact["input_constraints"]
            for feature in clinical_artifact["feature_names"]:
                constraint = constraints[feature]
                schema.append(
                    {
                        "name": feature,
                        "label": labels.get(feature, feature),
                        "type": constraint["type"],
                        "min": constraint.get("min"),
                        "max": constraint.get("max"),
                        "unit": constraint.get("unit"),
                        "options": constraint.get("options", []),
                    }
                )
        return render_template(
            "prediction.html",
            clinical_model_available=clinical_artifact is not None,
            clinical_model_error=clinical_error,
            schema=schema,
            mri_image_model_available=mri_artifact is not None,
            mri_image_model_error=mri_error,
            warning=WARNING,
        )

    @app.post("/api/predict")
    @app.post("/api/predict/clinical")
    def predict() -> tuple[Any, int]:
        artifact, model_error = _clinical_model_status()
        if artifact is None:
            return jsonify({
                "error": model_error or "No trained model is available."
            }), 503

        values = request.get_json(silent=True)
        if not isinstance(values, dict):
            return jsonify({
                "error": "Send patient inputs as a JSON object."
            }), 400
        missing = [
            feature
            for feature in artifact["feature_names"]
            if feature not in values or values[feature] in (None, "")
        ]
        if missing:
            return jsonify({
                "error": f"Missing required clinical fields: {missing}"
            }), 400

        try:
            result = predict_from_artifact(artifact, values)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result), 200

    @app.post("/api/predict/mri")
    def predict_mri() -> tuple[Any, int]:
        upload = request.files.get("mri_image")
        if upload is None or not upload.filename:
            return jsonify({"error": "Choose an MRI image file."}), 400

        filename = upload.filename.lower()
        valid_extension = (
            filename.endswith(".nii.gz")
            or Path(filename).suffix in MRI_IMAGE_EXTENSIONS
        )
        if not valid_extension:
            return jsonify({
                "error": (
                    "Unsupported MRI image type. Use PNG, JPEG, TIFF, DICOM, "
                    "or NIfTI."
                )
            }), 400

        upload.stream.seek(0, 2)
        size = upload.stream.tell()
        upload.stream.seek(0)
        if size > MAX_IMAGE_UPLOAD_BYTES:
            return jsonify({
                "error": "The MRI image exceeds the 10 MB upload limit."
            }), 400

        artifact, model_error = _mri_image_model_status()
        if artifact is None:
            return jsonify({
                "error": (
                    "MRI image prediction is unavailable. "
                    + (model_error or "No genuine MRI image model is available.")
                )
            }), 503

        return jsonify({
            "error": (
                "The MRI image model exists, but this application does not "
                "have a verified image preprocessing interface."
            )
        }), 503

    @app.get("/performance")
    def performance() -> str:
        comparison = _read_csv("model_comparison.csv")
        clinical_metrics = _reported_metrics(comparison, "clinical_values")
        multimodal_metrics = _reported_metrics(comparison, "multimodal")
        evaluation_available = (
            clinical_metrics is not None and multimodal_metrics is not None
        )
        return render_template(
            "performance.html",
            evaluation_available=evaluation_available,
            clinical_metrics=clinical_metrics,
            multimodal_metrics=multimodal_metrics,
            missing_evaluation_files=[
                str(RESULTS_DIR / "model_comparison.csv")
            ],
            warning=WARNING,
        )

    @app.get("/api/status")
    def status() -> tuple[Any, int]:
        clinical_artifact, clinical_error = _clinical_model_status()
        mri_artifact, mri_error = _mri_image_model_status()
        comparison = _read_csv("model_comparison.csv")
        return (
            jsonify(
                {
                    "clinical_model_available": clinical_artifact is not None,
                    "clinical_model_error": clinical_error,
                    "clinical_model_path": str(CLINICAL_MODEL_PATH),
                    "mri_image_model_available": mri_artifact is not None,
                    "mri_image_model_error": mri_error,
                    "mri_image_model_path": str(MRI_IMAGE_MODEL_PATH),
                    "evaluation_available": comparison is not None,
                }
            ),
            200,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
