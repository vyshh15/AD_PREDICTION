function setLoading(button, loading) {
  if (loading) {
    button.dataset.originalText = button.textContent;
    button.disabled = true;
    button.textContent = "Checking...";
  } else {
    button.disabled = false;
    button.textContent = button.dataset.originalText || button.textContent;
  }
}

async function parseJsonResponse(response) {
  return response.json().catch(() => ({
    error: "The prediction service returned an invalid response.",
  }));
}

function renderPrediction(result, elements) {
  const isProgression = result.prediction === 1;
  elements.outcome.textContent = isProgression
    ? "Predicted 24-month progression"
    : "Predicted no 24-month progression";
  elements.progression.textContent =
    `${(Number(result.probability_progression) * 100).toFixed(1)}%`;
  elements.nonProgression.textContent =
    `${(Number(result.probability_non_progression) * 100).toFixed(1)}%`;
  elements.result.hidden = false;
}

const clinicalForm = document.querySelector("#prediction-form");

if (clinicalForm) {
  const button = document.querySelector("#predict-button");
  const errorOutput = document.querySelector("#prediction-error");
  const resultOutput = document.querySelector("#prediction-result");

  clinicalForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorOutput.textContent = "";
    resultOutput.hidden = true;

    if (!clinicalForm.checkValidity()) {
      clinicalForm.reportValidity();
      return;
    }

    setLoading(button, true);
    try {
      const response = await fetch("/api/predict/clinical", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(
          Object.fromEntries(new FormData(clinicalForm).entries())
        ),
      });
      const result = await parseJsonResponse(response);
      if (!response.ok) {
        errorOutput.textContent =
          result.error || "The prediction could not be completed.";
        return;
      }
      renderPrediction(result, {
        outcome: document.querySelector("#prediction-outcome"),
        progression: document.querySelector("#progression-probability"),
        nonProgression: document.querySelector(
          "#non-progression-probability"
        ),
        result: resultOutput,
      });
    } catch (_error) {
      errorOutput.textContent =
        "The prediction service is unavailable. Please try again.";
    } finally {
      setLoading(button, false);
    }
  });
}

const mriForm = document.querySelector("#mri-form");

if (mriForm) {
  const button = document.querySelector("#mri-predict-button");
  const errorOutput = document.querySelector("#mri-error");

  mriForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorOutput.textContent = "";

    if (!mriForm.checkValidity()) {
      mriForm.reportValidity();
      return;
    }

    setLoading(button, true);
    try {
      const response = await fetch("/api/predict/mri", {
        method: "POST",
        body: new FormData(mriForm),
      });
      const result = await parseJsonResponse(response);
      errorOutput.textContent =
        result.error || "MRI image prediction is unavailable.";
    } catch (_error) {
      errorOutput.textContent =
        "The MRI image upload service is unavailable. Please try again.";
    } finally {
      setLoading(button, false);
    }
  });
}
