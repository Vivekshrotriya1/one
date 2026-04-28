const checkBtn = document.getElementById("checkBtn");
const newsText = document.getElementById("newsText");
const resultCard = document.getElementById("resultCard");
const labelEl = document.getElementById("label");
const confidenceEl = document.getElementById("confidence");
const badgeEl = document.getElementById("badge");

const API_URL = "http://127.0.0.1:5000/predict";

checkBtn.addEventListener("click", async () => {
  const text = newsText.value.trim();
  if (!text) {
    alert("Please enter news text.");
    return;
  }

  checkBtn.disabled = true;
  checkBtn.textContent = "Checking...";

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    resultCard.classList.remove("hidden");
    labelEl.textContent = `Label: ${data.label}`;
    badgeEl.className = "badge";

    if (data.label === "True News") {
      badgeEl.classList.add("true");
      badgeEl.textContent = "Likely True";
    } else if (data.label === "Fake News") {
      badgeEl.classList.add("fake");
      badgeEl.textContent = "Likely Fake";
    } else {
      badgeEl.classList.add("warn");
      badgeEl.textContent = "Low Context";
    }

    if (data.message) {
      confidenceEl.textContent = data.message;
    } else {
      confidenceEl.textContent = `Confidence: ${(data.confidence * 100).toFixed(2)}% | True: ${(data.prob_true * 100).toFixed(2)}% | Fake: ${(data.prob_fake * 100).toFixed(2)}%`;
    }
  } catch (error) {
    alert(error.message);
  } finally {
    checkBtn.disabled = false;
    checkBtn.textContent = "Check News";
  }
});
