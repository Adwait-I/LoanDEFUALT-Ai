/* app.js — LoanGuard AI Frontend Logic */

// ── Tab Switching ──
let edaLoaded = false;
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + target).classList.add("active");
    if (target === "eda" && !edaLoaded) { loadEDAPlots(); edaLoaded = true; }
  });
});


const form           = document.getElementById("predictForm");
const resultCard     = document.getElementById("resultCard");
const riskBadge      = document.getElementById("riskBadge");
const interpretation = document.getElementById("interpretation");
const probBarFill    = document.getElementById("probBarFill");
const safeProb       = document.getElementById("safeProb");
const defaultProb    = document.getElementById("defaultProb");
const jsonOutput     = document.getElementById("jsonOutput");
const submitBtn      = document.getElementById("submitBtn");
const spinner        = document.getElementById("spinner");
const btnText        = document.querySelector(".btn-text");
const copyBtn        = document.getElementById("copyBtn");

// ── Fetch and render metrics on page load ──
async function loadMetrics() {
  try {
    const res  = await fetch("/metrics");
    const data = await res.json();
    renderMetrics(data);
  } catch (e) {
    document.getElementById("metricsBody").innerHTML =
      `<tr><td colspan="5" class="loading-row">⚠ Could not load metrics.</td></tr>`;
  }
}

function renderMetrics(data) {
  const tbody = document.getElementById("metricsBody");
  const best  = data.best_model;
  const note  = document.getElementById("bestModelNote");
  let html = "";

  for (const [name, m] of Object.entries(data.models)) {
    const isBest = name === best;
    html += `
      <tr class="${isBest ? "best-row" : ""}">
        <td>${name}${isBest ? " ⭐" : ""}</td>
        <td class="metric-val">${(m.precision * 100).toFixed(1)}%</td>
        <td class="metric-val">${(m.recall    * 100).toFixed(1)}%</td>
        <td class="metric-val">${(m.f1_score  * 100).toFixed(1)}%</td>
        <td class="metric-val">${(m.roc_auc   * 100).toFixed(1)}%</td>
      </tr>`;
  }
  tbody.innerHTML = html;
  note.textContent = `✅ Best model: ${best}  |  ROC-AUC: ${(data.best_roc_auc * 100).toFixed(2)}%`;
}

// ── Form submit → predict ──
form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const strategy = document.querySelector('input[name="strategy"]:checked')?.value || "balanced";

  const payload = {
    strategy,
    age:               parseInt(document.getElementById("age").value),
    employment_status: document.getElementById("employment_status").value,
    years_experience:  parseInt(document.getElementById("years_experience").value),
    income:            parseFloat(document.getElementById("income").value),
    loan_amount:       parseFloat(document.getElementById("loan_amount").value),
    existing_debts:    parseFloat(document.getElementById("existing_debts").value),
    credit_score:      parseInt(document.getElementById("credit_score").value),
    loan_term:         parseInt(document.getElementById("loan_term").value),
    interest_rate:     parseFloat(document.getElementById("interest_rate").value),
    loan_purpose:      document.getElementById("loan_purpose").value,
  };

  for (const [k, v] of Object.entries(payload)) {
    if (v === "" || (typeof v === "number" && isNaN(v))) {
      alert(`Please fill in: ${k.replace(/_/g, " ")}`);
      return;
    }
  }

  submitBtn.disabled = true;
  spinner.classList.remove("hidden");
  btnText.textContent = "Analysing…";

  try {
    const res  = await fetch("/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.error) { alert("Error: " + data.error); return; }
    renderResult(data);

  } catch (err) {
    alert("Network error: " + err.message);
  } finally {
    submitBtn.disabled = false;
    spinner.classList.add("hidden");
    btnText.textContent = "Analyse Risk";
  }
});

function formatINR(val) {
  return "₹" + Number(val).toLocaleString("en-IN");
}

function renderResult(data) {
  const isRisky = data.prediction === 1;

  riskBadge.textContent = data.risk_label;
  riskBadge.className   = "result-badge " + (isRisky ? "risky" : "safe");
  interpretation.textContent = data.interpretation;

  // Strategy Info Badge
  document.getElementById("sibModel").textContent     = data.model_used || "—";
  document.getElementById("sibThreshold").textContent = data.threshold_used ?? "—";
  document.getElementById("sibTradeoff").textContent  = data.tradeoff || "—";

  const pct = Math.round(data.default_probability * 100);
  probBarFill.style.width = "0%";
  safeProb.textContent    = `Safe: ${Math.round(data.safe_probability * 100)}%`;
  defaultProb.textContent = `Default: ${pct}%`;

  resultCard.classList.remove("hidden");
  resultCard.scrollIntoView({ behavior: "smooth", block: "start" });

  setTimeout(() => {
    probBarFill.style.width      = pct + "%";
    probBarFill.style.background = isRisky
      ? "linear-gradient(90deg, #fbbf24, #f87171)"
      : "linear-gradient(90deg, #22d3a5, #6ee7b7)";
  }, 80);

  // Get form values for enriched JSON
  const income      = parseFloat(document.getElementById("income").value);
  const loanAmount  = parseFloat(document.getElementById("loan_amount").value);

  const pretty = JSON.stringify({
    prediction:          data.prediction,
    risk_label:          data.risk_label,
    default_probability: data.default_probability,
    safe_probability:    data.safe_probability,
    income_inr:          formatINR(income),
    loan_amount_inr:     formatINR(loanAmount),
    interpretation:      data.interpretation,
  }, null, 2);
  jsonOutput.textContent = pretty;
}

// ── Copy JSON ──
copyBtn.addEventListener("click", () => {
  navigator.clipboard.writeText(jsonOutput.textContent).then(() => {
    copyBtn.textContent = "Copied ✓";
    setTimeout(() => (copyBtn.textContent = "Copy"), 2000);
  });
});

// ── EDA Gallery ──
let plotPaths = [];
let currentPlot = 0;

function plotLabel(path) {
  const name = path.split("/").pop().replace(".png", "").replace(/_/g, " ");
  return name.replace(/^\d+\s*/, "").replace(/\b\w/g, c => c.toUpperCase());
}

async function loadEDAPlots() {
  const gallery  = document.getElementById("edaGallery");
  const loading  = document.getElementById("edaLoading");
  try {
    const res  = await fetch("/eda-plots");
    const data = await res.json();
    plotPaths  = data.plots || [];

    if (plotPaths.length === 0) {
      loading.innerHTML = "⚠ No plots found. Run <code>.venv/bin/python eda.py</code> first.";
      return;
    }
    loading.remove();

    plotPaths.forEach((src, i) => {
      const thumb = document.createElement("div");
      thumb.className = "eda-thumb";
      thumb.innerHTML = `<img src="${src}" alt="Plot ${i+1}" loading="lazy" /><div class="eda-thumb-label">${plotLabel(src)}</div>`;
      thumb.addEventListener("click", () => openLightbox(i));
      gallery.appendChild(thumb);
    });
  } catch (e) {
    loading.textContent = "⚠ Could not load plots.";
  }
}

// ── Lightbox ──
const lightbox  = document.getElementById("lightbox");
const lbImg     = document.getElementById("lbImg");
const lbCaption = document.getElementById("lbCaption");
const lbClose   = document.getElementById("lbClose");
const lbPrev    = document.getElementById("lbPrev");
const lbNext    = document.getElementById("lbNext");

function openLightbox(i) {
  currentPlot = i;
  lbImg.src   = plotPaths[i];
  lbCaption.textContent = `${i + 1} / ${plotPaths.length} — ${plotLabel(plotPaths[i])}`;
  lightbox.classList.remove("hidden");
  document.body.style.overflow = "hidden";
}
function closeLightbox() {
  lightbox.classList.add("hidden");
  document.body.style.overflow = "";
}
function navLight(dir) {
  currentPlot = (currentPlot + dir + plotPaths.length) % plotPaths.length;
  openLightbox(currentPlot);
}

if (lbClose) lbClose.addEventListener("click", closeLightbox);
if (lbPrev)  lbPrev.addEventListener("click",  () => navLight(-1));
if (lbNext)  lbNext.addEventListener("click",  () => navLight(+1));
lightbox && lightbox.addEventListener("click", e => { if (e.target === lightbox) closeLightbox(); });

document.addEventListener("keydown", e => {
  if (!lightbox || lightbox.classList.contains("hidden")) return;
  if (e.key === "Escape")      closeLightbox();
  if (e.key === "ArrowLeft")   navLight(-1);
  if (e.key === "ArrowRight")  navLight(+1);
});

// ── Init ──
loadMetrics();
