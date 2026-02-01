const uploadForm = document.getElementById("uploadForm");
const trainForm = document.getElementById("trainForm");
const columnTable = document.getElementById("columnTable");
const sessionId = document.getElementById("sessionId");
const rowCountEl = document.getElementById("rowCount");
const previewTable = document.getElementById("previewTable");
const uploadHint = document.getElementById("uploadHint");
const refreshColumnsBtn = document.getElementById("refreshColumns");
const loadDemoBtn = document.getElementById("loadDemo");
const resultNote = document.getElementById("resultNote");
const selectionHint = document.getElementById("selectionHint");

const metricEls = {
  accuracy: document.getElementById("metricAccuracy"),
  precision: document.getElementById("metricPrecision"),
  recall: document.getElementById("metricRecall"),
  f1: document.getElementById("metricF1"),
  roc_auc: document.getElementById("metricAUC"),
};
const featureTable = document.getElementById("featureTable");
const probabilityTable = document.getElementById("probabilityTable");
const defaultResultMessage = "Train a model to see metrics plus per-field impact, p-values, and correlations.";
const defaultSelectionMessage = "Select one target and at least one feature.";
const fieldDescriptions = {
  member_id: "Unique identifier for each World 50 executive member.",
  membership_tier: "Membership level (Global, Enterprise, Growth). Higher tiers expect deeper engagement and service.",
  industry: "Member's primary industry. Useful to spot sector-specific churn patterns.",
  events_attended_last_q: "Number of events attended in the last quarter. More events usually signal lower churn risk.",
  avg_event_rating: "Average post-event rating (1-5). Lower satisfaction can flag churn risk.",
  csm_touches_last_q: "Customer Success Manager touches last quarter. More proactive touches can reduce churn.",
  engagement_score: "Composite engagement index (0-100) combining attendance, feedback, and usage. Higher is better.",
  seat_count: "Number of seats/licenses held. Large seat counts without engagement can be churn-prone.",
  tenure_months: "Months since joining. Longer tenure can reduce churn, but stagnation can reverse it.",
  churned: "Binary churn label (1 = churned, 0 = retained). Target variable.",
};
const metricDescriptions = {
  accuracy: "Share of all predictions that are correct.",
  precision: "Of members predicted to churn, the share that actually churned.",
  recall: "Of all churners, the share we caught (sensitivity).",
  f1: "Harmonic mean of precision and recall; balances false positives/negatives.",
  roc_auc: "Probability the model ranks a random churner above a non-churner.",
};

const demoDataset = {
  datasetId: "world50-demo",
  rowCount: 840,
  columns: [
    { name: "member_id", dtype: "string" },
    { name: "membership_tier", dtype: "category" },
    { name: "industry", dtype: "category" },
    { name: "events_attended_last_q", dtype: "int" },
    { name: "avg_event_rating", dtype: "float" },
    { name: "csm_touches_last_q", dtype: "int" },
    { name: "engagement_score", dtype: "int" },
    { name: "seat_count", dtype: "int" },
    { name: "tenure_months", dtype: "int" },
    { name: "churned", dtype: "binary" },
  ],
  target: "churned",
  selectedFeatures: [
    "engagement_score",
    "avg_event_rating",
    "events_attended_last_q",
    "csm_touches_last_q",
    "tenure_months",
    "seat_count",
    "membership_tier",
    "industry",
  ],
  preview: [
    {
      member_id: "W50-401",
      membership_tier: "Global",
      industry: "Technology",
      events_attended_last_q: 5,
      avg_event_rating: 4.7,
      csm_touches_last_q: 3,
      engagement_score: 92,
      seat_count: 7,
      tenure_months: 28,
      churned: 0,
    },
    {
      member_id: "W50-402",
      membership_tier: "Enterprise",
      industry: "Healthcare",
      events_attended_last_q: 1,
      avg_event_rating: 3.8,
      csm_touches_last_q: 1,
      engagement_score: 55,
      seat_count: 4,
      tenure_months: 14,
      churned: 1,
    },
    {
      member_id: "W50-403",
      membership_tier: "Global",
      industry: "Finance",
      events_attended_last_q: 4,
      avg_event_rating: 4.9,
      csm_touches_last_q: 2,
      engagement_score: 88,
      seat_count: 6,
      tenure_months: 22,
      churned: 0,
    },
    {
      member_id: "W50-404",
      membership_tier: "Growth",
      industry: "Technology",
      events_attended_last_q: 2,
      avg_event_rating: 3.4,
      csm_touches_last_q: 0,
      engagement_score: 47,
      seat_count: 3,
      tenure_months: 9,
      churned: 1,
    },
    {
      member_id: "W50-405",
      membership_tier: "Enterprise",
      industry: "Industrial",
      events_attended_last_q: 3,
      avg_event_rating: 4.2,
      csm_touches_last_q: 1,
      engagement_score: 68,
      seat_count: 5,
      tenure_months: 17,
      churned: 0,
    },
  ],
  metrics: {
    accuracy: 0.87,
    precision: 0.82,
    recall: 0.79,
    f1: 0.8,
    roc_auc: 0.9,
  },
  feature_importance: [
    {
      feature: "engagement_score",
      coefficient: -1.24,
      p_value: 0.0004,
      r_value: -0.62,
      interpretation: "Higher engagement scores sharply reduce churn odds.",
    },
    {
      feature: "avg_event_rating",
      coefficient: -0.88,
      p_value: 0.0012,
      r_value: -0.41,
      interpretation: "Lower post-event ratings drive churn.",
    },
    {
      feature: "csm_touches_last_q",
      coefficient: -0.77,
      p_value: 0.009,
      r_value: -0.36,
      interpretation: "Consistent CSM touches lower churn likelihood.",
    },
    {
      feature: "events_attended_last_q",
      coefficient: -0.52,
      p_value: 0.018,
      r_value: -0.33,
      interpretation: "Recent event attendance keeps members engaged and retained.",
    },
    {
      feature: "tenure_months",
      coefficient: -0.31,
      p_value: 0.041,
      r_value: -0.22,
      interpretation: "Longer tenure modestly reduces churn risk.",
    },
    {
      feature: "seat_count",
      coefficient: 0.29,
      p_value: 0.052,
      r_value: 0.19,
      interpretation: "Large seat counts without engagement increase churn odds.",
    },
    {
      feature: "membership_tier=Growth",
      coefficient: 0.21,
      p_value: 0.08,
      r_value: 0.12,
      interpretation: "Growth tier churns more unless engagement stays high.",
    },
  ],
  narrative:
    "Engagement dominates: high scores, strong event ratings, and steady CSM touches sharply cut churn. Low-touch, low-rating accounts with larger seat counts are riskiest.",
  probabilities: Array.from({ length: 120 }, (_, i) => {
    const probability = Math.min(0.95, Math.max(0.05, Math.random() * 0.5 + (i % 2 ? 0.15 : 0.6)));
    const actual = probability > 0.55 ? 1 : 0;
    return { probability, actual, set: "demo" };
  }),
};

let datasetId = null;
let cachedColumns = [];
let demoMode = false;
let backendAvailable = false;
let currentFieldDescriptions = {};

function activateDemo(message = "Demo loaded. Upload a CSV to replace it.") {
  demoMode = true;
  backendAvailable = false;
  datasetId = demoDataset.datasetId;
  cachedColumns = demoDataset.columns || Object.keys(demoDataset.preview[0] || {}).map((name) => ({
    name,
    dtype: "unknown",
  }));
  currentFieldDescriptions = fieldDescriptions;
  sessionId.textContent = "DEMO";
  rowCountEl.textContent = demoDataset.rowCount;
  uploadHint.textContent = message;
  renderPreview(demoDataset.preview);
  renderColumns(cachedColumns);
  setSelections(demoDataset.target, demoDataset.selectedFeatures);
  renderMetrics(demoDataset.metrics);
  renderFeatureTable(demoDataset.feature_importance);
  renderProbabilityTable(demoDataset.probabilities);
  resultNote.textContent = demoDataset.narrative;
  selectionHint.textContent = "Demo loaded: churned as target, engagement signals as features.";
}

loadDemoBtn?.addEventListener("click", () => {
  activateDemo("Demo loaded. Upload a CSV to replace it.");
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const fileInput = uploadForm.querySelector('input[type="file"]');
  if (!fileInput.files.length) {
    uploadHint.textContent = "Choose a CSV file first.";
    return;
  }
  uploadHint.textContent = "Uploading…";
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Upload failed.");
    }
    const data = await res.json();
    backendAvailable = true;
    demoMode = false;
    datasetId = data.dataset_id;
    cachedColumns = normalizeColumns(data.columns);
    currentFieldDescriptions = {};
    sessionId.textContent = datasetId.slice(0, 8);
    rowCountEl.textContent = data.row_count;
    uploadHint.textContent = "Dataset ingested.";
    renderPreview(data.preview || []);
    renderColumns(cachedColumns);
    selectionHint.textContent = defaultSelectionMessage;
    resultNote.textContent = defaultResultMessage;
    renderMetrics(null);
    renderFeatureTable([]);
    renderProbabilityTable([]);
  } catch (err) {
    backendAvailable = false;
    activateDemo("API not reachable; staying in demo mode. Start the backend to ingest CSVs.");
  }
});

refreshColumnsBtn.addEventListener("click", async () => {
  if (!datasetId) {
    uploadHint.textContent = "Upload a dataset first.";
    return;
  }
  if (demoMode) {
    renderColumns(cachedColumns);
    setSelections(demoDataset.target, demoDataset.selectedFeatures);
    uploadHint.textContent = "Demo columns refreshed.";
    selectionHint.textContent = defaultSelectionMessage;
    currentFieldDescriptions = fieldDescriptions;
    return;
  }
  try {
    const res = await fetch(`/api/datasets/${datasetId}/columns`);
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Unable to load columns.");
    }
    const data = await res.json();
    cachedColumns = normalizeColumns(data.columns);
    rowCountEl.textContent = data.row_count;
    renderColumns(cachedColumns);
    selectionHint.textContent = defaultSelectionMessage;
    currentFieldDescriptions = {};
    renderProbabilityTable([]);
  } catch (err) {
    backendAvailable = false;
    activateDemo("API not reachable; staying in demo mode.");
  }
});

trainForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const target = document.querySelector('input[name="target"]:checked');
  const features = Array.from(document.querySelectorAll('input[name="features"]:checked')).map(
    (el) => el.value
  );

  if (!target) {
    selectionHint.textContent = "Pick a target column.";
    return;
  }
  if (!features.length) {
    selectionHint.textContent = "Pick at least one feature.";
    return;
  }

  if (demoMode || !backendAvailable) {
    if (!backendAvailable) {
      activateDemo("Backend not running; showing demo outputs.");
    }
    renderMetrics(demoDataset.metrics);
    renderFeatureTable(demoDataset.feature_importance);
    renderProbabilityTable(demoDataset.probabilities);
    resultNote.textContent = `${demoDataset.narrative} (demo output)`;
    return;
  }

  if (!datasetId) {
    uploadHint.textContent = "Upload data before training.";
    return;
  }

  const payload = {
    target: target.value,
    features,
    test_size: parseFloat(trainForm.test_size.value),
    random_state: 42,
    class_weight: trainForm.class_weight.value || null,
    max_iter: parseInt(trainForm.max_iter.value, 10),
  };

  selectionHint.textContent = "Ready to train.";
  resultNote.textContent = "Training…";
  try {
    const res = await fetch(`/api/datasets/${datasetId}/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Training failed.");
    }
    const data = await res.json();
    renderMetrics(data.metrics);
    renderFeatureTable(data.feature_importance);
    renderProbabilityTable(data.probabilities || []);
    resultNote.textContent = `Trained on ${data.n_train} train / ${data.n_test} test rows. Coefficients show direction; p-values show statistical evidence; R shows linear relationship strength.`;
    selectionHint.textContent = "Trained. Adjust selections or hyperparameters to iterate.";
  } catch (err) {
    backendAvailable = false;
    activateDemo("API not reachable; showing demo outputs.");
    resultNote.textContent = "Training failed on API; showing demo outputs.";
  }
});

function renderPreview(rows) {
  if (!rows || !rows.length) {
    previewTable.textContent = "No rows available.";
    return;
  }
  const table = document.createElement("table");
  const header = document.createElement("tr");
  Object.keys(rows[0]).forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col;
    header.appendChild(th);
  });
  table.appendChild(header);

  rows.forEach((row) => {
    const tr = document.createElement("tr");
    Object.entries(row).forEach(([key, val]) => {
      const td = document.createElement("td");
      td.textContent = val ?? "";
      if (currentFieldDescriptions[key]) {
        td.title = `${currentFieldDescriptions[key]} Value: ${val ?? ""}. Hover for meaning.`;
      }
      tr.appendChild(td);
    });
    table.appendChild(tr);
  });
  previewTable.innerHTML = "";
  previewTable.appendChild(table);
}

function renderColumns(columns) {
  if (!columns || !columns.length) {
    columnTable.textContent = "No columns detected.";
    return;
  }
  const container = document.createElement("div");
  container.className = "column-cards";

  columns.forEach((col) => {
    const card = document.createElement("div");
    card.className = "column-card";

    const titleRow = document.createElement("div");
    titleRow.className = "title-row";
    const nameEl = document.createElement("h4");
    nameEl.textContent = col.name || col;
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = col.dtype || "—";
    titleRow.append(nameEl, chip);

    const description = document.createElement("div");
    description.className = "description";
    description.textContent =
      currentFieldDescriptions[col.name] || "Select as target or feature to include it in the model.";
    card.title = description.textContent;
    nameEl.title = description.textContent;

    const selectRow = document.createElement("div");
    selectRow.className = "select-row";
    const targetBlock = document.createElement("div");
    targetBlock.className = "select-block";
    const targetTitle = document.createElement("div");
    targetTitle.className = "select-title";
    targetTitle.textContent = "Target (what we predict)";
    const targetHelp = document.createElement("div");
    targetHelp.className = "select-help";
    targetHelp.textContent = "Binary outcome column (1 = churned, 0 = retained). Only one.";
    const targetLabel = document.createElement("label");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "target";
    radio.value = col.name || col;
    radio.setAttribute("aria-label", `Set ${col.name || col} as target`);
    targetLabel.append(radio);
    targetBlock.append(targetTitle, targetHelp, targetLabel);

    const featureBlock = document.createElement("div");
    featureBlock.className = "select-block";
    const featureTitle = document.createElement("div");
    featureTitle.className = "select-title";
    featureTitle.textContent = "Features (signals we use)";
    const featureHelp = document.createElement("div");
    featureHelp.className = "select-help";
    featureHelp.textContent = "Inputs the model uses to predict churn. Pick as many as you want.";
    const featureLabel = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.name = "features";
    checkbox.value = col.name || col;
    checkbox.setAttribute("aria-label", `Use ${col.name || col} as feature`);
    featureLabel.append(checkbox);
    featureBlock.append(featureTitle, featureHelp, featureLabel);

    selectRow.append(targetBlock, featureBlock);

    card.append(titleRow, description, selectRow);
    container.appendChild(card);
  });

  columnTable.innerHTML = "";
  columnTable.appendChild(container);
}

function renderMetrics(metrics) {
  Object.entries(metricEls).forEach(([key, el]) => {
    el.textContent = "—";
    el.title = metricDescriptions[key] || "";
  });
  if (!metrics) return;
  Object.entries(metrics).forEach(([key, val]) => {
    const el = metricEls[key];
    if (el) {
      el.textContent = typeof val === "number" ? val.toFixed(3) : val;
    }
  });
}

function renderFeatureTable(rows) {
  if (!rows || !rows.length) {
    featureTable.textContent = "Train a model to see drivers.";
    return;
  }
  const table = document.createElement("table");
  const header = document.createElement("tr");
  ["Feature", "Coefficient (log-odds)", "p-value", "R", "Interpretation"].forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col;
    header.appendChild(th);
  });
  table.appendChild(header);

  rows.forEach((row) => {
    const tr = document.createElement("tr");
    const nameCell = document.createElement("td");
    nameCell.textContent = formatFeatureName(row.feature || row.raw_feature);
    const coefCell = document.createElement("td");
    coefCell.textContent = isNumber(row.coefficient) ? formatNumber(row.coefficient) : "—";
    if (row.interpretation) {
      coefCell.title = row.interpretation;
      nameCell.title = row.interpretation;
    }
    const pCell = document.createElement("td");
    pCell.append(formatPValue(row.p_value));
    const pLabel = significanceLabel(row.p_value);
    if (pLabel) {
      const sub = document.createElement("div");
      sub.className = "subtext";
      sub.textContent = pLabel;
      pCell.appendChild(sub);
    }
    const rCell = document.createElement("td");
    rCell.textContent = isNumber(row.r_value) ? row.r_value.toFixed(3) : "—";
    if (isNumber(row.r_value)) {
      rCell.title = "Correlation between this feature and churn (point-biserial).";
    }
    const interpCell = document.createElement("td");
    interpCell.textContent = row.interpretation || "—";
    tr.append(nameCell, coefCell, pCell, rCell, interpCell);
    table.appendChild(tr);
  });
  featureTable.innerHTML = "";
  featureTable.appendChild(table);
}

function setSelections(target, features = []) {
  if (target) {
    const targetInput = document.querySelector(`input[name="target"][value="${target}"]`);
    if (targetInput) targetInput.checked = true;
  }
  if (features.length) {
    features.forEach((feat) => {
      const featureInput = document.querySelector(`input[name="features"][value="${feat}"]`);
      if (featureInput) featureInput.checked = true;
    });
  }
}

function isNumber(val) {
  return typeof val === "number" && Number.isFinite(val);
}

function formatNumber(val) {
  return val > 0 ? `+${val.toFixed(3)}` : val.toFixed(3);
}

function formatPValue(p) {
  if (!isNumber(p)) return "—";
  if (p < 0.001) return "<0.001";
  return p.toFixed(3);
}

function normalizeColumns(cols) {
  if (!cols) return [];
  if (Array.isArray(cols) && cols.length && typeof cols[0] === "string") {
    return cols.map((name) => ({ name, dtype: "unknown" }));
  }
  return cols.map((c) => ({ name: c.name || c, dtype: c.dtype || "unknown" }));
}

function significanceLabel(p) {
  if (!isNumber(p)) return "";
  if (p < 0.001) return "Very strong evidence";
  if (p < 0.01) return "Strong evidence";
  if (p < 0.05) return "Moderate evidence";
  if (p < 0.1) return "Weak evidence";
  return "Not statistically significant";
}

function formatFeatureName(name) {
  if (!name) return "—";
  if (name.startsWith("num__")) return name.split("__", 1)[1];
  if (name.startsWith("cat__")) {
    const suffix = name.split("__", 1)[1];
    const [base, ...rest] = suffix.split("_");
    const level = rest.join("_");
    if (base && level) return `${base} = ${level}`;
  }
  return name;
}

function renderProbabilityTable(points = []) {
  if (!probabilityTable) return;
  if (!points || !points.length) {
    probabilityTable.textContent = "Train a model to see predicted vs actual.";
    return;
  }
  const top = [...points]
    .sort((a, b) => b.probability - a.probability)
    .slice(0, 30);
  const table = document.createElement("table");
  const header = document.createElement("tr");
  ["Member #", "Predicted churn %", "Actual"].forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col;
    header.appendChild(th);
  });
  table.appendChild(header);

  top.forEach((row, idx) => {
    const tr = document.createElement("tr");
    const idCell = document.createElement("td");
    idCell.textContent = row.index ?? idx;
    const probCell = document.createElement("td");
    probCell.textContent = `${(row.probability * 100).toFixed(1)}%`;
    const actualCell = document.createElement("td");
    actualCell.textContent = row.actual === 1 ? "Churned" : "Retained";
    actualCell.className = row.actual === 1 ? "negative" : "positive";
    tr.append(idCell, probCell, actualCell);
    table.appendChild(tr);
  });
  probabilityTable.innerHTML = "";
  probabilityTable.appendChild(table);
}

// Default to demo mode so npm run dev works without the Python API running.
activateDemo("Demo ready. Start the backend only if you need live training.");
