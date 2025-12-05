// main.js

let forecastChart = null;

async function fetchJSON(path) {
  const res = await fetch(path);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Server error ${res.status}: ${txt}`);
  }
  return res.json();
}

function setImageSrc(imgEl, url) {
  imgEl.src = url + "&_=" + Date.now();
  imgEl.style.display = 'block';
  document.getElementById('acfPlaceholder').style.display = 'none';
}

async function populateCountries() {
  const sel = document.getElementById("countrySelect");
  try {
    const countries = await fetchJSON("/api/countries");
    sel.innerHTML = "";

    // Add default option
    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = "Select a country...";
    defaultOpt.disabled = true;
    defaultOpt.selected = true;
    sel.appendChild(defaultOpt);

    for (const c of countries) {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      sel.appendChild(opt);
    }
  } catch (e) {
    console.error("Failed to populate countries:", e);
    sel.innerHTML = "<option>Error loading countries</option>";
  }
}

function renderStats(result) {
  const statsDiv = document.getElementById("summaryStats");
  const r = result.result;
  const lastYear = r.history_years[r.history_years.length - 1];
  const lastValue = r.history_values[r.history_values.length - 1];
  const forecastEndYear = r.forecast_years[r.forecast_years.length - 1];
  const forecastEndValue = r.forecast_values[r.forecast_values.length - 1];

  const change = ((forecastEndValue - lastValue) / lastValue) * 100;
  const changeClass = change > 0 ? "text-red-600" : "text-green-600";
  const changeIcon = change > 0 ? "↑" : "↓";

  statsDiv.innerHTML = `
    <div class="bg-white rounded-xl shadow-sm border border-gray-100 p-6">
      <div class="text-sm font-medium text-gray-500">Latest Historical Data (${lastYear})</div>
      <div class="mt-2 text-3xl font-bold text-gray-900">${lastValue.toLocaleString(undefined, { maximumFractionDigits: 0 })} <span class="text-sm font-normal text-gray-500">kt</span></div>
    </div>
    <div class="bg-white rounded-xl shadow-sm border border-gray-100 p-6">
      <div class="text-sm font-medium text-gray-500">Forecasted (${forecastEndYear})</div>
      <div class="mt-2 text-3xl font-bold text-gray-900">${forecastEndValue.toLocaleString(undefined, { maximumFractionDigits: 0 })} <span class="text-sm font-normal text-gray-500">kt</span></div>
    </div>
    <div class="bg-white rounded-xl shadow-sm border border-gray-100 p-6">
      <div class="text-sm font-medium text-gray-500">Projected Change</div>
      <div class="mt-2 text-3xl font-bold ${changeClass}">${changeIcon} ${Math.abs(change).toFixed(1)}%</div>
      <div class="text-xs text-gray-400 mt-1">Over ${r.forecast_years.length} years</div>
    </div>
  `;
}

function renderMetricsTable(metrics) {
  const tbody = document.getElementById("metricsTableBody");
  tbody.innerHTML = "";

  metrics.forEach(m => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="px-4 py-4 whitespace-nowrap text-sm font-medium text-gray-900">${m.model}</td>
      <td class="px-4 py-4 whitespace-nowrap text-sm text-right text-gray-500">${m.mae ? m.mae.toFixed(2) : "N/A"}</td>
      <td class="px-4 py-4 whitespace-nowrap text-sm text-right text-gray-500">${m.rmse ? m.rmse.toFixed(2) : "N/A"}</td>
      <td class="px-4 py-4 whitespace-nowrap text-sm text-right text-gray-500">${m.mape ? m.mape.toFixed(2) : "N/A"}%</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderDatasetSummary(summary) {
  const div = document.getElementById("datasetSummary");
  const topCountries = summary.top_countries.slice(0, 5).map(c => `${c.area} (${(c.total_emission / 1000000).toFixed(1)}M)`).join(", ");
  const shape = summary.dataset_overview.shape;

  div.innerHTML = `
    <p class="mb-2"><strong>Dataset Size:</strong> ${shape.rows} rows, ${shape.cols} columns</p>
    <p><strong>Top Emitters (All Time):</strong> ${topCountries}</p>
  `;
}

function updateChart(result) {
  const ctx = document.getElementById('forecastChart').getContext('2d');
  const r = result.result;

  const labels = [...r.history_years, ...r.forecast_years];
  const historyData = [...r.history_values, ...Array(r.forecast_years.length).fill(null)];
  // Connect the last historical point to the first forecast point for continuity
  const forecastData = [...Array(r.history_years.length - 1).fill(null), r.history_values[r.history_values.length - 1], ...r.forecast_values];

  if (forecastChart) {
    forecastChart.destroy();
  }

  forecastChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'Historical Data',
          data: historyData,
          borderColor: '#2563eb', // blue-600
          backgroundColor: 'rgba(37, 99, 235, 0.1)',
          borderWidth: 2,
          pointRadius: 3,
          pointHoverRadius: 5,
          fill: true,
          tension: 0.1
        },
        {
          label: 'Forecast',
          data: forecastData,
          borderColor: '#dc2626', // red-600
          backgroundColor: 'rgba(220, 38, 38, 0.1)',
          borderWidth: 2,
          borderDash: [5, 5],
          pointRadius: 3,
          pointHoverRadius: 5,
          fill: false,
          tension: 0.1
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: {
          position: 'top',
        },
        tooltip: {
          callbacks: {
            label: function (context) {
              let label = context.dataset.label || '';
              if (label) {
                label += ': ';
              }
              if (context.parsed.y !== null) {
                label += context.parsed.y.toLocaleString(undefined, { maximumFractionDigits: 2 }) + ' kt';
              }
              return label;
            }
          }
        }
      },
      scales: {
        y: {
          beginAtZero: false,
          title: {
            display: true,
            text: 'Total Emissions (kt)'
          },
          grid: {
            color: '#f3f4f6'
          }
        },
        x: {
          grid: {
            display: false
          }
        }
      }
    }
  });
}

document.getElementById("go").addEventListener("click", async () => {
  const countrySelect = document.getElementById("countrySelect");
  const country = countrySelect.value;
  const horizon = document.getElementById("horizon").value || 10;

  if (!country) {
    alert("Please select a country first.");
    return;
  }

  // UI Loading State
  const btn = document.getElementById("go");
  const btnText = document.getElementById("btnText");
  const btnSpinner = document.getElementById("btnSpinner");
  const dashboard = document.getElementById("dashboardContent");

  btn.disabled = true;
  btn.classList.add("opacity-75", "cursor-not-allowed");
  btnText.textContent = "Processing...";
  btnSpinner.classList.remove("hidden");

  const apiUrl = `/api/forecast?country=${encodeURIComponent(country)}&horizon=${encodeURIComponent(horizon)}`;

  try {
    const payload = await fetchJSON(apiUrl);

    // Show Dashboard
    dashboard.classList.remove("hidden");

    // Update Best Model Badge
    const bestModel = payload.result.best_model;
    const badge = document.getElementById("bestModelBadge");
    const badgeName = document.getElementById("bestModelName");
    if (bestModel) {
      badgeName.textContent = bestModel;
      badge.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
    }

    // Render Components
    renderStats(payload);
    updateChart(payload);
    renderMetricsTable(payload.result.metrics);
    renderDatasetSummary(payload.summary);

    // Update ACF Plot
    const acfUrl = `/plot/acf_pacf.png?country=${encodeURIComponent(country)}`;
    setImageSrc(document.getElementById("acfPlot"), acfUrl);

  } catch (err) {
    console.error(err);
    alert("Failed to fetch forecast: " + err.message);
  } finally {
    // Reset UI State
    btn.disabled = false;
    btn.classList.remove("opacity-75", "cursor-not-allowed");
    btnText.textContent = "Generate Forecast";
    btnSpinner.classList.add("hidden");
  }
});

// Initial population
populateCountries();
