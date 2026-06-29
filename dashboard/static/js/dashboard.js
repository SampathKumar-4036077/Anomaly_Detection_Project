/* =============================================================
   dashboard.js  —  Anomaly Detection Dashboard logic
   Chart.js 4 · Fetch API · Server-Sent Events
============================================================= */

// ── Chart instances (kept so we can update them later) ────────
let trendChart   = null;
let shapChart    = null;
let compareChart = null;
let gaugeCtx     = null;

// ── Simulation state ──────────────────────────────────────────
let simSource    = null;   // EventSource object
let simRunning   = false;

// ── Chart.js global defaults ──────────────────────────────────
Chart.defaults.color          = '#8b949e';
Chart.defaults.borderColor    = '#30363d';
Chart.defaults.font.family    = 'Inter, system-ui, sans-serif';
Chart.defaults.font.size      = 12;

// ═══════════════════════════════════════════════════════════════
//  GAUGE — drawn on <canvas> as a semicircle arc
// ═══════════════════════════════════════════════════════════════
function drawGauge(score) {
  const canvas = document.getElementById('gaugeCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const cx = W / 2, cy = H - 18, r = Math.min(W, H * 2) / 2 - 12;

  // Background arc
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, 0, false);
  ctx.lineWidth = 18;
  ctx.strokeStyle = '#1e293b';
  ctx.lineCap = 'round';
  ctx.stroke();

  // Score arc
  const ratio   = Math.max(0, Math.min(score, 100)) / 100;
  const endAngle = Math.PI + ratio * Math.PI;
  const color    = gaugeColor(score);

  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, endAngle, false);
  ctx.lineWidth = 18;
  ctx.strokeStyle = color;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Zone labels
  ctx.fillStyle = '#22c55e';
  ctx.font = 'bold 10px Inter';
  ctx.textAlign = 'left';
  ctx.fillText('NORMAL', 8, cy + 4);

  ctx.fillStyle = '#ef4444';
  ctx.textAlign = 'right';
  ctx.fillText('CRITICAL', W - 8, cy + 4);

  // Update number
  const numEl = document.getElementById('gaugeNumber');
  if (numEl) {
    numEl.textContent = isNaN(score) ? '—' : Math.round(score);
    numEl.style.color = color;
  }
}

function gaugeColor(score) {
  if (score >= 70) return '#ef4444';
  if (score >= 40) return '#f59e0b';
  return '#22c55e';
}

// ═══════════════════════════════════════════════════════════════
//  STATUS BADGE
// ═══════════════════════════════════════════════════════════════
function updateBadge(score) {
  const el = document.getElementById('statusBadge');
  if (!el || isNaN(score)) return;
  if (score >= 70) {
    el.className = 'badge badge-critical';
    el.textContent = '🔴 CRITICAL';
  } else if (score >= 40) {
    el.className = 'badge badge-warning';
    el.textContent = '🟡 WARNING';
  } else {
    el.className = 'badge badge-normal';
    el.textContent = '🟢 NORMAL';
  }
}

// ═══════════════════════════════════════════════════════════════
//  PIPELINE — Run via form
// ═══════════════════════════════════════════════════════════════
async function runPipeline() {
  const window_size = parseInt(document.getElementById('windowSize').value);
  const epochs      = parseInt(document.getElementById('epochs').value);
  const batch_size  = parseInt(document.getElementById('batchSize').value) || 64;
  const model       = document.getElementById('modelChoice').value;


  const errEl = document.getElementById('runError');
  errEl.classList.add('hidden');

  if (!window_size || window_size < 1) { showError(errEl, 'Please enter a valid Window Size.'); return; }
  if (!epochs      || epochs < 1)      { showError(errEl, 'Please enter a valid number of Epochs.'); return; }

  // UI: disable run button, show progress
  const btn = document.getElementById('btnRun');
  btn.disabled = true;
  document.getElementById('progressWrap').classList.remove('hidden');

  // Show pipeline status pill
  const modelLabel = model === 'both' ? 'Both Models' : model === 'A' ? 'Model A' : 'Model B';
  setPillState('running', `● Training ${modelLabel}…`);

  try {
    const res  = await fetch('/api/run', {
      method : 'POST',
      headers: {'Content-Type': 'application/json'},
      body   : JSON.stringify({ window: window_size, epochs, batch_size, model }),
    });
    const data = await res.json();
    if (!res.ok) { showError(errEl, data.error || 'Server error.'); btn.disabled = false; return; }

    // Poll status until done
    pollStatus(btn);

  } catch (err) {
    showError(errEl, 'Could not reach server: ' + err.message);
    btn.disabled = false;
    setPillState('idle', '● Idle');
  }
}

function pollStatus(btn) {
  const labelEl = document.getElementById('progressLabel');
  const fillEl  = document.getElementById('progressFill');
  const steps   = ['Training models…', 'Detecting anomalies…', 'Done'];

  const interval = setInterval(async () => {
    try {
      const res  = await fetch('/api/status');
      const data = await res.json();

      labelEl.textContent = data.step || '…';

      // Fake fill progress for visual feedback
      const pct = steps.indexOf(data.step);
      if (pct >= 0) fillEl.style.width = Math.min(90, (pct + 1) * 25) + '%';

      if (data.done) {
        clearInterval(interval);
        fillEl.style.width = '100%';
        labelEl.textContent = '✅ Done!';
        btn.disabled        = false;
        setPillState('done', '● Done');
        // Auto-load results
        setTimeout(() => { loadResults(); loadCompare(); }, 800);
      }

      if (data.error) {
        clearInterval(interval);
        showError(document.getElementById('runError'), data.error);
        btn.disabled = false;
        setPillState('error', '● Error');
      }
    } catch (_) {}
  }, 1500);
}

// ═══════════════════════════════════════════════════════════════
//  RESULTS — trend chart + gauge
// ═══════════════════════════════════════════════════════════════
async function loadResults() {
  try {
    const res  = await fetch('/api/results');
    if (!res.ok) return;
    const data = await res.json();

    drawGauge(data.latest_score);
    updateBadge(data.latest_score);

    document.getElementById('topFeature').textContent  = data.top_feature  || '—';
    document.getElementById('totalRows').textContent   = data.total_rows   || '—';

    buildTrendChart(data.indices, data.scores_a);

  } catch (_) {}
}

function buildTrendChart(labels, scores) {
  const ctx = document.getElementById('trendChart').getContext('2d');

  if (trendChart) { trendChart.destroy(); }

  trendChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label      : 'Anomaly Score (Model A)',
        data       : scores,
        borderColor: '#3b82f6',
        backgroundColor: 'rgba(59,130,246,0.08)',
        borderWidth: 1.5,
        pointRadius: 0,
        fill       : true,
        tension    : 0.2,
      }],
    },
    options: {
      animation  : { duration: 400 },
      responsive : true,
      plugins    : { legend: { display: false } },
      scales: {
        x: { display: false },
        y: {
          min: 0, max: 100,
          grid: { color: '#1e293b' },
          ticks: { stepSize: 25 },
        },
      },
    },
  });

  // Add colored horizontal bands as a plugin
  const bandsPlugin = {
    id: 'bands',
    beforeDraw(chart) {
      const { ctx, chartArea: {top, bottom, left, right}, scales: {y} } = chart;
      const zones = [
        { from: 0,  to: 40,  color: 'rgba(34,197,94,.06)'  },
        { from: 40, to: 70,  color: 'rgba(245,158,11,.06)' },
        { from: 70, to: 100, color: 'rgba(239,68,68,.09)'  },
      ];
      zones.forEach(z => {
        ctx.fillStyle = z.color;
        ctx.fillRect(left, y.getPixelForValue(z.to), right - left, y.getPixelForValue(z.from) - y.getPixelForValue(z.to));
      });
    },
  };
  trendChart.options.plugins.bands = {};
  Chart.register(bandsPlugin);
  trendChart.update();
}

// ═══════════════════════════════════════════════════════════════
//  SHAP
// ═══════════════════════════════════════════════════════════════
async function loadShap() {
  const index  = parseInt(document.getElementById('shapIndex').value) || 100;
  const errEl  = document.getElementById('shapError');

  errEl.classList.add('hidden');

  try {
    const res  = await fetch(`/api/shap?index=${index}`);
    const data = await res.json();

    if (data.error) { showError(errEl, data.error); return; }

    const labels = data.map(d => d.feature);
    const values = data.map(d => (d.shap * 100).toFixed(2));
    const colors = values.map(v => v > 10 ? 'rgba(239,68,68,.7)' : v > 5 ? 'rgba(245,158,11,.7)' : 'rgba(59,130,246,.7)');

    const ctx = document.getElementById('shapChart').getContext('2d');
    if (shapChart) shapChart.destroy();

    shapChart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label          : 'SHAP Contribution (%)',
          data           : values,
          backgroundColor: colors,
          borderRadius   : 5,
        }],
      },
      options: {
        indexAxis : 'y',
        responsive: true,
        plugins   : { legend: { display: false },
          tooltip: { callbacks: { label: ctx => ` ${ctx.parsed.x}%` } }
        },
        scales: {
          x: { grid: { color: '#1e293b' }, ticks: { callback: v => v + '%' } },
          y: { grid: { display: false } },
        },
      },
    });
  } catch (err) {
    showError(errEl, 'SHAP computation error: ' + err.message);
  }
}

// ═══════════════════════════════════════════════════════════════
//  MODEL COMPARISON
// ═══════════════════════════════════════════════════════════════
async function loadCompare() {
  try {
    const res  = await fetch('/api/compare');
    if (!res.ok) return;
    const data = await res.json();

    const ctx = document.getElementById('compareChart').getContext('2d');
    if (compareChart) compareChart.destroy();

    compareChart = new Chart(ctx, {
      type: 'line',
      data: {
        labels: data.indices,
        datasets: [
          {
            label          : 'Model A — Deep MLP',
            data           : data.model_a,
            borderColor    : '#3b82f6',
            backgroundColor: 'rgba(59,130,246,.06)',
            borderWidth    : 2,
            pointRadius    : 0,
            fill           : false,
            tension        : 0.2,
          },
          {
            label          : 'Model B — Shallow MLP',
            data           : data.model_b,
            borderColor    : '#f59e0b',
            backgroundColor: 'rgba(245,158,11,.06)',
            borderWidth    : 2,
            pointRadius    : 0,
            fill           : false,
            tension        : 0.2,
            borderDash     : [6, 3],
          },
        ],
      },
      options: {
        responsive: true,
        animation : { duration: 500 },
        plugins: {
          legend: {
            display: true,
            labels : { usePointStyle: true, pointStyle: 'circle', padding: 20 },
          },
        },
        scales: {
          x: { display: false },
          y: { min: 0, max: 100, grid: { color: '#1e293b' }, ticks: { stepSize: 25 } },
        },
      },
    });
  } catch (_) {}
}

// ═══════════════════════════════════════════════════════════════
//  REAL-TIME SIMULATION (SSE)
// ═══════════════════════════════════════════════════════════════
function toggleSimulation() {
  const btn = document.getElementById('btnSim');
  if (simRunning) {
    stopSimulation();
    btn.textContent = '▶ Start Real-Time Simulation';
    btn.classList.remove('active');
  } else {
    startSimulation();
    btn.textContent = '⏹ Stop Simulation';
    btn.classList.add('active');
  }
}

function startSimulation() {
  simSource  = new EventSource('/api/simulate');
  simRunning = true;

  simSource.onmessage = (event) => {
    try {
      const d = JSON.parse(event.data);
      if (d.error) { stopSimulation(); return; }

      const score = d.score_a;
      drawGauge(score);
      updateBadge(score);
      document.getElementById('topFeature').textContent = d.top_feature || '—';

      // Append to trend chart
      if (trendChart) {
        trendChart.data.labels.push(trendChart.data.labels.length);
        trendChart.data.datasets[0].data.push(score);
        // Keep only last 500 points
        if (trendChart.data.labels.length > 500) {
          trendChart.data.labels.shift();
          trendChart.data.datasets[0].data.shift();
        }
        trendChart.update('none');
      }
    } catch (_) {}
  };

  simSource.onerror = () => { stopSimulation(); };
}

function stopSimulation() {
  if (simSource) { simSource.close(); simSource = null; }
  simRunning = false;
}

// ═══════════════════════════════════════════════════════════════
//  HELPERS
// ═══════════════════════════════════════════════════════════════
function setPillState(state, text) {
  const pill = document.getElementById('pipelineStatus');
  pill.className = `status-pill ${state}`;
  pill.textContent = text;
}

function showError(el, msg) {
  el.textContent = '⚠ ' + msg;
  el.classList.remove('hidden');
}

// ── Init: draw empty gauge on load ────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  drawGauge(0);
});
