/* global Chart */

const form = document.getElementById("sim-form");
const logBox = document.getElementById("log-box");
const estimateEl = document.getElementById("estimate");
const runMeta = document.getElementById("run-meta");
const quotaBar = document.getElementById("quota-bar");
const btnStart = document.getElementById("btn-start");

let sentimentChart;
let shiftChart;

function logLine(msg) {
  logBox.textContent += msg + "\n";
  logBox.scrollTop = logBox.scrollHeight;
}

async function refreshEstimate() {
  const fd = new FormData(form);
  const n = fd.get("n_agents");
  const r = fd.get("num_rounds");
  const m = fd.get("mode");
  const res = await fetch(`/api/estimate?n_agents=${n}&num_rounds=${r}&mode=${m}`);
  const j = await res.json();
  estimateEl.textContent = `Perkiraan panggilan Gemini: sim=${j.simulation_requests}, sentimen=${j.sentiment_requests}, total=${j.total_requests}`;
}

["n_agents", "num_rounds", "mode"].forEach((name) => {
  form.elements[name].addEventListener("change", refreshEstimate);
});
refreshEstimate();

function ensureCharts() {
  const sctx = document.getElementById("chart-sentiment").getContext("2d");
  const xctx = document.getElementById("chart-shift").getContext("2d");
  if (!sentimentChart) {
    sentimentChart = new Chart(sctx, {
      type: "doughnut",
      data: {
        labels: ["positif", "negatif", "netral"],
        datasets: [
          {
            data: [0, 0, 0],
            backgroundColor: ["#2e7d32", "#c62828", "#757575"],
          },
        ],
      },
      options: { plugins: { title: { display: true, text: "Distribusi sentimen (LLM)" } } },
    });
  }
  if (!shiftChart) {
    shiftChart = new Chart(xctx, {
      type: "bar",
      data: {
        labels: ["berubah", "tetap"],
        datasets: [
          {
            label: "pergeseran opini (label LLM)",
            data: [0, 0],
            backgroundColor: ["#6a1b9a", "#455a64"],
          },
        ],
      },
      options: { plugins: { title: { display: true, text: "Opinion shift (sebelum vs sesudah)" } } },
    });
  }
}

function updateChartsFromAnalysis(analysis) {
  if (!analysis) return;
  ensureCharts();
  const d = analysis.sentiment_distribution_percent || {};
  sentimentChart.data.datasets[0].data = [
    d.positif || 0,
    d.negatif || 0,
    d.netral || 0,
  ];
  sentimentChart.update();
  const rows = analysis.opinion_shift || [];
  const changed = rows.filter((r) => r.berubah).length;
  const same = rows.length - changed;
  shiftChart.data.datasets[0].data = [changed, same];
  shiftChart.update();
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  btnStart.disabled = true;
  logBox.textContent = "";
  ensureCharts();

  const body = {
    policy: form.policy.value,
    n_agents: Number(form.n_agents.value),
    num_rounds: Number(form.num_rounds.value),
    mode: form.mode.value,
    seed: form.seed.value,
    temperature: Number(form.temperature.value),
  };

  const res = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const start = await res.json();
  if (!res.ok) {
    logLine("Gagal mulai: " + JSON.stringify(start));
    btnStart.disabled = false;
    return;
  }
  const runId = start.run_id;
  runMeta.innerHTML = `Run ID: <code>${runId}</code> — <a href="/api/runs/${runId}/export.zip">unduh ZIP ekspor</a>`;
  logLine("Streaming…");

  const es = new EventSource(`/api/runs/${runId}/stream`);
  es.onmessage = (ev) => {
    let data;
    try {
      data = JSON.parse(ev.data);
    } catch {
      return;
    }
    if (data.type === "round_message") {
      const m = data.message;
      logLine(`[r${m.round} ${m.persona_id}] ${m.pesan}`);
    } else if (data.type === "initial_response") {
      (data.items || []).forEach((it) => {
        logLine(`[awal ${it.persona_id}] ${it.ringkasan}`);
      });
    } else if (data.type === "persona_ready") {
      logLine(`Persona siap: ${(data.personas || []).length}`);
    } else if (data.type === "analysis_update" && data.analysis) {
      updateChartsFromAnalysis(data.analysis);
      const div = data.analysis.diversity || {};
      const agr = (data.analysis.agreement || {}).pairwise_agreement;
      logLine(
        `Analisis: kesepakatan pasangan=${agr}, entropi sentimen=${div.entropy_sentiment}, diversitas leksikal=${div.lexical_unique_ratio}`,
      );
    } else if (data.type === "quota_tick") {
      const q = data.quota || {};
      quotaBar.textContent = `Kuota: RPD ${q.rpd_used ?? "?"}/${q.rpd_limit ?? "?"}, RPM window: ${q.calls_in_last_minute ?? "?"}/${q.rpm_limit ?? "?"}`;
    } else if (data.type === "warning") {
      logLine("Peringatan: " + JSON.stringify(data));
    } else if (data.type === "error") {
      logLine("Error: " + (data.error || JSON.stringify(data)));
    } else if (data.type === "done") {
      logLine("Selesai: " + data.status);
      es.close();
      btnStart.disabled = false;
    }
  };
  es.onerror = () => {
    logLine("SSE terputus");
    es.close();
    btnStart.disabled = false;
  };
});
