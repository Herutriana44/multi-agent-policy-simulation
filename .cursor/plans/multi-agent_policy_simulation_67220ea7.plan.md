---
name: Multi-Agent Policy Simulation
overview: Membangun aplikasi Flask berbasis Python yang menjalankan pipeline multi-agent (Gemini, persona bervariasi) untuk simulasi respons kebijakan, debat berantai, analisis (distribusi sentimen via LLM/Gemini, pergeseran opini, diversitas, stabilitas, tingkat kesepakatan), pembatasan RPM/RPD terpusat, serta streaming live + ekspor log untuk penelitian.
todos:
  - id: scaffold-flask
    content: Scaffold Flask app, config (env), runs directory layout, research JSONL logger
    status: in_progress
  - id: rate-limit-gemini
    content: Implement global RPM/RPD limiter + Gemini client wrapper with structured JSON
    status: pending
  - id: persona-pipeline
    content: Persona generator agent + Pydantic validation + persist personas.json
    status: pending
  - id: simulation-sse
    content: Policy input, initial responses, interaction loop (batch + sequential), SSE live stream
    status: pending
  - id: todo-1776222766484-3al72j7wi
    content: LLM sentiment batches, shift/diversity/agreement metrics, live charts, ZIP export + run index
    status: pending
isProject: false
---

# Rencana: Pipeline simulasi multi-agent + Flask (live + analisis + kuota)

## Konteks

- Folder proyek saat ini **kosong**; implementasi dimulai dari nol.
- Model yang Anda sebut (`gemini-3.0-flash-lite-preview`) akan di-set lewat konfigurasi. Di dokumentasi Google AI per Maret 2026, model Flash-Lite serupa yang tercantum adalah `[gemini-3.1-flash-lite-preview](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite-preview)`. Default kode: gunakan env `GEMINI_MODEL` agar bisa mengikuti string resmi akun Anda tanpa mengunci ke nama yang mungkin berubah.

## Arsitektur tinggi

```mermaid
flowchart TB
  subgraph ui [Flask_UI]
    Web[HTML_JS_Charts]
    SSE[SSE_stream]
  end
  subgraph core [Simulation_Core]
    PG[PersonaGenerator]
    PI[PolicyInput]
    SA[SimulationOrchestrator]
    IL[InteractionLoop]
    AL[AnalysisLayer]
  end
  subgraph infra [Infra]
    RL[RateLimiter_RPM_RPD]
    LOG[ResearchLogger]
    GEM[Gemini_Client]
  end
  Web --> PI
  PI --> PG
  PG --> SA
  SA --> IL
  IL --> GEM
  GEM --> RL
  IL --> AL
  AL --> GEM
  SA --> LOG
  IL --> LOG
  AL --> LOG
  LOG --> SSE
  SSE --> Web
```



## Struktur modul (usulan)


| Area                          | Isi                                                                                                                                                                                                                                             |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app.py`                      | Factory Flask, blueprint, registrasi SSE                                                                                                                                                                                                        |
| `config.py`                   | Env: `GEMINI_API_KEY`, `GEMINI_MODEL`, `RPM_LIMIT=8`, `RPD_LIMIT=400`, path `DATA_DIR` / `RUNS_DIR`                                                                                                                                             |
| `services/gemini_client.py`   | Wrapper `google-genai` (`Client` + `generate_content`), JSON terstruktur (response_schema / JSON mode)                                                                                                                                          |
| `services/rate_limiter.py`    | **Satu gate global** untuk semua panggilan Gemini: sliding window RPM + counter harian RPD; persist counter harian ke file (mis. `runs/quota_state.json`) agar restart server tidak “reset” RPD; blocking `acquire()` dengan tunggu + log event |
| `agents/persona_generator.py` | Prompt: hasilkan array persona; skema JSON konsisten (lihat di bawah)                                                                                                                                                                           |
| `agents/simulation.py`        | Fase (1) respons awal per kebijakan, (2) loop diskusi                                                                                                                                                                                           |
| `agents/interaction.py`       | Topologi diskusi yang jelas dan dapat diparameterkan (lihat opsi di bawah)                                                                                                                                                                      |
| `analysis/sentiment.py`       | **Klasifikasi sentimen berbasis LLM** (Gemini, keluaran JSON): untuk setiap unit teks (respons awal, pesan per putaran, atau ringkasan per agent), label `positif                                                                               |
| `analysis/metrics.py`         | Opinion shift, diversity, agreement, agregasi untuk stabilitas                                                                                                                                                                                  |
| `logging/research_logger.py`  | Satu `run_id` (UUID); append **JSONL** per event; snapshot `manifest.json` (versi, seed, hyperparameter, model, quota)                                                                                                                          |
| `routes/api.py`               | `POST /api/runs`, `GET /api/runs/<id>/stream` (SSE), `GET /api/runs/<id>/export.zip`                                                                                                                                                            |
| `static/` + `templates/`      | UI: form kebijakan, jumlah agent, putaran, mode batch vs sequential; chart live (mis. Chart.js)                                                                                                                                                 |


## Skema JSON persona (rapikan dari spesifikasi Anda)

Gunakan kunci snake_case valid JSON, misalnya:

```json
[
  {
    "id": "kode_acak",
    "umur": 34,
    "pekerjaan": "…",
    "opini_awal": "…",
    "tingkat_pendidikan": "…"
  }
]
```

Generator memvalidasi dengan Pydantic lalu menyimpan ke log.

## Alur pipeline

1. **Persona Generator Agent** — satu (atau beberapa) panggilan Gemini dengan `response_mime_type=application/json` + schema; parameter `n_agents`, distribusi demografi (opsional).
2. **Policy Input** — teks bebas dari form/API; disimpan di log sebagai input resmi.
3. **Simulation Agent** — untuk setiap persona, hasilkan **stance/respons awal** terhadap kebijakan (field terstruktur: `ringkasan`, `sikap_self` opsional positif/negatif/netral, `alasan` singkat). Label `sikap_self` dipakai hanya sebagai **bandingan** dengan sentimen LLM (bukan sumber utama metrik sentimen).
4. **Interaction Loop** — transcript terpusat; tiap putaran memperbarui transcript. **Dua mode** (dipilih di UI, tercatat di manifest penelitian):
  - **Sequential (fidelitas tinggi)**: 1 panggilan Gemini per agent per putaran → banyak request; rate limiter akan **memperpanjang durasi** simulasi secara otomatis.
  - **Batch per putaran (hemat kuota)**:1 panggilan Gemini menghasilkan JSON berisi pesan semua agent untuk putaran itu (persona + konteks transcript sama), sehingga jumlah request ~ `1 (persona batch) + 1 (initial responses) + num_rounds` (dapat disesuaikan).
5. **Analysis Layer** (pasca tiap fase dan akhir run; semua panggilan analisis Gemini memakai **rate limiter + logging** yang sama):
  **Sentiment distribution** — agregat % positif/negatif/netral dari **label sentimen LLM** pada teks yang dipilih (mis. gabungan `ringkasan`+`alasan` per fase, atau per uttance debat). Prompt analisis: konteks kebijakan + teks netral Bahasa Indonesia; keluaran **JSON terstruktur** (daftar `{ id_utterance, sentimen, keyakinan_opsional }`). Untuk banyak unit teks: **chunk batch** (beberapa item per `generate_content`) guna menekan jumlah request; chunk size dikonfigurasi agar muat token.
  - **Opinion shift** — bandingkan sentimen LLM **sebelum diskusi** vs **sesudah diskusi** per `id` persona (atau per fase jika di-log per putaran); sertakan juga perbandingan opsional `sikap_self` vs LLM untuk laporan (calibration).
  - **Diversity of opinion** — entropi distribusi label sentimen LLM + proporsi kelas + metrik teks sederhana (mis. variasi panjang/normalized distinct n-gram ringan) tanpa model embedding terpisah; opsional penelitian: satu panggilan LLM “ringkas tema perbedaan” (menggunakan kuota).
  - **Stability simulation** — tidak otomatis dalam satu klik kecuali beberapa run dengan **seed** dokumentasi sama; bandingkan distribusi sentimen & shift antar `run_id` (`runs_index.csv`).
  - **Agreement rate** — dari **label sentimen LLM** akhir: fraksi pasangan agent dengan label sama / matriks kesesuaian; opsional tambahan: satu panggilan Gemini judge dengan rubrik (boros kuota).

## Live simulation di web

- Jalankan simulasi di **thread background** (atau `asyncio` + executor) per `run_id`; kirim event ke klien lewat **Server-Sent Events (SSE)** (`text/event-stream`): `persona_ready`, `initial_response`, `round_message`, `analysis_update`, `quota_tick`, `done`, `error`.
- Frontend: subscribe SSE, parse JSON, update Chart.js (pie sentimen, line agreement over rounds, tabel shift).
- Hindari WebSocket kecuali diperlukan; SSE cukup untuk one-way push.

## RPM = 8 dan RPD = 400

- **RPM**: jaga agar tidak lebih dari 8 permintaan **Gemini** per menit (sliding window 60 detik). Implementasi: timestamp queue + `sleep` hingga slot tersedia; log setiap `acquire`.
- **RPD**: hitung semua `generate_content` yang berhasil (dan opsional yang gagal) ke counter harian; jika mendekati 400, **hentikan run** dengan status `quota_exceeded` + rekomendasi parameter (kurangi agent/putaran atau pakai mode batch).
- Tampilkan di UI perkiraan **jumlah request** sebelum mulai (`estimate_requests`) berdasarkan mode dan parameter.

## Logging dan ekspor penelitian

Untuk setiap `run_id`, tulis folder mis. `runs/<run_id>/`:

- `manifest.json` — metadata lengkap (timestamp, seed, model, prompt template version, parameter simulasi).
- `events.jsonl` — setiap langkah (prompt ringkas + hash, output hash opsional, teks penuh di file terpisah bila besar).
- `personas.json`, `transcript.json`, `analysis.json`, `quota_usage.json`.
- Endpoint `GET /api/runs/<id>/export.zip` mengemas folder tersebut.

## Dependensi utama- `flask`, `pydantic`, `google-genai` (SDK baru) atau `google-generativeai` — pilih **satu**; rencana default: `google-genai` sesuai dokumentasi model 3.1.

- `python-dotenv` untuk env lokal.

## Risiko dan mitigasi

- **Kuota vs skala**: sequential + banyak agent akan sangat lambat; dokumentasikan di UI dan paper bahwa mode batch adalah aproksimasi debat paralel.
- **Stance dari LLM**: minta keluaran terstruktur + validasi; fallback parsing jika JSON rusak (1 retry terbatas, tercatat).
- **Reproducibility**: simpan `temperature`, `seed` (jika API mendukung), dan versi prompt.

## Urutan implementasi

1. Kerangka Flask + config + research logger + rate limiter + smoke test Gemini.
2. Persona generator + penyimpanan run.
3. Simulasi fase awal + transcript + SSE.
4. Interaction loop (batch + sequential).
5. Analisis metrik (shift, diversity, agreement) + chart.
6. Export ZIP + indeks run untuk studi stabilitas multi-run.

