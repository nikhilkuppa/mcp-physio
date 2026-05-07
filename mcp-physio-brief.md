# mcp-physio — Build Brief

You are building an MCP (Model Context Protocol) server in Python that lets LLM agents read, query, and analyze **multimodal physiological, neural, and behavioral signal data** — EEG, ECG, EOG, EMG, respiration, heart rate, eye tracking (gaze, pupil, saccades, blinks, fixations), head/motion tracking, and stimulus-aligned event data — across raw signal files (EDF/EDF+/BDF, FIF) and BIDS-organized datasets. Ship a working v0.1.0 to PyPI and GitHub within ~2–3 weeks.

## Hard constraints

- Python 3.11+, package manager `uv`, MIT license.
- Use the official MCP Python SDK (`mcp` package) with stdio transport.
- Wrap canonical libraries — do **not** reinvent: `pyedflib`, `mne`, `mne-bids`, `neurokit2`, `numpy`, `scipy`, `pandas`, `matplotlib`. Add `pybids` for BIDS metadata queries.
- Repo name `mcp-physio`. PyPI package name `mcp-physio`. Python module `mcp_physio`. Server identifier on registry: `physio`.
- All tools return JSON-serializable summaries by default. Raw signal arrays are never returned to the agent — they go to a working directory the agent references by path.
- Every tool has type hints, a docstring describing the agent-facing purpose, and at least one pytest test against a real fixture file.

## Core design principle

LLM agents cannot reason over high-rate, multi-channel, hours-long signal arrays — that's billions of floats. Tools must return **agent-friendly summaries** (statistics, band powers, event counts, derived metrics, plot file paths) by default. Raw data extraction always writes to a file path; the agent gets the path, not the data.

## Modalities supported in v0.1.0

The server is modality-aware: every tool that operates on a signal accepts a `modality` arg (`"eeg" | "ecg" | "eog" | "emg" | "resp" | "ppg" | "misc"`) or auto-detects from channel labels and BIDS metadata. The same tool will compute different derived metrics depending on modality (band powers for EEG, HRV for ECG, breathing rate for respiration, etc.).

Supported file formats:
- **Continuous signals**: EDF, EDF+, EDF+D (discontinuous), BDF (Biosemi 24-bit), FIF (MNE native).
- **Event/annotation streams**: EDF+ annotations, BIDS `events.tsv`, BIDS `_eyetrack.tsv` and `_motion.tsv` sidecars.
- **Tabular timeseries** (BIDS `*.tsv.gz` with `*_channels.tsv` and `*_events.tsv`): used for eye tracking, head motion, and pre-derived measures (heart rate, breathing rate, R-peak timestamps, blinks, saccades, fixations).
- **BIDS dataset roots** containing any combination of the above.

The server treats BBBD-style multimodal datasets (EEG in BDF + eye tracking and physiology in TSV sidecars + behavioral events) as a **first-class case**. If a tool can answer something from any of these sources, it should.

## Working directory pattern

The server accepts a `--workdir` CLI arg (default: `~/.mcp-physio/work`). Any tool that produces files (plots, extracted segments, converted formats, derived signals) writes to `{workdir}/{session_id}/{filename}` and returns the absolute path. Document this clearly.

## Tools to implement (v0.1.0)

Implement exactly these tools, with these names. Group them by purpose. Return types are dicts unless noted.

### A. Discovery & metadata

1. **`describe_file(path: str) -> dict`** — Auto-detect format (EDF/EDF+/BDF/FIF/TSV/BIDS-root). Return `{format, modalities_detected, n_channels, duration_seconds, sample_rates, start_datetime, summary}`. This is the entry point — agents call this first.

2. **`list_channels(path: str) -> dict`** — Return per-channel metadata: `{label, inferred_modality, unit, sample_rate_hz, physical_range, prefilter, transducer}`. Modality inference uses label heuristics (e.g. `Cz`→EEG, `ECG`/`EKG`→ECG, `EOG`/`HEOG`/`VEOG`→EOG, `Resp`→respiration). Expose the heuristic for transparency.

3. **`read_header(path: str) -> dict`** — Full header parse for EDF/EDF+/BDF/FIF. Patient info, recording info, EDF+D handling, BDF 24-bit support, unicode-safe.

4. **`read_annotations(path: str) -> dict`** — EDF+ annotations and/or BIDS `events.tsv` events. Return `{events: [{onset_seconds, duration_seconds, description, value, source}]}`. Sleep stages, stimulus markers, R-peaks, blinks all surface here when present.

### B. BIDS dataset awareness

5. **`bids_describe_dataset(bids_root: str) -> dict`** — Walk a BIDS dataset root. Return `{dataset_name, dataset_description, n_subjects, n_sessions, n_tasks, modalities_present, subjects, tasks, total_recordings, total_duration_hours}`. Use `pybids` and `mne-bids`.

6. **`bids_query_recordings(bids_root: str, subject: str | None = None, session: str | None = None, task: str | None = None, run: str | None = None, modality: str | None = None) -> dict`** — Return matching recording entries: `{recordings: [{subject, session, task, run, modality, file_path, sidecar_path, duration_seconds, sample_rate_hz}]}`. This is the bridge to BBBD and any other BIDS dataset — a single call lets the agent enumerate every EEG/eye/physio recording for a given subject.

7. **`bids_get_participants(bids_root: str) -> dict`** — Return `participants.tsv` rows (demographics, ASRS scores, digit-span scores, group labels — anything the dataset provides) plus the data dictionary from `participants.json`.

### C. Signal analysis (modality-aware)

8. **`compute_signal_stats(path: str, channel: str, start_time: float = 0, duration: float | None = None, modality: str | None = None) -> dict`** — Generic stats: mean, std, min, max, peak-to-peak, RMS. **Plus modality-specific derived metrics** when modality is EEG (band powers via Welch: delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45) or ECG (mean HR, HRV RMSSD, HRV SDNN via NeuroKit2) or respiration (mean breathing rate, breath-to-breath variability). Auto-detect modality from channel label if not provided.

9. **`detect_events(path: str, channel: str, event_type: str, params: dict | None = None) -> dict`** — Unified event detection. Supported `event_type` values: `"r_peaks"` (ECG QRS detection via NeuroKit2), `"breaths"` (respiration peak detection), `"blinks"` (EOG threshold), `"artifacts_amplitude"` (generic threshold), `"artifacts_ica"` (MNE ICA-based for EEG). Return `{event_type, n_events, events: [{onset, duration, amplitude}], method_used}`.

10. **`compute_hrv(path: str, ecg_channel: str | None = None, rpeaks_path: str | None = None, start_time: float = 0, duration: float | None = None) -> dict`** — Heart rate variability metrics. Either runs R-peak detection on an ECG channel or consumes pre-computed R-peak timestamps from a BIDS sidecar (BBBD provides these). Returns time-domain (RMSSD, SDNN, pNN50, mean HR) and frequency-domain (LF, HF, LF/HF) metrics.

11. **`extract_epochs(path: str, event_description: str, tmin: float, tmax: float, channels: list[str] | None = None, output_path: str | None = None) -> dict`** — Stimulus-locked or event-locked epoch extraction across any modality. Saves a numpy `.npy` plus metadata JSON. Return `{n_epochs, shape, channels, output_path, metadata_path}`.

### D. Eye tracking & behavioral signals

12. **`eyetrack_summary(path: str, start_time: float = 0, duration: float | None = None) -> dict`** — Works on BIDS `*_eyetrack.tsv` files or eye-channel data in EDF. Returns `{mean_pupil_size, pupil_variability, n_blinks, blink_rate_per_min, n_saccades, saccade_rate_per_min, mean_saccade_amplitude, n_fixations, fixation_rate_per_min, mean_fixation_duration, gaze_dispersion}`. BBBD ships derived blink/saccade/fixation streams — prefer those when present, fall back to detecting from raw gaze if not.

13. **`headmotion_summary(path: str, start_time: float = 0, duration: float | None = None) -> dict`** — Works on BIDS `*_motion.tsv` or head-position channels. Returns `{mean_position, position_range, total_displacement, mean_speed, peak_speed}` for X/Y/Z (or yaw/pitch/roll if available).

### E. Cross-modal analysis

14. **`align_modalities(bids_root: str, subject: str, task: str, run: str | None = None, modalities: list[str]) -> dict`** — Given a BIDS subject/task, return a unified time-aligned manifest: `{stimulus_duration, modality_streams: [{modality, file_path, sample_rate, n_samples, t0_offset_seconds, sync_method}]}`. This is what makes multimodal analysis tractable for an agent.

15. **`compare_conditions(bids_root: str, subject: str | list[str], task: str, condition_a_filter: dict, condition_b_filter: dict, metric: str, channel: str | None = None) -> dict`** — Given two conditions defined by `events.tsv` filters (e.g. `{"attention": "attentive"}` vs `{"attention": "distracted"}`), compute a metric (one of: `alpha_power`, `mean_hr`, `hrv_rmssd`, `blink_rate`, `saccade_rate`, `pupil_size`) for each condition and return `{condition_a, condition_b, difference, percent_change, n_subjects}`. This is the **headline tool** — it lets an agent reproduce findings like "alpha power is higher when distracted" in one call.

### F. Plotting & conversion

16. **`plot_signal(path: str, channel: str, start_time: float, duration: float, output_path: str | None = None) -> dict`** — PNG of a signal window with proper time axis and units. 1200px wide, 100 dpi. Return `{output_path, ...}`.

17. **`plot_psd(path: str, channel: str, start_time: float = 0, duration: float | None = None, output_path: str | None = None) -> dict`** — Welch PSD plot, log scale, 0–60 Hz. Returns `peak_frequency_hz` plus path.

18. **`plot_eyetrack_heatmap(path: str, start_time: float = 0, duration: float | None = None, output_path: str | None = None) -> dict`** — 2D gaze density heatmap (works on BIDS eyetrack TSVs). Useful for "where did participants look during this video segment."

19. **`convert(path: str, target_format: str, output_path: str | None = None) -> dict`** — Format conversion. Supported: EDF↔FIF, BDF→FIF, BIDS-tsv→pandas-pickle, EDF+annotations→BIDS-events-tsv. Saves to workdir.

### Total: 19 tools.

## Repo layout

```
mcp-physio/
├── pyproject.toml          # uv-managed, declares mcp-physio entry point
├── README.md               # see content spec below
├── LICENSE                 # MIT
├── .gitignore
├── .github/workflows/
│   ├── ci.yml              # ruff + pyright + pytest on push/PR
│   └── publish.yml         # publish to PyPI on tag v*
├── src/mcp_physio/
│   ├── __init__.py         # __version__
│   ├── __main__.py         # `python -m mcp_physio` entrypoint
│   ├── server.py           # MCP server, tool registration
│   ├── workdir.py          # session-scoped working directory mgmt
│   ├── modality.py         # modality inference from labels & sidecars
│   ├── io/
│   │   ├── __init__.py
│   │   ├── edf.py          # EDF/EDF+/BDF reading via pyedflib + mne
│   │   ├── fif.py          # FIF reading via mne
│   │   ├── tsv.py          # BIDS tsv timeseries readers
│   │   └── bids.py         # pybids / mne-bids wrappers
│   └── tools/
│       ├── __init__.py
│       ├── discovery.py    # describe_file, list_channels, read_header, read_annotations
│       ├── bids.py         # bids_describe_dataset, bids_query_recordings, bids_get_participants
│       ├── analysis.py     # compute_signal_stats, detect_events, compute_hrv, extract_epochs
│       ├── behavior.py     # eyetrack_summary, headmotion_summary
│       ├── crossmodal.py   # align_modalities, compare_conditions
│       ├── plotting.py     # plot_signal, plot_psd, plot_eyetrack_heatmap
│       └── conversion.py   # convert
├── tests/
│   ├── conftest.py         # fixture downloads
│   ├── fixtures/
│   │   └── README.md       # explains how fixtures are downloaded (do NOT commit large files)
│   ├── test_discovery.py
│   ├── test_bids.py
│   ├── test_analysis.py
│   ├── test_behavior.py
│   ├── test_crossmodal.py
│   ├── test_plotting.py
│   └── test_conversion.py
└── examples/
    ├── claude_desktop_config.json   # copy-paste config
    ├── bbbd_demo.ipynb              # the launch demo (see below)
    └── physionet_sleep_demo.ipynb
```

## pyproject.toml requirements

- Build backend: hatchling.
- `[project.scripts]` entry: `mcp-physio = "mcp_physio.__main__:main"`.
- Dependencies: `mcp>=1.0`, `pyedflib>=0.1.38`, `mne>=1.7`, `mne-bids>=0.15`, `pybids>=0.16`, `neurokit2>=0.2.7`, `numpy`, `scipy`, `pandas`, `matplotlib`.
- Dev dependencies: `pytest`, `pytest-asyncio`, `ruff`, `pyright`.
- Python: `>=3.11`.
- Classifiers, keywords (`mcp`, `eeg`, `ecg`, `physiology`, `eye-tracking`, `bids`, `neuroscience`, `biosignals`), project URLs.

## CI/CD

- `ci.yml`: matrix on Python 3.11 / 3.12, run `ruff check`, `ruff format --check`, `pyright`, `pytest`. Cache `uv` deps.
- `publish.yml`: trigger on `v*` git tags. Build with `uv build`, publish with `uv publish` using PyPI trusted publishing (OIDC). Add note in README about claiming the trusted publisher in PyPI.

## Test fixtures

Do not commit large files. In `tests/conftest.py`, write session-scoped fixtures that download small public files on first run and cache them in `tests/fixtures/cache/` (gitignored):

- A small Sleep-EDF EEG/EOG/ECG file from PhysioNet — use the smallest available in `sleep-cassette/`. Verify URL at fetch time.
- A small ECG record from PhysioNet's MIT-BIH Arrhythmia Database (one short record).
- A single subject from BBBD (smallest available — use the Zenodo API for `10.5281/zenodo.19241964`). This single subject acts as the BIDS-multimodal fixture and exercises EEG + ECG + EOG + respiration + eyetrack + motion in one place.
- If any download fails (no network in CI), tests using that fixture skip with a clear message, not error.

## README content spec

The README is the marketing surface — make it convert. In order:

1. **One-line pitch** at top: "MCP server that lets Claude (and any MCP-compatible AI) read and analyze multimodal physiological data — EEG, ECG, eye tracking, respiration, motion — across raw signal files and BIDS datasets."
2. **30-second install + Claude Desktop config** — copy-pasteable JSON snippet.
3. **What this is for** — 4 bullet use cases (analyze sleep studies, query BIDS multimodal datasets, reproduce attention/learning findings, compare conditions across modalities).
4. **Supported modalities & formats** table.
5. **Tool reference** — every tool with a one-line description and a minimal example agent prompt. Group by section (Discovery, BIDS, Analysis, Behavior, Cross-modal, Plotting, Conversion).
6. **Why summaries, not raw signals** — short design-rationale section.
7. **Working with BIDS multimodal datasets** — short section showing the BBBD example with three example agent prompts.
8. **Roadmap** — tease upcoming additions (real-time streaming, additional formats like CSV-from-wearables, Apple Health export support).
9. **Contributing**, **License**, **Citation**.

Include placeholder for a 30-second screen recording (`docs/demo.gif`) marked `TODO: record after first launch`.

## Launch demo notebook (`examples/bbbd_demo.ipynb`)

The notebook walks through the **Brain, Body, and Behavior Dataset (BBBD)** — published in *Scientific Data* (Madsen, Kuppa, Parra 2026, DOI 10.1038/s41597-026-07215-1, Zenodo 10.5281/zenodo.19241964, bioRxiv 10.1101/2025.04.29.651259). 178 participants, 110 hours, EEG (BDF) + ECG + EOG + respiration + heart-rate + breathing-rate + R-peak timestamps + breath-peak timestamps + pupil + gaze + saccades + blinks + fixations + head motion, all time-aligned to educational video stimuli, in BIDS format.

Notebook structure:

1. Download a single subject from the BBBD Zenodo record.
2. `bids_describe_dataset` → show the multimodal structure.
3. `bids_get_participants` → show demographics, ASRS, digit-span.
4. `bids_query_recordings` for one subject → enumerate every modality file.
5. `describe_file` and `list_channels` on the BDF and on a TSV sidecar.
6. `compute_signal_stats` on EEG → show alpha-band power.
7. `compute_hrv` on ECG (or from R-peak sidecar) → show HRV.
8. `eyetrack_summary` → show blink rate, saccade rate, pupil size.
9. **The punchline**: `compare_conditions` with `condition_a_filter={"attention": "attentive"}` and `condition_b_filter={"attention": "distracted"}` for `metric="alpha_power"`, then `metric="blink_rate"`, then `metric="hrv_rmssd"`. Reproduces three published findings from the BBBD paper in three tool calls. This is the demo punchline and the basis for the launch blog post / Twitter video.
10. Markdown closing cell pitching `mcp-physio`.

## MCP server implementation notes

- Use `mcp.server.Server` with stdio transport.
- Register tools with proper JSON schemas (Pydantic models internally, generate schemas).
- Resolve all file paths to absolute and validate existence before processing.
- All errors returned to the agent are human-readable strings, not stack traces. Wrap each tool body in try/except that returns `{"error": str(e), "error_type": type(e).__name__}`.
- Log to stderr (stdout is the MCP transport).
- For tools that may take >5s on large files, accept and respect a `start_time`/`duration` window so the agent can request small chunks.

## Out of scope for v0.1.0 (do not build)

- Real-time streaming / Lab Streaming Layer.
- DICOM, NIfTI, FCS, CZI, mzML, or any non-electrophysiology format.
- Wearable-specific parsers (Apple Health XML, Fitbit JSON, Oura, Whoop) — flag these in the roadmap as `mcp-wearables` (sibling server).
- Hosted/remote server mode.
- Authentication.
- ML model training. The server enables agent-driven analysis; it doesn't ship trained models.

## Definition of done

- [ ] `uv sync` works on a clean clone.
- [ ] `uv run pytest` passes locally with all fixtures.
- [ ] `uv run mcp-physio` starts the server (stdio, blocks waiting for client).
- [ ] CI green on a PR.
- [ ] All 19 tools implemented, tested, documented.
- [ ] README renders well on GitHub, includes the Claude Desktop config snippet.
- [ ] BBBD demo notebook runs end-to-end on a downloaded subject and reproduces the three condition-difference findings via `compare_conditions`.
- [ ] Tagged `v0.1.0`, pushed, PyPI publish workflow succeeds (or is one config step away).
- [ ] `examples/claude_desktop_config.json` works when pasted into a real Claude Desktop install.

## When you finish

Print: (1) the exact PyPI install command, (2) the Claude Desktop config JSON, (3) a short list of any decisions you had to make that weren't specified above, (4) any TODOs the user needs to handle (PyPI trusted publisher setup, recording the demo GIF, claiming the GitHub org/repo, etc.).
