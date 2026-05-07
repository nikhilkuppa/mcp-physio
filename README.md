# mcp-physio

MCP server that lets Claude (and any MCP-compatible AI) read and analyze multimodal physiological data — EEG, ECG, eye tracking, respiration, motion — across raw signal files and BIDS datasets.

> **TODO**: Record `docs/demo.gif` after first launch.

---

## 30-second install

```bash
pip install mcp-physio
# or with uv:
uv tool install mcp-physio
```

Add to your Claude Desktop config (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS):

```json
{
  "mcpServers": {
    "physio": {
      "command": "uvx",
      "args": ["mcp-physio"]
    }
  }
}
```

Then restart Claude Desktop. The server starts automatically.

**Optional: custom working directory for output files**

```json
{
  "mcpServers": {
    "physio": {
      "command": "uvx",
      "args": ["mcp-physio", "--workdir", "/path/to/your/output"]
    }
  }
}
```

---

## What this is for

- **Analyze sleep studies** — load Sleep-EDF recordings, compute EEG band powers, detect sleep stages, plot raw signals and PSDs.
- **Query BIDS multimodal datasets** — enumerate subjects, modalities, and recordings in one call; compare conditions across EEG, ECG, and eye tracking in three tool calls.
- **Reproduce attention/learning neuroscience findings** — `compare_conditions` lets an agent replicate published results (e.g. alpha power × attention state) without writing any code.
- **Extract and export data segments** — epoch around events, convert between EDF/FIF formats, export TSV sidecars to pandas pickles for downstream analysis.

---

## Supported modalities & formats

| Modality | Description | File formats |
|----------|-------------|--------------|
| EEG | Scalp EEG (10-20/10-5 electrodes) | EDF, EDF+C, EDF+D, BDF, FIF |
| ECG | Electrocardiography | EDF, BDF, FIF, TSV |
| EOG | Electrooculography (blink/eye movement) | EDF, BDF, FIF |
| EMG | Electromyography | EDF, BDF, FIF |
| Respiration | Breathing belt / chest expansion | EDF, BDF, TSV |
| PPG | Photoplethysmography | EDF, TSV |
| Eye tracking | Gaze XY, pupil size, blinks, saccades, fixations | BIDS `*_eyetrack.tsv` |
| Head motion | Position, orientation, velocity | BIDS `*_motion.tsv` |
| Events | Stimulus markers, sleep stages, R-peaks | EDF+ annotations, BIDS `*_events.tsv` |

---

## Tool reference

### Discovery

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `describe_file` | Auto-detect format, modalities, channels, duration | *"What modalities are in this EDF file?"* |
| `list_channels` | Per-channel metadata with inferred modality | *"List all channels and their types"* |
| `read_header` | Full EDF/BDF/FIF header (patient info, recording info) | *"What's the patient ID and recording start time?"* |
| `read_annotations` | EDF+ annotations + BIDS events.tsv | *"What events are in this recording?"* |

### BIDS

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `bids_describe_dataset` | Dataset-level summary (subjects, sessions, tasks, modalities) | *"Describe this BIDS dataset"* |
| `bids_query_recordings` | Filter recordings by subject/session/task/modality | *"Find all EEG files for subject 01"* |
| `bids_get_participants` | participants.tsv + data dictionary | *"Show me demographics and ASRS scores"* |

### Analysis

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `compute_signal_stats` | Stats + modality-specific metrics (EEG bands, HRV, breathing rate) | *"Compute alpha power for channel Cz"* |
| `detect_events` | R-peaks, breaths, blinks, amplitude artifacts, ICA artifacts | *"Detect R-peaks in the ECG channel"* |
| `compute_hrv` | Time & frequency domain HRV from ECG or pre-computed R-peaks | *"Compute HRV for the first 5 minutes"* |
| `extract_epochs` | Stimulus-locked epoch extraction → numpy .npy | *"Extract epochs around stimulus onset"* |

### Behavior

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `eyetrack_summary` | Blink rate, saccade rate, pupil size, gaze dispersion | *"What's the blink rate and mean pupil size?"* |
| `headmotion_summary` | Position range, total displacement, speed per axis | *"How much did the subject move their head?"* |

### Cross-modal

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `align_modalities` | Unified time-aligned manifest for a subject/task | *"Show me all streams for subject 01 on the attention task"* |
| `compare_conditions` | Compare EEG/ECG/eye metric across two event-defined conditions | *"Is alpha power higher when distracted vs. attentive?"* |

### Plotting

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `plot_signal` | Raw signal PNG (1200px wide, 100 dpi) | *"Plot 10 seconds of the EEG signal"* |
| `plot_psd` | Welch PSD plot (0–60 Hz, log scale) | *"Show the power spectrum of channel Oz"* |
| `plot_eyetrack_heatmap` | 2D gaze density heatmap | *"Where did the participant look during the video?"* |

### Conversion

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `convert` | EDF↔FIF, BDF→FIF, TSV→pickle, EDF+annotations→BIDS events.tsv | *"Convert this BDF file to FIF format"* |

---

## Why summaries, not raw signals?

LLM agents cannot reason over high-rate, multi-channel, hours-long signal arrays — that's billions of floats that won't fit in any context window and carry no meaning without domain-specific processing.

`mcp-physio` tools return **agent-friendly summaries**: statistics, band powers, HRV metrics, event counts, derived rates, and plot file paths. When raw data is needed (e.g. for downstream analysis), it's written to a working directory (`~/.mcp-physio/work` by default) and the agent receives the file path — not the data itself.

---

## Working with BIDS multimodal datasets

`mcp-physio` is designed around the BIDS multimodal case: multiple signal types from the same participant, time-aligned, with structured metadata.

**Example dataset: Brain, Body, and Behavior Dataset (BBBD)**

178 participants, 110 hours of data, including EEG (BDF) + ECG + EOG + respiration + heart rate + breathing rate + pupil + gaze + saccades + blinks + fixations + head motion — all aligned to educational video stimuli. Published in *Scientific Data* (Madsen, Kuppa, Parra 2026, DOI 10.1038/s41597-026-07215-1).

**Three example agent prompts:**

1. *"Download subject 01 from the BBBD dataset and describe all their recording modalities."*
2. *"For subject 01 on the video task, compare alpha power between attentive and distracted segments."*
3. *"Show me the blink rate and pupil size trends for the first 10 minutes of the eye tracking recording."*

See `examples/bbbd_demo.ipynb` for a complete walkthrough.

---

## Roadmap

- **Real-time streaming** via Lab Streaming Layer (LSL) — for live BCI and experiment monitoring.
- **Additional wearable formats** — CSV from consumer wearables (Empatica, Polar).
- **`mcp-wearables`** (sibling server) — Apple Health XML, Fitbit JSON, Oura, Whoop.
- **Automated report generation** — structured PDF/HTML summaries from a BIDS dataset.

---

## Contributing

1. Fork the repo and create a feature branch.
2. Run `uv sync --extra dev` to install dev dependencies.
3. Make changes, add tests, run `uv run pytest`.
4. Submit a pull request — CI must pass.

Please open an issue first for significant new features.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Citation

If you use `mcp-physio` in research, please cite:

```bibtex
@software{mcp_physio,
  title  = {mcp-physio: MCP server for multimodal physiological signal analysis},
  year   = {2026},
  url    = {https://github.com/nikhilkuppa/mcp-physio}
}
```

If you use the BBBD dataset, cite:

```bibtex
@article{madsen2026bbbd,
  title   = {Brain, Body, and Behavior Dataset},
  author  = {Madsen, J. and Kuppa, N. and Parra, L.C.},
  journal = {Scientific Data},
  year    = {2026},
  doi     = {10.1038/s41597-026-07215-1}
}
```
