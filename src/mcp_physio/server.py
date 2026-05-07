"""MCP server: tool registration and dispatch."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from mcp.server import Server
from mcp.types import TextContent, Tool

logger = logging.getLogger("mcp_physio")
logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_server() -> Server:
    """Create and configure the mcp-physio MCP server."""
    server = Server("physio")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return _TOOLS

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        logger.info("Tool call: %s args=%s", name, list(arguments.keys()))
        result = _dispatch(name, arguments)
        return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]

    return server


def _dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Route a tool call to the appropriate implementation."""
    try:
        # Discovery
        if name == "describe_file":
            from mcp_physio.tools.discovery import describe_file
            return describe_file(args["path"])
        if name == "list_channels":
            from mcp_physio.tools.discovery import list_channels
            return list_channels(args["path"])
        if name == "read_header":
            from mcp_physio.tools.discovery import read_header
            return read_header(args["path"])
        if name == "read_annotations":
            from mcp_physio.tools.discovery import read_annotations
            return read_annotations(args["path"])

        # BIDS
        if name == "bids_describe_dataset":
            from mcp_physio.tools.bids import bids_describe_dataset
            return bids_describe_dataset(args["bids_root"])
        if name == "bids_query_recordings":
            from mcp_physio.tools.bids import bids_query_recordings
            return bids_query_recordings(
                args["bids_root"],
                subject=args.get("subject"),
                session=args.get("session"),
                task=args.get("task"),
                run=args.get("run"),
                modality=args.get("modality"),
            )
        if name == "bids_get_participants":
            from mcp_physio.tools.bids import bids_get_participants
            return bids_get_participants(args["bids_root"])

        # Analysis
        if name == "compute_signal_stats":
            from mcp_physio.tools.analysis import compute_signal_stats
            return compute_signal_stats(
                args["path"], args["channel"],
                start_time=args.get("start_time", 0.0),
                duration=args.get("duration"),
                modality=args.get("modality"),
            )
        if name == "detect_events":
            from mcp_physio.tools.analysis import detect_events
            return detect_events(
                args["path"], args["channel"], args["event_type"],
                params=args.get("params"),
            )
        if name == "compute_hrv":
            from mcp_physio.tools.analysis import compute_hrv
            return compute_hrv(
                args["path"],
                ecg_channel=args.get("ecg_channel"),
                rpeaks_path=args.get("rpeaks_path"),
                start_time=args.get("start_time", 0.0),
                duration=args.get("duration"),
            )
        if name == "extract_epochs":
            from mcp_physio.tools.analysis import extract_epochs
            return extract_epochs(
                args["path"], args["event_description"],
                args["tmin"], args["tmax"],
                channels=args.get("channels"),
                output_path=args.get("output_path"),
            )

        # Behavior
        if name == "eyetrack_summary":
            from mcp_physio.tools.behavior import eyetrack_summary
            return eyetrack_summary(
                args["path"],
                start_time=args.get("start_time", 0.0),
                duration=args.get("duration"),
            )
        if name == "headmotion_summary":
            from mcp_physio.tools.behavior import headmotion_summary
            return headmotion_summary(
                args["path"],
                start_time=args.get("start_time", 0.0),
                duration=args.get("duration"),
            )

        # Cross-modal
        if name == "align_modalities":
            from mcp_physio.tools.crossmodal import align_modalities
            return align_modalities(
                args["bids_root"], args["subject"], args["task"],
                run=args.get("run"),
                modalities=args.get("modalities"),
            )
        if name == "compare_conditions":
            from mcp_physio.tools.crossmodal import compare_conditions
            return compare_conditions(
                args["bids_root"], args["subject"], args["task"],
                args["condition_a_filter"], args["condition_b_filter"],
                args["metric"],
                channel=args.get("channel"),
            )

        # Plotting
        if name == "plot_signal":
            from mcp_physio.tools.plotting import plot_signal
            return plot_signal(
                args["path"], args["channel"],
                args["start_time"], args["duration"],
                output_path=args.get("output_path"),
            )
        if name == "plot_psd":
            from mcp_physio.tools.plotting import plot_psd
            return plot_psd(
                args["path"], args["channel"],
                start_time=args.get("start_time", 0.0),
                duration=args.get("duration"),
                output_path=args.get("output_path"),
            )
        if name == "plot_eyetrack_heatmap":
            from mcp_physio.tools.plotting import plot_eyetrack_heatmap
            return plot_eyetrack_heatmap(
                args["path"],
                start_time=args.get("start_time", 0.0),
                duration=args.get("duration"),
                output_path=args.get("output_path"),
            )

        # Conversion
        if name == "convert":
            from mcp_physio.tools.conversion import convert
            return convert(
                args["path"], args["target_format"],
                output_path=args.get("output_path"),
            )

        return {"error": f"Unknown tool: {name}", "error_type": "ValueError"}

    except Exception as e:
        logger.exception("Unhandled error in tool %s", name)
        return {"error": str(e), "error_type": type(e).__name__}


# Tool schemas (JSON Schema for each tool)
_TOOLS: list[Tool] = [
    Tool(
        name="describe_file",
        description=(
            "Auto-detect format (EDF/EDF+/BDF/FIF/TSV/BIDS-root) and return a high-level summary. "
            "Call this first when exploring a new file. Returns format, modalities_detected, "
            "n_channels, duration_seconds, sample_rates, start_datetime, summary."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the file or BIDS dataset root directory."},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="list_channels",
        description=(
            "Return per-channel metadata for an EDF/EDF+/BDF/FIF file: label, inferred_modality, "
            "unit, sample_rate_hz, physical_range, prefilter, transducer."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to an EDF/EDF+/BDF/FIF file."},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="read_header",
        description=(
            "Read the full file header for EDF/EDF+/BDF/FIF files. Includes patient info, "
            "recording info, channel metadata. Handles EDF+D, BDF 24-bit, unicode."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="read_annotations",
        description=(
            "Read event/annotation data from EDF+ annotations and/or BIDS events.tsv. "
            "Returns events with onset_seconds, duration_seconds, description, value, source."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="bids_describe_dataset",
        description=(
            "Walk a BIDS dataset root and return a structural summary: dataset_name, "
            "n_subjects, n_sessions, n_tasks, modalities_present, subjects, tasks, total_recordings."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "bids_root": {"type": "string", "description": "Path to the BIDS dataset root directory."},
            },
            "required": ["bids_root"],
        },
    ),
    Tool(
        name="bids_query_recordings",
        description=(
            "Query a BIDS dataset for recordings matching subject, session, task, run, modality filters. "
            "Returns a list of matching files with metadata. Enumerates all modalities for a subject in one call."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "bids_root": {"type": "string"},
                "subject": {"type": "string", "description": "Subject label (with or without 'sub-' prefix)."},
                "session": {"type": "string"},
                "task": {"type": "string"},
                "run": {"type": "string"},
                "modality": {"type": "string", "description": "e.g. 'eeg', 'ecg', 'eyetrack', 'motion'"},
            },
            "required": ["bids_root"],
        },
    ),
    Tool(
        name="bids_get_participants",
        description=(
            "Return participants.tsv rows and data dictionary. Exposes demographics, group labels, "
            "ASRS scores, digit-span scores, and any other participant-level metadata."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "bids_root": {"type": "string"},
            },
            "required": ["bids_root"],
        },
    ),
    Tool(
        name="compute_signal_stats",
        description=(
            "Compute statistics for a physiological channel: mean, std, min, max, peak-to-peak, RMS. "
            "Plus modality-specific metrics: EEG band powers (delta/theta/alpha/beta/gamma), "
            "ECG heart rate & HRV, respiration breathing rate. Auto-detects modality from label."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "channel": {"type": "string", "description": "Channel label as it appears in the file."},
                "start_time": {"type": "number", "default": 0, "description": "Start time in seconds."},
                "duration": {"type": "number", "description": "Duration in seconds (omit for full file)."},
                "modality": {
                    "type": "string",
                    "enum": ["eeg", "ecg", "eog", "emg", "resp", "ppg", "misc"],
                    "description": "Override auto-detected modality.",
                },
            },
            "required": ["path", "channel"],
        },
    ),
    Tool(
        name="detect_events",
        description=(
            "Detect events in a physiological signal channel. "
            "Supported event_type: 'r_peaks' (ECG QRS), 'breaths' (respiration), "
            "'blinks' (EOG), 'artifacts_amplitude', 'artifacts_ica' (EEG). "
            "Returns n_events and a list of {onset, duration, amplitude}."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "channel": {"type": "string"},
                "event_type": {
                    "type": "string",
                    "enum": ["r_peaks", "breaths", "blinks", "artifacts_amplitude", "artifacts_ica"],
                },
                "params": {"type": "object", "description": "Optional detection parameters (e.g. threshold)."},
            },
            "required": ["path", "channel", "event_type"],
        },
    ),
    Tool(
        name="compute_hrv",
        description=(
            "Compute heart rate variability metrics. Accepts an ECG channel or pre-computed R-peak "
            "timestamps from a BIDS sidecar. Returns RMSSD, SDNN, pNN50, mean_hr_bpm, LF/HF power."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the signal file (EDF/BDF/FIF)."},
                "ecg_channel": {"type": "string", "description": "ECG channel label (if running R-peak detection)."},
                "rpeaks_path": {"type": "string", "description": "Path to pre-computed R-peak timestamps TSV."},
                "start_time": {"type": "number", "default": 0},
                "duration": {"type": "number"},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="extract_epochs",
        description=(
            "Extract stimulus-locked epochs across any modality. Saves a numpy .npy file + metadata JSON. "
            "Returns n_epochs, shape, channels, output_path, metadata_path."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "event_description": {"type": "string", "description": "Event description to match in annotations."},
                "tmin": {"type": "number", "description": "Epoch start relative to event (seconds)."},
                "tmax": {"type": "number", "description": "Epoch end relative to event (seconds)."},
                "channels": {"type": "array", "items": {"type": "string"}, "description": "Channel subset (omit for all)."},
                "output_path": {"type": "string"},
            },
            "required": ["path", "event_description", "tmin", "tmax"],
        },
    ),
    Tool(
        name="eyetrack_summary",
        description=(
            "Summarize eye tracking data from a BIDS eyetrack TSV or EOG channels in EDF. "
            "Returns mean_pupil_size, blink_rate, saccade_rate, fixation stats, gaze_dispersion. "
            "Prefers pre-derived columns when available (e.g. BBBD)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_time": {"type": "number", "default": 0},
                "duration": {"type": "number"},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="headmotion_summary",
        description=(
            "Summarize head motion data from a BIDS motion TSV or head-position channels. "
            "Returns mean_position, position_range, total_displacement, mean_speed, peak_speed per axis."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_time": {"type": "number", "default": 0},
                "duration": {"type": "number"},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="align_modalities",
        description=(
            "Return a unified time-aligned manifest for a BIDS subject/task across modalities. "
            "Reports file_path, sample_rate, n_samples, t0_offset, sync_method for each stream."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "bids_root": {"type": "string"},
                "subject": {"type": "string"},
                "task": {"type": "string"},
                "run": {"type": "string"},
                "modalities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Filter to specific modalities (omit for all).",
                },
            },
            "required": ["bids_root", "subject", "task"],
        },
    ),
    Tool(
        name="compare_conditions",
        description=(
            "Compare a physiological metric across two experimental conditions defined by events.tsv filters. "
            "Supported metrics: alpha_power, mean_hr, hrv_rmssd, blink_rate, saccade_rate, pupil_size. "
            "Returns condition_a, condition_b, difference, percent_change, n_subjects."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "bids_root": {"type": "string"},
                "subject": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Subject label or list of labels.",
                },
                "task": {"type": "string"},
                "condition_a_filter": {
                    "type": "object",
                    "description": "Filter dict matching events.tsv columns (e.g. {'attention': 'attentive'}).",
                },
                "condition_b_filter": {
                    "type": "object",
                    "description": "Filter dict for condition B (e.g. {'attention': 'distracted'}).",
                },
                "metric": {
                    "type": "string",
                    "enum": ["alpha_power", "mean_hr", "hrv_rmssd", "blink_rate", "saccade_rate", "pupil_size"],
                },
                "channel": {"type": "string", "description": "Override default channel selection."},
            },
            "required": ["bids_root", "subject", "task", "condition_a_filter", "condition_b_filter", "metric"],
        },
    ),
    Tool(
        name="plot_signal",
        description=(
            "Plot a signal window as a PNG (1200px wide, 100 dpi). Returns output_path."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "channel": {"type": "string"},
                "start_time": {"type": "number"},
                "duration": {"type": "number"},
                "output_path": {"type": "string"},
            },
            "required": ["path", "channel", "start_time", "duration"],
        },
    ),
    Tool(
        name="plot_psd",
        description=(
            "Plot Welch power spectral density (0–60 Hz, log scale). Returns peak_frequency_hz and output_path."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "channel": {"type": "string"},
                "start_time": {"type": "number", "default": 0},
                "duration": {"type": "number"},
                "output_path": {"type": "string"},
            },
            "required": ["path", "channel"],
        },
    ),
    Tool(
        name="plot_eyetrack_heatmap",
        description=(
            "Plot a 2D gaze density heatmap from a BIDS eyetrack TSV. "
            "Shows where participants looked during a recording segment."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_time": {"type": "number", "default": 0},
                "duration": {"type": "number"},
                "output_path": {"type": "string"},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="convert",
        description=(
            "Convert between physiological file formats. Supported: "
            "EDF/BDF→FIF (target_format='fif'), FIF→EDF ('edf'), "
            "BIDS TSV→pickle ('pickle'), EDF+annotations→BIDS events.tsv ('tsv')."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "target_format": {
                    "type": "string",
                    "enum": ["fif", "edf", "pickle", "tsv"],
                },
                "output_path": {"type": "string"},
            },
            "required": ["path", "target_format"],
        },
    ),
]
