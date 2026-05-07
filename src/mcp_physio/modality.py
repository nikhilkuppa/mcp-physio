"""Modality inference from channel labels and BIDS metadata."""

from __future__ import annotations

import re

MODALITY_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "eeg": [
        re.compile(r"^(Fp|AF|F|FC|C|CP|P|PO|O|Oz|Fz|Cz|Pz|Iz)\d*[zh]?$", re.IGNORECASE),
        re.compile(r"^EEG", re.IGNORECASE),
        re.compile(r"^[A-Z]{1,2}\d+$"),  # standard 10-20 labels like C3, O1
    ],
    "ecg": [
        re.compile(r"ECG", re.IGNORECASE),
        re.compile(r"EKG", re.IGNORECASE),
        re.compile(r"^(I|II|III|aVR|aVL|aVF|V\d)$", re.IGNORECASE),
    ],
    "eog": [
        re.compile(r"EOG", re.IGNORECASE),
        re.compile(r"HEOG", re.IGNORECASE),
        re.compile(r"VEOG", re.IGNORECASE),
        re.compile(r"^(LOC|ROC)$", re.IGNORECASE),
    ],
    "emg": [
        re.compile(r"EMG", re.IGNORECASE),
    ],
    "resp": [
        re.compile(r"Resp", re.IGNORECASE),
        re.compile(r"Respiration", re.IGNORECASE),
        re.compile(r"^RESP$", re.IGNORECASE),
        re.compile(r"Breath", re.IGNORECASE),
        re.compile(r"^AUX.*Resp", re.IGNORECASE),
    ],
    "ppg": [
        re.compile(r"PPG", re.IGNORECASE),
        re.compile(r"Pleth", re.IGNORECASE),
        re.compile(r"SpO2", re.IGNORECASE),
        re.compile(r"Pulse", re.IGNORECASE),
    ],
    "gaze": [
        re.compile(r"gaze", re.IGNORECASE),
        re.compile(r"pupil", re.IGNORECASE),
        re.compile(r"blink", re.IGNORECASE),
        re.compile(r"saccade", re.IGNORECASE),
        re.compile(r"fixation", re.IGNORECASE),
        re.compile(r"eye", re.IGNORECASE),
    ],
    "motion": [
        re.compile(r"motion", re.IGNORECASE),
        re.compile(r"head.*pos", re.IGNORECASE),
        re.compile(r"(pitch|yaw|roll)", re.IGNORECASE),
        re.compile(r"accel", re.IGNORECASE),
        re.compile(r"gyro", re.IGNORECASE),
    ],
}

# BIDS datatype / suffix -> modality
BIDS_SUFFIX_MAP: dict[str, str] = {
    "eeg": "eeg",
    "ieeg": "eeg",
    "ecg": "ecg",
    "eog": "eog",
    "emg": "emg",
    "resp": "resp",
    "ppg": "ppg",
    "eyetrack": "gaze",
    "motion": "motion",
    "physio": "misc",
    "stim": "misc",
}


def infer_modality_from_label(label: str) -> str:
    """Infer modality from a channel label using pattern matching.

    Returns one of: 'eeg', 'ecg', 'eog', 'emg', 'resp', 'ppg', 'gaze', 'motion', 'misc'.
    """
    for modality, patterns in MODALITY_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(label):
                return modality
    return "misc"


def infer_modality_from_bids_suffix(suffix: str) -> str:
    """Infer modality from a BIDS filename suffix."""
    return BIDS_SUFFIX_MAP.get(suffix.lower(), "misc")


def normalize_modality(modality: str | None) -> str | None:
    """Normalize a user-supplied modality string to a canonical form."""
    if modality is None:
        return None
    aliases = {
        "eeg": "eeg",
        "ecg": "ecg",
        "ekg": "ecg",
        "eog": "eog",
        "emg": "emg",
        "resp": "resp",
        "respiration": "resp",
        "breath": "resp",
        "ppg": "ppg",
        "pulse": "ppg",
        "gaze": "gaze",
        "eyetrack": "gaze",
        "eye": "gaze",
        "motion": "motion",
        "head": "motion",
        "misc": "misc",
    }
    return aliases.get(modality.lower(), "misc")
