"""
================================================================================
POLAR-AERO OMEGA TELEMETRY & ICE-HORIZON WORKBENCH (polar_omega_v4.py)
Architecture:
    Decoupled multi-threaded PyQt6 + PyQtGraph real-time simulation console:
      1) SimulationEngine (QThread): Stateful SciPy SOS bandpass filtering,
         Hann-windowed Welch PSD, WGS84 Skyfield ephemeris/Doppler, physical
         meteorological calculations, vectorized Omega & 132.EmYY4Dd286+91
         transforms, and slew-rate-limited duty-cycle synthesis.
      2) AIAnalystWorker (QThread): Non-blocking Google GenAI SDK worker using
         Pydantic structured JSON output with automatic local heuristic fallback.
      3) PersistenceWorker (QThread): Dedicated SQLite WAL batch writer,
         JSONL stream writer, RotatingFileHandler logger, and optional local UDP
         publisher.
      4) MainWindow (PyQt6): Tactile operative dials, switches, presets, TLE
         importer, KPI strip, oscilloscope, PSD, trend plots, polar sky radar,
         WGS84 ground-track view, 21-channel bar matrix, and pass table.

Note: Models synthetic atmospheric, RF-link, and sensor telemetry for simulation
and analysis; does not control physical weather hardware.
================================================================================
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import astuple, dataclass, fields, replace
from datetime import datetime, timedelta, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import queue
import socket
import sqlite3
import sys
import threading
import time

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDial,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg
from scipy import signal
from skyfield.api import EarthSatellite, load, wgs84

# Optional Google GenAI + Pydantic integration (clean offline fallback if absent)
try:
    from google import genai
    from google.genai import types as genai_types
    from pydantic import BaseModel

    class TelemetryAdvice(BaseModel):
        # No default values: keeps schema strictly compatible with Gemini structured output
        summary: str
        duty_shift: float

    GENAI_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    genai = None
    genai_types = None
    TelemetryAdvice = None
    GENAI_AVAILABLE = False

# --- CONSTANTS & DEFAULTS ---
DEFAULT_DB_PATH = "polar_arctic_omega_telemetry_v4.db"
DEFAULT_LOG_PATH = "polar_omega_communicator_v4.log"
DEFAULT_JSONL_PATH = "polar_omega_stream_v4.jsonl"
DEFAULT_UDP_HOST = "127.0.0.1"
DEFAULT_UDP_PORT = 50505
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

SPEED_OF_LIGHT_M_S = 299_792_458.0
SFREQ = 500.0
N_CHANNELS = 21
CHUNK_DURATION_S = 1.5
BATCH_SIZE = 10
HISTORY_LEN = 180
AI_EVAL_INTERVAL = 5

PROFILE_TAGS: tuple[str, ...] = (
    "ROUTE_ALPHA_01",
    "ROUTE_BETA_02",
    "ROUTE_GAMMA_03",
    "ROUTE_DELTA_04",
    "ROUTE_LOCAL_00",
)

ANTENNA_PULSE_SEQ: tuple[str, ...] = ("IN", "OUT", "OUT", "IN")

GLOBAL_NODES: dict[str, tuple[float, float]] = {
    "ARCTIC_INUVIK_POLAR": (68.3607, -133.5238),
    "ARCTIC_SVALBARD_HORIZON": (78.2232, 15.6267),
    "ARCTIC_ALERT_NUNAVUT": (82.5018, -62.3481),
    "ARCTIC_TROMSO_FJORD": (69.6492, 18.9553),
    "PACIFIC_VANCOUVER_COAST": (49.2827, -123.1207),
    "ATLANTIC_REYKJAVIK_FJORD": (64.1466, -21.9426),
    "GREENLAND_THULE_ICE": (76.5312, -68.7032),
    "ANTARCTIC_MCMURDO_RIDGE": (-77.8419, 166.6863),
    "ANTARCTIC_VOSTOK_PLATEAU": (-78.4645, 106.8373),
    "SIBERIA_YAKUTSK_PERMAFROST": (62.0397, 129.7422),
}

DEFAULT_TLES: list[tuple[str, str, str]] = [
    (
        "ISS (ZARYA)",
        "1 25544U 98067A   26085.51234567  .00016717  00000-0  10270-3 0  9993",
        "2 25544  51.6416  30.2981 0005423 147.2351 213.0882 15.49415352445121",
    ),
    (
        "NOAA-19 (REF)",
        "1 33591U 09005A   26085.50000000  .00000056  00000-0  34125-4 0  9992",
        "2 33591  99.1456 120.4567 0014234  45.1234 315.1234 14.12345678912345",
    ),
    (
        "METOP-B (REF)",
        "1 38771U 12049A   26085.40000000  .00000045  00000-0  28143-4 0  9990",
        "2 38771  98.7123  45.1234 0001234 120.1234 240.1234 14.21345678912345",
    ),
]

# Dark aerospace stylesheet
DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0b0f14;
    color: #d6e2ef;
    font-family: "Segoe UI", "Inter", "Consolas", sans-serif;
    font-size: 11px;
}
QGroupBox {
    border: 1px solid #1e2d3d;
    border-radius: 6px;
    margin-top: 8px;
    padding: 8px 6px 6px 6px;
    font-weight: 600;
    color: #6cc5f0;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QFrame#KpiCard {
    background-color: #111923;
    border: 1px solid #1f3144;
    border-radius: 6px;
}
QFrame#DialCard {
    background-color: #101720;
    border: 1px solid #1c2a3a;
    border-radius: 6px;
}
QPushButton {
    background-color: #172331;
    border: 1px solid #2b4259;
    border-radius: 4px;
    padding: 5px 8px;
    color: #d6e2ef;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1f3247;
    border-color: #4aa3df;
}
QPushButton:checked {
    background-color: #0e4a5e;
    border-color: #36d6f5;
    color: #e6fbff;
}
QPushButton#MasterRunBtn:checked {
    background-color: #135e3b;
    border-color: #3de091;
    color: #e9fff4;
}
QPushButton#DangerBtn {
    background-color: #3a1820;
    border-color: #9e3244;
}
QPushButton#DangerBtn:hover {
    background-color: #54202c;
}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #0f161f;
    border: 1px solid #283c50;
    border-radius: 4px;
    padding: 3px 6px;
    color: #e4eef7;
}
QPlainTextEdit, QTableWidget {
    background-color: #0c1219;
    border: 1px solid #1e2d3d;
    border-radius: 4px;
    gridline-color: #1a2735;
}
QHeaderView::section {
    background-color: #14202c;
    color: #7ccaf5;
    border: 1px solid #1e2d3d;
    padding: 4px;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #1e2d3d;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #121a24;
    color: #8fa6bc;
    padding: 6px 14px;
    border: 1px solid #1e2d3d;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #182738;
    color: #62d8ff;
    font-weight: 600;
}
QDial {
    background-color: #101720;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #1f3042;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 12px;
    margin: -5px 0;
    border-radius: 6px;
    background: #36c5f0;
}
QStatusBar {
    background-color: #0e151d;
    border-top: 1px solid #1e2d3d;
    color: #8fb8d8;
}
"""


# --- DATA CONTRACTS ---
@dataclass(frozen=True)
class EmitterControls:
    node_name: str = "ARCTIC_INUVIK_POLAR"
    custom_lat: float = 68.3607
    custom_lon: float = -133.5238
    use_custom_coords: bool = False
    satellite_mode: str = "AUTO_MAX_EL"  # or exact satellite name
    auto_cycle_nodes: bool = False
    pulse_mode: str = "AUTO"  # "AUTO" | "FORCE_IN" | "FORCE_OUT"
    filter_enabled: bool = True
    filter_low_hz: float = 0.8
    filter_high_hz: float = 48.0
    temp_offset_c: float = 0.0
    wind_speed_kmh: float = 28.0
    grey_opacity_bias_pct: float = 0.0
    moisture_bias_pct: float = 0.0
    pressure_anomaly_hpa: float = 0.0
    carrier_offset_mhz: float = 0.0
    manual_duty_override: bool = False
    manual_duty_ratio: float = 0.50
    max_duty_slew: float = 0.04
    polar_gain: float = 1.6
    harmonic_freq_hz: float = 12.0
    gate_freq_hz: float = 10.0
    cadence_ms: int = 1000
    ai_enabled: bool = True
    ai_interval: int = AI_EVAL_INTERVAL
    udp_enabled: bool = True
    recording_enabled: bool = True


@dataclass(frozen=True)
class TelemetryPacket:
    utc_timestamp: str
    node_location: str
    antenna_pulse_state: str
    profile_tag: str
    satellite_identifier: str
    sub_satellite_latitude: float
    sub_satellite_longitude: float
    topocentric_elevation: float
    topocentric_azimuth: float
    orbital_range_km: float
    doppler_shift_khz: float
    ambient_temp_c: float
    arctic_wind_chill_c: float
    dew_point_c: float
    vapor_pressure_hpa: float
    sky_grey_opacity_pct: float
    cloud_optical_depth: float
    atmospheric_moisture_rh: float
    barometric_pressure_hpa: float
    carrier_freq_mhz: float
    wavelength_m: float
    fspl_db: float
    transistor_duty_ratio: float
    spectral_peak_hz: float
    e21_spatial_energy: float
    x3_spectral_moment: float
    bc2x_coupling_coeff: float
    bd_dynamics_peak: float
    omega_acid_complexity: float
    algo_132_em_yy_4dd: float
    ai_learning_summary: str
    ai_recommended_duty_shift: float


PACKET_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(TelemetryPacket))
INSERT_SQL = (
    f"INSERT INTO polar_telemetry_stream ({', '.join(PACKET_FIELDS)}) "
    f"VALUES ({', '.join('?' for _ in PACKET_FIELDS)})"
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS polar_telemetry_stream (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    utc_timestamp TEXT NOT NULL,
    node_location TEXT NOT NULL,
    antenna_pulse_state TEXT NOT NULL,
    profile_tag TEXT NOT NULL,
    satellite_identifier TEXT NOT NULL,
    sub_satellite_latitude REAL,
    sub_satellite_longitude REAL,
    topocentric_elevation REAL,
    topocentric_azimuth REAL,
    orbital_range_km REAL,
    doppler_shift_khz REAL,
    ambient_temp_c REAL,
    arctic_wind_chill_c REAL,
    dew_point_c REAL,
    vapor_pressure_hpa REAL,
    sky_grey_opacity_pct REAL,
    cloud_optical_depth REAL,
    atmospheric_moisture_rh REAL,
    barometric_pressure_hpa REAL,
    carrier_freq_mhz REAL,
    wavelength_m REAL,
    fspl_db REAL,
    transistor_duty_ratio REAL,
    spectral_peak_hz REAL,
    e21_spatial_energy REAL,
    x3_spectral_moment REAL,
    bc2x_coupling_coeff REAL,
    bd_dynamics_peak REAL,
    omega_acid_complexity REAL,
    algo_132_em_yy_4dd REAL,
    ai_learning_summary TEXT,
    ai_recommended_duty_shift REAL
);
CREATE INDEX IF NOT EXISTS idx_polar_v4_ts_node
    ON polar_telemetry_stream(utc_timestamp, node_location);
"""


@dataclass(frozen=True)
class SatelliteSnapshot:
    name: str
    sub_lat: float
    sub_lon: float
    alt_deg: float
    az_deg: float
    range_km: float
    doppler_khz: float
    track_lons: np.ndarray
    track_lats: np.ndarray


@dataclass(frozen=True)
class CycleBundle:
    cycle: int
    packet: TelemetryPacket
    t_axis: np.ndarray
    ch_preview: np.ndarray  # shape (4, n_times)
    gate_wave: np.ndarray   # shape (n_times,)
    freqs: np.ndarray
    psd_db: np.ndarray
    ch_rms: np.ndarray      # shape (N_CHANNELS,)
    sat_snapshots: list[SatelliteSnapshot]
    raw_filtered: np.ndarray  # for optional MNE .fif snapshot export


# --- PURE MATH & PHYSICS HELPERS ---
def wind_chill_c(temp_c: float, wind_kmh: float) -> float:
    """Environment Canada / NWS wind chill formula; valid for T <= 10 C, V >= 4.8 km/h."""
    if temp_c > 10.0 or wind_kmh < 4.8:
        return temp_c
    v016 = wind_kmh**0.16
    return 13.12 + (0.6215 * temp_c) - (11.37 * v016) + (0.3965 * temp_c * v016)


def magnus_dew_point_and_vp(temp_c: float, rh_pct: float) -> tuple[float, float]:
    """Magnus-Tetens dew point (C) and actual vapor pressure (hPa)."""
    rh = max(1.0, min(100.0, rh_pct))
    a, b = 17.625, 243.04
    e_s = 6.1094 * math.exp((a * temp_c) / (temp_c + b))
    e_act = e_s * (rh / 100.0)
    gamma = math.log(rh / 100.0) + ((a * temp_c) / (b + temp_c))
    td = (b * gamma) / max(a - gamma, 1e-6)
    return td, e_act


def split_antimeridian(lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaN breaks where orbital ground track wraps across +/-180 deg."""
    if lons.size < 2:
        return lons, lats
    jumps = np.where(np.abs(np.diff(lons)) > 180.0)[0] + 1
    if jumps.size == 0:
        return lons, lats
    return np.insert(lons, jumps, np.nan), np.insert(lats, jumps, np.nan)


def compute_omega_and_132(
    tensor: np.ndarray,
    sfreq: float,
    alt_deg: float,
    wc_c: float,
    sky_opacity: float,
    moisture_rh: float,
    duty_ratio: float,
) -> tuple[float, float, float, float, float, float, float, np.ndarray, np.ndarray]:
    """
    Fully vectorized calculation of:
      1) -> E21.X3BC2X-%--> + 21 * BD^2
      2) -> 132.EmYY4Dd286+91-->
    """
    clean = np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    nperseg = min(512, clean.shape[1])
    freqs, psd = signal.welch(clean[0], fs=sfreq, window="hann", nperseg=nperseg)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-24))
    peak_hz = float(freqs[int(np.argmax(psd))])

    e21 = float(np.mean(clean * clean))
    q75, q25 = np.percentile(clean, [75, 25])
    x3 = float(q75 - q25)
    bc2x = float(np.std(clean) / (np.mean(np.abs(clean)) + 1e-12))
    bd = float(np.max(clean) - np.min(clean))
    bd_sq = bd * bd

    polar_weight = (
        1.0
        + (abs(wc_c) * 0.001)
        + (0.002 * alt_deg)
        + (0.25 * duty_ratio)
        + (0.0015 * sky_opacity)
    )
    omega = float(((e21 * x3 * bc2x * polar_weight) + (21.0 * bd_sq)) * 1e12)

    em = np.sqrt(np.mean(np.square(clean), axis=1))
    yy = np.mean(np.abs(np.gradient(clean, axis=1)), axis=1) * (1.0 + moisture_rh * 0.01)
    d4 = np.mean(np.abs(np.diff(clean, n=4, axis=1)), axis=1)
    raw_132 = np.mean(132.0 * (em * yy) * (4.0 * d4)) * 1e18
    algo_132 = float(raw_132 + (286.0 * (polar_weight * 1e-2)) + 91.0)

    return peak_hz, e21, x3, bc2x, bd, omega, algo_132, freqs, psd_db


# --- WORKER 1: ASYNC PERSISTENCE & TELEMETRY BUS ---
class PersistenceWorker(QThread):
    status_msg = pyqtSignal(str)

    def __init__(self, db_path: str, log_path: str, jsonl_path: str, udp_host: str, udp_port: int) -> None:
        super().__init__()
        self.db_path = db_path
        self.log_path = log_path
        self.jsonl_path = jsonl_path
        self.udp_target = (udp_host, udp_port)
        self._q: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=256)
        self._stop_evt = threading.Event()
        self.rows_written = 0

    def enqueue_packet(self, packet: TelemetryPacket, send_udp: bool) -> None:
        try:
            self._q.put_nowait(("packet", (packet, send_udp)))
        except queue.Full:
            pass  # Avoid stalling real-time DSP under heavy disk pressure

    def request_flush(self) -> None:
        try:
            self._q.put_nowait(("flush", None))
        except queue.Full:
            pass

    def stop(self) -> None:
        self._stop_evt.set()
        try:
            self._q.put_nowait(("stop", None))
        except queue.Full:
            pass
        self.wait(3000)

    def run(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(SCHEMA_SQL)
        conn.commit()
        cursor = conn.cursor()

        jsonl_fh = Path(self.jsonl_path).open("a", encoding="utf-8")

        logger = logging.getLogger("PolarOmegaV4")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        handler = RotatingFileHandler(self.log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        pending: list[tuple] = []

        def flush_db() -> None:
            if pending:
                cursor.executemany(INSERT_SQL, pending)
                conn.commit()
                self.rows_written += len(pending)
                pending.clear()
                self.status_msg.emit(f"DB flushed ({self.rows_written} rows total)")

        try:
            while not self._stop_evt.is_set() or not self._q.empty():
                try:
                    kind, payload = self._q.get(timeout=0.25)
                except queue.Empty:
                    continue

                if kind == "stop":
                    break
                if kind == "flush":
                    flush_db()
                    continue

                packet, send_udp = payload  # type: ignore[misc]
                pending.append(astuple(packet))
                if len(pending) >= BATCH_SIZE:
                    flush_db()

                raw_json = json.dumps(
                    {f: getattr(packet, f) for f in PACKET_FIELDS},
                    separators=(",", ":"),
                )
                jsonl_fh.write(raw_json + "\n")
                jsonl_fh.flush()

                if send_udp:
                    try:
                        sock.sendto(raw_json.encode("utf-8"), self.udp_target)
                    except OSError:
                        pass

                logger.info(
                    "node=%s sat=%s state=%s wc=%.1fC td=%.1fC grey=%.1f%% rh=%.1f%% duty=%.3f shift=%+.3f ai=%s",
                    packet.node_location,
                    packet.satellite_identifier,
                    packet.antenna_pulse_state,
                    packet.arctic_wind_chill_c,
                    packet.dew_point_c,
                    packet.sky_grey_opacity_pct,
                    packet.atmospheric_moisture_rh,
                    packet.transistor_duty_ratio,
                    packet.ai_recommended_duty_shift,
                    packet.ai_learning_summary,
                )
        finally:
            flush_db()
            conn.close()
            jsonl_fh.close()
            sock.close()
            handler.close()


# --- WORKER 2: NON-BLOCKING GOOGLE GENAI ANALYST ---
class AIAnalystWorker(QThread):
    advice_ready = pyqtSignal(str, float, str)  # summary, duty_shift, mode_badge

    def __init__(self, model_name: str, ai_allowed: bool) -> None:
        super().__init__()
        self.model_name = model_name
        self.ai_allowed = ai_allowed
        self._q: queue.Queue[tuple[str, list[dict[str, float]], bool]] = queue.Queue(maxsize=1)
        self._stop_evt = threading.Event()
        self._client = None

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if self.ai_allowed and GENAI_AVAILABLE and api_key:
            try:
                self._client = genai.Client(api_key=api_key)
            except Exception:
                self._client = None

    @property
    def is_live(self) -> bool:
        return self._client is not None

    def set_model_name(self, name: str) -> None:
        clean = name.strip()
        if clean:
            self.model_name = clean

    def submit_window(self, node_name: str, window: list[dict[str, float]], use_cloud: bool) -> None:
        # Latest-wins coalescing queue prevents stale backlog
        while True:
            try:
                self._q.put_nowait((node_name, window, use_cloud))
                break
            except queue.Full:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass

    def stop(self) -> None:
        self._stop_evt.set()
        self.wait(3000)

    def _local_heuristic(self, window: list[dict[str, float]], reason: str) -> tuple[str, float, str]:
        avg_wc = float(np.mean([h["wind_chill_c"] for h in window]))
        avg_op = float(np.mean([h["sky_opacity_pct"] for h in window]))
        avg_rh = float(np.mean([h["moisture_rh_pct"] for h in window]))
        avg_132 = float(np.mean([h["algo_132"] for h in window]))
        shift = float(np.clip(((avg_op - 80.0) * 0.002) - ((avg_wc + 40.0) * 0.001), -0.10, 0.10))
        summary = (
            f"{reason} | WC={avg_wc:.1f}C Grey={avg_op:.1f}% "
            f"RH={avg_rh:.1f}% 132={avg_132:.2f}"
        )
        return summary, round(shift, 4), "LOCAL"

    def run(self) -> None:
        try:
            while not self._stop_evt.is_set():
                try:
                    node_name, window, use_cloud = self._q.get(timeout=0.25)
                except queue.Empty:
                    continue

                if not window:
                    continue

                if not use_cloud or self._client is None:
                    reason = "Heuristic" if self._client is None else "AI paused"
                    summary, shift, mode = self._local_heuristic(window, reason)
                    self.advice_ready.emit(summary, shift, mode)
                    continue

                prompt = (
                    "You are a telemetry analyst for a simulated ice-horizon atmospheric and RF console. "
                    f"Active node: {node_name}. Rolling window JSON: {json.dumps(window)}. "
                    "Return a concise technical trend summary (under 18 words) and a bounded "
                    "duty_shift between -0.10 and 0.10."
                )
                try:
                    response = self._client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=genai_types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=TelemetryAdvice,
                            temperature=0.2,
                        ),
                    )
                    parsed = response.parsed
                    if parsed is not None:
                        summary = str(parsed.summary).strip()[:160]
                        shift = float(np.clip(float(parsed.duty_shift), -0.10, 0.10))
                    else:
                        raw = json.loads(response.text or "{}")
                        summary = str(raw.get("summary", "Grey-sky trend nominal.")).strip()[:160]
                        shift = float(np.clip(float(raw.get("duty_shift", 0.0)), -0.10, 0.10))
                    self.advice_ready.emit(summary, round(shift, 4), f"LIVE:{self.model_name}")
                except Exception as exc:
                    summary, shift, _ = self._local_heuristic(window, f"Fallback({type(exc).__name__})")
                    self.advice_ready.emit(summary, shift, "FALLBACK")
        finally:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass


# --- WORKER 3: REAL-TIME DSP + SKYFIELD + TELEMETRY ENGINE ---
class SimulationEngine(QThread):
    cycle_ready = pyqtSignal(object)  # emits CycleBundle
    log_event = pyqtSignal(str)

    def __init__(self, initial_controls: EmitterControls, ai_worker: AIAnalystWorker, persister: PersistenceWorker) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._controls = initial_controls
        self._ai_worker = ai_worker
        self._persister = persister

        self._stop_evt = threading.Event()
        self._paused = False
        self._wake_evt = threading.Event()
        self._rng = np.random.default_rng()

        self._ai_history: deque[dict[str, float]] = deque(maxlen=12)
        self._ai_summary = "AI engine ready (awaiting window)."
        self._ai_shift = 0.0
        self._prev_duty = 0.50

        self._ts = load.timescale()
        self._satellites: list[EarthSatellite] = [
            EarthSatellite(l1, l2, name, self._ts) for name, l1, l2 in DEFAULT_TLES
        ]

        self._n_times = int(SFREQ * CHUNK_DURATION_S)
        self._t_vec = np.linspace(0.0, CHUNK_DURATION_S, self._n_times, endpoint=False)
        self._filter_cfg: tuple[float, float] = (0.0, 0.0)
        self._sos: np.ndarray | None = None
        self._zi: np.ndarray | None = None
        self._rebuild_filter(initial_controls.filter_low_hz, initial_controls.filter_high_hz)

        self._node_keys = list(GLOBAL_NODES.keys())
        self._cycle = 0
        self._track_cache_cycle = -999
        self._track_cache_node = ""
        self._cached_tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def update_controls(self, controls: EmitterControls) -> None:
        with self._lock:
            self._controls = controls

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
        self._wake_evt.set()

    def set_ai_result(self, summary: str, duty_shift: float) -> None:
        with self._lock:
            self._ai_summary = summary
            self._ai_shift = duty_shift

    def trigger_ai_now(self) -> None:
        with self._lock:
            node = self._controls.node_name
            ai_on = self._controls.ai_enabled
            window = list(self._ai_history)
        if window:
            self._ai_worker.submit_window(node, window, ai_on)
            self.log_event.emit("Manual AI window evaluation queued.")

    def replace_satellites(self, tle_triplets: list[tuple[str, str, str]]) -> list[str]:
        sats = [EarthSatellite(l1, l2, name, self._ts) for name, l1, l2 in tle_triplets]
        with self._lock:
            self._satellites = sats
            self._track_cache_cycle = -999
        names = [s.name for s in sats]
        self.log_event.emit(f"Loaded {len(sats)} TLE satellite(s): {', '.join(names)}")
        return names

    def get_satellite_names(self) -> list[str]:
        with self._lock:
            return [s.name for s in self._satellites]

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        self.wait(3000)

    def _rebuild_filter(self, low_hz: float, high_hz: float) -> None:
        nyq = SFREQ * 0.5
        lo = max(0.2, min(low_hz, nyq - 2.0))
        hi = max(lo + 1.0, min(high_hz, nyq - 0.5))
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=SFREQ, output="sos")
        self._sos = sos
        self._zi = np.zeros((sos.shape[0], N_CHANNELS, 2), dtype=np.float64)
        self._filter_cfg = (low_hz, high_hz)

    def _compute_sat_snapshots(
        self,
        sats: list[EarthSatellite],
        lat: float,
        lon: float,
        dt_utc: datetime,
        node_key: str,
    ) -> list[SatelliteSnapshot]:
        t = self._ts.from_datetime(dt_utc)
        observer = wgs84.latlon(lat, lon)

        refresh_tracks = (
            self._track_cache_node != node_key
            or (self._cycle - self._track_cache_cycle) >= 12
        )
        if refresh_tracks:
            future_dts = [dt_utc + timedelta(minutes=m) for m in range(0, 96, 3)]
            t_arr = self._ts.from_datetimes(future_dts)
            new_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for sat in sats:
                sub = wgs84.subpoint_of(sat.at(t_arr))
                new_cache[sat.name] = split_antimeridian(
                    np.asarray(sub.longitude.degrees, dtype=np.float64),
                    np.asarray(sub.latitude.degrees, dtype=np.float64),
                )
            self._cached_tracks = new_cache
            self._track_cache_cycle = self._cycle
            self._track_cache_node = node_key

        snapshots: list[SatelliteSnapshot] = []
        for sat in sats:
            topo = (sat - observer).at(t)
            alt, az, dist = topo.altaz()
            sp = wgs84.subpoint_of(sat.at(t))

            pos = topo.position.km
            vel = topo.velocity.km_per_s
            rng_km = float(dist.km)
            range_rate_km_s = float(np.dot(pos, vel) / (np.linalg.norm(pos) + 1e-12))
            doppler_khz = -(range_rate_km_s * 1000.0 / SPEED_OF_LIGHT_M_S) * 137.5 * 1000.0

            tlons, tlats = self._cached_tracks.get(sat.name, (np.array([]), np.array([])))
            snapshots.append(
                SatelliteSnapshot(
                    name=sat.name,
                    sub_lat=float(sp.latitude.degrees),
                    sub_lon=float(sp.longitude.degrees),
                    alt_deg=float(alt.degrees),
                    az_deg=float(az.degrees),
                    range_km=rng_km,
                    doppler_khz=doppler_khz,
                    track_lons=tlons,
                    track_lats=tlats,
                )
            )
        return snapshots

    def run(self) -> None:
        while not self._stop_evt.is_set():
            cycle_start = time.monotonic()
            with self._lock:
                paused = self._paused
                ctrl = self._controls
                sats = list(self._satellites)
                ai_summary = self._ai_summary
                ai_shift = self._ai_shift

            if paused:
                self._wake_evt.wait(0.15)
                self._wake_evt.clear()
                continue

            self._cycle += 1
            dt_utc = datetime.now(tz=timezone.utc)

            if ctrl.use_custom_coords:
                node_name = f"CUSTOM_{ctrl.custom_lat:+.2f}_{ctrl.custom_lon:+.2f}"
                lat, lon = ctrl.custom_lat, ctrl.custom_lon
            elif ctrl.auto_cycle_nodes:
                node_name = self._node_keys[self._cycle % len(self._node_keys)]
                lat, lon = GLOBAL_NODES[node_name]
            else:
                node_name = ctrl.node_name
                lat, lon = GLOBAL_NODES.get(node_name, (68.3607, -133.5238))

            snapshots = self._compute_sat_snapshots(sats, lat, lon, dt_utc, node_name)
            if ctrl.satellite_mode == "AUTO_MAX_EL":
                active_sat = max(snapshots, key=lambda s: s.alt_deg)
            else:
                active_sat = next(
                    (s for s in snapshots if s.name == ctrl.satellite_mode),
                    snapshots[0],
                )

            if ctrl.pulse_mode == "AUTO":
                pulse_state = ANTENNA_PULSE_SEQ[(self._cycle - 1) % len(ANTENNA_PULSE_SEQ)]
            elif ctrl.pulse_mode == "FORCE_IN":
                pulse_state = "IN"
            else:
                pulse_state = "OUT"

            profile_tag = PROFILE_TAGS[(self._cycle - 1) % len(PROFILE_TAGS)]

            # Physical atmospheric simulation model
            phase = math.sin(self._cycle * 0.22)
            ambient_temp_c = (-18.0 - (abs(lat) * 0.34)) - (active_sat.alt_deg * 0.04) + (phase * 3.8) + ctrl.temp_offset_c
            wc_c = wind_chill_c(ambient_temp_c, ctrl.wind_speed_kmh)

            sky_opacity = float(
                np.clip(76.0 + (abs(lat) * 0.18) + (phase * 8.5) + ctrl.grey_opacity_bias_pct, 5.0, 99.5)
            )
            transmittance = max(1.0 - (sky_opacity / 100.0), 0.005)
            optical_depth = float(-math.log(transmittance))

            moisture_rh = float(
                np.clip(80.0 + (math.cos(self._cycle * 0.17) * 10.0) + ctrl.moisture_bias_pct, 10.0, 99.0)
            )
            dew_pt_c, vapor_hpa = magnus_dew_point_and_vp(ambient_temp_c, moisture_rh)
            pressure_hpa = float(1013.25 - (sky_opacity * 0.26) + (phase * 5.0) + ctrl.pressure_anomaly_hpa)

            # RF link budget + carrier scaling + slew-rate-limited duty ratio
            carrier_mhz = float(
                max(30.0, 137.5 + max(0.0, active_sat.alt_deg) * 0.15 + (moisture_rh * 0.008) + ctrl.carrier_offset_mhz)
            )
            wavelength_m = float(SPEED_OF_LIGHT_M_S / (carrier_mhz * 1e6))
            fspl_db = float(32.44 + 20.0 * math.log10(carrier_mhz) + 20.0 * math.log10(max(active_sat.range_km, 1.0)))

            if ctrl.manual_duty_override:
                target_duty = float(np.clip(ctrl.manual_duty_ratio, 0.05, 0.95))
            else:
                base_duty = 0.50 + (active_sat.alt_deg / 180.0) - (abs(wc_c) * 0.002)
                target_duty = float(np.clip(base_duty + ai_shift, 0.05, 0.95))

            delta = float(np.clip(target_duty - self._prev_duty, -ctrl.max_duty_slew, ctrl.max_duty_slew))
            duty_ratio = float(np.clip(self._prev_duty + delta, 0.05, 0.95))
            self._prev_duty = duty_ratio

            # Signal synthesis (21 channels)
            harmonic_base = (
                np.sin(2.0 * np.pi * ctrl.harmonic_freq_hz * self._t_vec) * 1.5e-6
                + np.cos(2.0 * np.pi * min(ctrl.harmonic_freq_hz * 2.3, 180.0) * self._t_vec) * 0.6e-6
            )
            transistor_gate = signal.square(2.0 * np.pi * ctrl.gate_freq_hz * self._t_vec, duty=duty_ratio) * 0.25e-6
            raw_matrix = (
                self._rng.standard_normal((N_CHANNELS, self._n_times)) * (0.8e-6 * ctrl.polar_gain)
                + harmonic_base
                + transistor_gate
            )

            # Stateful continuous SOS bandpass filtering
            if ctrl.filter_enabled:
                if (ctrl.filter_low_hz, ctrl.filter_high_hz) != self._filter_cfg:
                    self._rebuild_filter(ctrl.filter_low_hz, ctrl.filter_high_hz)
                assert self._sos is not None and self._zi is not None
                processed, self._zi = signal.sosfilt(self._sos, raw_matrix, axis=1, zi=self._zi)
            else:
                processed = raw_matrix

            peak_hz, e21, x3, bc2x, bd, omega_val, algo_132, freqs, psd_db = compute_omega_and_132(
                processed, SFREQ, active_sat.alt_deg, wc_c, sky_opacity, moisture_rh, duty_ratio
            )

            self._ai_history.append(
                {
                    "wind_chill_c": round(wc_c, 2),
                    "sky_opacity_pct": round(sky_opacity, 2),
                    "moisture_rh_pct": round(moisture_rh, 2),
                    "omega_complexity": round(omega_val, 4),
                    "algo_132": round(algo_132, 4),
                    "duty_ratio": round(duty_ratio, 3),
                }
            )
            if self._cycle == 1 or self._cycle % max(1, ctrl.ai_interval) == 0:
                self._ai_worker.submit_window(node_name, list(self._ai_history), ctrl.ai_enabled)

            packet = TelemetryPacket(
                utc_timestamp=dt_utc.isoformat(),
                node_location=node_name,
                antenna_pulse_state=pulse_state,
                profile_tag=profile_tag,
                satellite_identifier=active_sat.name,
                sub_satellite_latitude=active_sat.sub_lat,
                sub_satellite_longitude=active_sat.sub_lon,
                topocentric_elevation=active_sat.alt_deg,
                topocentric_azimuth=active_sat.az_deg,
                orbital_range_km=active_sat.range_km,
                doppler_shift_khz=active_sat.doppler_khz * (carrier_mhz / 137.5),
                ambient_temp_c=ambient_temp_c,
                arctic_wind_chill_c=wc_c,
                dew_point_c=dew_pt_c,
                vapor_pressure_hpa=vapor_hpa,
                sky_grey_opacity_pct=sky_opacity,
                cloud_optical_depth=optical_depth,
                atmospheric_moisture_rh=moisture_rh,
                barometric_pressure_hpa=pressure_hpa,
                carrier_freq_mhz=carrier_mhz,
                wavelength_m=wavelength_m,
                fspl_db=fspl_db,
                transistor_duty_ratio=duty_ratio,
                spectral_peak_hz=peak_hz,
                e21_spatial_energy=e21,
                x3_spectral_moment=x3,
                bc2x_coupling_coeff=bc2x,
                bd_dynamics_peak=bd,
                omega_acid_complexity=omega_val,
                algo_132_em_yy_4dd=algo_132,
                ai_learning_summary=ai_summary,
                ai_recommended_duty_shift=ai_shift,
            )

            if ctrl.recording_enabled:
                self._persister.enqueue_packet(packet, ctrl.udp_enabled)

            ch_rms = np.sqrt(np.mean(np.square(processed), axis=1)) * 1e6  # µV RMS
            bundle = CycleBundle(
                cycle=self._cycle,
                packet=packet,
                t_axis=self._t_vec,
                ch_preview=processed[:4] * 1e6,
                gate_wave=transistor_gate * 1e6,
                freqs=freqs,
                psd_db=psd_db,
                ch_rms=ch_rms,
                sat_snapshots=snapshots,
                raw_filtered=processed,
            )
            self.cycle_ready.emit(bundle)

            target_s = ctrl.cadence_ms / 1000.0
            elapsed = time.monotonic() - cycle_start
            remaining = target_s - elapsed
            if remaining > 0.0:
                self._wake_evt.wait(remaining)
                self._wake_evt.clear()


# --- REUSABLE HARDWARE-STYLE WIDGETS ---
class RotaryDialWidget(QFrame):
    """Tactile rotary QDial paired with scaled float readout."""

    value_changed = pyqtSignal(float)

    def __init__(
        self,
        title: str,
        min_val: float,
        max_val: float,
        default_val: float,
        step: float,
        unit: str = "",
        fmt: str = "{:+.1f}",
    ) -> None:
        super().__init__()
        self.setObjectName("DialCard")
        self._step = step
        self._unit = unit
        self._fmt = fmt

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(2)

        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("color: #9ec0dc; font-size: 10px; font-weight: 600;")

        self.dial = QDial()
        self.dial.setNotchesVisible(True)
        self.dial.setMinimum(int(round(min_val / step)))
        self.dial.setMaximum(int(round(max_val / step)))
        self.dial.setValue(int(round(default_val / step)))
        self.dial.setFixedSize(64, 64)

        self.readout = QLabel(self._format(default_val))
        self.readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.readout.setStyleSheet(
            "color: #4ee1ff; font-family: Consolas, monospace; font-size: 11px; font-weight: 700;"
        )

        self.dial.valueChanged.connect(self._on_int_changed)
        layout.addWidget(lbl)
        layout.addWidget(self.dial, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.readout)

    def _format(self, val: float) -> str:
        return f"{self._fmt.format(val)}{self._unit}"

    def _on_int_changed(self, iv: int) -> None:
        val = iv * self._step
        self.readout.setText(self._format(val))
        self.value_changed.emit(val)

    def value(self) -> float:
        return self.dial.value() * self._step

    def set_value(self, val: float) -> None:
        self.dial.setValue(int(round(val / self._step)))


class KpiCard(QFrame):
    def __init__(self, title: str, accent: str = "#4ee1ff") -> None:
        super().__init__()
        self.setObjectName("KpiCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(64)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(1)

        t_lbl = QLabel(title.upper())
        t_lbl.setStyleSheet("color: #7e9bb6; font-size: 9px; font-weight: 700; letter-spacing: 0.6px;")
        self.val_lbl = QLabel("--")
        self.val_lbl.setStyleSheet(
            f"color: {accent}; font-family: Consolas, monospace; font-size: 15px; font-weight: 700;"
        )
        self.sub_lbl = QLabel("")
        self.sub_lbl.setStyleSheet("color: #9cb4ca; font-size: 10px;")

        layout.addWidget(t_lbl)
        layout.addWidget(self.val_lbl)
        layout.addWidget(self.sub_lbl)

    def set_reading(self, value: str, sub: str = "") -> None:
        self.val_lbl.setText(value)
        self.sub_lbl.setText(sub)


class TleImportDialog(QDialog):
    """Modal editor letting operators paste fresh 3LE/TLE sets at runtime."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Custom TLE Constellation (3-Line Format)")
        self.resize(620, 320)

        layout = QVBoxLayout(self)
        info = QLabel(
            "Paste one or more satellites in 3-line format (Name / Line 1 / Line 2), e.g. from CelesTrak:"
        )
        self.editor = QPlainTextEdit()
        sample = "\n".join(f"{n}\n{l1}\n{l2}" for n, l1, l2 in DEFAULT_TLES)
        self.editor.setPlainText(sample)
        self.editor.setFont(QFont("Consolas", 10))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout.addWidget(info)
        layout.addWidget(self.editor)
        layout.addWidget(buttons)

    def parse_triplets(self) -> list[tuple[str, str, str]]:
        lines = [ln.strip() for ln in self.editor.toPlainText().splitlines() if ln.strip()]
        if len(lines) < 3 or len(lines) % 3 != 0:
            raise ValueError("Expected multiples of 3 non-empty lines (Name, Line 1, Line 2).")
        triplets: list[tuple[str, str, str]] = []
        for idx in range(0, len(lines), 3):
            name, l1, l2 = lines[idx], lines[idx + 1], lines[idx + 2]
            if not (l1.startswith("1 ") and l2.startswith("2 ")):
                raise ValueError(f"Malformed TLE lines for '{name}'. Line 1 must start with '1 ', Line 2 with '2 '.")
            triplets.append((name, l1, l2))
        return triplets


# --- MAIN PYQT6 CONSOLE ---
class MainWindow(QMainWindow):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.setWindowTitle("Polar-Aero Omega v4.0 — Ice-Horizon Telemetry & RF Simulation Workbench")
        self.resize(1520, 920)
        self.args = args

        pg.setConfigOptions(antialias=True, background="#0c1219", foreground="#c9d8e7")

        self._controls = EmitterControls(
            ai_enabled=not args.disable_ai,
            ai_interval=args.ai_interval,
        )
        self._packet_ring: deque[TelemetryPacket] = deque(maxlen=HISTORY_LEN)
        self._last_bundle: CycleBundle | None = None

        # Start backend workers
        self.persister = PersistenceWorker(
            args.db, args.log, args.jsonl, args.udp_target, args.udp_port
        )
        self.ai_worker = AIAnalystWorker(args.gemini_model, not args.disable_ai)
        self.engine = SimulationEngine(self._controls, self.ai_worker, self.persister)

        self._build_ui()
        self._connect_signals()

        self.persister.start()
        self.ai_worker.start()
        self.engine.start()

        mode_str = f"LIVE ({args.gemini_model})" if self.ai_worker.is_live else "LOCAL HEURISTIC"
        self._append_log(f"Workbench online | AI: {mode_str} | UDP target: {args.udp_target}:{args.udp_port}")

    # --- UI CONSTRUCTION ---
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # Top KPI strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.kpi_temp = KpiCard("Wind Chill / Amb", "#5ce1e6")
        self.kpi_dew = KpiCard("Dew Pt / Vapor", "#78b8ff")
        self.kpi_sky = KpiCard("Grey-Sky / τ", "#c2d4e6")
        self.kpi_rf = KpiCard("Carrier / FSPL", "#f7c948")
        self.kpi_duty = KpiCard("Duty Ratio / Δ", "#4ee08a")
        self.kpi_sat = KpiCard("Tracked Sat", "#a792ff")
        self.kpi_omega = KpiCard("Omega Complexity", "#ff8c66")
        self.kpi_132 = KpiCard("132.EmYY4Dd286+91", "#ff68a8")
        for card in (
            self.kpi_temp, self.kpi_dew, self.kpi_sky, self.kpi_rf,
            self.kpi_duty, self.kpi_sat, self.kpi_omega, self.kpi_132,
        ):
            kpi_row.addWidget(card)
        root_layout.addLayout(kpi_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_control_panel())
        splitter.addWidget(self._build_right_tabs())
        splitter.setSizes([380, 1140])
        root_layout.addWidget(splitter, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready — simulation loop running.")

    def _build_left_control_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(430)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 4, 8, 8)
        layout.setSpacing(6)

        # 1) Master switches
        sw_group = QGroupBox("Master Operatives & Switches")
        sw_grid = QGridLayout(sw_group)

        self.btn_run = QPushButton("● ENGINE ACTIVE")
        self.btn_run.setObjectName("MasterRunBtn")
        self.btn_run.setCheckable(True)
        self.btn_run.setChecked(True)

        self.btn_auto_node = QPushButton("Cycle Global Nodes")
        self.btn_auto_node.setCheckable(True)

        self.btn_ai = QPushButton("AI Adaptive Loop")
        self.btn_ai.setCheckable(True)
        self.btn_ai.setChecked(self._controls.ai_enabled)

        self.btn_filter = QPushButton("SOS Bandpass ON")
        self.btn_filter.setCheckable(True)
        self.btn_filter.setChecked(True)

        self.btn_udp = QPushButton("UDP Stream ON")
        self.btn_udp.setCheckable(True)
        self.btn_udp.setChecked(True)

        self.btn_record = QPushButton("DB / JSONL Rec ON")
        self.btn_record.setCheckable(True)
        self.btn_record.setChecked(True)

        self.btn_manual_duty = QPushButton("Manual Duty Override")
        self.btn_manual_duty.setCheckable(True)

        self.btn_custom_coords = QPushButton("Use Custom Lat/Lon")
        self.btn_custom_coords.setCheckable(True)

        sw_grid.addWidget(self.btn_run, 0, 0, 1, 2)
        sw_grid.addWidget(self.btn_auto_node, 1, 0)
        sw_grid.addWidget(self.btn_ai, 1, 1)
        sw_grid.addWidget(self.btn_filter, 2, 0)
        sw_grid.addWidget(self.btn_udp, 2, 1)
        sw_grid.addWidget(self.btn_record, 3, 0)
        sw_grid.addWidget(self.btn_manual_duty, 3, 1)
        sw_grid.addWidget(self.btn_custom_coords, 4, 0, 1, 2)
        layout.addWidget(sw_group)

        # 2) Node & Constellation selectors
        loc_group = QGroupBox("Ground Node & Orbital Target")
        loc_form = QFormLayout(loc_group)

        self.cmb_node = QComboBox()
        self.cmb_node.addItems(list(GLOBAL_NODES.keys()))

        coord_row = QHBoxLayout()
        self.spn_lat = QDoubleSpinBox()
        self.spn_lat.setRange(-90.0, 90.0)
        self.spn_lat.setDecimals(4)
        self.spn_lat.setValue(68.3607)
        self.spn_lon = QDoubleSpinBox()
        self.spn_lon.setRange(-180.0, 180.0)
        self.spn_lon.setDecimals(4)
        self.spn_lon.setValue(-133.5238)
        coord_row.addWidget(QLabel("Lat:"))
        coord_row.addWidget(self.spn_lat)
        coord_row.addWidget(QLabel("Lon:"))
        coord_row.addWidget(self.spn_lon)

        self.cmb_sat = QComboBox()
        self.cmb_sat.addItem("AUTO_MAX_EL")
        self.cmb_sat.addItems(self.engine.get_satellite_names())

        self.cmb_pulse = QComboBox()
        self.cmb_pulse.addItems(["AUTO", "FORCE_IN", "FORCE_OUT"])

        self.btn_import_tle = QPushButton("Import / Update Live TLEs...")

        loc_form.addRow("Station:", self.cmb_node)
        loc_form.addRow("Coords:", coord_row)
        loc_form.addRow("Satellite:", self.cmb_sat)
        loc_form.addRow("Pulse Gate:", self.cmb_pulse)
        loc_form.addRow(self.btn_import_tle)
        layout.addWidget(loc_group)

        # 3) Tactile Rotary Dials
        dial_group = QGroupBox("Atmospheric & Emitter Rotary Dials")
        dial_grid = QGridLayout(dial_group)
        dial_grid.setSpacing(6)

        self.dial_temp = RotaryDialWidget("Thermal Δ", -35.0, 20.0, 0.0, 0.5, "°C")
        self.dial_wind = RotaryDialWidget("Wind Speed", 0.0, 120.0, 28.0, 1.0, " km/h", "{:.0f}")
        self.dial_grey = RotaryDialWidget("Grey-Sky Δ", -30.0, 30.0, 0.0, 0.5, "%")
        self.dial_rh = RotaryDialWidget("Moisture Δ", -35.0, 35.0, 0.0, 0.5, "%")
        self.dial_freq = RotaryDialWidget("Carrier Δ", -15.0, 15.0, 0.0, 0.1, " MHz")
        self.dial_duty = RotaryDialWidget("Duty Trim", 0.05, 0.95, 0.50, 0.01, "", "{:.2f}")
        self.dial_gain = RotaryDialWidget("Polar Gain", 0.5, 5.0, 1.6, 0.1, "×", "{:.1f}")
        self.dial_press = RotaryDialWidget("Press Δ", -40.0, 40.0, 0.0, 1.0, " hPa", "{:+.0f}")

        dials = [
            self.dial_temp, self.dial_wind, self.dial_grey, self.dial_rh,
            self.dial_freq, self.dial_duty, self.dial_gain, self.dial_press,
        ]
        for idx, d in enumerate(dials):
            dial_grid.addWidget(d, idx // 4, idx % 4)
        layout.addWidget(dial_group)

        # 4) Precision Signal, Filter & Timing Controls
        dsp_group = QGroupBox("DSP Filter, Timing & Waveforms")
        dsp_form = QFormLayout(dsp_group)

        self.sld_harm = QSlider(Qt.Orientation.Horizontal)
        self.sld_harm.setRange(1, 45)
        self.sld_harm.setValue(12)
        self.lbl_harm = QLabel("12 Hz")
        harm_row = QHBoxLayout()
        harm_row.addWidget(self.sld_harm)
        harm_row.addWidget(self.lbl_harm)

        self.sld_gate = QSlider(Qt.Orientation.Horizontal)
        self.sld_gate.setRange(1, 40)
        self.sld_gate.setValue(10)
        self.lbl_gate = QLabel("10 Hz")
        gate_row = QHBoxLayout()
        gate_row.addWidget(self.sld_gate)
        gate_row.addWidget(self.lbl_gate)

        self.spn_f_lo = QDoubleSpinBox()
        self.spn_f_lo.setRange(0.2, 100.0)
        self.spn_f_lo.setValue(0.8)
        self.spn_f_lo.setSingleStep(0.2)
        self.spn_f_hi = QDoubleSpinBox()
        self.spn_f_hi.setRange(5.0, 240.0)
        self.spn_f_hi.setValue(48.0)
        self.spn_f_hi.setSingleStep(1.0)
        filt_row = QHBoxLayout()
        filt_row.addWidget(QLabel("Lo:"))
        filt_row.addWidget(self.spn_f_lo)
        filt_row.addWidget(QLabel("Hi:"))
        filt_row.addWidget(self.spn_f_hi)

        self.spn_slew = QDoubleSpinBox()
        self.spn_slew.setRange(0.005, 0.250)
        self.spn_slew.setDecimals(3)
        self.spn_slew.setSingleStep(0.005)
        self.spn_slew.setValue(0.040)

        self.spn_cadence = QSpinBox()
        self.spn_cadence.setRange(200, 3000)
        self.spn_cadence.setSingleStep(100)
        self.spn_cadence.setValue(1000)
        self.spn_cadence.setSuffix(" ms")

        self.spn_ai_int = QSpinBox()
        self.spn_ai_int.setRange(1, 30)
        self.spn_ai_int.setValue(self._controls.ai_interval)
        self.spn_ai_int.setSuffix(" cyc")

        self.edit_model = QLineEdit(self.args.gemini_model)

        dsp_form.addRow("Harmonic:", harm_row)
        dsp_form.addRow("Trans. Gate:", gate_row)
        dsp_form.addRow("Bandpass:", filt_row)
        dsp_form.addRow("Duty Slew:", self.spn_slew)
        dsp_form.addRow("Cadence:", self.spn_cadence)
        dsp_form.addRow("AI Interval:", self.spn_ai_int)
        dsp_form.addRow("AI Model:", self.edit_model)
        layout.addWidget(dsp_group)

        # 5) Presets & Actions
        preset_group = QGroupBox("Atmospheric Presets & Quick Ops")
        p_grid = QGridLayout(preset_group)
        self.btn_pre_arctic = QPushButton("Extreme Arctic Freeze")
        self.btn_pre_grey = QPushButton("Grey-Sky Saturation")
        self.btn_pre_van = QPushButton("Vancouver Coastal")
        self.btn_pre_reset = QPushButton("Nominal Reset")
        self.btn_pre_reset.setObjectName("DangerBtn")

        p_grid.addWidget(self.btn_pre_arctic, 0, 0)
        p_grid.addWidget(self.btn_pre_grey, 0, 1)
        p_grid.addWidget(self.btn_pre_van, 1, 0)
        p_grid.addWidget(self.btn_pre_reset, 1, 1)
        layout.addWidget(preset_group)

        layout.addStretch(1)
        scroll.setWidget(panel)
        return scroll

    def _build_right_tabs(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.addTab(self._build_telemetry_tab(), "Live Telemetry & RF")
        tabs.addTab(self._build_orbital_tab(), "Skyfield Radar & Global Grid")
        tabs.addTab(self._build_matrix_ai_tab(), "Channel Matrix, Passes & AI Ops")
        return tabs

    def _build_telemetry_tab(self) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setSpacing(6)

        # 1) Oscilloscope
        self.plot_scope = pg.PlotWidget(title="Multi-Channel Array Waveform (CH 1-4) + Transistor Gate")
        self.plot_scope.setLabel("left", "Amplitude", units="µV")
        self.plot_scope.setLabel("bottom", "Time", units="s")
        self.plot_scope.showGrid(x=True, y=True, alpha=0.2)
        self.plot_scope.addLegend(offset=(10, 10))
        colors = ["#38d9f5", "#ff9e5e", "#7ae582", "#c792ea"]
        self.scope_curves = [
            self.plot_scope.plot(pen=pg.mkPen(c, width=1.4), name=f"CH_{i+1:02d}")
            for i, c in enumerate(colors)
        ]
        self.gate_curve = self.plot_scope.plot(
            pen=pg.mkPen("#ffe066", width=1.2, style=Qt.PenStyle.DashLine), name="Gate"
        )

        # 2) Welch PSD
        self.plot_psd = pg.PlotWidget(title="Hann-Windowed Welch Power Spectral Density (CH_01)")
        self.plot_psd.setLabel("left", "PSD", units="dB/Hz")
        self.plot_psd.setLabel("bottom", "Frequency", units="Hz")
        self.plot_psd.setXRange(0, 120)
        self.plot_psd.showGrid(x=True, y=True, alpha=0.2)
        self.psd_curve = self.plot_psd.plot(pen=pg.mkPen("#4ee08a", width=1.8))
        self.peak_line = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("#ff6884", width=1.2, style=Qt.PenStyle.DashLine)
        )
        self.plot_psd.addItem(self.peak_line)

        # 3) Atmospheric trends
        self.plot_atmo = pg.PlotWidget(title="Cold-Horizon Atmospheric Telemetry (Rolling Window)")
        self.plot_atmo.setLabel("bottom", "Cycle Index")
        self.plot_atmo.setLabel("left", "°C / %")
        self.plot_atmo.showGrid(x=True, y=True, alpha=0.2)
        self.plot_atmo.addLegend(offset=(10, 10))
        self.curve_wc = self.plot_atmo.plot(pen=pg.mkPen("#5ce1e6", width=1.8), name="Wind Chill °C")
        self.curve_dp = self.plot_atmo.plot(pen=pg.mkPen("#78b8ff", width=1.4), name="Dew Pt °C")
        self.curve_grey = self.plot_atmo.plot(pen=pg.mkPen("#c2d4e6", width=1.6), name="Grey-Sky %")
        self.curve_rh = self.plot_atmo.plot(pen=pg.mkPen("#f7c948", width=1.4), name="RH %")

        # 4) Algorithm & Duty trends
        self.plot_algo = pg.PlotWidget(title="Omega Complexity, 132.EmYY4Dd286+91 & Duty Ratio")
        self.plot_algo.setLabel("bottom", "Cycle Index")
        self.plot_algo.showGrid(x=True, y=True, alpha=0.2)
        self.plot_algo.addLegend(offset=(10, 10))
        self.curve_omega = self.plot_algo.plot(pen=pg.mkPen("#ff8c66", width=1.7), name="Omega")
        self.curve_132 = self.plot_algo.plot(pen=pg.mkPen("#ff68a8", width=1.7), name="132.EmYY4Dd")
        self.curve_duty = self.plot_algo.plot(pen=pg.mkPen("#4ee08a", width=1.7), name="Duty ×100")

        grid.addWidget(self.plot_scope, 0, 0)
        grid.addWidget(self.plot_psd, 0, 1)
        grid.addWidget(self.plot_atmo, 1, 0)
        grid.addWidget(self.plot_algo, 1, 1)
        return page

    def _build_orbital_tab(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setSpacing(8)

        # Polar Sky Radar
        self.plot_radar = pg.PlotWidget(title="Local Topocentric Sky Radar (AOS / LOS)")
        self.plot_radar.setAspectLocked(True)
        self.plot_radar.setXRange(-105, 105)
        self.plot_radar.setYRange(-105, 105)
        self.plot_radar.hideAxis("bottom")
        self.plot_radar.hideAxis("left")

        theta = np.linspace(0, 2 * np.pi, 181)
        for elev, style in ((0, Qt.PenStyle.SolidLine), (30, Qt.PenStyle.DotLine), (60, Qt.PenStyle.DotLine)):
            r = 90.0 - elev
            self.plot_radar.plot(r * np.cos(theta), r * np.sin(theta), pen=pg.mkPen("#29425a", style=style))
            lbl = pg.TextItem(f"{elev}°", color="#6d8ba6", anchor=(0.5, 1.0))
            lbl.setPos(0, r)
            self.plot_radar.addItem(lbl)

        for ang_deg, txt in ((0, "N"), (90, "E"), (180, "S"), (270, "W")):
            rad = math.radians(ang_deg)
            self.plot_radar.plot(
                [0, 90 * math.sin(rad)], [0, 90 * math.cos(rad)], pen=pg.mkPen("#1f3347")
            )
            lbl = pg.TextItem(txt, color="#78c8f5", anchor=(0.5, 0.5))
            lbl.setPos(98 * math.sin(rad), 98 * math.cos(rad))
            self.plot_radar.addItem(lbl)

        self.radar_scatter = pg.ScatterPlotItem(size=12)
        self.plot_radar.addItem(self.radar_scatter)
        self.radar_labels: list[pg.TextItem] = []

        # Equirectangular WGS84 Graticule & Orbital Tracks
        self.plot_map = pg.PlotWidget(title="WGS84 Global Station Grid & 90-Min Orbital Ground Tracks")
        self.plot_map.setXRange(-180, 180)
        self.plot_map.setYRange(-90, 90)
        self.plot_map.setLabel("bottom", "Longitude", units="deg")
        self.plot_map.setLabel("left", "Latitude", units="deg")
        self.plot_map.showGrid(x=True, y=True, alpha=0.22)

        for plat, col in ((66.5, "#365f82"), (0.0, "#3a4d5f"), (-66.5, "#365f82")):
            self.plot_map.plot(
                [-180, 180], [plat, plat], pen=pg.mkPen(col, style=Qt.PenStyle.DashLine, width=1.0)
            )

        node_lons = [coord[1] for coord in GLOBAL_NODES.values()]
        node_lats = [coord[0] for coord in GLOBAL_NODES.values()]
        self.map_nodes = pg.ScatterPlotItem(
            node_lons, node_lats, size=8, brush=pg.mkBrush("#4d8bb8"), pen=pg.mkPen("#c4e4ff")
        )
        self.plot_map.addItem(self.map_nodes)
        self.map_active_node = pg.ScatterPlotItem(
            size=14, symbol="star", brush=pg.mkBrush("#4ee08a"), pen=pg.mkPen("#e6fff0")
        )
        self.plot_map.addItem(self.map_active_node)
        self.map_track_curves: dict[str, pg.PlotDataItem] = {}
        self.map_sat_scatter = pg.ScatterPlotItem(size=12, symbol="t")
        self.plot_map.addItem(self.map_sat_scatter)

        layout.addWidget(self.plot_radar, stretch=2)
        layout.addWidget(self.plot_map, stretch=3)
        return page

    def _build_matrix_ai_tab(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setSpacing(6)

        self.plot_bars = pg.PlotWidget(title="21-Channel Array RMS Magnitude (µV)")
        self.plot_bars.setLabel("left", "RMS", units="µV")
        self.plot_bars.setLabel("bottom", "Antenna Channel")
        self.plot_bars.setXRange(0, N_CHANNELS + 1)
        self.plot_bars.showGrid(x=False, y=True, alpha=0.2)
        self.bar_item = pg.BarGraphItem(
            x=np.arange(1, N_CHANNELS + 1),
            height=np.zeros(N_CHANNELS),
            width=0.68,
            brush=pg.mkBrush("#2899cc"),
            pen=pg.mkPen("#66d4ff", width=0.6),
        )
        self.plot_bars.addItem(self.bar_item)
        v.addWidget(self.plot_bars, stretch=2)

        self.sat_table = QTableWidget(0, 7)
        self.sat_table.setHorizontalHeaderLabels(
            ["Satellite", "Sub-Lat (°)", "Sub-Lon (°)", "Elev (°)", "Az (°)", "Range (km)", "Doppler (kHz) / Vis"]
        )
        self.sat_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.sat_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        v.addWidget(self.sat_table, stretch=2)

        # Action toolbar
        bar = QHBoxLayout()
        self.btn_ai_now = QPushButton("Trigger AI Eval Now")
        self.btn_flush_db = QPushButton("Flush SQLite Buffer")
        self.btn_export_csv = QPushButton("Export Ring to CSV...")
        self.btn_export_fif = QPushButton("Export Buffer to MNE .fif...")
        self.lbl_ai_badge = QLabel("AI: INIT")
        self.lbl_ai_badge.setStyleSheet(
            "background-color: #162638; color: #5ce1e6; border: 1px solid #2b4b6b; "
            "border-radius: 4px; padding: 4px 8px; font-family: Consolas, monospace; font-weight: 700;"
        )
        bar.addWidget(self.btn_ai_now)
        bar.addWidget(self.btn_flush_db)
        bar.addWidget(self.btn_export_csv)
        bar.addWidget(self.btn_export_fif)
        bar.addStretch(1)
        bar.addWidget(self.lbl_ai_badge)
        v.addLayout(bar)

        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(400)
        self.log_console.setFont(QFont("Consolas", 9))
        v.addWidget(self.log_console, stretch=2)
        return page

    # --- SIGNAL WIRING ---
    def _connect_signals(self) -> None:
        self.engine.cycle_ready.connect(self._on_cycle_bundle)
        self.engine.log_event.connect(self._append_log)
        self.ai_worker.advice_ready.connect(self._on_ai_advice)
        self.persister.status_msg.connect(lambda msg: self.status_bar.showMessage(msg, 4000))

        self.btn_run.toggled.connect(self._on_run_toggled)
        self.btn_auto_node.toggled.connect(self._sync_controls)
        self.btn_ai.toggled.connect(self._sync_controls)
        self.btn_filter.toggled.connect(self._on_filter_toggled)
        self.btn_udp.toggled.connect(self._on_udp_toggled)
        self.btn_record.toggled.connect(self._on_record_toggled)
        self.btn_manual_duty.toggled.connect(self._sync_controls)
        self.btn_custom_coords.toggled.connect(self._sync_controls)

        self.cmb_node.currentTextChanged.connect(self._on_node_selected)
        self.cmb_sat.currentTextChanged.connect(self._sync_controls)
        self.cmb_pulse.currentTextChanged.connect(self._sync_controls)
        self.spn_lat.valueChanged.connect(self._sync_controls)
        self.spn_lon.valueChanged.connect(self._sync_controls)

        for dial in (
            self.dial_temp, self.dial_wind, self.dial_grey, self.dial_rh,
            self.dial_freq, self.dial_duty, self.dial_gain, self.dial_press,
        ):
            dial.value_changed.connect(lambda _: self._sync_controls())

        self.sld_harm.valueChanged.connect(lambda v: (self.lbl_harm.setText(f"{v} Hz"), self._sync_controls()))
        self.sld_gate.valueChanged.connect(lambda v: (self.lbl_gate.setText(f"{v} Hz"), self._sync_controls()))
        self.spn_f_lo.valueChanged.connect(self._sync_controls)
        self.spn_f_hi.valueChanged.connect(self._sync_controls)
        self.spn_slew.valueChanged.connect(self._sync_controls)
        self.spn_cadence.valueChanged.connect(self._sync_controls)
        self.spn_ai_int.valueChanged.connect(self._sync_controls)
        self.edit_model.editingFinished.connect(
            lambda: (
                self.ai_worker.set_model_name(self.edit_model.text()),
                self._append_log(f"AI model set to '{self.edit_model.text().strip()}'"),
            )
        )

        self.btn_import_tle.clicked.connect(self._open_tle_dialog)
        self.btn_ai_now.clicked.connect(self.engine.trigger_ai_now)
        self.btn_flush_db.clicked.connect(self.persister.request_flush)
        self.btn_export_csv.clicked.connect(self._export_csv)
        self.btn_export_fif.clicked.connect(self._export_mne_fif)

        self.btn_pre_arctic.clicked.connect(lambda: self._apply_preset("ARCTIC"))
        self.btn_pre_grey.clicked.connect(lambda: self._apply_preset("GREY"))
        self.btn_pre_van.clicked.connect(lambda: self._apply_preset("VANCOUVER"))
        self.btn_pre_reset.clicked.connect(lambda: self._apply_preset("NOMINAL"))

    # --- CONTROL CALLBACKS ---
    def _on_run_toggled(self, active: bool) -> None:
        self.btn_run.setText("● ENGINE ACTIVE" if active else "❚❚ ENGINE PAUSED")
        self.engine.set_paused(not active)
        self.status_bar.showMessage("Simulation resumed." if active else "Simulation paused.")

    def _on_filter_toggled(self, on: bool) -> None:
        self.btn_filter.setText("SOS Bandpass ON" if on else "Filter BYPASSED")
        self._sync_controls()

    def _on_udp_toggled(self, on: bool) -> None:
        self.btn_udp.setText("UDP Stream ON" if on else "UDP Stream OFF")
        self._sync_controls()

    def _on_record_toggled(self, on: bool) -> None:
        self.btn_record.setText("DB / JSONL Rec ON" if on else "Recording OFF")
        self._sync_controls()

    def _on_node_selected(self, node_name: str) -> None:
        if node_name in GLOBAL_NODES:
            lat, lon = GLOBAL_NODES[node_name]
            self.spn_lat.blockSignals(True)
            self.spn_lon.blockSignals(True)
            self.spn_lat.setValue(lat)
            self.spn_lon.setValue(lon)
            self.spn_lat.blockSignals(False)
            self.spn_lon.blockSignals(False)
        self._sync_controls()

    def _sync_controls(self) -> None:
        self._controls = replace(
            self._controls,
            node_name=self.cmb_node.currentText(),
            custom_lat=self.spn_lat.value(),
            custom_lon=self.spn_lon.value(),
            use_custom_coords=self.btn_custom_coords.isChecked(),
            satellite_mode=self.cmb_sat.currentText(),
            auto_cycle_nodes=self.btn_auto_node.isChecked(),
            pulse_mode=self.cmb_pulse.currentText(),
            filter_enabled=self.btn_filter.isChecked(),
            filter_low_hz=self.spn_f_lo.value(),
            filter_high_hz=self.spn_f_hi.value(),
            temp_offset_c=self.dial_temp.value(),
            wind_speed_kmh=self.dial_wind.value(),
            grey_opacity_bias_pct=self.dial_grey.value(),
            moisture_bias_pct=self.dial_rh.value(),
            pressure_anomaly_hpa=self.dial_press.value(),
            carrier_offset_mhz=self.dial_freq.value(),
            manual_duty_override=self.btn_manual_duty.isChecked(),
            manual_duty_ratio=self.dial_duty.value(),
            max_duty_slew=self.spn_slew.value(),
            polar_gain=self.dial_gain.value(),
            harmonic_freq_hz=float(self.sld_harm.value()),
            gate_freq_hz=float(self.sld_gate.value()),
            cadence_ms=self.spn_cadence.value(),
            ai_enabled=self.btn_ai.isChecked(),
            ai_interval=self.spn_ai_int.value(),
            udp_enabled=self.btn_udp.isChecked(),
            recording_enabled=self.btn_record.isChecked(),
        )
        self.engine.update_controls(self._controls)

    def _apply_preset(self, preset: str) -> None:
        if preset == "ARCTIC":
            self.cmb_node.setCurrentText("ARCTIC_ALERT_NUNAVUT")
            self.btn_custom_coords.setChecked(False)
            self.dial_temp.set_value(-18.0)
            self.dial_wind.set_value(72.0)
            self.dial_grey.set_value(10.0)
            self.dial_rh.set_value(8.0)
            self.dial_gain.set_value(2.8)
            self.dial_press.set_value(-22.0)
        elif preset == "GREY":
            self.dial_grey.set_value(25.0)
            self.dial_rh.set_value(20.0)
            self.dial_press.set_value(-18.0)
            self.dial_temp.set_value(-4.0)
            self.dial_wind.set_value(35.0)
        elif preset == "VANCOUVER":
            self.cmb_node.setCurrentText("PACIFIC_VANCOUVER_COAST")
            self.btn_custom_coords.setChecked(False)
            self.dial_temp.set_value(22.0)
            self.dial_wind.set_value(18.0)
            self.dial_grey.set_value(8.0)
            self.dial_rh.set_value(12.0)
            self.dial_gain.set_value(1.2)
            self.dial_press.set_value(4.0)
        else:  # NOMINAL
            self.dial_temp.set_value(0.0)
            self.dial_wind.set_value(28.0)
            self.dial_grey.set_value(0.0)
            self.dial_rh.set_value(0.0)
            self.dial_freq.set_value(0.0)
            self.dial_duty.set_value(0.50)
            self.dial_gain.set_value(1.6)
            self.dial_press.set_value(0.0)
            self.btn_manual_duty.setChecked(False)
            self.btn_custom_coords.setChecked(False)
            self.sld_harm.setValue(12)
            self.sld_gate.setValue(10)
        self._sync_controls()
        self._append_log(f"Applied preset: {preset}")

    def _open_tle_dialog(self) -> None:
        dlg = TleImportDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                triplets = dlg.parse_triplets()
                names = self.engine.replace_satellites(triplets)
                self.cmb_sat.blockSignals(True)
                self.cmb_sat.clear()
                self.cmb_sat.addItem("AUTO_MAX_EL")
                self.cmb_sat.addItems(names)
                self.cmb_sat.blockSignals(False)
                self._sync_controls()
            except Exception as exc:
                QMessageBox.warning(self, "Invalid TLE Data", str(exc))

    def _export_csv(self) -> None:
        if not self._packet_ring:
            QMessageBox.information(self, "Export CSV", "No telemetry cycles recorded yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Telemetry Ring CSV", "polar_omega_snapshot.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        with Path(path).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(PACKET_FIELDS)
            for pkt in self._packet_ring:
                writer.writerow(astuple(pkt))
        self._append_log(f"Exported {len(self._packet_ring)} packets to {path}")

    def _export_mne_fif(self) -> None:
        if self._last_bundle is None:
            return
        try:
            import mne  # lazy optional dependency
        except ImportError:
            QMessageBox.warning(
                self, "MNE-Python Missing", "Install `mne` (`pip install mne`) to export .fif files."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Current Chunk as MNE .fif", "polar_chunk_raw.fif", "FIF Files (*.fif)"
        )
        if not path:
            return
        info = mne.create_info(
            ch_names=[f"ANTENNA_CH_{i+1:02d}" for i in range(N_CHANNELS)],
            sfreq=SFREQ,
            ch_types=["eeg"] * N_CHANNELS,
        )
        raw = mne.io.RawArray(self._last_bundle.raw_filtered, info, verbose=False)
        raw.save(path, overwrite=True, verbose=False)
        self._append_log(f"Exported MNE Raw FIF snapshot to {path}")

    # --- LIVE UI UPDATE SLOTS ---
    @pyqtSlot(str, float, str)
    def _on_ai_advice(self, summary: str, duty_shift: float, mode: str) -> None:
        self.engine.set_ai_result(summary, duty_shift)
        self.lbl_ai_badge.setText(f"AI [{mode}] Δ{duty_shift:+.3f}")
        self._append_log(f"[AI {mode}] Δ={duty_shift:+.4f} | {summary}")

    @pyqtSlot(object)
    def _on_cycle_bundle(self, bundle: CycleBundle) -> None:
        self._last_bundle = bundle
        pkt = bundle.packet
        self._packet_ring.append(pkt)

        # KPI Cards
        self.kpi_temp.set_reading(f"{pkt.arctic_wind_chill_c:+.1f} °C", f"Amb {pkt.ambient_temp_c:+.1f} °C")
        self.kpi_dew.set_reading(f"{pkt.dew_point_c:+.1f} °C", f"e={pkt.vapor_pressure_hpa:.2f} hPa | RH {pkt.atmospheric_moisture_rh:.0f}%")
        self.kpi_sky.set_reading(f"{pkt.sky_grey_opacity_pct:.1f}%", f"τ={pkt.cloud_optical_depth:.2f} | {pkt.barometric_pressure_hpa:.0f} hPa")
        self.kpi_rf.set_reading(f"{pkt.carrier_freq_mhz:.2f} MHz", f"λ={pkt.wavelength_m:.2f} m | {pkt.fspl_db:.1f} dB")
        self.kpi_duty.set_reading(f"{pkt.transistor_duty_ratio:.3f}", f"AI Δ{pkt.ai_recommended_duty_shift:+.3f} | {pkt.antenna_pulse_state}")
        vis_tag = "AOS" if pkt.topocentric_elevation >= 0 else "LOS"
        self.kpi_sat.set_reading(
            f"{pkt.topocentric_elevation:+.1f}° ({vis_tag})",
            f"{pkt.satellite_identifier.split()[0]} | Az {pkt.topocentric_azimuth:.0f}°",
        )
        self.kpi_omega.set_reading(f"{pkt.omega_acid_complexity:.3f}", f"Peak {pkt.spectral_peak_hz:.1f} Hz")
        self.kpi_132.set_reading(f"{pkt.algo_132_em_yy_4dd:.3f}", f"{pkt.node_location[:18]}")

        # Oscilloscope & PSD
        for i, curve in enumerate(self.scope_curves):
            curve.setData(bundle.t_axis, bundle.ch_preview[i] + (i * 6.0))
        self.gate_curve.setData(bundle.t_axis, bundle.gate_wave * 4.0 - 8.0)
        self.psd_curve.setData(bundle.freqs, bundle.psd_db)
        self.peak_line.setValue(pkt.spectral_peak_hz)

        # Rolling trend plots
        xs = np.arange(bundle.cycle - len(self._packet_ring) + 1, bundle.cycle + 1)
        self.curve_wc.setData(xs, [p.arctic_wind_chill_c for p in self._packet_ring])
        self.curve_dp.setData(xs, [p.dew_point_c for p in self._packet_ring])
        self.curve_grey.setData(xs, [p.sky_grey_opacity_pct for p in self._packet_ring])
        self.curve_rh.setData(xs, [p.atmospheric_moisture_rh for p in self._packet_ring])

        self.curve_omega.setData(xs, [p.omega_acid_complexity for p in self._packet_ring])
        self.curve_132.setData(xs, [p.algo_132_em_yy_4dd for p in self._packet_ring])
        self.curve_duty.setData(xs, [p.transistor_duty_ratio * 100.0 for p in self._packet_ring])

        # Channel bar matrix
        self.bar_item.setOpts(height=bundle.ch_rms)

        # Polar sky radar & WGS84 map
        for item in self.radar_labels:
            self.plot_radar.removeItem(item)
        self.radar_labels.clear()

        radar_spots = []
        sat_map_spots = []
        track_colors = ["#36d6f5", "#f7c948", "#ff7898", "#7ae582", "#c792ea"]
        self.sat_table.setRowCount(len(bundle.sat_snapshots))

        for idx, snap in enumerate(bundle.sat_snapshots):
            is_aos = snap.alt_deg >= 0.0
            is_active = snap.name == pkt.satellite_identifier
            r = 90.0 - snap.alt_deg if is_aos else 95.0
            rad = math.radians(snap.az_deg)
            rx, ry = r * math.sin(rad), r * math.cos(rad)
            col = "#4ee08a" if is_active else ("#38d9f5" if is_aos else "#ff5f70")
            radar_spots.append({"pos": (rx, ry), "brush": pg.mkBrush(col), "pen": pg.mkPen("#ffffff")})

            lbl = pg.TextItem(snap.name.split()[0], color=col, anchor=(0.5, 1.2))
            lbl.setPos(rx, ry)
            self.plot_radar.addItem(lbl)
            self.radar_labels.append(lbl)

            if snap.name not in self.map_track_curves:
                tcol = track_colors[idx % len(track_colors)]
                self.map_track_curves[snap.name] = self.plot_map.plot(
                    pen=pg.mkPen(tcol, width=1.1, style=Qt.PenStyle.DotLine)
                )
            self.map_track_curves[snap.name].setData(
                snap.track_lons, snap.track_lats, connect="finite"
            )
            sat_map_spots.append(
                {
                    "pos": (snap.sub_lon, snap.sub_lat),
                    "brush": pg.mkBrush(col),
                    "pen": pg.mkPen("#0b0f14"),
                    "size": 14 if is_active else 10,
                }
            )

            row_vals = [
                snap.name,
                f"{snap.sub_lat:+.2f}",
                f"{snap.sub_lon:+.2f}",
                f"{snap.alt_deg:+.2f}",
                f"{snap.az_deg:.1f}",
                f"{snap.range_km:.1f}",
                f"{snap.doppler_khz:+.2f} kHz ({'AOS' if is_aos else 'LOS'})",
            ]
            for c_idx, text in enumerate(row_vals):
                cell = QTableWidgetItem(text)
                cell.setForeground(QColor("#4ee08a" if is_active else "#d6e2ef"))
                self.sat_table.setItem(idx, c_idx, cell)

        self.radar_scatter.setData(radar_spots)
        self.map_sat_scatter.setData(sat_map_spots)

        if self._controls.use_custom_coords:
            n_lat, n_lon = self._controls.custom_lat, self._controls.custom_lon
        else:
            n_lat, n_lon = GLOBAL_NODES.get(pkt.node_location, (self._controls.custom_lat, self._controls.custom_lon))
        self.map_active_node.setData([n_lon], [n_lat])

        self.status_bar.showMessage(
            f"Cycle {bundle.cycle:04d} | {pkt.node_location} [{pkt.antenna_pulse_state}] "
            f"| {pkt.satellite_identifier} | Peak {pkt.spectral_peak_hz:.2f} Hz "
            f"| DB Rows Written: {self.persister.rows_written}"
        )

    @pyqtSlot(str)
    def _append_log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_console.appendPlainText(f"[{stamp}] {msg}")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.status_bar.showMessage("Shutting down workers cleanly...")
        self.engine.stop()
        self.ai_worker.stop()
        self.persister.stop()
        event.accept()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Polar-Aero Omega v4.0 PyQt6 Workbench")
    parser.add_argument("--db", default=DEFAULT_DB_PATH)
    parser.add_argument("--log", default=DEFAULT_LOG_PATH)
    parser.add_argument("--jsonl", default=DEFAULT_JSONL_PATH)
    parser.add_argument("--udp-target", default=DEFAULT_UDP_HOST)
    parser.add_argument("--udp-port", type=int, default=DEFAULT_UDP_PORT)
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--ai-interval", type=int, default=AI_EVAL_INTERVAL)
    parser.add_argument("--disable-ai", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = MainWindow(args)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
