from __future__ import annotations

from dataclasses import dataclass, field
import os
import queue
import sys
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from holistic_lstm_infer import (
    FEATURE_DIM, HolisticLSTMInfer, load_model_meta, validate_model,
    configure_gpu_memory,
)
from tcp_ingest_server import PayloadFrame, TCPIngestServer


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


# The glasses send a control message as an ordinary [len:u32be][payload] frame on the same TCP
# connection as the video. An H.264 access unit starts with 00 00 00 01 and a JPEG with FF D8, so
# a payload starting with this text can never be mistaken for a video frame.
CONTROL_PREFIX = b"ASLCTL "


def parse_control(payload: bytes) -> Optional[str]:
    """Return the command of a control frame ("START"), or None for a video frame."""
    if not payload.startswith(CONTROL_PREFIX) or len(payload) > 64:
        return None
    return payload[len(CONTROL_PREFIX):].strip(b" \r\n\0").decode("ascii", "replace").upper()


class InferenceGate:
    """Decides which received frames go to the model: the glasses button's three-press cycle.

    Press 1 opens the camera connection. Video only, so the signer can get into frame.
    Press 2 sends the control frame b"ASLCTL START". Frames received after it go to the model.
    Press 3 closes the connection. The stored words go to the sentence step (Ollama).
    always_on=True (INFER_ON_CONNECT=1) runs the model from the moment the stream connects,
    for glasses firmware that does not send the control frame yet.
    """

    def __init__(self, always_on: bool = False) -> None:
        self.always_on = always_on
        self._lock = threading.Lock()
        self._stream_id: Optional[int] = None
        self._since = 0.0

    def start(self, stream_id: int, received_ts: float) -> bool:
        """Turn the model on for this stream. False if it was already on."""
        with self._lock:
            if self._stream_id == stream_id:
                return False
            self._stream_id, self._since = stream_id, received_ts
            return True

    def is_on(self, stream_id: int) -> bool:
        if self.always_on:
            return True
        with self._lock:
            return self._stream_id == stream_id

    def allows(self, stream_id: int, received_ts: float) -> bool:
        """Frames already queued when START arrived are still positioning video."""
        if self.always_on:
            return True
        with self._lock:
            return self._stream_id == stream_id and received_ts >= self._since


class FrameSampler:
    """Keep every Nth decoded frame.

    The model is trained on every 2nd frame of 30 fps video (15 fps). The glasses stream is about
    15 fps, so FRAME_STRIDE=1 supplies the same target rate. The stride is
    applied to arriving frames (before the queue that drops frames when inference is slow), so it
    does not depend on how fast inference runs. Set FRAME_STRIDE=1 to use every frame.
    """

    def __init__(self, stride: int) -> None:
        self.stride = max(int(stride), 1)
        self._count = 0

    def keep(self) -> bool:
        keep = self._count % self.stride == 0
        self._count += 1
        return keep


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "asl_36word_old", "asl_36word_old.h5"
)


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


def parse_size(text: str) -> Optional[Tuple[int, int]]:
    """'640x360' -> (640, 360); '' or '0' -> None (no crop/resize to a training size)."""
    text = text.strip().lower()
    if not text or text == "0":
        return None
    w, h = text.split("x")
    return int(w), int(h)


def model_settings(meta: dict) -> dict:
    """Decision rules and input format: model_meta.json first, then the environment, then defaults."""
    actions_env = env_str("ACTIONS", "")
    if actions_env:
        actions = [a.strip() for a in actions_env.split(",") if a.strip()]
    else:
        actions = list(meta.get("actions") or ["hello", "thanks", "iloveyou"])
    size_env = os.environ.get("FRAME_SIZE")
    if size_env is not None:
        frame_size = parse_size(size_env)
    elif meta.get("frame_size"):
        frame_size = (int(meta["frame_size"][0]), int(meta["frame_size"][1]))
    else:
        frame_size = None
    mp_meta = meta.get("mediapipe") or {}
    pose_complexity = int(mp_meta.get("pose_complexity", meta.get("model_complexity", 0)))
    hands_complexity = mp_meta.get("hands_complexity")
    hands_env = os.environ.get("HANDS_COMPLEXITY")
    if hands_env:
        hands_complexity = int(hands_env)
    return {
        "actions": actions,
        "sequence_length": env_int("SEQUENCE_LENGTH", int(meta.get("window", 30))),
        "stable_n": env_int("STABLE_N", int(meta.get("stable_n", 10))),
        "threshold": env_float("THRESHOLD", float(meta.get("threshold", 0.5))),
        "min_hand_frac": env_float("MIN_HAND_FRAC", float(meta.get("min_hand_frac", 0.6))),
        # Exported frame_stride describes 30 fps training footage. The deployed sender is 15 fps.
        "frame_stride": env_int("FRAME_STRIDE", 1),
        "model_complexity": env_int("MODEL_COMPLEXITY", pose_complexity),
        "hands_complexity": None if hands_complexity is None else int(hands_complexity),
        "min_detection_confidence": float(mp_meta.get("min_detection_confidence", 0.5)),
        "min_tracking_confidence": float(mp_meta.get("min_tracking_confidence", 0.5)),
        "repeat_reset": env_int("REPEAT_RESET", int(meta.get("repeat_reset", 15))),
        "strict_confidence": env_bool("STRICT_CONFIDENCE", False),
        "sample_fps": float(meta.get("effective_fps", 15.0)),
        "frame_size": frame_size,
    }

@dataclass
class LatestState:
    actions: Sequence[str]
    max_sentence: int = 5
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    latest_frame_bgr: Optional[np.ndarray] = None
    latest_frame_rgb: Optional[np.ndarray] = None
    latest_sentence: List[str] = field(default_factory=list)
    latest_probs: Optional[np.ndarray] = None
    latest_quality_reason: Optional[str] = None
    latest_landmarks: Optional[dict] = None
    # Bumped on every change so the preview can skip re-encoding unchanged data.
    version: int = 0
    # JPEG rendering changes only for a new image or a matching overlay.
    preview_version: int = 0
    landmark_max_age_sec: float = 0.25
    latest_landmarks_ts: float = 0.0
    latest_frame_ts: float = 0.0
    latest_stream_id: int = 0
    # Web viewer: the English sentence for the current gloss list, infer fps, and when the last gloss came in.
    english: str = ""
    infer_fps: float = 0.0
    last_gloss_ts: float = 0.0
    gloss_seq: int = 0  # bumped on every new gloss or clear, so a worker can tell the list changed
    # Button cycle shown by the web viewer: idle -> positioning (press 1) -> translating (press 2)
    # -> interpreting (press 3, while Ollama writes the sentence) -> idle.
    phase: str = "idle"

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase
            self.version += 1

    def end_interpreting(self) -> None:
        """The sentence step is done. Leaves a newer phase (the next press) alone."""
        with self._lock:
            if self.phase == "interpreting":
                self.phase = "idle"
                self.version += 1

    def clear_candidate(self) -> None:
        """Forget the last stream's guess and skeleton, so positioning shows no stale word."""
        with self._lock:
            self.latest_probs = None
            self.latest_quality_reason = None
            self.latest_landmarks = None
            self.version += 1
            self.preview_version += 1

    def update_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self.latest_frame_bgr = frame_bgr.copy()
            self.version += 1

    def update_frame_rgb(self, frame_rgb: np.ndarray, *, stream_id: int = 0) -> None:
        """Store the newest decoded frame without copying or converting it.

        Called from the decode thread for every frame, so the preview shows
        all decoded video and does not wait for MediaPipe/LSTM inference.
        """
        with self._lock:
            self.latest_frame_rgb = frame_rgb
            self.latest_frame_ts = time.monotonic()
            if stream_id != self.latest_stream_id:
                self.latest_landmarks = None
            self.latest_stream_id = stream_id
            self.version += 1
            self.preview_version += 1

    def set_inference(
        self, probs: Optional[np.ndarray], landmarks: Optional[dict],
        *, frame_rgb: Optional[np.ndarray] = None,
        frame_ts: Optional[float] = None, stream_id: int = 0,
        quality_reason: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.latest_probs = None if probs is None else np.array(probs, copy=True)
            self.latest_quality_reason = quality_reason
            # Inference takes longer than a camera frame on the Nano. Permit a
            # recent skeleton, with age measured from its source frame rather
            # than completion, without holding back the live video.
            source_ts = frame_ts
            if source_ts is None and frame_rgb is self.latest_frame_rgb:
                source_ts = self.latest_frame_ts
            if (
                source_ts is not None and stream_id == self.latest_stream_id
                and 0 <= time.monotonic() - source_ts <= self.landmark_max_age_sec
                and (landmarks is not None or self.latest_landmarks is not None)
            ):
                self.latest_landmarks = landmarks
                self.latest_landmarks_ts = source_ts
                self.preview_version += 1
            self.version += 1

    def push_gloss(self, gloss: str) -> None:
        with self._lock:
            if self.latest_sentence and self.latest_sentence[-1] == gloss:
                return
            self.latest_sentence.append(gloss)
            if len(self.latest_sentence) > self.max_sentence:
                self.latest_sentence = self.latest_sentence[-self.max_sentence :]
            self.english = ""  # stale until the sentence worker answers for the new list
            self.last_gloss_ts = time.monotonic()
            self.gloss_seq += 1
            self.version += 1

    def clear_sentence(self) -> None:
        with self._lock:
            self.latest_sentence = []
            self.english = ""
            self.gloss_seq += 1
            self.version += 1

    def take_glosses(self) -> Optional[Tuple[int, List[str]]]:
        """Hand the stored words to the sentence step and clear the list.

        The English sentence already on screen is kept, and gloss_seq stays the same so the
        sentence for these words can still be stored when it comes back.
        """
        with self._lock:
            if not self.latest_sentence:
                return None
            glosses = list(self.latest_sentence)
            self.latest_sentence = []
            self.version += 1
            return self.gloss_seq, glosses

    def drop_unsent_glosses(self) -> None:
        """Drop stored words without sending them. Keeps the sentence on screen."""
        with self._lock:
            if not self.latest_sentence:
                return
            self.latest_sentence = []
            self.version += 1

    def set_english(self, text: str, for_seq: int) -> None:
        """Store the sentence only if the gloss list has not changed since it was requested."""
        with self._lock:
            if for_seq == self.gloss_seq:
                self.english = text

    def set_infer_fps(self, fps: float) -> None:
        with self._lock:
            self.infer_fps = fps

    def api_state(self) -> dict:
        """JSON for the web viewer. Does not touch the frame, so polling is cheap."""
        with self._lock:
            top, conf = "", 0.0
            if self.latest_probs is not None:
                best = int(np.argmax(self.latest_probs))
                if not self.actions[best].startswith("_"):
                    top, conf = self.actions[best], float(self.latest_probs[best])
            return {
                "glosses": list(self.latest_sentence),
                "english": self.english,
                "top": top,
                "confidence": round(conf, 3),
                "quality_reason": self.latest_quality_reason,
                "has_frame": self.latest_frame_rgb is not None and time.monotonic() - self.latest_frame_ts < 2.0,
                "fps": round(self.infer_fps, 1),
                "phase": self.phase,
            }

    def preview_snapshot(self) -> tuple:
        """(version, frame_rgb, sentence, probs, actions, landmarks) for the preview.

        The frame array is shared, not copied; callers must only read it.
        """
        with self._lock:
            if self.latest_landmarks is not None and time.monotonic() - self.latest_landmarks_ts > self.landmark_max_age_sec:
                self.latest_landmarks = None
                self.preview_version += 1
            return (
                self.preview_version,
                self.latest_frame_rgb,
                list(self.latest_sentence),
                None if self.latest_probs is None else np.array(self.latest_probs, copy=True),
                list(self.actions),
                self.latest_landmarks,
            )

    def snapshot(
        self,
    ) -> tuple[Optional[np.ndarray], List[str], Optional[np.ndarray], Sequence[str]]:
        with self._lock:
            frame = None if self.latest_frame_bgr is None else self.latest_frame_bgr.copy()
            sentence = list(self.latest_sentence)
            probs = None if self.latest_probs is None else np.array(self.latest_probs, copy=True)
            actions = list(self.actions)
        return frame, sentence, probs, actions


@dataclass(frozen=True)
class DecodedWorkFrame:
    rgb: np.ndarray
    received_ts: float
    stream_id: int = 0
    decoded_ts: float = field(default_factory=time.monotonic)
    classify: bool = True


@dataclass
class PipelineStats:
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    payloads: int = 0
    payload_bytes: int = 0
    payload_drops: int = 0
    decoded: int = 0
    decoded_drops: int = 0
    decode_errors: int = 0
    inferred: int = 0
    glosses: int = 0
    latency_ms: float = 0.0

    def add(self, field_name: str, amount: int = 1) -> None:
        with self._lock:
            setattr(self, field_name, int(getattr(self, field_name)) + amount)

    def set_latency(self, latency_ms: float) -> None:
        with self._lock:
            self.latency_ms = latency_ms

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return {
                "payloads": self.payloads,
                "payload_bytes": self.payload_bytes,
                "payload_drops": self.payload_drops,
                "decoded": self.decoded,
                "decoded_drops": self.decoded_drops,
                "decode_errors": self.decode_errors,
                "inferred": self.inferred,
                "glosses": self.glosses,
                "latency_ms": self.latency_ms,
            }


def put_latest(target: queue.Queue, item: object) -> bool:
    """Put an independent frame, evicting the oldest item when full."""
    dropped = False
    while True:
        try:
            target.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                target.get_nowait()
                dropped = True
            except queue.Empty:
                continue


def start_stats_reporter(
    stats: PipelineStats,
    payload_q: queue.Queue,
    decoded_q: queue.Queue,
    interval: int,
    extra: Optional[Callable[[], str]] = None,
    on_infer_fps: Optional[Callable[[float], None]] = None,
) -> None:
    def report() -> None:
        previous = stats.snapshot()
        previous_ts = time.monotonic()
        while True:
            time.sleep(interval)
            current = stats.snapshot()
            now = time.monotonic()
            elapsed = max(now - previous_ts, 0.001)
            rx_fps = (current["payloads"] - previous["payloads"]) / elapsed
            decode_fps = (current["decoded"] - previous["decoded"]) / elapsed
            infer_fps = (current["inferred"] - previous["inferred"]) / elapsed
            if on_infer_fps is not None:
                on_infer_fps(infer_fps)
            mbps = (
                (current["payload_bytes"] - previous["payload_bytes"])
                * 8.0
                / elapsed
                / 1_000_000.0
            )
            print(
                "[stats] "
                f"rx={rx_fps:.1f}fps/{mbps:.2f}Mbps "
                f"decode={decode_fps:.1f}fps infer={infer_fps:.1f}fps "
                f"drops(payload={int(current['payload_drops'])},"
                f"decoded={int(current['decoded_drops'])}) "
                f"errors={int(current['decode_errors'])} "
                f"queues(payload={payload_q.qsize()},decoded={decoded_q.qsize()}) "
                f"latency={current['latency_ms']:.1f}ms"
            )
            if extra is not None:
                timing = extra()
                if timing:
                    print(f"[timing] per inferred frame: {timing}")
            previous = current
            previous_ts = now

    threading.Thread(target=report, name="pipeline-stats", daemon=True).start()


def start_sentence_worker(latest: LatestState, jobs: "queue.Queue") -> None:
    """Turn a finished word list into one English sentence, off the inference thread.

    The glasses button decides when a list is finished. This thread only runs Ollama for lists
    the button already handed over. If Ollama is missing or slow the plain words come back, and
    decode and inference are never blocked either way.
    """
    try:
        from gloss_to_sentence import gloss_to_sentence, preload_ollama
    except Exception as exc:
        print(f"[sentence] disabled (gloss_to_sentence not importable): {exc!r}")
        return

    def work() -> None:
        # Preload without generation. A fallback string is not proof of a working model.
        try:
            started = time.monotonic()
            ready = preload_ollama()
            status = "Ollama loaded" if ready else "Ollama preload failed; sentences will use plain words if requests fail"
            print(f"[sentence] {status} ({time.monotonic() - started:.1f}s)")
        except Exception as exc:
            print(f"[sentence] warm-up failed: {exc!r}")
        while True:
            seq, glosses = jobs.get()
            try:
                text = gloss_to_sentence(glosses)
            except Exception as exc:
                text = " ".join(glosses)
                print(f"[sentence] failed: {exc!r}")
            print(f"[sentence] {' '.join(glosses)} -> {text}")
            latest.set_english(text, seq)
            if jobs.empty():
                latest.end_interpreting()

    threading.Thread(target=work, name="sentence-llm", daemon=True).start()
    print("[sentence] worker on; the third button press (stream stop) sends the stored words")


def main() -> None:
    host = env_str("HOST", "0.0.0.0")
    port = env_int("PORT", 5000)
    preview_http = env_bool("PREVIEW_HTTP", False)
    preview_port = env_int("PREVIEW_PORT", 8000)
    # The button ends a phrase, so keep enough words for a full one (it used to hold only 5).
    preview_max_sentence = env_int("PREVIEW_MAX_SENTENCE", 12)
    preview_fps = env_int("PREVIEW_FPS", 15)
    preview_width = env_int("PREVIEW_WIDTH", 640)
    preview_quality = env_int("PREVIEW_JPEG_QUALITY", 75)
    preview_landmarks = env_bool("PREVIEW_LANDMARKS", True)
    payload_format = env_str("PAYLOAD_FORMAT", "h264").strip().lower()
    stats_interval = env_int("STATS_INTERVAL_SEC", 5)

    # Default: the 36-word old-profile model; MODEL_PATH overrides it.
    model_path = env_str("MODEL_PATH", DEFAULT_MODEL_PATH)
    if not os.path.isfile(model_path):
        raise RuntimeError(f"Model file not found: {model_path}. Set MODEL_PATH to a trained LSTM .h5 file.")

    # Defaults come from the model_meta.json exported next to the model (the exact settings it was
    # trained and tested with); an environment variable overrides any single value.
    meta = load_model_meta(model_path)
    settings = model_settings(meta)

    import tensorflow as tf

    configure_gpu_memory(tf)
    model = tf.keras.models.load_model(model_path, compile=False)
    # Stop early with a clear message if the model was trained on a different feature set or word list.
    validate_model(model, settings["sequence_length"], settings["actions"])
    sampler = FrameSampler(settings["frame_stride"])

    # One compiled graph for the fixed input shape: much cheaper per call than eager model(x).
    @tf.function(
        input_signature=[tf.TensorSpec([1, settings["sequence_length"], FEATURE_DIM], tf.float32)]
    )
    def fast_predict(x):
        return model(x, training=False)

    # Finish graph compilation before accepting camera traffic.
    fast_predict(np.zeros((1, settings["sequence_length"], FEATURE_DIM), dtype=np.float32)).numpy()

    infer = HolisticLSTMInfer(
        model=model,
        actions=settings["actions"],
        sequence_length=settings["sequence_length"],
        threshold=settings["threshold"],
        stable_n=settings["stable_n"],
        model_complexity=settings["model_complexity"],
        hands_complexity=settings["hands_complexity"],
        min_detection_confidence=settings["min_detection_confidence"],
        min_tracking_confidence=settings["min_tracking_confidence"],
        infer_width=env_int("INFER_WIDTH", 640),
        repeat_reset=settings["repeat_reset"],
        min_hand_frac=settings["min_hand_frac"],
        frame_size=settings["frame_size"],
        parallel=env_bool("PARALLEL_MEDIAPIPE", True),
        predict_fn=fast_predict,
        strict_confidence=settings["strict_confidence"],
        quality_gate=env_bool("QUALITY_GATE", False),
        require_current_hand=env_bool("REQUIRE_CURRENT_HAND", True),
    )
    print(
        f"[main] model={model_path} settings from "
        f"{meta.get('_path', 'defaults (no model_meta.json next to the model)')}"
    )
    print(
        f"[main] actions={','.join(settings['actions'])} window={settings['sequence_length']} "
        f"frame_stride={settings['frame_stride']} frame_size={settings['frame_size']} "
        f"threshold={settings['threshold']} stable_n={settings['stable_n']} "
        f"min_hand_frac={settings['min_hand_frac']} model_complexity={settings['model_complexity']} "
        f"hands_complexity={settings['hands_complexity']} repeat_reset={settings['repeat_reset']}"
        f" strict_confidence={settings['strict_confidence']} sample_fps={settings['sample_fps']} "
        f"quality_gate={infer.quality_gate} require_current_hand={infer.require_current_hand}"
    )
    if payload_format == "jpeg":
        from decode_jpeg import JpegPayloadDecoder

        decoder = JpegPayloadDecoder()
    elif payload_format == "h264":
        from decode_h264 import H264PayloadDecoder

        decoder = H264PayloadDecoder()
    else:
        raise RuntimeError("PAYLOAD_FORMAT must be 'h264' or 'jpeg'")

    # H.264 access units must enter the decoder in order. This queue applies
    # TCP backpressure instead of discarding dependent compressed frames.
    payload_q: "queue.Queue[PayloadFrame]" = queue.Queue(
        maxsize=env_int("PAYLOAD_QUEUE_SIZE", 64)
    )
    # Decoded RGB frames are independent, so keeping only the freshest few is
    # safe when MediaPipe/inference is slower than the camera.
    decoded_q: "queue.Queue[DecodedWorkFrame]" = queue.Queue(
        maxsize=env_int("DECODED_QUEUE_SIZE", 2)
    )
    stats = PipelineStats()
    latest = LatestState(
        actions=settings["actions"], max_sentence=preview_max_sentence,
        landmark_max_age_sec=max(0.0, env_float("PREVIEW_LANDMARK_MAX_AGE_MS", 250.0)) / 1000.0,
    )

    if preview_http:
        try:
            from preview_http import PreviewHTTPServer

            from pairing import DEFAULT_IDLE_SEC, Pairing

            # One phone at a time; the slot frees itself after PAIRING_IDLE_SEC without contact
            # (PREVIEW_PAIRING=0 turns the lock off for development).
            pairing = (
                Pairing(env_float("PAIRING_IDLE_SEC", DEFAULT_IDLE_SEC))
                if env_bool("PREVIEW_PAIRING", True)
                else None
            )
            use_https = env_bool("PREVIEW_HTTPS", False)
            preview_server = PreviewHTTPServer(
                latest_state=latest,
                host="0.0.0.0",
                port=preview_port,
                max_fps=float(preview_fps),
                width=preview_width,
                quality=preview_quality,
                pairing=pairing,
                https=use_https,
                https_host=env_str("PREVIEW_HTTPS_HOST", "10.42.0.1"),
            )
            lock_text = "off" if pairing is None else f"one phone at a time, frees after {pairing.idle_sec:g}s idle"
            print(f"[preview] one-phone lock: {lock_text}; https={'on' if use_https else 'off'}")
            threading.Thread(
                target=preview_server.serve_forever,
                name="preview-http",
                daemon=True,
            ).start()
            print(f"[preview] http listening on 0.0.0.0:{preview_port}")
        except Exception as exc:
            print(f"[preview] disabled (failed to start): {exc!r}")
            preview_http = False

    # Press 1 streams video only; the control frame from press 2 turns the model on.
    gate = InferenceGate(always_on=env_bool("INFER_ON_CONNECT", False))
    print(
        "[button] model runs from stream start (INFER_ON_CONNECT=1)" if gate.always_on
        else "[button] press 1: video only, press 2: model on, press 3: stop and write the sentence"
    )

    def on_control(frame: PayloadFrame, command: str) -> None:
        if command == "START":
            if gate.start(frame.stream_id, frame.received_ts):
                latest.set_phase("translating")
                print(f"[button] stream {frame.stream_id}: model on")
        else:
            print(f"[button] ignored unknown control command {command!r}")

    def on_payload(frame: PayloadFrame) -> None:
        command = parse_control(frame.payload)
        if command is not None:
            on_control(frame, command)
            return
        stats.add("payloads")
        stats.add("payload_bytes", len(frame.payload))
        if payload_format == "h264":
            payload_q.put(frame)
        elif put_latest(payload_q, frame):
            stats.add("payload_drops")

    def decode_worker() -> None:
        current_stream_id = -1
        last_error_log_ts = 0.0
        while True:
            payload = payload_q.get()
            if payload_format == "h264" and payload.stream_id != current_stream_id:
                decoder.reset()
                current_stream_id = payload.stream_id
            try:
                decoded_frames = decoder.decode_payload(payload.payload)
            except Exception as exc:
                stats.add("decode_errors")
                now = time.monotonic()
                if now - last_error_log_ts >= 5.0:
                    print(f"[decode] invalid payload (rate-limited): {exc!r}")
                    last_error_log_ts = now
                continue

            for decoded in decoded_frames:
                stats.add("decoded")
                if preview_http:
                    # Show every decoded frame; do not wait for inference.
                    latest.update_frame_rgb(decoded.rgb, stream_id=payload.stream_id)
                classify = gate.allows(payload.stream_id, payload.received_ts)
                if not classify and not (preview_http and preview_landmarks):
                    continue
                if not sampler.keep():
                    continue  # skipped by FRAME_STRIDE; the model only sees every Nth frame
                work = DecodedWorkFrame(
                    rgb=decoded.rgb,
                    received_ts=payload.received_ts,
                    stream_id=payload.stream_id,
                    classify=classify,
                )
                if put_latest(decoded_q, work):
                    stats.add("decoded_drops")

    threading.Thread(
        target=decode_worker,
        name="video-decode",
        daemon=True,
    ).start()

    # The glasses button opens the camera connection (press 1), turns the model on with a control
    # frame (press 2) and closes the connection (press 3). Stop sends the stored words to Ollama;
    # start drops any words that were never sent. finish_stream holds the id of a
    # stream that has stopped and still needs its words sent.
    sentence_jobs: "queue.Queue" = queue.Queue()
    finish_lock = threading.Lock()
    finish_stream: dict = {"id": None}

    def on_stream_connect(stream_id: int) -> None:
        with finish_lock:
            finishing = finish_stream["id"] is not None
        if not finishing:
            latest.drop_unsent_glosses()
        latest.clear_candidate()
        latest.set_phase("translating" if gate.always_on else "positioning")
        print(f"[sentence] stream {stream_id} started")

    def on_stream_disconnect(stream_id: int) -> None:
        with finish_lock:
            finish_stream["id"] = stream_id
        # Only a stream that reached press 2 can have words to interpret.
        latest.set_phase("interpreting" if gate.is_on(stream_id) else "idle")
        print(f"[sentence] stream {stream_id} stopped")

    def finish_stopped_stream() -> None:
        pending = latest.take_glosses()
        if pending is None:
            latest.end_interpreting()
            print("[sentence] stream ended with no stored words")
            return
        if env_bool("SENTENCE_LLM", True):
            sentence_jobs.put(pending)
        else:
            seq, glosses = pending
            latest.set_english(" ".join(glosses), seq)
            latest.end_interpreting()
        print(f"[sentence] sending {' '.join(pending[1])}")

    server = TCPIngestServer(
        host=host,
        port=port,
        on_frame=on_payload,
        on_connect=on_stream_connect,
        on_disconnect=on_stream_disconnect,
        idle_timeout=env_float("TCP_IDLE_TIMEOUT_SEC", 10.0),
    )
    threading.Thread(
        target=server.serve_forever,
        name="tcp-ingest",
        daemon=True,
    ).start()
    start_stats_reporter(
        stats,
        payload_q,
        decoded_q,
        max(stats_interval, 1),
        extra=infer.timer.summary_and_reset,
        on_infer_fps=latest.set_infer_fps,
    )

    if env_bool("SENTENCE_LLM", True):
        start_sentence_worker(latest, sentence_jobs)

    print(
        f"[main] listening {host}:{port}, payload={payload_format}, "
        f"payload_queue={payload_q.maxsize}, decoded_queue={decoded_q.maxsize}"
    )

    inference_stream_id = None
    last_frame_ts = None
    max_frame_gap = env_float("INFER_MAX_GAP_SEC", 1.0)
    if not np.isfinite(settings["sample_fps"]) or settings["sample_fps"] <= 0:
        raise ValueError("The model's effective_fps must be finite and positive.")
    try:
        while True:
            try:
                work = decoded_q.get(timeout=0.2)
            except queue.Empty:
                # The button has stopped the stream and every frame already received is inferred.
                # The short wait covers a frame still inside the decoder, not a signing pause.
                with finish_lock:
                    pending_id = finish_stream["id"]
                if pending_id is not None and payload_q.empty() and decoded_q.empty():
                    time.sleep(0.3)
                    with finish_lock:
                        if (
                            finish_stream["id"] == pending_id
                            and payload_q.empty()
                            and decoded_q.empty()
                        ):
                            finish_stream["id"] = None
                            stopped = True
                        else:
                            stopped = False
                    if stopped:
                        finish_stopped_stream()
                continue

            with finish_lock:
                stopped_id = finish_stream["id"]
                if stopped_id is not None and work.stream_id != stopped_id:
                    finish_stream["id"] = None
                    new_session = True
                else:
                    new_session = False
            if new_session:
                # The next press already started a new stream. Send the previous words first.
                finish_stopped_stream()

            if inference_stream_id is not None and (
                work.stream_id != inference_stream_id
                or (last_frame_ts is not None and work.decoded_ts - last_frame_ts > max_frame_gap)
            ):
                infer.reset()
                print("[infer] reset tracking and recognition history after stream change or frame gap")
            inference_stream_id = work.stream_id
            last_frame_ts = work.decoded_ts
            # FRAME_STRIDE already samples the camera stream before this queue.
            # Decode-completion times can bunch together after network jitter.
            # Process each surviving frame instead of sampling those arrival times.
            try:
                prediction = infer.push_frame(work.rgb, classify=work.classify)
            except Exception as exc:
                print(f"[infer] frame failed: {exc!r}")
                continue

            if preview_http:
                try:
                    landmarks = infer.preview_landmarks() if preview_landmarks else None
                    latest.set_inference(
                        infer.last_probs, landmarks, frame_rgb=work.rgb,
                        frame_ts=work.decoded_ts, stream_id=work.stream_id,
                        quality_reason=infer.last_quality_reason,
                    )
                except Exception:
                    pass

            stats.add("inferred")
            stats.set_latency((time.monotonic() - work.received_ts) * 1000.0)
            if prediction is not None:
                stats.add("glosses")
                print(
                    f"[gloss] {prediction.gloss} "
                    f"(conf={prediction.confidence:.3f})"
                )
                latest.push_gloss(prediction.gloss)
    finally:
        infer.close()
        server.stop()


if __name__ == "__main__":
    main()
