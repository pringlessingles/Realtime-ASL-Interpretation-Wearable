from __future__ import annotations

from dataclasses import dataclass, field
import os
import queue
import sys
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from holistic_lstm_infer import FEATURE_DIM, HolisticLSTMInfer, load_model_meta, validate_model
from tcp_ingest_server import PayloadFrame, TCPIngestServer


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


class FrameSampler:
    """Keep every Nth decoded frame.

    The model is trained on every 2nd frame of 30 fps video (15 fps). The glasses stream is about
    30 fps, so FRAME_STRIDE=2 gives the model the same timing it was trained on. The stride is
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
    os.path.dirname(os.path.abspath(__file__)), "models", "asl_32word_test1", "asl_32word_test1.h5"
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
    return {
        "actions": actions,
        "sequence_length": env_int("SEQUENCE_LENGTH", int(meta.get("window", 30))),
        "stable_n": env_int("STABLE_N", int(meta.get("stable_n", 10))),
        "threshold": env_float("THRESHOLD", float(meta.get("threshold", 0.5))),
        "min_hand_frac": env_float("MIN_HAND_FRAC", float(meta.get("min_hand_frac", 0.6))),
        "frame_stride": env_int("FRAME_STRIDE", int(meta.get("frame_stride", 2))),
        "model_complexity": env_int("MODEL_COMPLEXITY", int(meta.get("model_complexity", 0))),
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
    latest_landmarks: Optional[dict] = None
    # Bumped on every change so the preview can skip re-encoding unchanged data.
    version: int = 0
    # Web viewer: the English sentence for the current gloss list, infer fps, and when the last gloss came in.
    english: str = ""
    infer_fps: float = 0.0
    last_gloss_ts: float = 0.0
    gloss_seq: int = 0  # bumped on every new gloss or clear, so a worker can tell the list changed

    def update_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self.latest_frame_bgr = frame_bgr.copy()
            self.version += 1

    def update_frame_rgb(self, frame_rgb: np.ndarray) -> None:
        """Store the newest decoded frame without copying or converting it.

        Called from the decode thread for every frame, so the preview shows
        all decoded video and does not wait for MediaPipe/LSTM inference.
        """
        with self._lock:
            self.latest_frame_rgb = frame_rgb
            self.version += 1

    def set_inference(self, probs: Optional[np.ndarray], landmarks: Optional[dict]) -> None:
        with self._lock:
            self.latest_probs = None if probs is None else np.array(probs, copy=True)
            self.latest_landmarks = landmarks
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

    def set_english(self, text: str, for_seq: int) -> None:
        """Store the sentence only if the gloss list has not changed since it was requested."""
        with self._lock:
            if for_seq == self.gloss_seq:
                self.english = text

    def set_infer_fps(self, fps: float) -> None:
        with self._lock:
            self.infer_fps = fps

    def pending_sentence(self, quiet_sec: float) -> Optional[Tuple[int, List[str]]]:
        """(seq, glosses) once signing has paused for quiet_sec and no sentence exists yet, else None."""
        with self._lock:
            if not self.latest_sentence or self.english:
                return None
            if time.monotonic() - self.last_gloss_ts < quiet_sec:
                return None
            return self.gloss_seq, list(self.latest_sentence)

    def api_state(self) -> dict:
        """JSON for the web viewer. Does not touch the frame, so polling is cheap."""
        with self._lock:
            top, conf = "", 0.0
            if self.latest_probs is not None:
                for name, p in zip(self.actions, self.latest_probs):
                    if name != "_idle" and float(p) > conf:
                        top, conf = name, float(p)
            return {
                "glosses": list(self.latest_sentence),
                "english": self.english,
                "top": top,
                "confidence": round(conf, 3),
                "has_frame": self.latest_frame_rgb is not None,
                "fps": round(self.infer_fps, 1),
            }

    def preview_snapshot(self) -> tuple:
        """(version, frame_rgb, sentence, probs, actions, landmarks) for the preview.

        The frame array is shared, not copied; callers must only read it.
        """
        with self._lock:
            return (
                self.version,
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


def start_sentence_worker(latest: LatestState, quiet_sec: float) -> None:
    """Turn the signed words into one English sentence after signing pauses, off the inference thread.

    Uses a local Ollama model (gloss_to_sentence.py). If Ollama is missing or slow the plain words come
    back, and decode and inference are never blocked either way.
    """
    try:
        from gloss_to_sentence import gloss_to_sentence
    except Exception as exc:
        print(f"[sentence] disabled (gloss_to_sentence not importable): {exc!r}")
        return

    def work() -> None:
        # Load the model into memory now, so the first real sentence does not pay the 5-10 s load.
        try:
            started = time.monotonic()
            gloss_to_sentence(["water", "want"])
            print(f"[sentence] model warm-up {time.monotonic() - started:.1f}s")
        except Exception as exc:
            print(f"[sentence] warm-up failed: {exc!r}")
        while True:
            time.sleep(0.3)
            pending = latest.pending_sentence(quiet_sec)
            if pending is None:
                continue
            seq, glosses = pending
            try:
                text = gloss_to_sentence(glosses)
            except Exception as exc:
                text = " ".join(glosses)
                print(f"[sentence] failed: {exc!r}")
            print(f"[sentence] {' '.join(glosses)} -> {text}")
            latest.set_english(text, seq)

    threading.Thread(target=work, name="sentence-llm", daemon=True).start()
    print("[sentence] worker on (SENTENCE_LLM=0 turns it off)")


def main() -> None:
    if "--unpair" in sys.argv[1:]:
        # Free the one-phone lock without loading TensorFlow: the next phone to open the page pairs.
        from pairing import DEFAULT_PAIRING_FILE, Pairing

        Pairing(env_str("PAIRING_FILE", DEFAULT_PAIRING_FILE)).unpair()
        print("Unpaired. The next phone to open the page becomes the owner.")
        return

    host = env_str("HOST", "0.0.0.0")
    port = env_int("PORT", 5000)
    preview_http = env_bool("PREVIEW_HTTP", False)
    preview_port = env_int("PREVIEW_PORT", 8000)
    preview_max_sentence = env_int("PREVIEW_MAX_SENTENCE", 5)
    preview_fps = env_int("PREVIEW_FPS", 30)
    preview_width = env_int("PREVIEW_WIDTH", 640)
    preview_quality = env_int("PREVIEW_JPEG_QUALITY", 75)
    preview_landmarks = env_bool("PREVIEW_LANDMARKS", True)
    payload_format = env_str("PAYLOAD_FORMAT", "h264").strip().lower()
    stats_interval = env_int("STATS_INTERVAL_SEC", 5)

    # Default: the 32-word model shipped next to this file; MODEL_PATH overrides it.
    model_path = env_str("MODEL_PATH", DEFAULT_MODEL_PATH)
    if not os.path.isfile(model_path):
        raise RuntimeError(f"Model file not found: {model_path}. Set MODEL_PATH to a trained LSTM .h5 file.")

    # Defaults come from the model_meta.json exported next to the model (the exact settings it was
    # trained and tested with); an environment variable overrides any single value.
    meta = load_model_meta(model_path)
    settings = model_settings(meta)

    import tensorflow as tf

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

    infer = HolisticLSTMInfer(
        model=model,
        actions=settings["actions"],
        sequence_length=settings["sequence_length"],
        threshold=settings["threshold"],
        stable_n=settings["stable_n"],
        model_complexity=settings["model_complexity"],
        infer_width=env_int("INFER_WIDTH", 640),
        repeat_reset=env_int("REPEAT_RESET", 15),
        min_hand_frac=settings["min_hand_frac"],
        frame_size=settings["frame_size"],
        parallel=env_bool("PARALLEL_MEDIAPIPE", True),
        predict_fn=fast_predict,
    )
    print(
        f"[main] model={model_path} settings from "
        f"{meta.get('_path', 'defaults (no model_meta.json next to the model)')}"
    )
    print(
        f"[main] actions={','.join(settings['actions'])} window={settings['sequence_length']} "
        f"frame_stride={settings['frame_stride']} frame_size={settings['frame_size']} "
        f"threshold={settings['threshold']} stable_n={settings['stable_n']} "
        f"min_hand_frac={settings['min_hand_frac']} model_complexity={settings['model_complexity']}"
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
    latest = LatestState(actions=settings["actions"], max_sentence=preview_max_sentence)

    if preview_http:
        try:
            from preview_http import PreviewHTTPServer

            from pairing import DEFAULT_PAIRING_FILE, Pairing

            # One paired phone at a time (PREVIEW_PAIRING=0 turns the lock off for development).
            pairing = (
                Pairing(env_str("PAIRING_FILE", DEFAULT_PAIRING_FILE))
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
            lock_text = "off" if pairing is None else ("paired" if pairing.paired else "waiting for first phone")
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

    def on_payload(frame: PayloadFrame) -> None:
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
                    latest.update_frame_rgb(decoded.rgb)
                if not sampler.keep():
                    continue  # skipped by FRAME_STRIDE; the model only sees every Nth frame
                work = DecodedWorkFrame(
                    rgb=decoded.rgb,
                    received_ts=payload.received_ts,
                )
                if put_latest(decoded_q, work):
                    stats.add("decoded_drops")

    threading.Thread(
        target=decode_worker,
        name="video-decode",
        daemon=True,
    ).start()

    server = TCPIngestServer(host=host, port=port, on_frame=on_payload)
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
        start_sentence_worker(latest, quiet_sec=env_float("SENTENCE_QUIET_SEC", 1.5))

    print(
        f"[main] listening {host}:{port}, payload={payload_format}, "
        f"payload_queue={payload_q.maxsize}, decoded_queue={decoded_q.maxsize}"
    )

    try:
        while True:
            work = decoded_q.get()

            try:
                prediction = infer.push_frame(work.rgb)
            except Exception as exc:
                print(f"[infer] frame failed: {exc!r}")
                continue

            if preview_http:
                try:
                    landmarks = infer.preview_landmarks() if preview_landmarks else None
                    latest.set_inference(infer.last_probs, landmarks)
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
