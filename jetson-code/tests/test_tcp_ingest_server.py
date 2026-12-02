from pathlib import Path
import socket
import struct
import sys
import time
import unittest
from unittest.mock import MagicMock, patch


JETSON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JETSON_DIR))

from tcp_ingest_server import H264Frame, PayloadFrame, TCPIngestServer, _recv_exact


class TCPIngestServerTests(unittest.TestCase):
    def test_partial_header_and_payload_survive_poll_timeouts_in_same_stream(self):
        payload = b"first payload"
        header = struct.pack(">I", len(payload))
        receiver = MagicMock()
        receiver.__enter__.return_value = receiver
        receiver.recv.side_effect = [
            header[:2], socket.timeout(), header[2:],
            payload[:3], socket.timeout(), payload[3:],
            struct.pack(">I", 4), b"next",
        ]
        frames, events = [], []

        def receive(frame):
            frames.append(frame)
            if len(frames) == 2:
                server.stop()

        server = TCPIngestServer(
            on_frame=receive, on_connect=lambda i: events.append(("connect", i)),
            on_disconnect=lambda i: events.append(("disconnect", i)),
        )
        listener = MagicMock()
        listener.__enter__.return_value = listener
        listener.accept.return_value = (receiver, ("esp32", 10001))
        with patch("tcp_ingest_server.socket.socket", return_value=listener):
            server.serve_forever()
        self.assertEqual([f.payload for f in frames], [payload, b"next"])
        self.assertEqual([f.stream_id for f in frames], [1, 1])
        self.assertEqual(events, [("connect", 1), ("disconnect", 1)])

    def test_idle_limit_still_releases_a_dead_sender(self):
        receiver = MagicMock()
        receiver.recv.side_effect = socket.timeout()
        with patch("tcp_ingest_server.time.monotonic", side_effect=[0.0, 11.0]):
            with self.assertRaisesRegex(ConnectionError, "no TCP bytes"):
                _recv_exact(receiver, 4, idle_timeout=10.0)

    def test_button_stop_and_restart_creates_new_stream(self):
        """A closed ESP connection must not prevent the next button press."""
        first_sender, first_receiver = socket.socketpair()
        second_sender, second_receiver = socket.socketpair()
        for connection in (first_sender, first_receiver, second_sender, second_receiver):
            self.addCleanup(connection.close)

        first_payload = b"\x00\x00\x00\x01first H.264 access unit"
        second_payload = b"\x00\x00\x00\x01new stream H.264 access unit"
        # Include a zero-length keepalive before the first access unit.
        first_sender.sendall(struct.pack(">II", 0, len(first_payload)) + first_payload)
        first_sender.shutdown(socket.SHUT_WR)
        second_sender.sendall(struct.pack(">I", len(second_payload)) + second_payload)

        frames = []

        def receive(frame):
            frames.append(frame)
            if len(frames) == 2:
                server.stop()

        server = TCPIngestServer(on_frame=receive)
        listener = MagicMock()
        listener.__enter__.return_value = listener
        listener.accept.side_effect = [
            (first_receiver, ("esp32", 10001)),
            (second_receiver, ("esp32", 10002)),
        ]

        started = time.monotonic()
        with patch("tcp_ingest_server.socket.socket", return_value=listener):
            server.serve_forever()

        self.assertEqual([frame.payload for frame in frames], [first_payload, second_payload])
        self.assertEqual([frame.stream_id for frame in frames], [1, 2])
        self.assertTrue(all(isinstance(frame, PayloadFrame) for frame in frames))
        self.assertTrue(all(started <= frame.received_ts <= time.monotonic() for frame in frames))
        self.assertIs(H264Frame, PayloadFrame)

    def test_connect_and_disconnect_callbacks_follow_each_stream(self):
        """The stream button opens and closes the connection; main.py uses that to send the words."""
        first_sender, first_receiver = socket.socketpair()
        second_sender, second_receiver = socket.socketpair()
        for connection in (first_sender, first_receiver, second_sender, second_receiver):
            self.addCleanup(connection.close)

        first_sender.sendall(struct.pack(">I", 5) + b"first")
        first_sender.shutdown(socket.SHUT_WR)
        second_sender.sendall(struct.pack(">I", 6) + b"second")
        second_sender.shutdown(socket.SHUT_WR)

        events = []
        server = TCPIngestServer(
            on_frame=lambda frame: events.append(("frame", frame.stream_id)),
            on_connect=lambda stream_id: events.append(("connect", stream_id)),
            on_disconnect=lambda stream_id: (
                events.append(("disconnect", stream_id)),
                server.stop() if stream_id == 2 else None,
            ),
        )
        listener = MagicMock()
        listener.__enter__.return_value = listener
        listener.accept.side_effect = [
            (first_receiver, ("esp32", 10001)),
            (second_receiver, ("esp32", 10002)),
        ]
        with patch("tcp_ingest_server.socket.socket", return_value=listener):
            server.serve_forever()

        self.assertEqual(
            events,
            [
                ("connect", 1), ("frame", 1), ("disconnect", 1),
                ("connect", 2), ("frame", 2), ("disconnect", 2),
            ],
        )

    def test_incomplete_frame_is_discarded_before_reconnection(self):
        first_sender, first_receiver = socket.socketpair()
        second_sender, second_receiver = socket.socketpair()
        for connection in (first_sender, first_receiver, second_sender, second_receiver):
            self.addCleanup(connection.close)

        first_sender.sendall(struct.pack(">I", 10) + b"partial")
        first_sender.shutdown(socket.SHUT_WR)
        second_sender.sendall(struct.pack(">I", 4) + b"next")

        frames = []

        def receive(frame):
            frames.append(frame)
            server.stop()

        server = TCPIngestServer(on_frame=receive)
        listener = MagicMock()
        listener.__enter__.return_value = listener
        listener.accept.side_effect = [
            (first_receiver, ("esp32", 10001)),
            (second_receiver, ("esp32", 10002)),
        ]

        with patch("tcp_ingest_server.socket.socket", return_value=listener):
            server.serve_forever()

        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].payload, b"next")
        self.assertEqual(frames[0].stream_id, 2)


if __name__ == "__main__":
    unittest.main()
