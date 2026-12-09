"""Simulated Linux input only: no physical input is grabbed and no poweroff runs."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import asl_power_button as button


class ButtonTests(unittest.TestCase):
    def test_requires_complete_press_and_ignores_repeat(self):
        tracker = button.PressTracker()
        self.assertFalse(tracker.feed(116, 1, 10))
        self.assertFalse(tracker.feed(116, 2, 10.1))
        self.assertTrue(tracker.feed(116, 0, 10.3))
        self.assertFalse(tracker.feed(116, 0, 10.4))

    def test_sleep_key_supported(self):
        tracker = button.PressTracker()
        tracker.feed(142, 1, 10)
        self.assertTrue(tracker.feed(142, 0, 10.2))

    def test_held_at_start_requires_new_press(self):
        tracker = button.PressTracker({116})
        tracker.feed(116, 1, 10)
        self.assertFalse(tracker.feed(116, 0, 11))
        tracker.feed(116, 1, 12)
        self.assertTrue(tracker.feed(116, 0, 12.5))

    def test_bounce_long_hold_and_other_keys_ignored(self):
        tracker = button.PressTracker()
        for key, start, end in [(116, 10, 10.01), (116, 11, 15), (30, 20, 20.5)]:
            tracker.feed(key, 1, start)
            self.assertFalse(tracker.feed(key, 0, end))

    def test_lost_events_reset_press(self):
        tracker = button.PressTracker()
        tracker.feed(116, 1, 10)
        tracker.reset()
        self.assertFalse(tracker.feed(116, 0, 10.5))
        tracker.feed(116, 1, 11)
        self.assertTrue(tracker.feed(116, 0, 11.2))

    def test_auto_selects_board_instead_of_keyboard(self):
        devices = [("a", "USB Keyboard", {116}), ("b", "gpio-keys", {116})]
        self.assertEqual(button.choose_device(devices, "auto"), devices[1])

    def test_missing_or_ambiguous_input_refused(self):
        for devices in ([], [("a", "gpio-keys", {116}), ("b", "gpio-keys", {142})]):
            with self.assertRaises(RuntimeError):
                button.choose_device(devices, "auto")

    def test_explicit_device_needs_power_key(self):
        devices = [("a", "gpio-keys", {116}), ("b", "mouse", set())]
        self.assertEqual(button.choose_device(devices, "a"), devices[0])
        with self.assertRaises(RuntimeError):
            button.choose_device(devices, "b")

    def exercise_input(self, chunks, execute=False):
        fake_fcntl = types.SimpleNamespace(ioctl=Mock())
        with patch.dict(sys.modules, {"fcntl": fake_fcntl}), \
                patch.object(button.os, "O_NONBLOCK", 2048, create=True), \
                patch.object(button.os, "open", return_value=7), \
                patch.object(button.os, "close") as close, \
                patch.object(button.os, "read", side_effect=[*chunks, b""]), \
                patch.object(button.select, "select", return_value=([7], [], [])), \
                patch.object(button, "ioctl_read", return_value=bytearray(96)), \
                patch.object(button, "run_command", return_value=False) as run:
            with self.assertRaises(RuntimeError):
                button.listen("/dev/input/event0", execute)
            fake_fcntl.ioctl.assert_called_once_with(7, button.EVIOCGRAB, 1)
            close.assert_called_once_with(7)
            return run.call_args_list

    def test_fragmented_dry_run_input_never_runs_commands(self):
        events = button.EVENT.pack(10, 0, 1, 116, 1) + button.EVENT.pack(10, 300000, 1, 116, 0)
        self.assertEqual(self.exercise_input([events[:5], events[5:]]), [])

    def test_live_input_requests_only_orderly_poweroff(self):
        events = button.EVENT.pack(10, 0, 1, 116, 1) + button.EVENT.pack(10, 300000, 1, 116, 0)
        self.assertEqual(self.exercise_input([events], True), [call(["systemctl", "poweroff"], 15)])

    def test_syn_dropped_batch_is_discarded(self):
        events = b"".join(button.EVENT.pack(*event) for event in [
            (10, 0, 0, 3, 0), (10, 1000, 1, 116, 0),
            (10, 2000, 1, 116, 1), (10, 300000, 1, 116, 0), (10, 301000, 0, 0, 0),
        ])
        self.assertEqual(self.exercise_input([events], True), [])


if __name__ == "__main__":
    unittest.main()
