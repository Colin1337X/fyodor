"""Pure tests of one-action dispatch. No real desktop, audio or shell access."""

import base64
import ctypes as ct
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import Mock, patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import fyodor_desktop_tools as tools


class DesktopTools(unittest.TestCase):
    def setUp(self):
        self.win = tools._Window(11, 222, "Selected document")
        # Skip binding any Win32 DLLs. Even if run on Windows every native
        # call has to go through a fake below.
        self.api = object.__new__(tools._Desktop)
        self.api.selected = None
        self.api.current = Mock(return_value=self.win)
        self.api.inputs = Mock(side_effect=lambda count, events, size: count)
        self.api.dpi = Mock(return_value=42)
        self.api.size = Mock(return_value=(2, 1))
        self.api.move = Mock(return_value=True)
        self.api.screen = Mock(return_value=True)
        self.api.cursor = Mock(side_effect=lambda p: _set_point(p, 1, 0))
        self.api.hit = Mock(return_value=99)
        self.api.ancestor = Mock(return_value=self.win.handle)
        p = patch.object(tools, "_desktop", return_value=self.api)
        p.start()
        self.addCleanup(p.stop)

    def test_exact_user_selected_window_survives_approval(self):
        title = tools.foreground()
        self.assertEqual(title, self.win.title)
        cli = tools._Window(33, 44, "Approval terminal")
        self.api.current.side_effect = [cli, self.win, self.win, self.win]
        with patch.object(tools.time, "sleep") as pause:
            tools.execute("key", {"key": "Ctrl+Shift+s"}, title)
            pause.assert_called_once()
        count, events, size = self.api.inputs.call_args.args
        self.assertEqual(size, ct.sizeof(tools._Input))
        self.assertEqual(count, 6)
        self.assertEqual([e.payload.keyboard.vk for e in events], [17, 16, 83, 83, 16, 17])
        self.assertEqual([e.payload.keyboard.flags for e in events], [0, 0, 0, 2, 2, 2])

    def test_wrong_target_stale_handle_and_focus_race(self):
        title = tools.foreground()
        other = tools._Window(11, 333, title)
        self.api.current.return_value = other
        with self.assertRaisesRegex(RuntimeError, "different window"):
            tools.execute("type_text", {"text": "blocked"}, title)
        with self.assertRaisesRegex(RuntimeError, "regain focus"):
            tools._refocus(self.api, "partial", timeout=0)
        self.api.current.side_effect = [self.win, self.win, other]
        with self.assertRaisesRegex(RuntimeError, "changed"):
            tools.execute("key", {"key": "enter"}, title)
        self.api.inputs.assert_not_called()

    def test_invalid_requests_fail_before_target_access(self):
        self.assertEqual(set(tools.SPECS), {"screenshot", "key", "type_text", "mouse"})
        for name, args in [
            ("listen_once", {}), ("screenshot", {"expected_window": "override"}),
            ("key", {"key": "alt+alt+x"}), ("key", {"key": "ctrl+not-a-key"}),
            ("type_text", {"text": "a\0b"}), ("type_text", {"text": "x" * 2049}),
            ("mouse", {"action": "move", "x": True, "y": 0}),
            ("mouse", {"action": "click", "x": 0, "y": 1, "steps": 1}),
            ("mouse", {"action": "scroll", "x": 0, "y": 1, "steps": 0}),
            ("mouse", {"action": "scroll", "x": 0, "y": 1}),
        ]:
            with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                tools.execute(name, args, self.win.title)
        with self.assertRaises(ValueError):
            tools.execute("screenshot", {}, "")
        self.api.current.assert_not_called()

    def test_unicode_and_partial_send(self):
        text = "雪🐆"
        tools.execute("type_text", {"text": text}, self.win.title)
        count, events, _ = self.api.inputs.call_args.args
        self.assertEqual(count, 6)
        self.assertEqual([e.payload.keyboard.flags for e in events], [4, 6] * 3)
        code_units = b"".join(struct.pack("<H", e.payload.keyboard.scan) for e in events[::2])
        self.assertEqual(code_units.decode("utf-16-le"), text)
        self.api.inputs.side_effect = None
        self.api.inputs.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "1 of 2"):
            tools.execute("key", {"key": "tab"}, self.win.title)

    def test_pointer_bounds_occlusion_and_dpi_restore(self):
        args = {"action": "click", "x": 1, "y": 0}
        with self.assertRaises(ValueError):
            tools.execute("mouse", {**args, "x": 2}, self.win.title)
        self.api.ancestor.return_value = 333
        with self.assertRaisesRegex(RuntimeError, "obscured"):
            tools.execute("mouse", args, self.win.title)
        self.api.move.assert_not_called()
        self.api.ancestor.return_value = self.win.handle
        self.api.cursor.side_effect = lambda p: _set_point(p, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "Pointer target changed"):
            tools.execute("mouse", args, self.win.title)
        self.api.inputs.assert_not_called()
        self.api.dpi.assert_called_with(42)

    def test_pointer_click_move_and_wheel(self):
        args = {"x": 1, "y": 0}
        tools.execute("mouse", dict(args, action="move"), self.win.title)
        self.api.move.assert_called_once_with(1, 0)
        self.api.inputs.assert_not_called()
        tools.execute("mouse", dict(args, action="click", button="right"), self.win.title)
        _, click, _ = self.api.inputs.call_args.args
        self.assertEqual([e.payload.mouse.flags for e in click], [8, 16])
        tools.execute("mouse", dict(args, action="scroll", steps=-2), self.win.title)
        _, wheel, _ = self.api.inputs.call_args.args
        self.assertEqual(wheel[0].payload.mouse.flags, 0x800)
        self.assertEqual(wheel[0].payload.mouse.data, tools.wt.DWORD(-240).value)

    def test_synthetic_png_only_and_size_limit(self):
        # BGRX red and green samples, with ignored high bytes.
        raw = bytes((0, 0, 255, 10, 0, 255, 0, 20))
        image = tools._png(2, 1, raw)
        self.api.capture = Mock(return_value=image)
        result = tools.execute("screenshot", {}, self.win.title)
        self.api.capture.assert_called_once_with(self.win, 2, 1)
        self.assertIn(self.win.title, result["description"])
        png = base64.b64decode(result["png"], validate=True)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        offset, chunks = 8, {}
        while offset < len(png):
            size, name = struct.unpack_from(">I4s", png, offset)
            chunks[name] = png[offset+8:offset+8+size]
            crc, = struct.unpack_from(">I", png, offset+8+size)
            self.assertEqual(zlib.crc32(name + chunks[name]), crc)
            offset += 12 + size
        self.assertEqual(list(chunks), [b"IHDR", b"IDAT", b"IEND"])
        self.assertEqual(zlib.decompress(chunks[b"IDAT"]), bytes((0, 255, 0, 0, 0, 255, 0)))
        with patch.object(tools, "_PNG_LIMIT", 16), self.assertRaisesRegex(ValueError, "8 MiB"):
            tools._png(2, 1, raw)

    def test_dictation_cannot_be_called_by_model(self):
        with patch.object(tools.subprocess, "run") as process:
            for value in (-1, 0, True, "1", 61):
                with self.assertRaises(ValueError):
                    tools.listen_once(value)
            process.assert_not_called()


def _set_point(pointer, x, y):
    point = ct.cast(pointer, ct.POINTER(tools.wt.POINT)).contents
    point.x, point.y = x, y
    return True


if __name__ == "__main__":
    unittest.main()
