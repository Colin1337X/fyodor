"""One-shot Windows desktop actions for Fyodor's approval-gated local harness.

The harness gets a target from the user, displays each proposed action, and
calls execute only after approval. The model cannot supply the target title.
Dictation is a separate user command and is never advertised as a model tool.
Importing this module opens no devices and starts no background work.
"""

import base64
import ctypes as ct
from ctypes import wintypes as wt
from functools import lru_cache
import os
from pathlib import Path
import struct
import subprocess
import time
from typing import NamedTuple
import zlib


_PNG_LIMIT = 8 * 1024 * 1024
_MAX_PIXELS = 16 * 1024 * 1024
_TEXT_LIMIT = 2048
SPECS = {
    "screenshot": (
        "Capture the selected window's client area. Coordinates start at the top left (0, 0).",
        {}, [],
    ),
    "key": (
        "Send one key or chord to the selected window, for example enter, ctrl+l or ctrl+shift+s.",
        {"key": {"type": "string", "minLength": 1, "maxLength": 48}}, ["key"],
    ),
    "type_text": (
        "Type literal Unicode text into the selected window without using the clipboard.",
        {"text": {"type": "string", "minLength": 1, "maxLength": _TEXT_LIMIT}}, ["text"],
    ),
    "mouse": (
        "Move, click or scroll at selected-window screenshot coordinates. Positive scroll steps go up.",
        {"action": {"type": "string", "enum": ["move", "click", "scroll"]},
         "x": {"type": "integer", "minimum": 0}, "y": {"type": "integer", "minimum": 0},
         "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
         "steps": {"type": "integer", "minimum": -100, "maximum": 100,
                   "description": "Required only for scroll. Use a nonzero signed number of wheel steps."}},
        ["action", "x", "y"],
    ),
}


class _Window(NamedTuple):
    handle: int
    pid: int
    title: str


class _Keyboard(ct.Structure):
    _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ct.c_size_t)]


class _Mouse(ct.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD),
                ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ct.c_size_t)]


class _Payload(ct.Union):
    _fields_ = [("keyboard", _Keyboard), ("mouse", _Mouse)]


class _Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("payload", _Payload)]


_MODIFIERS = {"ctrl": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B}
_KEYS = {
    "backspace": 8, "tab": 9, "enter": 13, "esc": 27, "escape": 27, "space": 32,
    "pageup": 33, "pagedown": 34, "end": 35, "home": 36, "left": 37, "up": 38,
    "right": 39, "down": 40, "insert": 45, "delete": 46, "minus": 0xBD,
    "plus": 0xBB, "comma": 0xBC, "period": 0xBE, "slash": 0xBF,
    **{k: ord(k.upper()) for k in "abcdefghijklmnopqrstuvwxyz0123456789"},
    **{f"f{i}": 0x6F + i for i in range(1, 25)},
}


def _chord(key):
    parts = [s.strip() for s in key.lower().split("+")]
    if (parts[-1] not in _KEYS or any(s not in _MODIFIERS for s in parts[:-1])
            or len(set(parts)) != len(parts)):
        raise ValueError("Use one named key or a chord such as ctrl+shift+s.")
    codes = [_MODIFIERS[s] for s in parts[:-1]] + [_KEYS[parts[-1]]]
    # KEYEVENTF_EXTENDEDKEY for navigation and Windows keys. Release in reverse.
    return [_Keyboard(vk, 0, release | int(33 <= vk <= 46 or vk == 0x5B))
            for release, keys in ((0, codes), (2, reversed(codes))) for vk in keys]


def _unicode_keys(text):
    # Send UTF-16 code units, including both halves of non-BMP characters.
    units = struct.iter_unpack("<H", text.encode("utf-16-le"))
    return [_Keyboard(0, unit, flags) for (unit,) in units for flags in (4, 6)]


def _validate(name, args):
    if not isinstance(name, str) or name not in SPECS or not isinstance(args, dict):
        raise ValueError("Unknown desktop action or invalid arguments.")
    _, props, required = SPECS[name]
    if args.keys() - props.keys() or not set(required) <= args.keys():
        raise ValueError("Missing or unexpected desktop action arguments.")
    for field, value in args.items():
        schema = props[field]
        if schema["type"] == "integer":
            if type(value) is not int or not schema["minimum"] <= value <= schema.get("maximum", 2**31 - 1):
                raise ValueError(f"Invalid desktop coordinate or amount for {field}.")
        elif (not isinstance(value, str) or "\x00" in value
              or not 1 <= len(value) <= schema.get("maxLength", 48)
              or ("enum" in schema and value not in schema["enum"])):
            raise ValueError(f"Invalid desktop action field {field}.")
    if name == "mouse":
        action = args["action"]
        if (("button" in args and action != "click") or ("steps" in args and action != "scroll")
                or (action == "scroll" and not args.get("steps"))):
            raise ValueError("Use button only for click and supply nonzero steps only for scroll.")


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _png(width, height, pixels):
    """Encode top-down BGRX as RGB without persisting screenshots to disk."""
    if len(pixels) != width * height * 4:
        raise ValueError("Incomplete screenshot pixels.")
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressor = zlib.compressobj(3)
    data = bytearray()
    row = bytearray(1 + 3 * width)  # First byte selects PNG filter 0.
    for start in range(0, len(pixels), 4 * width):
        src = pixels[start:start + 4 * width]
        row[1::3], row[2::3], row[3::3] = src[2::4], src[1::4], src[0::4]
        data.extend(compressor.compress(row))
        if len(data) > _PNG_LIMIT:
            raise ValueError("Screenshot exceeds 8 MiB. Resize the target window.")
    data.extend(compressor.flush())
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", data) + _chunk(b"IEND", b"")
    if len(png) > _PNG_LIMIT:
        raise ValueError("Screenshot exceeds 8 MiB. Resize the target window.")
    return png


def _bind(library, name, result, *params):
    fn = getattr(library, name)
    fn.argtypes, fn.restype = params, result
    return fn


class _Desktop:
    """Bind pointer-sized Win32 handles explicitly, including on 64-bit Python."""

    def __init__(self):
        user = ct.WinDLL("user32", use_last_error=True)
        gdi = ct.WinDLL("gdi32", use_last_error=True)
        self.active = _bind(user, "GetForegroundWindow", wt.HWND)
        self.pid = _bind(user, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, ct.POINTER(wt.DWORD))
        self.title = _bind(user, "GetWindowTextW", ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int)
        self.rect = _bind(user, "GetClientRect", wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))
        self.screen = _bind(user, "ClientToScreen", wt.BOOL, wt.HWND, ct.POINTER(wt.POINT))
        self.hit = _bind(user, "WindowFromPoint", wt.HWND, wt.POINT)
        self.ancestor = _bind(user, "GetAncestor", wt.HWND, wt.HWND, wt.UINT)
        self.move = _bind(user, "SetCursorPos", wt.BOOL, ct.c_int, ct.c_int)
        self.cursor = _bind(user, "GetCursorPos", wt.BOOL, ct.POINTER(wt.POINT))
        self.inputs = _bind(user, "SendInput", wt.UINT, wt.UINT, ct.POINTER(_Input), ct.c_int)
        self.dpi = _bind(user, "SetThreadDpiAwarenessContext", wt.HANDLE, wt.HANDLE)
        self.hung = _bind(user, "IsHungAppWindow", wt.BOOL, wt.HWND)
        self.render = _bind(user, "PrintWindow", wt.BOOL, wt.HWND, wt.HDC, wt.UINT)
        self.make_dc = _bind(gdi, "CreateCompatibleDC", wt.HDC, wt.HDC)
        self.bitmap = _bind(gdi, "CreateDIBSection", wt.HBITMAP, wt.HDC, ct.c_void_p,
                            wt.UINT, ct.POINTER(ct.c_void_p), wt.HANDLE, wt.DWORD)
        self.select = _bind(gdi, "SelectObject", wt.HGDIOBJ, wt.HDC, wt.HGDIOBJ)
        self.flush = _bind(gdi, "GdiFlush", wt.BOOL)
        self.delete_dc = _bind(gdi, "DeleteDC", wt.BOOL, wt.HDC)
        self.delete_bitmap = _bind(gdi, "DeleteObject", wt.BOOL, wt.HGDIOBJ)
        self.selected = None

    def current(self):
        handle = self.active()
        if not handle:
            return None
        pid, title = wt.DWORD(), ct.create_unicode_buffer(32768)
        if not self.pid(handle, ct.byref(pid)) or not self.title(handle, title, len(title)):
            return None
        return _Window(handle, pid.value, title.value)

    def size(self, window):
        rect = wt.RECT()
        if not self.rect(window.handle, ct.byref(rect)) or min(rect.right, rect.bottom) < 1:
            raise RuntimeError("The selected window has no visible client area.")
        return rect.right, rect.bottom

    def capture(self, window, width, height):
        if width * height > _MAX_PIXELS or self.hung(window.handle):
            raise RuntimeError("Select a responsive window of at most 16 megapixels.")
        dc = self.make_dc(None)
        if not dc:
            raise RuntimeError("Could not create a screenshot device context.")
        bitmap = previous = None
        try:
            bits = ct.c_void_p()
            header = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
            bitmap = self.bitmap(dc, header, 0, ct.byref(bits), None, 0)
            if not bitmap or not bits.value:
                raise RuntimeError("Could not create a screenshot bitmap.")
            previous = self.select(dc, bitmap)
            # Request client content from this window only, never the desktop
            # behind it. Some applications cannot render via PrintWindow.
            if not previous or not self.render(window.handle, dc, 3) or not self.flush():
                raise RuntimeError("This window could not provide a screenshot.")
            _recheck(self, window)
            return _png(width, height, ct.string_at(bits, width * height * 4))
        finally:
            if previous:
                self.select(dc, previous)
            if bitmap:
                self.delete_bitmap(bitmap)
            self.delete_dc(dc)

    def send(self, window, events):
        items = [(_Input(1, _Payload(keyboard=e)) if isinstance(e, _Keyboard)
                  else _Input(0, _Payload(mouse=e))) for e in events]
        inputs = (_Input * len(items))(*items)
        _recheck(self, window)
        sent = self.inputs(len(items), inputs, ct.sizeof(_Input))
        if sent != len(items):
            raise RuntimeError(f"Windows delivered {sent} of {len(items)} events. Inspect the target before retrying.")

    def pointer(self, window, action, x, y, button="left", steps=0):
        width, height = self.size(window)
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Coordinates are outside the selected window.")
        point = wt.POINT(x, y)
        if not self.screen(window.handle, ct.byref(point)) or self.ancestor(self.hit(point), 2) != window.handle:
            raise RuntimeError("The requested point is obscured or outside the selected window.")
        _recheck(self, window)
        if not self.move(point.x, point.y):
            raise RuntimeError("Windows could not position the pointer.")
        cursor = wt.POINT()
        if (not self.cursor(ct.byref(cursor)) or (cursor.x, cursor.y) != (point.x, point.y)
                or self.ancestor(self.hit(cursor), 2) != window.handle):
            raise RuntimeError("Pointer target changed. No click or scroll was sent.")
        if action == "click":
            down, up = {"left": (2, 4), "right": (8, 16), "middle": (32, 64)}[button]
            self.send(window, [_Mouse(flags=down), _Mouse(flags=up)])
        elif action == "scroll":
            self.send(window, [_Mouse(flags=0x800, data=120 * steps)])


@lru_cache(maxsize=1)
def _desktop():
    if os.name != "nt":
        raise RuntimeError("Fyodor desktop actions require Windows.")
    return _Desktop()


def foreground() -> str:
    """Bind the user's active window by process, handle and exact visible title."""
    desktop = _desktop()
    desktop.selected = desktop.current()
    return desktop.selected.title if desktop.selected else ""


def _recheck(desktop, window):
    if desktop.current() != window:
        raise RuntimeError("The selected window changed. Select it again before retrying.")


def _refocus(desktop, expected_window, timeout=8):
    # Approval normally focuses the CLI. Let the user return to their target.
    # Never steal focus or search for another window by partial title.
    deadline = time.monotonic() + timeout
    while True:
        window = desktop.current()
        if window and window.title == expected_window:
            if (desktop.selected and desktop.selected.title == expected_window
                    and desktop.selected != window):
                raise RuntimeError("A different window has this title. Select the intended target again.")
            desktop.selected = window
            _recheck(desktop, window)
            return window
        if time.monotonic() >= deadline:
            raise RuntimeError("Target window did not regain focus. The desktop action was cancelled.")
        time.sleep(0.1)


def execute(name, args, expected_window: str) -> str | dict:
    """Perform one approved action against an exact user-selected target."""
    _validate(name, args)
    if not isinstance(expected_window, str) or not expected_window.strip():
        raise ValueError("Select a titled target window before approving desktop actions.")
    events = None
    if name == "key":
        events = _chord(args["key"])
    elif name == "type_text":
        events = _unicode_keys(args["text"])
    desktop = _desktop()
    window = _refocus(desktop, expected_window)
    if events:
        desktop.send(window, events)
    else:
        # Scope physical-pixel coordinates to this invocation and thread.
        old_dpi = desktop.dpi(-4)
        if not old_dpi:
            raise RuntimeError("Windows could not establish per-monitor pixel coordinates.")
        try:
            if name == "screenshot":
                width, height = desktop.size(window)
                png = desktop.capture(window, width, height)
                return {"png": base64.b64encode(png).decode("ascii"),
                        "description": f"{window.title} client area ({width} × {height} pixels). Origin is top left."}
            desktop.pointer(window, **args)
        finally:
            desktop.dpi(old_dpi)
    return f"Sent {name} to the selected window."


def listen_once(timeout=10) -> str:
    """Listen for one phrase with Windows speech recognition on a user command."""
    if type(timeout) is not int or not 1 <= timeout <= 60:
        raise ValueError("Dictation timeout must be 1 to 60 seconds.")
    if os.name != "nt":
        raise RuntimeError("Local dictation requires Windows speech recognition.")
    system = ct.create_unicode_buffer(32768)
    directory = _bind(ct.WinDLL("kernel32"), "GetSystemDirectoryW", wt.UINT, wt.LPWSTR, wt.UINT)
    if not 0 < directory(system, len(system)) < len(system):
        raise RuntimeError("Cannot locate Windows PowerShell.")
    powershell = Path(system.value) / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    # The only interpolated value is a bounded integer. No recognized content
    # is interpreted by PowerShell or passed to a second shell.
    script = """
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$engine=[System.Speech.Recognition.SpeechRecognitionEngine]::new()
try {
    $engine.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
    $engine.SetInputToDefaultAudioDevice()
    $phrase=$engine.Recognize([TimeSpan]::FromSeconds(%d))
    if ($null -ne $phrase) { [Console]::Out.Write($phrase.Text) }
} finally {
    $engine.Dispose()
}
""" % timeout
    try:
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", script],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout + 5,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Windows dictation timed out.") from exc
    if result.returncode:
        raise RuntimeError("Dictation failed. Check microphone access and the Windows speech language pack.")
    return result.stdout.decode("utf-8-sig").strip()
