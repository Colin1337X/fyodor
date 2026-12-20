// Win32 calls for one approved action. Handles travel as decimal strings.
// Input and output use UTF-8 JSON lines on the parent process's private pipes.
using System;
using System.IO;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.Web.Script.Serialization;

public static class FyodorDesktop
{
    public class Window { public string handle, title; public uint pid; }
    public class Event { public bool mouse; public ushort vk, scan; public uint data, flags; }
    public class Request {
        public string op, context;
        public Window target;
        public int x, y, width, height;
        public Point? cursor;
        public Event[] events;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct Point { public int x, y; }
    [StructLayout(LayoutKind.Sequential)]
    struct Rect { public int left, top, right, bottom; }
    [StructLayout(LayoutKind.Sequential)]
    struct Keyboard { public ushort vk, scan; public uint flags, time; public UIntPtr extra; }
    [StructLayout(LayoutKind.Sequential)]
    struct Mouse { public int x, y; public uint data, flags, time; public UIntPtr extra; }
    [StructLayout(LayoutKind.Explicit)]
    struct Payload {
        [FieldOffset(0)] public Mouse mouse;
        [FieldOffset(0)] public Keyboard key;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct Input { public uint kind; public Payload payload; }
    [StructLayout(LayoutKind.Sequential)]
    struct BitmapInfo {
        public uint size;
        public int width, height;
        public ushort planes, bits;
        public uint compression, bytes, xppm, yppm, colors, important;
    }

    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern int GetWindowText(IntPtr h, StringBuilder text, int max);
    [DllImport("user32.dll")] static extern bool GetClientRect(IntPtr h, out Rect bounds);
    [DllImport("user32.dll")] static extern bool ClientToScreen(IntPtr h, ref Point p);
    [DllImport("user32.dll")] static extern IntPtr WindowFromPoint(Point p);
    [DllImport("user32.dll")] static extern IntPtr GetAncestor(IntPtr h, uint mode);
    [DllImport("user32.dll")] static extern bool GetCursorPos(out Point p);
    [DllImport("user32.dll")] static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] static extern uint SendInput(uint count, Input[] events, int bytes);
    [DllImport("user32.dll")] static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
    [DllImport("user32.dll")] static extern bool IsHungAppWindow(IntPtr h);
    [DllImport("user32.dll")] static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    [DllImport("gdi32.dll")] static extern IntPtr CreateCompatibleDC(IntPtr original);
    [DllImport("gdi32.dll")] static extern IntPtr CreateDIBSection(IntPtr dc, ref BitmapInfo info,
        uint usage, out IntPtr bits, IntPtr section, uint offset);
    [DllImport("gdi32.dll")] static extern IntPtr SelectObject(IntPtr dc, IntPtr bitmap);
    [DllImport("gdi32.dll")] static extern bool GdiFlush();
    [DllImport("gdi32.dll")] static extern bool DeleteDC(IntPtr dc);
    [DllImport("gdi32.dll")] static extern bool DeleteObject(IntPtr bitmap);

    static Window Current() {
        IntPtr h = GetForegroundWindow();
        uint pid;
        var title = new StringBuilder(32768);
        if (h == IntPtr.Zero || GetWindowThreadProcessId(h, out pid) == 0 ||
            GetWindowText(h, title, title.Capacity) == 0) return null;
        return new Window { handle = h.ToString(), pid = pid, title = title.ToString() };
    }

    static IntPtr Verify(Window target) {
        Window active = Current();
        if (active == null || target == null || active.pid != target.pid ||
            active.handle != target.handle || active.title != target.title)
            throw new InvalidOperationException("The selected window changed. Select it again.");
        return new IntPtr(long.Parse(active.handle));
    }

    static bool Inside(IntPtr handle, Point point) {
        return GetAncestor(WindowFromPoint(point), 2) == handle;
    }

    static uint Send(Request req, IntPtr h) {
        var events = new Input[req.events.Length];
        for (int i = 0; i < events.Length; ++i) {
            Event e = req.events[i];
            events[i].kind = e.mouse ? 0u : 1u;
            if (e.mouse)
                events[i].payload.mouse = new Mouse { flags = e.flags, data = e.data };
            else
                events[i].payload.key = new Keyboard { vk = e.vk, scan = e.scan, flags = e.flags };
        }
        if (req.cursor.HasValue) {
            Point p;
            if (!GetCursorPos(out p) || p.x != req.cursor.Value.x ||
                p.y != req.cursor.Value.y || !Inside(h, p))
                throw new InvalidOperationException("Pointer target changed. Action cancelled.");
        }
        Verify(req.target);
        return SendInput((uint)events.Length, events, Marshal.SizeOf(typeof(Input)));
    }

    // Ask only the selected application to render its client area. The raw
    // image stays in memory and travels compressed to the Node PNG writer.
    static string Capture(Request req, IntPtr h) {
        Rect bounds;
        if (req.width < 1 || req.height < 1 || (long)req.width * req.height > 16777216 ||
            !GetClientRect(h, out bounds) || bounds.right != req.width || bounds.bottom != req.height ||
            IsHungAppWindow(h)) throw new InvalidOperationException("Check window size and responsiveness.");
        var info = new BitmapInfo { size = 40, width = req.width, height = -req.height, planes = 1, bits = 32 };
        IntPtr dc = CreateCompatibleDC(IntPtr.Zero);
        if (dc == IntPtr.Zero) throw new InvalidOperationException("Could not create a screenshot context.");
        IntPtr bitmap = IntPtr.Zero, previous = IntPtr.Zero, bits;
        try {
            bitmap = CreateDIBSection(dc, ref info, 0, out bits, IntPtr.Zero, 0);
            if (bitmap == IntPtr.Zero || bits == IntPtr.Zero) throw new InvalidOperationException("No bitmap.");
            previous = SelectObject(dc, bitmap);
            Verify(req.target);
            if (previous == IntPtr.Zero || !PrintWindow(h, dc, 3) || !GdiFlush())
                throw new InvalidOperationException("This window could not provide a screenshot.");
            Verify(req.target);
            var pixels = new byte[req.width * req.height * 4];
            Marshal.Copy(bits, pixels, 0, pixels.Length);
            using (var stream = new MemoryStream()) {
                using (var zip = new DeflateStream(stream, CompressionMode.Compress, true))
                    zip.Write(pixels, 0, pixels.Length);
                return Convert.ToBase64String(stream.ToArray());
            }
        } finally {
            if (previous != IntPtr.Zero) SelectObject(dc, previous);
            if (bitmap != IntPtr.Zero) DeleteObject(bitmap);
            DeleteDC(dc);
        }
    }

    static object Dispatch(Request req) {
        if (req.op == "current") return Current();
        if (req.op == "dpi") {
            IntPtr old = SetThreadDpiAwarenessContext(new IntPtr(long.Parse(req.context)));
            if (old == IntPtr.Zero) throw new InvalidOperationException("Cannot select per-monitor coordinates.");
            return old.ToString();
        }
        IntPtr h = Verify(req.target);
        Point point = new Point { x = req.x, y = req.y };
        switch (req.op) {
            case "size":
                Rect rect;
                if (!GetClientRect(h, out rect) || rect.right < 1 || rect.bottom < 1)
                    throw new InvalidOperationException("Select a window with a visible client area.");
                return new { width = rect.right, height = rect.bottom };
            case "screen":
                if (!ClientToScreen(h, ref point)) throw new InvalidOperationException("Invalid point.");
                return new { point.x, point.y, inside = Inside(h, point) };
            case "move":
                if (!Inside(h, point) || !SetCursorPos(point.x, point.y))
                    throw new InvalidOperationException("Windows could not position the pointer.");
                return true;
            case "cursor":
                if (!GetCursorPos(out point)) throw new InvalidOperationException("Cannot read pointer location.");
                return new { point.x, point.y, inside = Inside(h, point) };
            case "send": return Send(req, h);
            case "capture": return Capture(req, h);
            default: throw new InvalidOperationException("Unknown desktop operation.");
        }
    }

    public static void Serve() {
        var json = new JavaScriptSerializer { MaxJsonLength = 100 * 1024 * 1024 };
        string line;
        while ((line = Console.ReadLine()) != null) {
            try {
                var result = Dispatch(json.Deserialize<Request>(line));
                Console.WriteLine(json.Serialize(new { value = result }));
            } catch (Exception error) {
                Console.WriteLine(json.Serialize(new { error = error.Message }));
            }
        }
    }
}
