// Runs only inside a new hidden test console, with no connection to the
// interactive desktop. Keys are INPUT_RECORDs written into the private buffer.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;

public class ConsoleFixture {
    [StructLayout(LayoutKind.Sequential)]
    struct Startup {
        public int size;
        public IntPtr reserved, desktop, title;
        public int x, y, width, height, columns, rows, fill, flags;
        public short show, reservedCount;
        public IntPtr reservedBytes, input, output, error;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct Child { public IntPtr handle, thread; public uint pid, tid; }
    [StructLayout(LayoutKind.Sequential)]
    struct Security { public int length; public IntPtr descriptor; public int inherit; }
    [StructLayout(LayoutKind.Sequential)]
    struct Coord { public short x, y; }
    [StructLayout(LayoutKind.Sequential)]
    struct Bounds { public short left, top, right, bottom; }
    [StructLayout(LayoutKind.Sequential)]
    struct Info { public Coord size, cursor; public ushort attributes; public Bounds window; public Coord max; }
    [StructLayout(LayoutKind.Sequential)]
    struct Key {
        public ushort type;
        public int down;
        public ushort repeat, code, scan, character;
        public uint control;
    }
    [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool CreateProcess(string app, StringBuilder command, IntPtr pa, IntPtr ta, bool inherit,
        uint flags, IntPtr env, string cwd, ref Startup startup, out Child child);
    [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr CreateFile(string name, uint access, uint share, ref Security sa, uint mode, uint attr, IntPtr template);
    [DllImport("kernel32")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32")] static extern bool GetExitCodeProcess(IntPtr h, out uint result);
    [DllImport("kernel32")] static extern bool TerminateProcess(IntPtr h, uint result);
    [DllImport("kernel32")] static extern uint GetConsoleProcessList([Out] uint[] pids, uint size);
    [DllImport("kernel32")] static extern bool GetConsoleMode(IntPtr h, out uint value);
    [DllImport("kernel32")] static extern bool GetConsoleScreenBufferInfo(IntPtr h, out Info info);
    [DllImport("kernel32", CharSet=CharSet.Unicode)]
    static extern bool ReadConsoleOutputCharacter(IntPtr h, StringBuilder text, uint size, Coord pos, out uint read);
    [DllImport("kernel32", CharSet=CharSet.Unicode)]
    static extern bool WriteConsoleInput(IntPtr h, ref Key key, uint count, out uint sent);

    public class ActionStep { public int[] keys; public string[] visible, absent; }
    public class Scenario { public string color, launcher; public ActionStep[] actions; }

    static void Require(bool ok, string message) {
        if (!ok) throw new InvalidOperationException(message);
    }
    static IntPtr Handle(string name) {
        var sa = new Security { length = Marshal.SizeOf(typeof(Security)), inherit = 1 };
        IntPtr h = CreateFile(name, 0xC0000000, 3, ref sa, 3, 0, IntPtr.Zero);
        Require(h != new IntPtr(-1), "Failed to open " + name);
        return h;
    }
    static uint Mode(IntPtr h) {
        uint mode;
        Require(GetConsoleMode(h, out mode), "Missing console mode");
        return mode;
    }
    static string Visible() {
        IntPtr h = Handle("CONOUT$");
        try {
            Info info;
            Require(GetConsoleScreenBufferInfo(h, out info), "No console buffer");
            int size = info.size.x * info.size.y;
            uint read;
            var text = new StringBuilder(size + 1);
            Require(ReadConsoleOutputCharacter(h, text, (uint)size, new Coord(), out read), "Cannot read fixture buffer");
            return text.ToString();
        } finally { CloseHandle(h); }
    }
    static void Wait(Func<bool> condition, string expected) {
        var clock = Stopwatch.StartNew();
        while (clock.ElapsedMilliseconds < 5000) {
            if (condition()) return;
            Thread.Sleep(25);
        }
        throw new TimeoutException("Console failed to show " + expected);
    }
    static void Play(IntPtr input, ActionStep step) {
        foreach (int item in step.keys) {
            bool virtualKey = item >= 65536;
            char c = virtualKey ? '\0' : (char)item;
            var key = new Key {
                type = 1, down = 1, repeat = 1, character = c,
                code = virtualKey ? (ushort)(item - 65536) : (char.IsLetter(c) ? char.ToUpperInvariant(c) : (ushort)0)
            };
            uint sent;
            Require(WriteConsoleInput(input, ref key, 1, out sent) && sent == 1, "Fixture input failed");
        }
        if (step.visible.Length + step.absent.Length > 0) Wait(delegate {
            string screen = Visible();
            foreach (var text in step.visible) if (!screen.Contains(text)) return false;
            foreach (var text in step.absent) if (screen.Contains(text)) return false;
            return true;
        }, string.Join(", ", step.visible));
    }
    static void Launch(string exe, string args, IntPtr input, IntPtr output, Scenario test) {
        bool worker = test == null;
        var startup = new Startup { size = Marshal.SizeOf(typeof(Startup)), flags = worker ? 1 : 256,
            input = input, output = output, error = output };
        Child child;
        var command = new StringBuilder("\"" + exe + "\" " + args);
        Require(CreateProcess(exe, command, IntPtr.Zero, IntPtr.Zero, !worker, worker ? 16u : 0u,
            IntPtr.Zero, null, ref startup, out child), "Cannot launch fixture process");
        try {
            if (!worker) {
                if (test.launcher == null) Wait(() => (Mode(input) & 6) == 0, "raw mode");
                foreach (var step in test.actions) Play(input, step);
            }
            Require(WaitForSingleObject(child.handle, worker ? 25000u : 5000u) == 0, "Fixture process timed out");
            uint code;
            Require(GetExitCodeProcess(child.handle, out code) && code == 0, "Fixture process failed");
        } finally {
            if (WaitForSingleObject(child.handle, 0) != 0) {
                TerminateProcess(child.handle, 1);
                WaitForSingleObject(child.handle, 5000);
            }
            CloseHandle(child.handle);
            CloseHandle(child.thread);
        }
    }

    static int Main(string[] args) {
        try {
            if (args.Length == 0) {
                Launch(Assembly.GetExecutingAssembly().Location, "worker", IntPtr.Zero, IntPtr.Zero, null);
                return 0;
            }
            uint[] pids = new uint[2];
            Require(GetConsoleProcessList(pids, 2) == 1 && pids[0] == Process.GetCurrentProcess().Id,
                "The worker requires its own console");
            var cases = new JavaScriptSerializer().Deserialize<Scenario[]>(File.ReadAllText("cases.json"));
            IntPtr input = Handle("CONIN$"), output = Handle("CONOUT$");
            try {
                uint before = Mode(input), after = Mode(output);
                foreach (var test in cases) {
                    Launch(test.launcher ?? Environment.GetEnvironmentVariable("FYODOR_TUI_TEST"),
                        test.launcher == null ? "--store test.db --namespace test --theme fyodor --preview on --color " + test.color : "",
                        input, output, test);
                    Require(Mode(input) == before && Mode(output) == after, "Console modes not restored");
                }
            } finally {
                CloseHandle(input);
                CloseHandle(output);
            }
            return 0;
        } catch (Exception ex) {
            File.AppendAllText("error.txt", ex.ToString() + Environment.NewLine);
            return 1;
        }
    }
}
