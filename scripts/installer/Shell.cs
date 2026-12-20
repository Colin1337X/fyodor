using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text;
using Microsoft.Win32;

namespace FyodorSetup
{
    internal static class Shell
    {
        private const string Key = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Fyodor.NativeDesktop.x64";
        private const string Owner = "Fyodor Desktop Setup (2a014dee-7ab7-48c2-8ec2-d49770daf88e)";
        private const string App = "fyodor-desktop.exe";
        private const string Uninstaller = "Uninstall.exe";
        private static readonly string[] Names = { "Fyodor.lnk", "Fyodor Desktop.lnk", "Fyodor (Native).lnk" };

#if FYODOR_SETUP_TESTS
        // No registry, special-folder or process access in an installer test build.
        private static string testRoot;
        internal static void SetTestRoot(string folder)
        {
            testRoot = Path.GetFullPath(folder);
            Directory.CreateDirectory(testRoot);
        }
#endif

        private static string Folder(bool desktop)
        {
#if FYODOR_SETUP_TESTS
            string path = Path.Combine(testRoot, desktop ? "Desktop" : "Programs");
            Directory.CreateDirectory(path);
#else
            string path = Environment.GetFolderPath(desktop ? Environment.SpecialFolder.DesktopDirectory :
                Environment.SpecialFolder.Programs, Environment.SpecialFolderOption.Create);
#endif
            if (String.IsNullOrEmpty(path)) throw new IOException("Windows could not locate the shortcut folder.");
            return path;
        }

        private static string Normalize(string path)
        {
            if (String.IsNullOrWhiteSpace(path) || path.Length <= 3 || !Char.IsLetter(path[0]) ||
                path[1] != ':' || (path[2] != '\\' && path[2] != '/') || path.IndexOf('"') >= 0)
                throw new ArgumentException("An absolute installation path is required.");
            string full = Path.GetFullPath(path).TrimEnd('\\', '/');
            if (full.Length <= 3) throw new ArgumentException("Choose a folder below the drive root.");
            return full;
        }

        private static bool Same(string first, string second)
        {
            return String.Equals(first, second, StringComparison.OrdinalIgnoreCase);
        }

        private static Dictionary<string, object> ReadEntry()
        {
#if FYODOR_SETUP_TESTS
            string file = Path.Combine(testRoot, "registration.txt");
            if (!File.Exists(file)) return null;
            return new Dictionary<string, object> { { "SetupOwner", Owner }, { "InstallLocation", File.ReadAllText(file) } };
#else
            using (RegistryKey key = Registry.CurrentUser.OpenSubKey(Key))
            {
                if (key == null) return null;
                var values = new Dictionary<string, object>(StringComparer.OrdinalIgnoreCase);
                foreach (string name in key.GetValueNames())
                    values[name] = key.GetValue(name, null, RegistryValueOptions.DoNotExpandEnvironmentNames);
                return values;
            }
#endif
        }

        private static string Location(Dictionary<string, object> values)
        {
            object owner, path;
            if (values == null || !values.TryGetValue("SetupOwner", out owner) || !Object.Equals(owner, Owner)
                || !values.TryGetValue("InstallLocation", out path)) return null;
            try { return Normalize(path as string); }
            catch (ArgumentException) { return null; }
            catch (NotSupportedException) { return null; }
            catch (PathTooLongException) { return null; }
        }

        private static void WriteEntry(Dictionary<string, object> values)
        {
#if FYODOR_SETUP_TESTS
            string file = Path.Combine(testRoot, "registration.txt");
            if (values == null) File.Delete(file);
            else File.WriteAllText(file, (string)values["InstallLocation"]);
#else
            if (values == null)
            {
                Registry.CurrentUser.DeleteSubKey(Key, false);
                return;
            }
            using (RegistryKey key = Registry.CurrentUser.CreateSubKey(Key))
            {
                foreach (var pair in values) key.SetValue(pair.Key, pair.Value);
                foreach (string name in key.GetValueNames())
                    if (!values.ContainsKey(name)) key.DeleteValue(name, false);
            }
#endif
        }

        private static bool Present(string folder)
        {
            return folder != null && File.Exists(Path.Combine(folder, App)) && File.Exists(Path.Combine(folder, Uninstaller));
        }

        internal static string InstalledPath()
        {
            string path = Location(ReadEntry());
            // Repair an owned installation even if its desktop executable or
            // uninstaller is missing. The manifest still protects local files.
            return path != null && (Present(path) || Package.IsInstalled(path)) ? path : null;
        }

        internal static void Launch(string destination)
        {
#if FYODOR_SETUP_TESTS
            throw new InvalidOperationException("Launching applications is disabled in the setup test harness.");
#else
            string folder = Normalize(destination);
            var info = new ProcessStartInfo(Path.Combine(folder, App))
            {
                WorkingDirectory = folder,
                UseShellExecute = false
            };
            string compiler = Path.Combine(folder, "backend", "nvrtc64_130_0.dll");
            if (String.IsNullOrEmpty(info.EnvironmentVariables["NYA_CUDA_NVRTC"]) && File.Exists(compiler))
                info.EnvironmentVariables["NYA_CUDA_NVRTC"] = compiler;
            Process.Start(info);
#endif
        }

        internal static bool HasDesktopShortcut(string destination)
        {
            string folder = Folder(true), path = Normalize(destination);
            foreach (string name in Names)
                if (Owns(Path.Combine(folder, name), path)) return true;
            return false;
        }

        internal static void Register(string destination, bool desktopShortcut)
        {
            string path = Normalize(destination);
            if (!Present(path)) throw new FileNotFoundException("The desktop app or its uninstaller is missing.");
            var entry = new Dictionary<string, object>(StringComparer.OrdinalIgnoreCase) {
                { "SetupOwner", Owner }, { "DisplayName", "Fyodor" }, { "Publisher", "Fyodor" },
                { "DisplayVersion", BuildInfo.Version }, { "InstallLocation", path },
                { "DisplayIcon", "\"" + Path.Combine(path, App) + "\",0" },
                { "UninstallString", "\"" + Path.Combine(path, Uninstaller) + "\"" },
                { "NoModify", 1 }, { "NoRepair", 1 }
            };
            Update(path, entry, desktopShortcut);
        }

        internal static void Unregister(string destination)
        {
            Update(Normalize(destination), null, false);
        }

        private static void Update(string path, Dictionary<string, object> next, bool desktop)
        {
            var previous = ReadEntry();
            string old = Location(previous);
            if (next == null && !Same(old, path)) return; // A superseded uninstaller must leave a newer install alone.
            if (previous != null && old == null)
                throw new IOException("Another application owns the Fyodor setup entry.");
            if (old != null && !Same(old, path) && (Present(old) || Package.IsInstalled(old)))
                throw new IOException("Fyodor is already installed in " + old + ".");

            var undo = new Stack<Action>();
            try
            {
                foreach (bool isDesktop in new[] { false, true })
                {
                    string folder = Folder(isDesktop);
                    bool want = next != null && (!isDesktop || desktop);
                    if (old != null && !Same(old, path)) RemoveLinks(folder, old, undo);
                    if (want) AddLink(folder, path, undo);
                    else RemoveLinks(folder, path, undo);
                }
                undo.Push(delegate { WriteEntry(previous); });
                WriteEntry(next);
            }
            catch (Exception failure)
            {
                var errors = new List<Exception> { failure };
                while (undo.Count != 0)
                {
                    try { undo.Pop()(); }
                    catch (Exception error) { errors.Add(error); }
                }
                if (errors.Count > 1) throw new AggregateException("Shortcut or registration rollback failed.", errors);
                throw;
            }
        }

        private static void RemoveLinks(string folder, string destination, Stack<Action> undo)
        {
            foreach (string name in Names)
            {
                string path = Path.Combine(folder, name);
                if (!Owns(path, destination)) continue;
                byte[] contents = File.ReadAllBytes(path);
                File.Delete(path);
                undo.Push(delegate {
                    using (var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write))
                        stream.Write(contents, 0, contents.Length);
                });
            }
        }

        private static void AddLink(string folder, string destination, Stack<Action> undo)
        {
            string path = null;
            foreach (string name in Names)
            {
                string candidate = Path.Combine(folder, name);
                if (Owns(candidate, destination)) return;
                if (path == null && !File.Exists(candidate) && !Directory.Exists(candidate)) path = candidate;
            }
            if (path == null) throw new IOException("All Fyodor shortcut names are in use in " + folder + ".");
            string temp = Path.Combine(folder, Guid.NewGuid().ToString("N") + ".lnk");
            var link = (IShellLinkW)new ShellLink();
            try
            {
                string exe = Path.Combine(destination, App);
                link.SetPath(exe);
                link.SetWorkingDirectory(destination);
                link.SetIconLocation(exe, 0);
                link.SetDescription(Owner);
                ((IPersistFile)link).Save(temp, true);
                File.Move(temp, path); // Never replace another user's link.
                undo.Push(delegate { if (Owns(path, destination)) File.Delete(path); });
            }
            finally
            {
                Marshal.FinalReleaseComObject(link);
                if (File.Exists(temp)) File.Delete(temp);
            }
        }

        private static bool Owns(string file, string destination)
        {
            if (!File.Exists(file) || (File.GetAttributes(file) & FileAttributes.ReparsePoint) != 0) return false;
            var link = (IShellLinkW)new ShellLink();
            try
            {
                ((IPersistFile)link).Load(file, 0);
                var text = new StringBuilder(32768);
                link.GetDescription(text, text.Capacity);
                if (text.ToString() != Owner) return false;
                link.GetArguments(text, text.Capacity);
                if (text.Length != 0) return false;
                link.GetPath(text, text.Capacity, IntPtr.Zero, 4); // SLGP_RAWPATH, no resolution or execution
                return Same(text.ToString(), Path.Combine(destination, App));
            }
            catch (COMException) { return false; }
            catch (IOException) { return false; }
            finally { Marshal.FinalReleaseComObject(link); }
        }

        [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
        private class ShellLink { }

        // The Unicode shell-link interface keeps file paths out of command lines and icon strings.
        [ComImport, Guid("000214F9-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IShellLinkW
        {
            void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size, IntPtr data, int flags);
            void GetIDList(out IntPtr list);
            void SetIDList(IntPtr list);
            void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
            void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
            void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
            void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string text);
            void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
            void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string text);
            void GetHotkey(out short key);
            void SetHotkey(short key);
            void GetShowCmd(out int command);
            void SetShowCmd(int command);
            void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size, out int index);
            void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string text, int index);
            void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, int reserved);
            void Resolve(IntPtr window, int flags);
            void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
        }
    }
}
