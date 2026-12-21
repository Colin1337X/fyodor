using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.RegularExpressions;

namespace FyodorSetup
{
    internal static class SourceBuild
    {
        const long SizeLimit = 256L * 1024 * 1024;
        const string Script = @"scripts\installer\compile.ps1";
        const string Step = "FYODOR_STEP ";
        const string Error = "FYODOR_ERROR ";

        static void Require(bool valid, string message)
        {
            if (!valid) throw new InvalidDataException(message);
        }

        static void Report(Action<int, string> progress, int value, string message)
        {
            if (progress != null) progress(value, message);
        }

        static void CheckDirectory(string path)
        {
            DirectoryInfo dir = new DirectoryInfo(path);
            Require(dir.FullName.Length > 2 && dir.FullName[1] == ':' && dir.Exists,
                "Choose an existing local folder for Setup and temporary build files.");
            for (; dir != null; dir = dir.Parent)
                Require((dir.Attributes & FileAttributes.ReparsePoint) == 0,
                    "Setup cannot build through a link or junction at " + dir.FullName);
        }

        // The release tree uses simple ASCII components. This also excludes drive
        // names, alternate streams, backslashes, short-name aliases and controls.
        static readonly Regex Component = new Regex(@"^[a-zA-Z0-9_.@+-]+\z");
        static readonly Regex Device = new Regex(@"^(CON|NUL|AUX|PRN|COM[0-9]|LPT[0-9])(\.|$)",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        static void Extract(string root)
        {
            using (Stream data = typeof(SourceBuild).Assembly.GetManifestResourceStream("FyodorSource.zip"))
            {
                Require(data != null && data.Length > 0 && data.Length <= SizeLimit,
                    "Setup is missing its build sources. Use the full installer or the prebuilt option.");
                using (SHA256 sha = SHA256.Create())
                    Require(BitConverter.ToString(sha.ComputeHash(data)).Replace("-", "") == BuildInfo.SourceSha256,
                        "The source archive failed its integrity check. Download Setup again.");
                data.Position = 0;
                using (var zip = new ZipArchive(data, ZipArchiveMode.Read))
                {
                    var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    byte[] buffer = new byte[65536];
                    long remaining = SizeLimit;
                    Require(zip.Entries.Count <= 16384, "Too many source archive entries.");
                    foreach (ZipArchiveEntry entry in zip.Entries)
                    {
                        string name = entry.FullName;
                        bool directory = name.EndsWith("/", StringComparison.Ordinal);
                        if (directory) name = name.Substring(0, name.Length - 1);
                        int kind = (entry.ExternalAttributes >> 16) & 0xF000;
                        Require(name.Length > 0 && name.Length < 240 && seen.Add(name)
                            && (kind == 0 || kind == (directory ? 0x4000 : 0x8000))
                            && (entry.ExternalAttributes & (int)FileAttributes.ReparsePoint) == 0
                            && (directory ? entry.Length == 0 : (entry.ExternalAttributes & (int)FileAttributes.Directory) == 0)
                            && entry.Length >= 0 && entry.Length <= remaining, "Invalid or duplicate source archive entry.");
                        remaining -= entry.Length;
                        string path = root;
                        string[] parts = name.Split('/');
                        for (int i = 0; i < parts.Length; i++)
                        {
                            string part = parts[i];
                            Require(Component.IsMatch(part) && !part.EndsWith(".", StringComparison.Ordinal)
                                && !Device.IsMatch(part), "Unsafe path in source archive.");
                            path = Path.Combine(path, part);
                            if (directory || i < parts.Length - 1)
                            {
                                Directory.CreateDirectory(path);
                                Require((File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0,
                                    "Unexpected link in the source directory.");
                            }
                        }
                        if (directory) continue;
                        using (Stream input = entry.Open())
                        using (var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                        {
                            long left = entry.Length;
                            while (left > 0)
                            {
                                int count = input.Read(buffer, 0, (int)Math.Min(buffer.Length, left));
                                Require(count > 0, "Incomplete build source.");
                                output.Write(buffer, 0, count);
                                left -= count;
                            }
                            Require(input.ReadByte() == -1, "Invalid build source length.");
                        }
                    }
                    Require(seen.Contains("scripts/installer/compile.ps1") && seen.Contains("frontend/package.json")
                        && File.Exists(Path.Combine(root, Script)) && File.Exists(Path.Combine(root, @"frontend\package.json")),
                        "The source archive is incomplete.");
                }
            }
        }

        static string ShortLine(string text)
        {
            text = text.Trim();
            return text.Length <= 300 ? text : text.Substring(0, 297) + "...";
        }

        static void Run(string root, string stage, bool portable, Action<int, string> progress)
        {
            var start = new ProcessStartInfo {
                FileName = Path.Combine(Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe"),
                Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" +
                    Path.Combine(root, Script) + "\" -Destination \"" + stage + "\"" + (portable ? " -Portable" : ""),
                WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
                WindowStyle = ProcessWindowStyle.Hidden, RedirectStandardOutput = true, RedirectStandardError = true
            };
            using (var process = new Process { StartInfo = start })
            {
                // Drain both pipes during the build. Keep only the installer's own
                // diagnostic or a short fallback if PowerShell itself fails.
                string error = null, standardError = null, fallback = null;
                process.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) {
                    if (String.IsNullOrWhiteSpace(e.Data)) return;
                    if (e.Data.StartsWith(Error, StringComparison.Ordinal))
                        standardError = ShortLine(e.Data.Substring(Error.Length));
                    else if (fallback == null) fallback = ShortLine(e.Data);
                };
                process.Start();
                process.BeginErrorReadLine();
                int percent = 40;
                bool compilingCuda = false;
                string line;
                while ((line = process.StandardOutput.ReadLine()) != null)
                {
                    if (line.StartsWith(Step, StringComparison.Ordinal))
                    {
                        compilingCuda = line.StartsWith(Step + "Compiling Taffy (CPU and CUDA ", StringComparison.Ordinal);
                        percent = Math.Min(80, percent + 5);
                        Report(progress, percent, ShortLine(line.Substring(Step.Length)));
                    }
                    else if (compilingCuda && line.StartsWith("[", StringComparison.Ordinal))
                    {
                        // The CUDA Ninja build can take much longer than the other steps.
                        // Show its own counts without treating them as whole-install progress.
                        Match item = Regex.Match(line, @"^\[(\d{1,6})/(\d{1,6})\] ");
                        if (item.Success)
                        {
                            int current = int.Parse(item.Groups[1].Value);
                            int total = int.Parse(item.Groups[2].Value);
                            if (current > 0 && current <= total)
                                Report(progress, percent + (4 * current / total),
                                    "Building Taffy CUDA (" + current + " of " + total + ")");
                        }
                        else if (line.Contains("%]"))
                        {
                            compilingCuda = false;
                            Report(progress, percent + 4, "Building the Taffy CPU fallback");
                        }
                    }
                    if (line.StartsWith(Error, StringComparison.Ordinal))
                        error = ShortLine(line.Substring(Error.Length));
                }
                process.WaitForExit();
                if (process.ExitCode != 0)
                    throw new InvalidOperationException("Source build failed. " + (error ?? standardError ?? fallback ??
                        "Check the build tools or choose the prebuilt version."));
            }
        }

        internal static void Compile(string stage, bool portable, Action<int, string> progress)
        {
            Report(progress, 40, "Verifying build sources");
            CheckDirectory(stage);
            string temp = Path.GetFullPath(Path.GetTempPath());
            CheckDirectory(temp);
            string root = Path.Combine(temp, "fy-" + Guid.NewGuid().ToString("N").Substring(0, 20));
            Require(CreateDirectory(root, IntPtr.Zero), "Cannot create a private build directory. Check your TEMP folder.");
            try
            {
                CheckDirectory(root);
                Extract(root);
                Run(root, stage, portable, progress);
                Report(progress, 85, "Checking the compiled files");
            }
            finally
            {
                // Cargo and npm can exceed MAX_PATH. Remove only this fresh
                // directory, without traversing junctions or symbolic links.
                if (!RemoveTree(@"\\?\" + root))
                    Report(progress, 85, "Some temporary build files remain in " + root);
            }
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct FindData
        {
            public FileAttributes Attributes;
            public System.Runtime.InteropServices.ComTypes.FILETIME Creation, Access, Write;
            public uint SizeHigh, SizeLow, Reserved0, Reserved1;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)] public string Name;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 14)] public string AlternateName;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern bool CreateDirectory(string path, IntPtr security);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern FileAttributes GetFileAttributes(string path);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern bool SetFileAttributes(string path, FileAttributes attrs);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern bool DeleteFile(string path);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern bool RemoveDirectory(string path);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindFirstFile(string path, out FindData data);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern bool FindNextFile(IntPtr handle, out FindData data);
        [DllImport("kernel32.dll")] static extern bool FindClose(IntPtr handle);

        static bool RemoveTree(string path)
        {
            FileAttributes attrs = GetFileAttributes(path);
            if ((int)attrs == -1) return false;
            bool directory = (attrs & FileAttributes.Directory) != 0;
            if ((attrs & FileAttributes.ReparsePoint) != 0)
                return directory ? RemoveDirectory(path) : DeleteFile(path);
            if ((attrs & FileAttributes.ReadOnly) != 0) SetFileAttributes(path, FileAttributes.Normal);
            if (!directory) return DeleteFile(path);
            FindData item;
            IntPtr handle = FindFirstFile(path + @"\*", out item);
            if (handle != new IntPtr(-1))
            {
                try
                {
                    do
                    {
                        if (item.Name != "." && item.Name != "..")
                            RemoveTree(path + "\\" + item.Name);
                    } while (FindNextFile(handle, out item));
                }
                finally { FindClose(handle); }
            }
            return RemoveDirectory(path);
        }
    }
}
