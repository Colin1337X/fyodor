using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

namespace FyodorSetup
{
    internal static class Package
    {
        const string Marker = ".fyodor-install.manifest";
        const string Header = "Fyodor installation v3";
        const string CudaHeader = "Fyodor installation v4";
        const string GtkHeader = "Fyodor installation v5";
        const string GtkCudaHeader = "Fyodor installation v6";
        const string PreviousHeader = "Fyodor installation v2";
        const string Taffy = "backend/taffy/taffy.dll";
        const string TaffyLicense = "backend/taffy/LICENSE.txt";
        const string LegacyHeader = "Fyodor installation v1";
        const string FontNotice = "backend/font-licenses.txt";
        const string Remover = "Uninstall.exe";

        // Only the build-time allowlist determines owned paths. Never trust
        // files listed by an installed manifest or supplied by an archive.
        internal static readonly string[] GtkFiles = ReadGtkInventory();
        static readonly string[] Directories = {
            "backend", "backend/companions", "backend/taffy",
            "gtk", "gtk/share", "gtk/share/glib-2.0", "gtk/share/glib-2.0/schemas"
        };

        static string[] ReadGtkInventory()
        {
            var names = new List<string>();
            using (var reader = new StreamReader(Resource("GtkRuntime.txt")))
            {
                string line;
                while ((line = reader.ReadLine()) != null) names.Add(line.Split(' ')[0]);
            }
            return names.ToArray();
        }

        // Neither a forged manifest nor a zip entry can nominate arbitrary files.
        // Keep this list in sync with the portable build. Never own a workspace.
        static readonly string[] Files = {
            "backend/companions/Fyodor-Companion.ps1", "backend/companions/fyodor_agent.mjs",
            "backend/companions/fyodor_desktop_tools.mjs", "backend/companions/fyodor_desktop_win32.cs",
            "backend/companions/neutrino_fyodor.mjs", "backend/CUDA-LICENSE.txt",
            "backend/fyodor-backend.exe", "backend/fyodor-bench.exe", "backend/fyodor-plan.exe",
            "backend/fyodor-train.exe", "backend/fyodor-tui.exe", "backend/fyodor.exe",
            "backend/nvrtc-builtins64_131.dll", "backend/nvrtc64_130_0.dll", "backend/theme-licenses.txt", FontNotice,
            "fyodor-desktop.exe", "LICENSE.txt", "README.txt", "Start-Fyodor-CLI.cmd",
            "Start-Fyodor-Companion.cmd", "Start-Fyodor-TUI.cmd", "Start-Fyodor.cmd",
            "THIRD-PARTY-NOTICES.txt", Taffy, TaffyLicense, Remover
        };

        // CPU Taffy stays installed. A CUDA plugin is usable only together
        // with its three matching runtime DLLs, all from the same major version.
        const string TaffyCuda = "backend/taffy/taffy-cuda.dll";
        static readonly string[] CudaFiles = {
            TaffyCuda, "backend/taffy/cudart64_12.dll", "backend/taffy/cublas64_12.dll", "backend/taffy/cublasLt64_12.dll",
            "backend/taffy/cudart64_13.dll", "backend/taffy/cublas64_13.dll", "backend/taffy/cublasLt64_13.dll"
        };

        static bool HasCuda(Dictionary<string, string> files)
        {
            int count = 0;
            foreach (string file in CudaFiles)
                if (files.ContainsKey(file)) count++;
            if (count == 0) return false;
            foreach (string major in new[] { "12", "13" })
                if (count == 4 && files.ContainsKey(TaffyCuda)
                    && files.ContainsKey("backend/taffy/cudart64_" + major + ".dll")
                    && files.ContainsKey("backend/taffy/cublas64_" + major + ".dll")
                    && files.ContainsKey("backend/taffy/cublasLt64_" + major + ".dll")) return true;
            throw new InvalidDataException("Taffy needs a complete set of matching CUDA 12 or CUDA 13 libraries.");
        }

        static void Require(bool ok, string message)
        {
            if (!ok) throw new InvalidDataException(message);
        }

        static void Report(Action<int, string> progress, int percent, string text)
        {
            if (progress != null) progress(percent, text);
        }

        static string Root(string path)
        {
            Require(!String.IsNullOrWhiteSpace(path) && path.Length > 3 && Char.IsLetter(path[0])
                && path[1] == ':' && (path[2] == '\\' || path[2] == '/'),
                "Choose an absolute installation folder on a local drive.");
            path = path.Replace('/', '\\').TrimEnd('\\');
            Require(path.Length > 3 && path.IndexOf(':', 2) < 0 && Path.GetFullPath(path) == path,
                "Choose a folder below the drive root without relative components.");
            foreach (string part in path.Substring(3).Split('\\'))
                Require(part.Length > 0 && !part.EndsWith(".") && !part.EndsWith(" "),
                    "The folder name has an invalid ending.");
            CheckPath(path);
            return path;
        }

        // Check existing parents as well as the final component. File.Exists
        // alone misses broken links and suppresses access errors.
        static void CheckPath(string path)
        {
            DirectoryInfo info = new DirectoryInfo(path);
            if (info.Parent != null) CheckPath(info.Parent.FullName);
            try
            {
                Require((File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0,
                    "Setup cannot follow a link or junction at " + path);
            }
            catch (FileNotFoundException) { }
            catch (DirectoryNotFoundException) { }
        }

        static string At(string root, string relative)
        {
            string file = Path.Combine(root, relative.Replace('/', '\\'));
            CheckPath(file);
            return file;
        }

        static string Digest(Stream input)
        {
            using (SHA256 sha = SHA256.Create())
                return BitConverter.ToString(sha.ComputeHash(input)).Replace("-", "");
        }

        static string HashFile(string path)
        {
            using (Stream stream = File.OpenRead(path)) return Digest(stream);
        }

        static Dictionary<string, string> Inventory(string root)
        {
            string marker = At(root, Marker);
            if (!File.Exists(marker)) return null;
            const string invalid = "The Fyodor installation manifest is damaged or incompatible.";
            Require(new FileInfo(marker).Length <= 16384, invalid);
            string[] lines = File.ReadAllLines(marker);
            // v1 predates the font notice. Neither v1 nor v2 owned Taffy.
            Require(lines.Length > 0, invalid);
            bool gtk = lines[0] == GtkHeader || lines[0] == GtkCudaHeader;
            int count = lines.Length - (gtk ? GtkFiles.Length : 0);
            bool legacy = count == Files.Length - 2 && lines[0] == LegacyHeader;
            bool previous = count == Files.Length - 1 && lines[0] == PreviousHeader;
            bool cuda = count == Files.Length + 5 && lines[0] == (gtk ? GtkCudaHeader : CudaHeader);
            Require(legacy || previous || cuda || (count == Files.Length + 1 && lines[0] == (gtk ? GtkHeader : Header)), invalid);
            var result = new Dictionary<string, string>(StringComparer.Ordinal);
            for (int i = 1; i < lines.Length; ++i)
            {
                string[] pair = lines[i].Split('\t');
                Require(pair.Length == 2 && (Array.IndexOf(Files, pair[1]) >= 0
                    || (gtk && Array.IndexOf(GtkFiles, pair[1]) >= 0)
                    || (cuda && Array.IndexOf(CudaFiles, pair[1]) >= 0))
                    && (!legacy || pair[1] != FontNotice)
                    && (!(legacy || previous) || (pair[1] != Taffy && pair[1] != TaffyLicense))
                    && !result.ContainsKey(pair[1]) && pair[0].Length == 64, invalid);
                foreach (char c in pair[0]) Require(Uri.IsHexDigit(c), invalid);
                result.Add(pair[1], pair[0]);
            }
            Require(HasCuda(result) == cuda, invalid);
            return result;
        }

        public static bool IsInstalled(string destination)
        {
            try { return Inventory(Root(destination)) != null; }
            catch (IOException) { return false; }
            catch (InvalidDataException) { return false; }
            catch (ArgumentException) { return false; }
            catch (NotSupportedException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
        }

        static Stream Resource(string name)
        {
            Stream data = typeof(Package).Assembly.GetManifestResourceStream(name);
            Require(data != null && data.Length > 0, "Setup is missing " + name);
            return data;
        }

        static MemoryStream ExpandVerified(Stream data)
        {
            if (BuildInfo.ExpandedBytes == 0) return null;
            var expanded = Lzms.Expand(data, BuildInfo.ExpandedBytes);
            Require(Digest(expanded) == BuildInfo.ExpandedSha256, "The uncompressed package failed its integrity check.");
            expanded.Position = 0;
            return expanded;
        }

        static void Copy(Stream input, string target, long length, string name)
        {
            using (var output = new FileStream(target, FileMode.CreateNew, FileAccess.Write))
            {
                input.CopyTo(output);
                Require(output.Length == length, "Incomplete file " + name);
                output.Flush(true);
            }
        }

        // Source compilation can replace the desktop, six tools and Taffy. Never
        // move an extra build artifact into a new installation with the folder.
        static void CheckSourceOutput(string stage, Dictionary<string, string> payload)
        {
            const string invalid = "The local build produced unexpected files.";
            // A local compiler may add a plugin, remove it, or change CUDA
            // versions. Read the final list from the staged files only.
            foreach (string name in CudaFiles)
            {
                payload.Remove(name);
                if (File.Exists(At(stage, name))) payload.Add(name, null);
            }
            HasCuda(payload);
            var expected = new HashSet<string>(StringComparer.Ordinal);
            foreach (string name in payload.Keys)
            {
                string file = At(stage, name);
                expected.Add(file);
                Require(new FileInfo(file).Length > 0, "Empty build output " + name);
                if (payload[name] != null)
                    Require(HashFile(file) == payload[name], "The build modified " + name);
            }
            var folders = new List<string> { stage };
            foreach (string name in Directories)
            {
                string path = At(stage, name);
                expected.Add(path);
                folders.Add(path);
            }
            foreach (string dir in folders)
                foreach (string path in Directory.GetFileSystemEntries(dir))
                    Require(expected.Remove(path), invalid);
            Require(expected.Count == 0, invalid);
        }

        static Dictionary<string, string> Stage(string stage, Action<int, string> progress, int buildMode)
        {
            Report(progress, 2, "Verifying package");
            foreach (string dir in Directories) Directory.CreateDirectory(At(stage, dir));
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var payload = new Dictionary<string, string>(StringComparer.Ordinal);
            bool packed = BuildInfo.ExpandedBytes != 0;
            using (Stream data = Resource(packed ? "Fyodor.zip.lzms" : "Fyodor.zip"))
            {
                Require(Digest(data) == BuildInfo.PackageSha256, "The package failed its integrity check.");
                data.Position = 0;
                using (var expanded = ExpandVerified(data))
                using (var zip = new ZipArchive(expanded ?? data, ZipArchiveMode.Read))
                {
                    string prefix = "Fyodor-" + BuildInfo.Version + "-windows-x64/";
                    long total = 0, cudaBytes = 0;
                    foreach (ZipArchiveEntry entry in zip.Entries)
                    {
                        string path = entry.FullName;
                        int type = (entry.ExternalAttributes >> 16) & 0xF000;
                        Require(path.StartsWith(prefix, StringComparison.Ordinal),
                            "The portable archive must have the single root " + prefix);
                        Require(seen.Add(path)
                            && (entry.ExternalAttributes & (int)FileAttributes.ReparsePoint) == 0
                            && (type == 0 || type == 0x8000 || type == 0x4000),
                            "Invalid or duplicate entry in the package.");
                        string name = path.Substring(prefix.Length);
                        if (name == "" || (name.EndsWith("/", StringComparison.Ordinal) &&
                            Array.IndexOf(Directories, name.Substring(0, name.Length - 1)) >= 0))
                        {
                            Require(entry.Length == 0, "Invalid package directory.");
                            continue;
                        }
                        bool optional = Array.IndexOf(CudaFiles, name) >= 0;
                        Require(name != Remover && (optional || Array.IndexOf(Files, name) >= 0 || Array.IndexOf(GtkFiles, name) >= 0)
                            && entry.Length > 0 && entry.Length <= (optional ? 2147483648L - cudaBytes : 536870912L - total),
                            "Unexpected package entry " + name);
                        if (optional) cudaBytes += entry.Length;
                        else total += entry.Length;
                        string file = At(stage, name);
                        using (Stream input = entry.Open()) Copy(input, file, entry.Length, name);
                        // The final executable hashes are taken after compilation.
                        bool tool = name.EndsWith(".exe", StringComparison.Ordinal) && Array.IndexOf(Files, name) >= 0;
                        payload.Add(name, optional || name == Taffy || tool ? null : HashFile(file));
                        Report(progress, 5 + (buildMode == 0 ? 65 : 35) * payload.Count / zip.Entries.Count, "Extracting " + entry.Name);
                    }
                }
            }
            Require(payload.Count == Files.Length - 1 + GtkFiles.Length + (HasCuda(payload) ? 4 : 0), "The package is incomplete.");
            if (buildMode != 0)
            {
                SourceBuild.Compile(stage, buildMode == 2, progress);
                Report(progress, 86, "Verifying the local build");
                CheckSourceOutput(stage, payload);
            }
            using (Stream data = Resource(Remover)) Copy(data, At(stage, Remover), data.Length, Remover);
            payload.Add(Remover, null);
            var lines = new List<string> { HasCuda(payload) ? GtkCudaHeader : GtkHeader };
            var inventory = new List<string>(Files);
            inventory.AddRange(GtkFiles);
            inventory.AddRange(CudaFiles);
            foreach (string name in inventory)
                if (payload.ContainsKey(name))
                    lines.Add((payload[name] ?? HashFile(At(stage, name))) + "\t" + name);
            File.WriteAllLines(At(stage, Marker), lines, new UTF8Encoding(false));
            return payload;
        }

        // Remove only known temporary files. Never recursively delete a folder.
        static void Clean(string root, bool scratch, bool keepRoot = false)
        {
            try
            {
                if (scratch)
                {
                    foreach (string name in Files) File.Delete(At(root, name));
                    foreach (string name in GtkFiles) File.Delete(At(root, name));
                    foreach (string name in CudaFiles) File.Delete(At(root, name));
                    File.Delete(At(root, Marker));
                }
                for (int index = Directories.Length - 1; index >= -1; --index)
                {
                    string name = index < 0 ? "" : Directories[index];
                    if (keepRoot && name == "") break;
                    string dir = name == "" ? Root(root) : At(root, name);
                    if (Directory.Exists(dir) && Directory.GetFileSystemEntries(dir).Length == 0)
                        Directory.Delete(dir, false);
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            catch (InvalidDataException) { }
        }

        public static void Install(string destination, Action<int, string> progress, Action register = null, int buildMode = 0)
        {
            Require(buildMode >= 0 && buildMode <= 2, "Choose a valid installation method.");
            Apply(Root(destination), false, progress, register, buildMode);
        }

        public static void Uninstall(string destination, Action<int, string> progress)
        {
            Apply(Root(destination), true, progress, null, 0);
        }

        static void Apply(string root, bool remove, Action<int, string> progress, Action register, int buildMode)
        {
            Require(!File.Exists(root), "Select a folder, not a file.");
            var previous = Inventory(root);
            string oldMarker = previous == null ? null : HashFile(At(root, Marker));
            if (previous == null)
            {
                Require(!remove, "No Fyodor installation was found here.");
                Require(!Directory.Exists(root) || Directory.GetFileSystemEntries(root).Length == 0,
                    "Choose a new or empty folder for Fyodor.");
            }
            string parent = Path.GetDirectoryName(root);
            string temp = Path.Combine(parent, ".fyodor-" + Guid.NewGuid().ToString("N"));
            string stage = temp + ".new", backup = temp + ".old";
            var rollback = new Stack<Action>();
            bool keepBackup = false, freshInPlace = false;
            try
            {
                var staged = remove ? null : Stage(stage, progress, buildMode);
                if (!remove && !Directory.Exists(root))
                {
                    Report(progress, 90, "Installing Fyodor");
                    CheckPath(root);
                    Directory.Move(stage, root);
                    // Fresh installations have no previous files to restore.
                    // Honor the same ownership rules if registration fails.
                    rollback.Push(delegate { Uninstall(root, null); });
                }
                else
                {
                    // Commit the marker last. Revert completed operations in reverse
                    // order if any file is locked, changed or inaccessible.
                    foreach (string dir in Directories) Directory.CreateDirectory(At(backup, dir));
                    freshInPlace = previous == null;
                    if (!remove)
                    {
                        foreach (string dir in Directories)
                        {
                            string folder = At(root, dir);
                            if (Directory.Exists(folder)) continue;
                            Directory.CreateDirectory(folder);
                            rollback.Push(delegate {
                                CheckPath(folder);
                                if (Directory.GetFileSystemEntries(folder).Length == 0) Directory.Delete(folder);
                            });
                        }
                    }
                    var names = new List<string>(Files);
                    if (!remove || previous.ContainsKey(GtkFiles[0])) names.AddRange(GtkFiles);
                    foreach (string file in CudaFiles)
                    {
                        if ((previous != null && previous.ContainsKey(file)) || (!remove && staged.ContainsKey(file)))
                            names.Add(file);
                        else if (!remove)
                        {
                            // Installing around an unowned DLL could load the wrong plugin.
                            string local = At(root, file);
                            Require(!File.Exists(local), "Move the local Taffy library before installing: " + local);
                        }
                    }
                    names.Add(Marker);
                    int index = 0;
                    int start = remove ? 0 : buildMode == 0 ? 70 : 86;
                    foreach (string item in names)
                    {
                        string name = item;
                        bool retire = remove || (name != Marker && !staged.ContainsKey(name));
                        Report(progress, start + (++index * (98 - start) / names.Count),
                            (retire ? "Removing " : "Installing ") + Path.GetFileName(name));
                        string target = At(root, name), saved = At(backup, name);
                        if (name == Marker)
                            Require(oldMarker == (File.Exists(target) ? HashFile(target) : null),
                                "The installation changed during setup. Please try again.");
                        if (File.Exists(target))
                        {
                            if (remove && name == Remover && String.Equals(target, typeof(Package).Assembly.Location,
                                StringComparison.OrdinalIgnoreCase)) continue;
                            bool owned = previous != null && (name == Marker ||
                                (previous.ContainsKey(name) && HashFile(target) == previous[name]));
                            if (!owned && remove) continue;
                            Require(owned, "A local file would be changed: " + target);
                            if (retire) File.Move(target, saved);
                            else File.Replace(At(stage, name), target, saved);
                            rollback.Push(delegate {
                                CheckPath(saved);
                                CheckPath(target);
                                if (retire) File.Move(saved, target);
                                else File.Replace(saved, target, null);
                            });
                        }
                        else if (!retire)
                        {
                            File.Move(At(stage, name), target);
                            rollback.Push(delegate { CheckPath(target); File.Move(target, At(stage, name)); });
                        }
                    }
                }
                // Shell registration rolls back its own changes. Keep the old
                // files and manifest until it succeeds, including on upgrades.
                if (register != null) register();
            }
            catch
            {
                while (rollback.Count != 0)
                {
                    try { rollback.Pop()(); }
                    catch { keepBackup = true; }
                }
                if (keepBackup) throw new IOException("Rollback was incomplete. Recovery files are in " + backup);
                if (freshInPlace) Clean(root, false, true);
                throw;
            }
            finally
            {
                Clean(stage, true);
                if (!keepBackup) Clean(backup, true);
            }
            if (remove) Clean(root, false);
            Report(progress, 100, remove ? "Fyodor removed" : "Fyodor installed");
        }
    }
}
