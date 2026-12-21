// Only the packaging core is linked. The fixture resources are inert text.
using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;

namespace FyodorSetup
{
    // Inert stand-in for the compiler. This test never invokes an external tool.
    internal static class SourceBuild
    {
        internal static readonly string[] Executables = {
            "fyodor-desktop.exe", "backend/fyodor.exe", "backend/fyodor-tui.exe",
            "backend/fyodor-bench.exe", "backend/fyodor-plan.exe",
            "backend/fyodor-train.exe", "backend/fyodor-backend.exe", "backend/taffy/taffy.dll"
        };
        internal static string Fault;
        internal static int Calls;

        internal static void Compile(string stage, bool portable, Action<int, string> progress)
        {
            Calls++;
            progress(40, "Simulating compilation");
            foreach (string name in Executables)
            {
                string path = Path.Combine(stage, name);
                string content = File.ReadAllText(path);
                if (content != BuildInfo.Version + ":" + name || Package.IsInstalled(stage))
                    throw new Exception("Compilation did not receive the verified staging directory.");
                File.WriteAllText(path, (portable ? "generic:" : "native:") + content);
                if (Fault == "interrupted") throw new IOException("Simulated compiler failure");
            }
            if (Fault == "missing") File.Delete(Path.Combine(stage, Executables.Last()));
            if (Fault == "empty") File.WriteAllText(Path.Combine(stage, Executables.First()), "");
            if (Fault == "notice") File.WriteAllText(Path.Combine(stage, "backend/font-licenses.txt"), "changed");
            progress(85, "Simulated build complete");
        }
    }

    internal static class PackageTests
    {
        const string Marker = ".fyodor-install.manifest";
        const string Legacy = "0.3.0";
        static readonly string Previous = BuildInfo.Previous;
        const string Current = BuildInfo.Release;
        const string Desktop = "fyodor-desktop.exe";
        const string FontNotice = "backend/font-licenses.txt";
        const string Extra = @"backend\companions\user-note.txt";
        const string Database = "workspace.db";
        static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
        static readonly string App = Path.Combine(Root, "Fyodor \u96ea " + Previous);
        static int reports;

        static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception(message);
        }

        static void ExpectFailure(Action operation, string message)
        {
            try { operation(); }
            catch (IOException) { return; }
            catch (InvalidDataException) { return; }
            catch (InvalidOperationException) { return; }
            catch (UnauthorizedAccessException) { return; }
            catch (ArgumentException) { return; }
            throw new Exception("Expected rejection: " + message);
        }

        static void Progress(int value, string message) { reports++; }

        static void Write(string dir, string name, string value)
        {
            File.WriteAllText(Path.Combine(dir, name), value);
        }

        static void Verify(string dir, string name, string value)
        {
            Check(File.ReadAllText(Path.Combine(dir, name)) == value, "Unexpected contents in " + name);
        }

        static string Hash(string path)
        {
            using (var sha = SHA256.Create())
            using (var input = File.OpenRead(path))
                return BitConverter.ToString(sha.ComputeHash(input)).Replace("-", "");
        }

        static void VerifyPackage(string dir, string version, string variant = "")
        {
            Check(Package.IsInstalled(dir), "Missing installed state");
            string[] lines = File.ReadAllLines(Path.Combine(dir, Marker));
            if (version == Legacy)
            {
                Check(lines.Length == 25 && lines[0] == "Fyodor installation v1", "Wrong legacy manifest");
                Check(!File.Exists(Path.Combine(dir, FontNotice)), "Unexpected font notice in legacy installation");
            }
            else
            {
                if (version == Previous)
                    Check(lines.Length == 26 && lines[0] == "Fyodor installation v2", "Wrong v2 manifest");
                else
                    Check(lines.Length == 28 && lines[0] == "Fyodor installation v3", "Wrong v3 manifest");
                Verify(dir, FontNotice, version + ":" + FontNotice);
            }
            foreach (var line in lines.Skip(1))
            {
                string[] fields = line.Split('\t');
                Check(fields.Length == 2, "Malformed manifest entry");
                string path = fields[1];
                Check(!Path.IsPathRooted(path) && !path.Contains(".."), "Unsafe manifest path");
                Verify(dir, path, (SourceBuild.Executables.Contains(path) ? variant : "") + version + ":" + path);
                Check(Hash(Path.Combine(dir, path)) == fields[0], "Incorrect digest for " + path);
            }
            Verify(dir, Desktop, variant + version + ":" + Desktop);
            Verify(dir, "Uninstall.exe", version + ":Uninstall.exe");
        }

        static void VerifyUserData()
        {
            Verify(App, Database, "private database");
            Verify(App, Extra, "unlisted companion file");
            Verify(Root, Database, "outside the application");
        }

        static void Seed()
        {
            Check(!Package.IsInstalled(App), "Fresh directory looks installed");
            Write(Root, Database, "outside the application");
            Package.Install(App, Progress);
            Check(SourceBuild.Calls == 0, "Prebuilt setup ran the compiler");
            // Reconstruct the actual previous manifest without Taffy.
            string manifest = Path.Combine(App, Marker);
            string[] lines = File.ReadAllLines(manifest)
                .Where(line => !line.Contains("\tbackend/taffy/") && (Previous != Legacy || !line.EndsWith("\t" + FontNotice))).ToArray();
            lines[0] = Previous == Legacy ? "Fyodor installation v1" : "Fyodor installation v2";
            File.WriteAllLines(manifest, lines);
            if (Previous == Legacy) File.Delete(Path.Combine(App, FontNotice));
            File.Delete(Path.Combine(App, "backend/taffy/LICENSE.txt"));
            File.Delete(Path.Combine(App, "backend/taffy/taffy.dll"));
            Directory.Delete(Path.Combine(App, "backend/taffy"));
            VerifyPackage(App, Previous);
            Check(reports > 0, "Install did not report progress");
            Write(App, Database, "private database");
            Write(App, Extra, "unlisted companion file");

            string foreign = Path.Combine(Root, "not owned");
            Directory.CreateDirectory(foreign);
            Write(foreign, Desktop, "someone else's application");
            Check(!Package.IsInstalled(foreign), "Unmarked application looks installed");
            ExpectFailure(() => Package.Install(foreign, Progress), "nonempty unowned directory");
            ExpectFailure(() => Package.Uninstall(foreign, Progress), "unowned directory");
            Verify(foreign, Desktop, "someone else's application");
            Check(Directory.GetFileSystemEntries(foreign).Length == 1, "Unowned directory modified");
            ExpectFailure(() => Package.Install("relative", Progress), "relative destination");
            Check(!Directory.Exists("relative"), "Created relative destination");
            ExpectFailure(() => Package.Install(Path.Combine(foreign, "..", "unsafe"), Progress),
                "destination with parent traversal");
            Check(!Directory.Exists(Path.Combine(Root, "unsafe")), "Followed parent traversal");
            ExpectFailure(() => Package.Install(Path.Combine(App, Database), Progress), "destination is a file");
            VerifyUserData();
        }

        static void RejectPayload()
        {
            // An invalid upgrade must leave the existing application and its data intact.
            string previous = Hash(Path.Combine(App, Marker));
            ExpectFailure(() => Package.Install(App, Progress, null, 1), "invalid embedded archive");
            Check(SourceBuild.Calls == 0, "Compiler ran before package validation");
            Check(Hash(Path.Combine(App, Marker)) == previous, "Failed upgrade rewrote the manifest");
            VerifyPackage(App, Previous);
            VerifyUserData();
        }

        static void UpgradeAndRemove()
        {
            ExpectFailure(() => Package.Install(App, Progress, null, 3), "invalid build mode");
            Check(SourceBuild.Calls == 0, "Invalid installation method ran the compiler");
            string originalMarker = Hash(Path.Combine(App, Marker));
            foreach (string fault in new[] { "interrupted", "missing", "empty", "notice" })
            {
                SourceBuild.Fault = fault;
                bool registered = false;
                ExpectFailure(() => Package.Install(App, Progress, () => registered = true, 1), fault);
                Check(!registered && Hash(Path.Combine(App, Marker)) == originalMarker,
                    "Failed build changed registration or installation");
                VerifyPackage(App, Previous);
                VerifyUserData();
            }
            Check(SourceBuild.Calls == 4, "Missing source build failure coverage");
            SourceBuild.Fault = null;
            bool interrupted = false;
            ExpectFailure(() => Package.Install(App, (percent, message) => {
                if (percent >= 80 && percent < 95)
                {
                    interrupted = true;
                    throw new IOException("Test interrupted a partial upgrade");
                }
            }), "interrupted upgrade");
            Check(interrupted, "Upgrade stopped before the test interruption");
            VerifyPackage(App, Previous);
            VerifyUserData();

            Write(App, Desktop, "locally modified");
            ExpectFailure(() => Package.Install(App, Progress), "modified installed file");
            Verify(App, Desktop, "locally modified");
            Write(App, Desktop, Previous + ":" + Desktop);
            VerifyPackage(App, Previous);

            // A user's new v1 notice and an edited v2 notice must both survive.
            string manifest = Path.Combine(App, Marker);
            Write(App, FontNotice, "local file");
            ExpectFailure(() => Package.Install(App, Progress), "unowned or edited notice in an old install");
            Verify(App, FontNotice, "local file");
            if (String.Equals(Previous, Legacy)) File.Delete(Path.Combine(App, FontNotice));
            else Write(App, FontNotice, Previous + ":" + FontNotice);
            VerifyPackage(App, Previous);
            string oldManifest = Hash(manifest);
            ExpectFailure(() => Package.Install(App, Progress, delegate {
                VerifyPackage(App, Current, "native:");
                throw new IOException("Simulated Windows registration error");
            }, 1), "failed upgrade registration");
            Check(Hash(manifest) == oldManifest, "Registration failure lost the previous manifest");
            VerifyPackage(App, Previous);
            VerifyUserData();
            Package.Install(App, Progress, null, 1);
            VerifyPackage(App, Current, "native:");
            VerifyUserData();
            Package.Install(App, Progress, null, 2);
            VerifyPackage(App, Current, "generic:");
            VerifyUserData();

            File.Delete(Path.Combine(App, FontNotice));
            File.Delete(Path.Combine(App, Desktop));
            Check(Package.IsInstalled(App), "Repair path lost when desktop executable is missing");
            Package.Install(App, Progress);
            VerifyPackage(App, Current);
            VerifyUserData();

            // A late sharing violation must put all previously removed files back.
            using (File.Open(Path.Combine(App, "README.txt"), FileMode.Open, FileAccess.Read, FileShare.None))
                ExpectFailure(() => Package.Uninstall(App, Progress), "locked file");
            VerifyPackage(App, Current);
            VerifyUserData();

            string marker = Path.Combine(App, Marker);
            byte[] original = File.ReadAllBytes(marker);
            foreach (string path in new[] { Database, "../" + Database })
            {
                string digest = Hash(Path.Combine(App, path));
                string[] lines = File.ReadAllLines(marker);
                lines[1] = digest + "\t" + path;
                File.WriteAllLines(marker, lines);
                Check(!Package.IsInstalled(App), "Invalid manifest treated as a valid install");
                ExpectFailure(() => Package.Uninstall(App, Progress), "forged manifest entry " + path);
                VerifyUserData();
                File.WriteAllBytes(marker, original);
                VerifyPackage(App, Current);
            }

            Write(App, "README.txt", "edited locally");
            reports = 0;
            Package.Uninstall(App, Progress);
            Check(reports > 0 && !Package.IsInstalled(App), "Uninstall did not complete");
            VerifyUserData();
            Verify(App, "README.txt", "edited locally");
            Check(Directory.GetFiles(App, "*", SearchOption.AllDirectories).Length == 3,
                "Uninstall left unexpected files");

            string empty = Path.Combine(Root, "empty");
            SourceBuild.Fault = "interrupted";
            ExpectFailure(() => Package.Install(empty, Progress, null, 2), "failed fresh source build");
            Check(!Directory.Exists(empty), "Compiler failure fell back to prebuilt");
            SourceBuild.Fault = null;
            ExpectFailure(() => Package.Install(empty, Progress, delegate {
                throw new IOException("Simulated Windows registration error");
            }), "failed fresh registration");
            Check(!Directory.Exists(empty), "Failed registration left a new install");
            Directory.CreateDirectory(empty);
            Package.Install(empty, Progress, null, 1);
            VerifyPackage(empty, Current, "native:");
            Package.Uninstall(empty, Progress);
            Check(!Directory.Exists(empty) || Directory.GetFileSystemEntries(empty).Length == 0,
                "Unmodified installation was not removed");
        }

        public static int Main(string[] args)
        {
            try
            {
                var folder = new DirectoryInfo(Root.TrimEnd('\\'));
                Check(folder.Name.StartsWith("Fyodor-package-tests-", StringComparison.Ordinal)
                    && String.Equals(folder.Parent.FullName.TrimEnd('\\'), Path.GetTempPath().TrimEnd('\\'),
                        StringComparison.OrdinalIgnoreCase), "Test program must run inside its temporary folder");
                Directory.SetCurrentDirectory(Root);
                switch (args.Single())
                {
                    case "before": Seed(); break;
                    case "after": UpgradeAndRemove(); break;
                    default: RejectPayload(); break;
                }
                Check(Directory.GetDirectories(Root, ".fyodor-*").Length == 0, "Staging files left behind");
                Console.WriteLine("PASS package " + args[0]);
                return 0;
            }
            catch (Exception error)
            {
                Console.Error.WriteLine(error);
                return 1;
            }
        }
    }
}
