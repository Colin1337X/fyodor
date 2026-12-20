// Only the packaging core is linked. The fixture resources are inert text.
using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;

namespace FyodorSetup
{
    internal static class PackageTests
    {
        const string Marker = ".fyodor-install.manifest";
        const string Legacy = "0.3.0";
        const string Previous = BuildInfo.Previous;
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

        static void VerifyPackage(string dir, string version)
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
                Check(lines.Length == 26 && lines[0] == "Fyodor installation v2", "Wrong manifest");
                Verify(dir, FontNotice, version + ":" + FontNotice);
            }
            foreach (var line in lines.Skip(1))
            {
                string[] fields = line.Split('\t');
                Check(fields.Length == 2, "Malformed manifest entry");
                string path = fields[1];
                Check(!Path.IsPathRooted(path) && !path.Contains(".."), "Unsafe manifest path");
                Verify(dir, path, version + ":" + path);
                Check(Hash(Path.Combine(dir, path)) == fields[0], "Incorrect digest for " + path);
            }
            Verify(dir, Desktop, version + ":" + Desktop);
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
            // Reconstruct 0.3.0's actual inventory before exercising any update.
            // 0.4.0 already owns the font notice and uses the current v2 format.
            if (String.Equals(Previous, Legacy))
            {
                string manifest = Path.Combine(App, Marker);
                string[] lines = File.ReadAllLines(manifest).Where(line => !line.EndsWith("\t" + FontNotice)).ToArray();
                lines[0] = "Fyodor installation v1";
                File.WriteAllLines(manifest, lines);
                File.Delete(Path.Combine(App, FontNotice));
            }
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
            ExpectFailure(() => Package.Install(App, Progress), "invalid embedded archive");
            Check(Hash(Path.Combine(App, Marker)) == previous, "Failed upgrade rewrote the manifest");
            VerifyPackage(App, Previous);
            VerifyUserData();
        }

        static void UpgradeAndRemove()
        {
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
                VerifyPackage(App, Current);
                throw new IOException("Simulated Windows registration error");
            }), "failed upgrade registration");
            Check(Hash(manifest) == oldManifest, "Registration failure lost the previous manifest");
            VerifyPackage(App, Previous);
            VerifyUserData();
            Package.Install(App, Progress);
            VerifyPackage(App, Current);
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
            ExpectFailure(() => Package.Install(empty, Progress, delegate {
                throw new IOException("Simulated Windows registration error");
            }), "failed fresh registration");
            Check(!Directory.Exists(empty), "Failed registration left a new install");
            Directory.CreateDirectory(empty);
            Package.Install(empty, Progress);
            VerifyPackage(empty, Current);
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
