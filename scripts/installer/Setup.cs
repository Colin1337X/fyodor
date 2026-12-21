using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Forms = System.Windows.Forms;

[assembly: AssemblyTitle("Fyodor Setup")]
[assembly: AssemblyCompany("Fyodor")]
[assembly: AssemblyProduct("Fyodor")]
[assembly: AssemblyVersion(FyodorSetup.BuildInfo.Version + ".0")]
[assembly: AssemblyFileVersion(FyodorSetup.BuildInfo.Version + ".0")]
[assembly: AssemblyInformationalVersion(FyodorSetup.BuildInfo.Version)]

namespace FyodorSetup
{
    internal sealed class Setup
    {
#if UNINSTALL
        static readonly bool Remove = true;
#else
        static readonly bool Remove = false;
#endif
        readonly Window window;
        readonly Button apply, cancel, browse;
        readonly TextBlock heading, intro, message;
        readonly ProgressBar meter;
        readonly TextBox destination;
        readonly CheckBox shortcut;
        readonly RadioButton nativeBuild, genericBuild, prebuilt;
        bool busy, done;
        string location;

        static Stream Resource(string name)
        {
            return typeof(Setup).Assembly.GetManifestResourceStream(name);
        }

        [STAThread]
        static int Main(string[] args)
        {
            try
            {
                string path = Path.GetDirectoryName(typeof(Setup).Assembly.Location);
                if (Remove)
                {
                    // Run outside the installed folder so the original uninstaller
                    // can be removed along with the other verified program files.
                    if (args.Length == 0)
                    {
                        if (!Package.IsInstalled(path)) throw new IOException("This is not a Fyodor installation.");
                        string temp = Path.Combine(Path.GetTempPath(), "Fyodor-Uninstall-" + Guid.NewGuid().ToString("N") + ".exe");
                        File.Copy(typeof(Setup).Assembly.Location, temp, false);
                        Process.Start(new ProcessStartInfo(temp, "\"" + path + "\"") {
                            UseShellExecute = false, WorkingDirectory = Path.GetTempPath()
                        });
                        return 0;
                    }
                    if (args.Length != 1 || !Package.IsInstalled(args[0]))
                        throw new IOException("Open Uninstall.exe in the installed Fyodor folder.");
                    path = args[0];
                }
                string mutexName = @"Local\Fyodor.Native.Setup";
#if FYODOR_SETUP_TESTS
                // Each fixture owns a separate shell and installation directory.
                mutexName += ".Test." + Path.GetFileName(Environment.GetEnvironmentVariable("FYODOR_TEST_ROOT"));
#endif
                using (var mutex = new Mutex(false, mutexName))
                {
                    try { if (!mutex.WaitOne(0)) throw new IOException("Another Fyodor setup window is already open."); }
                    catch (AbandonedMutexException) { }
                    try
                    {
#if FYODOR_SETUP_TESTS
                        Shell.SetTestRoot(Environment.GetEnvironmentVariable("FYODOR_TEST_ROOT"));
#endif
                        var app = new Application();
                        var ui = new Setup(Remove ? path : Shell.InstalledPath());
#if FYODOR_SETUP_TESTS
                        ui.TestWindow();
#endif
                        return app.Run(ui.window);
                    }
                    finally { mutex.ReleaseMutex(); }
                }
            }
            catch (Exception error)
            {
#if FYODOR_SETUP_TESTS
                File.WriteAllText(Path.Combine(Environment.GetEnvironmentVariable("FYODOR_TEST_ROOT"), "failure.txt"), error.ToString());
#else
                MessageBox.Show(error.GetBaseException().Message, "Fyodor Setup", MessageBoxButton.OK, MessageBoxImage.Warning);
#endif
                return 1;
            }
        }

        T Find<T>(string name) where T : class { return (T)window.FindName(name); }

        Setup(string installed)
        {
            using (Stream xml = Resource("Setup.xaml")) window = (Window)XamlReader.Load(xml);
            var viewport = Find<Viewbox>("Viewport");
            viewport.MaxWidth = Math.Max(300, SystemParameters.WorkArea.Width - 36);
            viewport.MaxHeight = Math.Max(190, SystemParameters.WorkArea.Height - 64);
            using (Stream logo = Resource("Logo.png"))
            {
                var image = BitmapFrame.Create(logo, BitmapCreateOptions.None, BitmapCacheOption.OnLoad);
                window.Icon = image;
                Find<Image>("Logo").Source = image;
            }
            Find<TextBlock>("Version").Text = "Version " + BuildInfo.Version;
            heading = Find<TextBlock>("Heading");
            intro = Find<TextBlock>("Intro");
            message = Find<TextBlock>("Message");
            meter = Find<ProgressBar>("Meter");
            apply = Find<Button>("Apply");
            cancel = Find<Button>("CancelButton");
            browse = Find<Button>("Browse");
            destination = Find<TextBox>("Destination");
            shortcut = Find<CheckBox>("Shortcut");
            nativeBuild = Find<RadioButton>("NativeBuild");
            genericBuild = Find<RadioButton>("GenericBuild");
            prebuilt = Find<RadioButton>("Prebuilt");
#if FYODOR_SETUP_TESTS
            if (Environment.GetEnvironmentVariable("FYODOR_TEST_COMPILE") != "1") prebuilt.IsChecked = true;
#endif
            nativeBuild.Checked += (s, e) => ShowRequirements();
            genericBuild.Checked += (s, e) => ShowRequirements();
            prebuilt.Checked += (s, e) => ShowRequirements();
            ShowRequirements();
            destination.Text = installed ?? Path.Combine(Environment.GetFolderPath(
                Environment.SpecialFolder.LocalApplicationData), "Programs", "Fyodor");
            destination.ToolTip = destination.Text;
            if (Remove)
            {
                window.Title = "Uninstall Fyodor";
                heading.Text = "Remove Fyodor?";
                intro.Text = "Setup will remove Fyodor and its shortcuts. Models, workspaces and modified files will stay on your computer.";
                apply.Content = "_Uninstall";
                apply.IsDefault = false;
                cancel.IsDefault = true;
                ShowStatus(installed, false);
            }
            else if (installed != null)
            {
                heading.Text = "Update or repair Fyodor";
                intro.Text = "Close Fyodor before continuing. Setup will refresh the program files and keep your models and workspaces.";
                destination.IsReadOnly = true;
                browse.Visibility = Visibility.Collapsed;
                shortcut.IsChecked = Shell.HasDesktopShortcut(installed);
                apply.Content = "_Update or repair";
            }
            window.Closing += (s, e) => e.Cancel = busy;
            window.PreviewKeyDown += (s, e) => { if (e.Key == Key.Escape && !busy) window.Close(); };
            cancel.Click += (s, e) => window.Close();
            apply.Click += (s, e) => Start();
            browse.Click += (s, e) => {
                using (var picker = new Forms.FolderBrowserDialog {
                    Description = "Choose an empty installation folder for Fyodor",
                    SelectedPath = destination.Text, ShowNewFolderButton = true
                })
                {
                    if (picker.ShowDialog() == Forms.DialogResult.OK)
                        destination.Text = picker.SelectedPath;
                }
            };
            destination.TextChanged += (s, e) => destination.ToolTip = destination.Text;
        }

        void ShowRequirements()
        {
            bool binary = prebuilt.IsChecked == true;
            Find<TextBlock>("Footprint").Text = "Prebuilt size  ·  " + BuildInfo.SizeMiB + " MiB" +
                (binary ? "" : "   ·   Compiling requires additional temporary disk space.");
            Find<TextBlock>("Requirements").Text = binary ?
                "Use the included Windows x64 binaries. No compiler or dependency downloads are required. Supports CPU and compatible NVIDIA GPUs." :
                "Requires CMake 3.25+, Git, MinGW-w64 C/C++, Node.js 22.12+, npm, Rust MSVC, VS 2022 C++ Build Tools and the Windows SDK. Setup downloads build dependencies. " +
                (genericBuild.IsChecked == true ? "Uses generic CPU settings. " : "Tunes for this CPU. ") +
                "Without CUDA 13 headers, the build is CPU-only.";
        }

        void ShowStatus(string text, bool showMeter)
        {
            Find<StackPanel>("Options").Visibility = Visibility.Collapsed;
            Find<StackPanel>("Status").Visibility = Visibility.Visible;
            meter.Visibility = showMeter ? Visibility.Visible : Visibility.Collapsed;
            message.Text = text;
        }

        void Progress(int value, string text)
        {
            window.Dispatcher.Invoke(new Action(delegate {
                meter.Value = value;
                message.Text = text;
            }));
        }

        void Start()
        {
            if (busy) return;
            if (done)
            {
                if (!Remove)
                {
                    try { Shell.Launch(location); }
                    catch (Exception e) { MessageBox.Show(window, e.Message, "Could not open Fyodor"); return; }
                }
                window.Close();
                return;
            }
            location = destination.Text.Trim().Replace('/', '\\').TrimEnd('\\');
            bool desktop = shortcut.IsChecked == true;
            int buildMode = prebuilt.IsChecked == true ? 0 : genericBuild.IsChecked == true ? 2 : 1;
            busy = true;
            apply.IsEnabled = cancel.IsEnabled = false;
            heading.Text = Remove ? "Removing Fyodor" : "Installing Fyodor";
            intro.Text = location;
            ShowStatus("Checking files…", true);
            meter.Value = 0;
            var worker = new Thread(new ThreadStart(delegate {
                Exception failure = null;
                try
                {
                    if (Remove)
                    {
                        bool registered = String.Equals(location, Shell.InstalledPath(), StringComparison.OrdinalIgnoreCase);
                        bool hadShortcut = registered && Shell.HasDesktopShortcut(location);
                        Shell.Unregister(location);
                        try { Package.Uninstall(location, Progress); }
                        catch { if (registered && Package.IsInstalled(location)) Shell.Register(location, hadShortcut); throw; }
                    }
                    else
                    {
                        Package.Install(location, Progress, delegate { Shell.Register(location, desktop); }, buildMode);
                    }
                }
                catch (Exception ex) { failure = ex; }
                window.Dispatcher.Invoke(new Action(delegate { Finish(failure); }));
            }));
            worker.SetApartmentState(ApartmentState.STA);
            worker.Start();
        }

        void Finish(Exception error)
        {
            busy = false;
            apply.IsEnabled = cancel.IsEnabled = true;
            if (error != null)
            {
                heading.Text = Remove ? "Could not remove Fyodor" : "Could not install Fyodor";
                intro.Text = error.Message;
                intro.ToolTip = error.Message;
                apply.Content = "_Try again";
                if (Remove) ShowStatus(location, false);
                else {
                    Find<StackPanel>("Status").Visibility = Visibility.Collapsed;
                    Find<StackPanel>("Options").Visibility = Visibility.Visible;
                }
            }
            else
            {
                done = true;
                heading.Text = Remove ? "Fyodor was removed" : "Fyodor is ready";
                intro.Text = Remove ? "Your personal files have been preserved." :
                    "You can launch Fyodor from the Start menu or open it now.";
                ShowStatus(Remove ? "" : "Explore the code in Settings → Advanced options → Function atlas.", false);
                apply.Content = Remove ? "_Close" : "_Open Fyodor";
                cancel.Content = "Finish";
                if (Remove) cancel.Visibility = Visibility.Collapsed;
                apply.Focus();
            }
#if FYODOR_SETUP_TESTS
            if (error != null)
                File.WriteAllText(Path.Combine(Environment.GetEnvironmentVariable("FYODOR_TEST_ROOT"), "failure.txt"), error.ToString());
            Capture(done ? "complete" : "error");
            Application.Current.Shutdown(done ? 0 : 1);
#endif
        }

#if FYODOR_SETUP_TESTS
        void TestWindow()
        {
            window.ContentRendered += (s, e) => {
                if (!Remove) {
                    destination.Text = Path.Combine(Environment.GetEnvironmentVariable("FYODOR_TEST_ROOT"), "App");
                    shortcut.IsChecked = true;
                }
                Capture("start");
                Start();
            };
        }

        void Capture(string name)
        {
            var view = (FrameworkElement)window.Content;
            view.UpdateLayout();
            var bmp = new RenderTargetBitmap((int)view.ActualWidth, (int)view.ActualHeight, 96, 96, PixelFormats.Pbgra32);
            bmp.Render(view);
            var image = new PngBitmapEncoder();
            image.Frames.Add(BitmapFrame.Create(bmp));
            string file = (Remove ? "uninstall-" : "install-") + name + ".png";
            using (var stream = File.Create(Path.Combine(Environment.GetEnvironmentVariable("FYODOR_TEST_ROOT"), file)))
                image.Save(stream);
        }
#endif
    }
}
