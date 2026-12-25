import { invokeDesktop } from './platform.js';
import './updates.css';

function nextStep(file) {
  if (file.endsWith('.exe')) return 'Close Fyodor and run Setup. Choose Update or repair to keep your installation folder.';
  if (file.endsWith('.sh')) return 'Rerun the installer with your original options and install folder. It keeps a backup.';
  if (file.endsWith('source-installer.zip')) return 'Extract the archive and run Install Fyodor.command with your original options.';
  if (file.endsWith('.dmg')) return 'Quit Fyodor and replace the app in Applications.';
  if (file.endsWith('.deb')) return 'Open the Debian package to upgrade Fyodor.';
  return 'Extract the archive into a new folder. Keep your existing copy until you have tested the update.';
}

// Checking and downloading are separate user actions. Reopening Settings
// restores the last result and never issues a background network request.
let status = 'Only checks GitHub when you ask.';
let release, pending = false, root;
function render() {
  if (!root) return;
  const check = root.querySelector('[data-update-check]');
  const download = root.querySelector('[data-update-download]');
  check.disabled = pending;
  download.disabled = pending;
  download.hidden = !release?.available;
  root.querySelector('[role=status]').textContent = status;
}
async function run(download) {
  if (pending) return;
  pending = true;
  status = download ? 'Downloading and verifying SHA-256…' : 'Checking GitHub Releases…';
  render();
  try {
    if (download) {
      const path = await invokeDesktop('download_release', {version:release.version});
      status = 'Verified and saved to ' + path + '. ' + nextStep(release.file);
      release = null;
    } else {
      release = await invokeDesktop('check_release');
      status = release.available
        ? 'Fyodor ' + release.version + ' is available. ' + release.file + ' · ' +
          (release.size / 1048576).toFixed(1) + ' MiB'
        : 'You’re up to date.';
    }
  } catch (error) {
    release = null;
    status = String(error?.message || error || 'Unable to check for updates.');
  } finally {
    pending = false;
    render();
  }
}
export function installUpdates(settings, version) {
  if (!(import.meta.env.DEV && window.fyodorTestHost)) return;
  root = document.createElement('section');
  root.className = 'settings-section fyodor-updates';
  root.innerHTML = `<div><h3>Updates</h3><span></span></div>
    <p role="status" aria-live="polite"></p>
    <div><button type="button" data-update-check>Check for updates</button>
    <button type="button" data-update-download hidden>Download update</button></div>`;
  root.querySelector('span').textContent = 'Fyodor ' + version;
  root.querySelector('[data-update-check]').addEventListener('click', () => run(false));
  root.querySelector('[data-update-download]').addEventListener('click', () => run(true));
  settings.querySelector('.advanced-options').after(root);
  render();
}
