import './function-atlas.css';
import { icon } from './icons.js';
import { invokeDesktop } from './platform.js';
import logo from '../app-icon.svg?url';

export function installAdvancedOptions(settings) {
  const advanced = document.createElement('details');
  advanced.className = 'advanced-options';
  advanced.innerHTML = `
    <summary>Advanced options</summary>
    <button type="button" id="open-function-atlas" aria-haspopup="dialog">
      ${icon('atlas')}
      <span><b>Function atlas</b><small>Explore functions by language, follow calls and inspect external dependencies.</small></span>
      <span aria-hidden="true">→</span>
    </button>`;
  settings.querySelector('.settings-grid').after(advanced);
  advanced.querySelector('button').addEventListener('click', () => openFunctionAtlas(settings));
}

async function checkForUpdate(version, signal) {
  if ((import.meta.env.DEV && window.fyodorTestHost)) return invokeDesktop('atlas_update', { version });
  if (import.meta.env.DEV) {
    const response = await fetch('/__fyodor/atlas?version=' + version, { cache: 'no-store', signal });
    if (!response.ok) throw Error('Watcher unavailable');
    return response.json();
  }
  return null;
}

// Keep the atlas independent of model state, including unsaved edits in the
// Settings dialog underneath it. No graph data is loaded until it is opened.
export function openFunctionAtlas(settings) {
  if (document.getElementById('function-atlas')) return;
  const dialog = document.createElement('dialog');
  dialog.id = 'function-atlas';
  dialog.setAttribute('aria-labelledby', 'atlas-heading');
  dialog.innerHTML = `
    <header>
      <img src="${logo}" alt="">
      <span>Advanced options</span>
      <h2 id="atlas-heading">Function atlas</h2>
      <small></small>
      <button type="button" aria-label="Close function atlas" autofocus>
        ${settings ? 'Back to settings' : 'Close'} <span aria-hidden="true">×</span>
      </button>
    </header>
    <section role="status"><span>Loading function atlas…</span><button type="button" hidden>Try again</button></section>
    <iframe title="Function atlas graph" sandbox="allow-scripts allow-downloads" referrerpolicy="no-referrer"></iframe>`;
  const frame = dialog.querySelector('iframe');
  const status = dialog.querySelector('section');
  const retry = status.querySelector('button');
  const stats = dialog.querySelector('small');
  const connection = new AbortController();
  const { signal } = connection;
  let version,
    timer,
    waiting,
    polling = false;

  // The sandbox has an opaque origin. Only the exact child window can send
  // messages and only fixed UI signals are accepted. No IPC is forwarded.
  const send = (type, data) =>
    frame.contentWindow?.postMessage({ type: 'fyodor:atlas:' + type, ...data }, '*');
  const showError = () => {
    clearTimeout(waiting);
    status.hidden = retry.hidden = false;
    status.querySelector('span').textContent = 'The graph could not be loaded.';
  };
  async function poll() {
    if (polling || !version || signal.aborted || document.hidden) return;
    polling = true;
    try {
      const update = await checkForUpdate(version, signal);
      if (signal.aborted) return;
      if (update?.phase === 'ready' && update.version !== version && update.payload) {
        send('refresh', { version: update.version, payload: update.payload });
      } else send('status', { phase: update?.phase || 'stopped' });
    } catch {
      if (!signal.aborted) send('status', { phase: 'error' });
    } finally {
      polling = false;
    }
  }
  window.addEventListener(
    'message',
    (event) => {
      if (event.source !== frame.contentWindow || !dialog.open) return;
      const data = event.data;
      if (data?.type === 'fyodor:atlas:close') dialog.close();
      if (data?.type === 'fyodor:atlas:error' && !version) showError();
      if (
        data?.type !== 'fyodor:atlas:ready' ||
        !/^[a-f0-9]{16}$/.test(data.version) ||
        !Number.isSafeInteger(data.count) ||
        !Number.isSafeInteger(data.references)
      )
        return;
      clearTimeout(waiting);
      const initial = !version;
      version = data.version;
      status.hidden = true;
      stats.textContent =
        data.count.toLocaleString() +
        ' functions  ·  ' +
        data.references.toLocaleString() +
        ' references';
      if (initial) {
        frame.focus();
        if ((import.meta.env.DEV && window.fyodorTestHost) || import.meta.env.DEV) {
          timer = setInterval(poll, 2000);
          document.addEventListener('visibilitychange', poll, { signal });
          void poll();
        }
      }
    },
    { signal },
  );

  function load() {
    retry.hidden = true;
    status.querySelector('span').textContent = 'Loading function atlas…';
    clearTimeout(waiting);
    waiting = setTimeout(showError, 15000);
    frame.src = '/fyodor-function-atlas.html?embedded=1';
  }
  retry.addEventListener('click', load);
  dialog.querySelector('header button').addEventListener('click', () => dialog.close());
  dialog.addEventListener(
    'close',
    () => {
      clearTimeout(waiting);
      clearInterval(timer);
      connection.abort();
      dialog.remove();
      if (settings?.open) settings.querySelector('#open-function-atlas').focus();
    },
    { once: true },
  );
  document.body.append(dialog);
  dialog.showModal();
  load();
}
