// The standalone report and the desktop share one viewer. The release only
// includes the reviewed snapshot, never an untracked file from a developer PC.
import { createHash } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const atlas = resolve(root, 'scripts/function_atlas');
const htmlName = 'fyodor-function-atlas.html';
const scriptName = 'fyodor-function-atlas.js';

export function atlasAssets() {
  const snapshot = readFileSync(resolve(atlas, 'snapshot.json.gz'));
  const template = readFileSync(resolve(atlas, 'template.html'), 'utf8');
  const viewer = readFileSync(resolve(atlas, 'atlas.js'), 'utf8');
  const icon = readFileSync(resolve(root, 'frontend/app-icon.svg'), 'base64');
  const version = createHash('sha256')
    .update(snapshot)
    .update(viewer)
    .update(template)
    .digest('hex')
    .slice(0, 16);
  const html = template
    .replace('<script>%%APP%%</script>', '<script src="./' + scriptName + '"></script>')
    .replaceAll('%%VERSION%%', version)
    .replaceAll('%%ICON%%', 'data:image/svg+xml;base64,' + icon)
    .replace('%%PAYLOAD%%', snapshot.toString('base64'));
  if (html.includes('%%') || !html.includes(scriptName))
    throw Error('Unexpected function atlas template');
  return { [htmlName]: html, [scriptName]: viewer.replaceAll('%%VERSION%%', version) };
}

// Only send data compiled by the local watcher. Its executable HTML, source
// files and cache paths never cross into the application.
export function liveUpdate(version, checkout = root) {
  const path = resolve(checkout, '.tools/function-atlas/live.css');
  const meta = statSync(path, { throwIfNoEntry: false });
  if (!meta?.isFile() || meta.size > 1024 || Date.now() - meta.mtimeMs > 15000) return null;
  const match = readFileSync(path, 'utf8').match(
    /--atlas-build:v([a-f0-9]{16});--atlas-phase:(ready|building|error|stopped);/,
  );
  if (!match) return null;
  const update = { version: match[1], phase: match[2] };
  if (update.phase !== 'ready' || update.version === version) return update;
  const file = resolve(checkout, htmlName);
  if (statSync(file).size > 16 * 1024 * 1024) throw Error('Atlas exceeds the live update limit');
  const html = readFileSync(file, 'utf8');
  const payload = html.match(
    /<script id="data" type="application\/octet-stream" data-version="([0-9a-f]{16})">\s*([A-Za-z0-9+/]+={0,2})\s*<\/script>/,
  );
  if (!payload || !payload[2].startsWith('H4sI') || payload[2].length % 4 !== 0) {
    throw Error('Incomplete atlas data');
  }
  if (payload[1] !== update.version) return { phase: 'building', version };
  return { ...update, payload: payload[2] };
}

export function functionAtlas() {
  return {
    name: 'fyodor-function-atlas',
    generateBundle() {
      for (const [fileName, source] of Object.entries(atlasAssets())) {
        this.emitFile({ type: 'asset', fileName, source });
      }
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = new URL(req.url, 'http://localhost');
        const name = url.pathname.slice(1);
        const polling = name === '__fyodor/atlas';
        if (req.method !== 'GET' || (!polling && name !== htmlName && name !== scriptName))
          return next();
        res.setHeader('Cache-Control', 'no-store');
        if (polling) {
          const local = ['::1', '127.0.0.1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress);
          res.setHeader('Content-Type', 'application/json');
          if (!local || req.headers['sec-fetch-site'] !== 'same-origin') return res.end('null');
          try {
            res.end(JSON.stringify(liveUpdate(url.searchParams.get('version'))));
          } catch {
            res.end('{"phase":"error"}');
          }
          return;
        }
        res.setHeader(
          'Content-Type',
          name === htmlName ? 'text/html; charset=utf-8' : 'text/javascript; charset=utf-8',
        );
        res.end(atlasAssets()[name]);
      });
    },
  };
}
