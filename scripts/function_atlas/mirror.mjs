// Publish an independent, offline-capable file. Only its local source links
// and update heartbeat point back to the checkout.
import { createHash, randomUUID } from 'node:crypto';
import { lstatSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';

const name = 'fyodor-function-atlas.html';
const charset = '<meta charset="utf-8" />';
const url = (path) => pathToFileURL(path).href.replaceAll('&', '&amp;').replaceAll('"', '&quot;');

// A tab on a previously configured drive must never reload against a newer
// version that was only written to a different drive.
export const mirrorStatus = (dest) =>
  'mirror-' + createHash('sha256').update(resolve(dest)).digest('hex').slice(0, 16) + '.css';

export function mirrorTarget(root, dest) {
  if (!dest || !isAbsolute(dest) || basename(dest) !== name || resolve(dest) === join(root, name))
    throw Error('Choose an absolute path ending in ' + name + ' outside the checkout root.');
  const target = resolve(dest);
  const folder = lstatSync(dirname(target));
  if (!folder.isDirectory()) throw Error('Choose an existing local directory.');
  const marker = '<meta name="fyodor-mirror" content="' + url(root + sep) +
    '" data-target="' + url(target) + '" data-status="' + mirrorStatus(target) + '" />';
  const stat = lstatSync(target, { throwIfNoEntry: false });
  if (stat && (!stat.isFile() || stat.size > 16 * 1024 * 1024 ||
      !readFileSync(target, 'utf8').slice(0, 4096).includes(marker)))
    throw Error('Refusing to overwrite a file that is not this checkout’s atlas mirror: ' + target);
  return { target, marker };
}

export function publishMirror(root, dest, html) {
  const { target, marker } = mirrorTarget(root, dest);
  if (!html.includes(charset)) throw Error('Atlas template is missing its charset.');
  const data = html.replace(charset, () => charset + '\n    ' + marker);
  const tmp = target + '.' + randomUUID() + '.tmp';
  try {
    writeFileSync(tmp, data, { flag: 'wx' });
    renameSync(tmp, target);
  } catch (error) {
    if (error.code !== 'EEXIST' && lstatSync(tmp, { throwIfNoEntry: false })) unlinkSync(tmp);
    throw error;
  }
}
