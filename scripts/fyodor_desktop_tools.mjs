// One approval, one action on the exact window selected by the user.
// Device access starts only in foreground(), execute() or listenOnce().
import { spawn, spawnSync } from 'node:child_process';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { crc32, deflateSync, inflateRawSync } from 'node:zlib';

const MAX_PIXELS = 16 * 1024 * 1024, MAX_PNG = 8 * 1024 * 1024;
const point = { type: 'integer', minimum: 0 };
export const SPECS = {
  screenshot: ["Capture the selected window's client area. Coordinates start at the top left (0, 0).", {}, []],
  key: ['Send one key or chord to the selected window, for example enter, ctrl+l or ctrl+shift+s.',
    { key: { type: 'string', minLength: 1, maxLength: 48 } }, ['key']],
  type_text: ['Type literal Unicode text into the selected window without using the clipboard.',
    { text: { type: 'string', minLength: 1, maxLength: 2048 } }, ['text']],
  mouse: ['Move, click or scroll at selected-window screenshot coordinates. Positive scroll steps go up.', {
    action: { type: 'string', enum: ['move', 'click', 'scroll'] }, x: point, y: point,
    button: { type: 'string', enum: ['left', 'right', 'middle'], default: 'left' },
    steps: { type: 'integer', minimum: -100, maximum: 100,
      description: 'Required only for scroll. Use a nonzero signed number of wheel steps.' },
  }, ['action', 'x', 'y']],
};

const modifiers = { ctrl: 17, shift: 16, alt: 18, win: 91 };
const keys = {
  backspace: 8, tab: 9, enter: 13, esc: 27, escape: 27, space: 32,
  pageup: 33, pagedown: 34, end: 35, home: 36, left: 37, up: 38, right: 39, down: 40,
  insert: 45, delete: 46, minus: 189, plus: 187, comma: 188, period: 190, slash: 191,
};
for (const c of 'abcdefghijklmnopqrstuvwxyz0123456789') keys[c] = c.toUpperCase().charCodeAt(0);
for (let i = 1; i <= 24; i++) keys['f' + i] = 111 + i;
function check(ok, reason) { if (!ok) throw new Error(reason); }

function inputEvents(name, args) {
  check(typeof name === 'string' && Object.hasOwn(SPECS, name) && args && typeof args === 'object' &&
    !Array.isArray(args), 'Unknown desktop action or invalid arguments.');
  const [, props, required] = SPECS[name];
  check(Object.keys(args).every(k => Object.hasOwn(props, k)) && required.every(k => Object.hasOwn(args, k)),
    'Missing or unexpected desktop action arguments.');
  for (const [key, value] of Object.entries(args)) {
    const spec = props[key];
    if (spec.type === 'integer') {
      check(Number.isInteger(value) && value >= spec.minimum && value <= (spec.maximum ?? 2147483647),
        'Invalid coordinate or amount for ' + key);
    } else {
      check(typeof value === 'string' && value.isWellFormed() && !value.includes('\0') &&
        value.length && [...value].length <= (spec.maxLength ?? 48) && (!spec.enum || spec.enum.includes(value)),
        'Invalid desktop action field ' + key);
    }
  }
  if (name === 'mouse') {
    check((!Object.hasOwn(args, 'button') || args.action === 'click') &&
      (args.action === 'scroll' ? args.steps : !Object.hasOwn(args, 'steps')),
    'Use button only for click and supply nonzero steps only for scroll.');
  }
  if (name === 'key') {
    const parts = args.key.toLowerCase().split('+').map(s => s.trim());
    const key = parts.pop();
    check(Object.hasOwn(keys, key) && parts.every(k => Object.hasOwn(modifiers, k)) &&
      new Set(parts).size === parts.length, 'Use one named key or a chord such as ctrl+shift+s.');
    const codes = [...parts.map(m => modifiers[m]), keys[key]];
    return [...codes, ...codes.slice().reverse()].map((vk, index) => ({
      vk, flags: (index >= codes.length ? 2 : 0) | ((vk >= 33 && vk <= 46) || vk === 91 ? 1 : 0),
    }));
  }
  if (name === 'type_text') {
    const events = [];
    for (let i = 0; i < args.text.length; i++) {
      const scan = args.text.charCodeAt(i); // Both UTF-16 halves of supplementary characters.
      events.push({ scan, flags: 4 }, { scan, flags: 6 });
    }
    return events;
  }
}

function chunk(type, data) {
  const bytes = Buffer.alloc(data.length + 12);
  bytes.writeUInt32BE(data.length);
  bytes.write(type, 4, 'ascii');
  data.copy(bytes, 8);
  bytes.writeUInt32BE(crc32(bytes.subarray(4, -4)), bytes.length - 4);
  return bytes;
}

export function encodePng(width, height, pixels, limit = MAX_PNG) {
  check(pixels.length === width * height * 4 && width * height <= MAX_PIXELS, 'Invalid screenshot dimensions.');
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = 2;
  const rows = Buffer.alloc((3 * width + 1) * height); // Filter 0 per RGB row.
  let input = 0, output = 0;
  for (let y = 0; y < height; y++) {
    output++;
    for (let x = 0; x < width; x++, input += 4) {
      rows[output++] = pixels[input + 2];
      rows[output++] = pixels[input + 1];
      rows[output++] = pixels[input];
    }
  }
  const png = Buffer.concat([Buffer.from('89504e470d0a1a0a', 'hex'), chunk('IHDR', header),
    chunk('IDAT', deflateSync(rows, { level: 3 })), chunk('IEND', Buffer.alloc(0))]);
  check(png.length <= limit, 'Screenshot exceeds 8 MiB. Resize the target window.');
  return png;
}

function powershell() {
  check(process.platform === 'win32', 'Fyodor desktop actions require Windows.');
  return join(process.env.SystemRoot, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
}

const bridge = String.raw`
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -Path $env:FYODOR_DESKTOP_SOURCE -ReferencedAssemblies 'System.Web.Extensions.dll'
[FyodorDesktop]::Serve()
`;

// The child receives only data over stdin. Its command is constant. Close the
// process after each action so no desktop or audio device stays attached.
async function withWindowsSession(action) {
  const child = spawn(powershell(), ['-NoProfile', '-NonInteractive', '-Command', bridge], {
    env: { ...process.env, FYODOR_DESKTOP_SOURCE: fileURLToPath(new URL('./fyodor_desktop_win32.cs', import.meta.url)) },
    windowsHide: true,
  });
  const replies = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const lines = replies[Symbol.asyncIterator]();
  const timer = setTimeout(() => child.kill(), 24000);
  let error = '';
  child.on('error', e => { error = e.message; });
  child.stdin.on('error', e => { error = e.message; });
  child.stderr.on('data', b => { error = (error + b.toString()).slice(-2048); });
  try {
    return await action(async (op, fields = {}) => {
      child.stdin.write(JSON.stringify({ op, ...fields }) + '\n');
      const reply = await lines.next();
      if (reply.done) throw new Error(error.trim() || 'The Windows desktop helper stopped or timed out.');
      const response = JSON.parse(reply.value);
      if (response.error) throw new Error(response.error);
      return response.value;
    });
  } finally {
    clearTimeout(timer);
    child.stdin.end();
    replies.close();
  }
}

const dictation = String.raw`
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new()
try {
    $engine.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
    $engine.SetInputToDefaultAudioDevice()
    $phrase = $engine.Recognize([TimeSpan]::FromSeconds([int]$env:FYODOR_SPEECH_TIMEOUT))
    if ($null -ne $phrase) { [Console]::Out.Write($phrase.Text) }
} finally { $engine.Dispose() }
`;

function same(a, b) {
  return a && b && a.handle === b.handle && a.pid === b.pid && a.title === b.title;
}

export class Desktop {
  constructor(session = withWindowsSession) {
    this.specs = SPECS;
    this.session = session;
    this.selected = null;
  }

  async foreground() {
    this.selected = null;
    this.selected = await this.session(call => call('current'));
    return this.selected?.title || '';
  }

  async execute(name, args, title, timeout = 8000) {
    const events = inputEvents(name, args);
    const target = this.selected;
    check(typeof title === 'string' && title.trim() && target?.title === title, 'Select a titled target window.');
    return this.session(async call => {
      const deadline = performance.now() + timeout;
      for (;;) {
        const current = await call('current');
        if (current?.title === title) {
          check(same(current, target), 'A different window has this title. Select the intended target again.');
          break;
        }
        check(performance.now() < deadline, 'Target window did not regain focus. The desktop action was cancelled.');
        await delay(100);
      }
      async function recheck() {
        check(same(await call('current'), target), 'The selected window changed. Select it again before retrying.');
      }
      async function send(items, cursor) {
        await recheck();
        const count = await call('send', { target, events: items, cursor });
        check(count === items.length, 'Windows delivered ' + count + ' of ' + items.length + ' events. Inspect the target.');
      }
      await recheck();
      if (events) await send(events);
      else {
        const oldDpi = await call('dpi', { context: '-4' });
        try {
          const { width, height } = await call('size', { target });
          if (name === 'screenshot') {
            check(width * height <= MAX_PIXELS, 'Select a responsive window of at most 16 megapixels.');
            const data = await call('capture', { target, width, height });
            await recheck();
            const pixels = inflateRawSync(Buffer.from(data, 'base64'), { maxOutputLength: width * height * 4 });
            const png = encodePng(width, height, pixels).toString('base64');
            return { png, description: title + ' client area (' + width + ' × ' + height + ' pixels). Origin is top left.' };
          }
          const { x, y, action, button = 'left', steps } = args;
          check(x < width && y < height, 'Coordinates are outside the selected window.');
          const p = await call('screen', { target, x, y });
          check(p.inside, 'The requested point is obscured or outside the selected window.');
          await recheck();
          await call('move', { target, x: p.x, y: p.y });
          const cursor = await call('cursor', { target });
          check(cursor.inside && cursor.x === p.x && cursor.y === p.y,
            'Pointer target changed. No click or scroll was sent.');
          if (action === 'click') {
            const flags = { left: [2, 4], right: [8, 16], middle: [32, 64] }[button];
            await send(flags.map(flags => ({ mouse: true, flags })), cursor);
          } else if (action === 'scroll') {
            await send([{ mouse: true, flags: 0x800, data: (120 * steps) >>> 0 }], cursor);
          }
        } finally { await call('dpi', { context: oldDpi }); }
      }
      return 'Sent ' + name + ' to the selected window.';
    });
  }

  listenOnce(timeout = 10) {
    check(Number.isInteger(timeout) && timeout >= 1 && timeout <= 60, 'Dictation timeout must be 1 to 60 seconds.');
    const proc = spawnSync(powershell(), ['-NoProfile', '-NonInteractive', '-Command', dictation], {
      env: { ...process.env, FYODOR_SPEECH_TIMEOUT: String(timeout) }, encoding: 'utf8',
      timeout: (timeout + 5) * 1000, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    });
    check(proc.error?.code !== 'ETIMEDOUT', 'Windows dictation timed out.');
    check(proc.status === 0, 'Dictation failed. Check microphone access and the Windows speech language pack.');
    return proc.stdout.trim();
  }
}
