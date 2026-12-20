// Synthetic windows, input events, pixels and dictation only. No real devices.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { crc32, deflateRawSync, inflateSync } from 'node:zlib';
import { Desktop, encodePng, SPECS } from '../../scripts/fyodor_desktop_tools.mjs';
import { Agent } from '../../scripts/fyodor_agent.mjs';

const win = { handle: '11', pid: 222, title: 'Selected document' };
const other = { ...win, pid: 333 };
const raw = Buffer.from([0, 0, 255, 10, 0, 255, 0, 20]);
function device() {
  const calls = [];
  const api = {
    current: () => win,
    dpi: () => '42',
    size: () => ({ width: 2, height: 1 }),
    screen: () => ({ x: 1, y: 0, inside: true }),
    cursor: () => ({ x: 1, y: 0, inside: true }),
    move: () => true,
    send: ({ events }) => events.length,
    capture: () => deflateRawSync(raw).toString('base64'),
  };
  const desktop = new Desktop(action => action((op, args) => {
    calls.push({ op, ...args });
    return api[op](args);
  }));
  const actions = name => calls.filter(c => c.op === name);
  const execute = (name, args) => desktop.execute(name, args, win.title);
  return { api, desktop, calls, actions, execute };
}

test('focus returns after approval and the chord releases in reverse order', async () => {
  const { desktop, api, execute, actions } = device();
  assert.equal(await desktop.foreground(), win.title);
  let count = 0;
  api.current = () => count++ ? win : { ...other, title: 'Approval terminal' };
  await execute('key', { key: 'ctrl+shift+s' });
  const [{ events, target }] = actions('send');
  assert.deepEqual(target, win);
  assert.deepEqual(events.map(e => e.vk), [17, 16, 83, 83, 16, 17]);
  assert.deepEqual(events.map(e => e.flags), [0, 0, 0, 2, 2, 2]);
});

test('stale handle, title mismatch, focus timeout and final identity check', async () => {
  const { desktop, api, execute, actions } = device();
  await assert.rejects(execute('key', { key: 'tab' }), /target/);
  await desktop.foreground();
  api.current = () => other;
  await assert.rejects(execute('type_text', { text: 'blocked' }), /different window/);
  api.current = () => ({ ...win, title: 'partial' });
  await assert.rejects(desktop.execute('key', { key: 'enter' }, win.title, 0), /regain focus/);
  const sequence = [win, win, other];
  api.current = () => sequence.shift();
  await assert.rejects(execute('key', { key: 'enter' }), /changed/);
  assert.equal(actions('send').length, 0);
});

test('invalid actions and dictation requests fail before device access', async () => {
  const { desktop, calls, execute } = device();
  desktop.selected = win;
  assert.deepEqual(Object.keys(SPECS), ['screenshot', 'key', 'type_text', 'mouse']);
  for (const [name, args] of [
    ['listen_once', {}], ['screenshot', { expected_window: 'override' }],
    ['key', { key: 'alt+alt+x' }], ['key', { key: 'ctrl+not-a-key' }], ['key', { key: 'constructor' }],
    ['type_text', { text: 'a\0b' }], ['type_text', { text: 'x'.repeat(2049) }],
    ['mouse', { action: 'move', x: true, y: 0 }], ['mouse', { action: 'click', x: 0, y: 1, steps: 1 }],
    ['mouse', { action: 'scroll', x: 0, y: 1, steps: 0 }], ['mouse', { action: 'scroll', x: 0, y: 1 }],
  ]) await assert.rejects(execute(name, args));
  await assert.rejects(desktop.execute('screenshot', {}, ''));
  for (const timeout of [-1, 0, true, '1', 61]) assert.throws(() => desktop.listenOnce(timeout), /timeout/);
  assert.equal(calls.length, 0);
});

test('UTF-16 surrogate pairs and partial input detection', async () => {
  const { desktop, api, execute, actions } = device();
  await desktop.foreground();
  await execute('type_text', { text: '雪🐆' });
  const [{ events }] = actions('send');
  assert.deepEqual(events.map(e => e.flags), [4, 6, 4, 6, 4, 6]);
  assert.equal(String.fromCharCode(...events.filter(e => e.flags === 4).map(e => e.scan)), '雪🐆');
  api.send = () => 1;
  await assert.rejects(execute('key', { key: 'tab' }), /1 of 2/);
});

test('bounds, occlusion and pointer races always restore DPI', async () => {
  const { desktop, api, execute, actions } = device();
  await desktop.foreground();
  const args = { action: 'click', x: 1, y: 0 };
  await assert.rejects(execute('mouse', { ...args, x: 2 }), /outside/);
  const screen = api.screen;
  api.screen = () => ({ ...screen(), inside: false });
  await assert.rejects(execute('mouse', args), /obscured/);
  assert.equal(actions('move').length, 0);
  api.screen = screen;
  api.cursor = () => ({ x: 0, y: 0, inside: true });
  await assert.rejects(execute('mouse', args), /Pointer target changed/);
  assert.equal(actions('send').length, 0);
  assert.deepEqual(actions('dpi').map(c => c.context), ['-4', '42', '-4', '42', '-4', '42']);
});

test('mouse movement, right click and signed wheel amount', async () => {
  const { desktop, execute, actions } = device();
  await desktop.foreground();
  await execute('mouse', { action: 'move', x: 1, y: 0 });
  assert.equal(actions('send').length, 0);
  assert.deepEqual(actions('move'), [{ op: 'move', target: win, x: 1, y: 0 }]);
  await execute('mouse', { action: 'click', x: 1, y: 0, button: 'right' });
  await execute('mouse', { action: 'scroll', x: 1, y: 0, steps: -2 });
  const [click, wheel] = actions('send');
  assert.deepEqual(click.events.map(e => e.flags), [8, 16]);
  assert.deepEqual(wheel.events, [{ mouse: true, flags: 0x800, data: -240 >>> 0 }]);
});

test('synthetic client PNG preserves colors, dimensions, CRCs and size limit', async () => {
  const { desktop, execute, actions } = device();
  await desktop.foreground();
  const result = await execute('screenshot', {});
  assert.deepEqual(actions('capture'), [{ op: 'capture', target: win, width: 2, height: 1 }]);
  assert(result.description.includes(win.title));
  const png = Buffer.from(result.png, 'base64');
  assert.equal(png.toString('hex', 0, 8), '89504e470d0a1a0a');
  const chunks = {};
  for (let offset = 8; offset < png.length;) {
    const size = png.readUInt32BE(offset);
    chunks[png.toString('ascii', offset + 4, offset + 8)] = png.subarray(offset + 8, offset + 8 + size);
    assert.equal(crc32(png.subarray(offset + 4, offset + 8 + size)), png.readUInt32BE(offset + 8 + size));
    offset += 12 + size;
  }
  assert.deepEqual(Object.keys(chunks), ['IHDR', 'IDAT', 'IEND']);
  assert.deepEqual(inflateSync(chunks.IDAT), Buffer.from([0, 255, 0, 0, 0, 255, 0]));
  assert.throws(() => encodePng(2, 1, raw, 16), /8 MiB/);
});

test('capture approval is independent of image disclosure', async () => {
  const { desktop } = device();
  const replies = [{ content: '{"tool":"screenshot","arguments":{}}' }, { content: 'Done' }];
  const decisions = [true, false];
  const agent = new Agent({ local: true, endpoint: 'mock', chat: () => replies.shift() }, '.',
    { desktop, ask: () => decisions.shift(), tell: () => {} });
  agent.target = await desktop.foreground();
  await agent.turn('check');
  assert.equal(decisions.length, 0);
  assert(!JSON.stringify(agent.messages).includes('data:image/png'));
  assert(JSON.stringify(agent.messages).includes('Image withheld'));
});
