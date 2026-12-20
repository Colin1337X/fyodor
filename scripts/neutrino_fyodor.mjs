// Run Neutrino roleplay and physics against a local Fyodor or llama.cpp server.
import { fork, spawn, spawnSync } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { accessSync, constants, existsSync, mkdirSync, readFileSync, realpathSync, renameSync,
  rmSync, statSync, writeFileSync } from 'node:fs';
import { request as httpRequest } from 'node:http';
import { createServer } from 'node:net';
import { homedir } from 'node:os';
import { basename, delimiter, dirname, isAbsolute, join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const HOST = '127.0.0.1';
const windows = process.platform === 'win32';
const script = fileURLToPath(import.meta.url);
const location = path => resolve(path.replace(/^~(?=$|[\\/])/, () => homedir()));
const hex = size => randomBytes(size).toString('hex');
const usage = 'Usage: fyodor neutrino {doctor,start,status,stop,tui,sim} [options]\n' +
  '  --engine PATH        Neutrino executable (FYODOR_NEUTRINO)\n' +
  '  --workspace PATH     Story workspace (default ~/.fyodor/neutrino/workspace.json)\n' +
  '  --endpoint URL       Local OpenAI API base (FYODOR_API_BASE). Set FYODOR_API_KEY separately.\n' +
  '  --model ID           Narrator ID (FYODOR_MODEL or the first loaded model)\n' +
  '  --port N             Tau web port (default 7000, 0 for automatic)\n' +
  '  --gateway-port N     Private gateway port (default 0)\n' +
  '  --story TITLE        Start a new roleplay story with narrator tools enabled\n' +
  '  --plan FILE          Simulation plan (default cistern example)\n' +
  '  --commit             Permit a staged simulation to edit the branch\n' +
  '  --force              Stop even during generation\n' +
  '  --json               Machine-readable output';

function parse() {
  const options = {
    help: { type: 'boolean', short: 'h' },
    engine: { type: 'string', default: process.env.FYODOR_NEUTRINO },
    workspace: { type: 'string', default: join(homedir(), '.fyodor', 'neutrino', 'workspace.json') },
    endpoint: { type: 'string', default: process.env.FYODOR_API_BASE ?? 'http://127.0.0.1:8080/v1' },
    model: { type: 'string', default: process.env.FYODOR_MODEL },
    port: { type: 'string', default: '7000' }, 'gateway-port': { type: 'string', default: '0' },
    story: { type: 'string' }, plan: { type: 'string' },
    commit: { type: 'boolean' }, force: { type: 'boolean' }, json: { type: 'boolean' },
  };
  const { values, positionals } = parseArgs({ options, allowPositionals: true });
  if (values.help) return { help: true };
  if (positionals.length !== 1 ||
      !['doctor', 'start', '_serve', 'tui', 'sim', 'stop', 'status'].includes(positionals[0])) throw Error(usage);
  const workspace = location(values.workspace);
  const directory = join(dirname(workspace), '.' + basename(workspace) + '.fyodor');
  return { ...values, workspace, directory, action: positionals[0] };
}

function findEngine(explicit) {
  if (explicit) {
    const path = location(explicit);
    if (!statSync(path, { throwIfNoEntry: false })?.isFile()) throw Error('No Neutrino executable at ' + path);
    return path;
  }
  const name = windows ? 'neutrino.exe' : 'neutrino';
  const roots = [resolve(dirname(script), '../../neutrino')];
  if (windows) roots.push('E:/proj/neutrino');
  const dirs = ['dist/unified-windows/Neutrino', 'build-unified-windows', 'build',
    'build/Release', 'build-release', 'build-windows'];
  for (const dir of [...roots.flatMap(root => dirs.map(d => join(root, d))),
    ...(process.env.PATH ?? '').split(delimiter).filter(isAbsolute)]) {
    const path = resolve(dir, name);
    try {
      accessSync(path, constants.X_OK);
      if (statSync(path).isFile()) return path;
    } catch { /* Continue to the next installation. */ }
  }
  throw Error('Install Neutrino or pass --engine PATH to its executable.');
}

function localEndpoint(raw) {
  // Reject credentials, path traversal, redirects to other hosts and URL aliases.
  const match = /^http:\/\/(?:127\.0\.0\.1|localhost):(\d+)(\/(?:openai\/)?v1)?\/*$/i.exec(raw);
  if (!match || !(+match[1] > 0 && +match[1] <= 65535)) {
    throw Error('Use a loopback HTTP base such as http://127.0.0.1:8080/v1.');
  }
  return 'http://' + HOST + ':' + Number(match[1]) + (match[2] ?? '/v1');
}

function request(url, { token, web, command, timeout = 4000 } = {}) {
  const { port, pathname } = new URL(url);
  const headers = { Accept: 'application/json' };
  if (web) headers['X-Neutrino-Web'] = '1';
  if (token) headers.Authorization = 'Bearer ' + token;
  const body = command === undefined ? undefined : JSON.stringify({ action: 'submit', text: command });
  if (body) {
    headers['Content-Type'] = 'application/json';
    headers['Content-Length'] = Buffer.byteLength(body);
  }
  // Always connect directly to IPv4 loopback. Never forward credentials on a redirect.
  return new Promise((accept, reject) => {
    const req = httpRequest({
      hostname: HOST, port: port || 80, path: pathname, method: body ? 'POST' : 'GET',
      headers, agent: false, signal: AbortSignal.timeout(timeout),
    }, async response => {
      try {
        if (response.statusCode !== 200) {
          const hint = response.statusCode === 401 && !web ? ' Check FYODOR_API_KEY.' : '';
          throw Error(pathname + ' returned HTTP ' + response.statusCode + '.' + hint);
        }
        const chunks = [];
        let size = 0;
        for await (const chunk of response) {
          size += chunk.length;
          if (size > 32 * 1024 ** 2) throw Error('Neutrino response too large.');
          chunks.push(chunk);
        }
        let data;
        try { data = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { /* Reject below. */ }
        if (!data || typeof data !== 'object' || Array.isArray(data)) {
          throw Error('Expected a JSON object from ' + pathname);
        }
        accept(data);
      } catch (error) {
        reject(error);
        response.destroy();
      }
    });
    req.once('error', reject);
    req.end(body);
  });
}

function childEnvironment() {
  const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^(NEUTRINO_|FYODOR_)/i.test(k)));
  const bypass = HOST + ',localhost';
  return { ...env, NEUTRINO_SERVER_BIND: HOST, NEUTRINO_WEB_BIND: HOST, NO_PROXY: bypass, no_proxy: bypass };
}

async function doctor(args) {
  const engine = findEngine(args.engine);
  const endpoint = localEndpoint(args.endpoint);
  const result = spawnSync(engine, ['--version'], {
    encoding: 'utf8', timeout: 6000, windowsHide: true, env: childEnvironment(),
  });
  const version = result.stdout?.trim();
  if (result.status !== 0 || !version?.startsWith('Neutrino ')) {
    throw Error('Neutrino version check failed. Use a complete build including libcurl.');
  }
  const catalog = await request(endpoint + '/models', { token: process.env.FYODOR_API_KEY }).catch(error => {
    if (error.code) throw Error('Cannot reach ' + endpoint + '/models. Start the local model server first.');
    throw error;
  });
  const ids = Array.isArray(catalog.data)
    ? catalog.data.map(x => x?.id).filter(id => typeof id === 'string' && id) : [];
  if (!ids.length) throw Error('No narrator available. Load a text model in Fyodor first.');
  const model = args.model || ids[0];
  if (!ids.includes(model)) throw Error('Model missing from the local catalog. Available IDs: ' + ids.join(', '));
  return { engine, version, model, endpoint, workspace: args.workspace };
}

function bind(address) {
  return new Promise((accept, reject) => {
    const socket = createServer(peer => peer.destroy());
    socket.once('error', reject);
    socket.listen(address, () => accept(socket));
  });
}

async function freePort(raw) {
  if (!/^\d+$/.test(raw) || +raw > 65535) throw Error('Port must be 0 (automatic) or 1 to 65535.');
  const probe = await bind({ host: HOST, port: Number(raw), exclusive: true });
  const { port } = probe.address();
  await new Promise(done => probe.close(done));
  return port;
}

// The supervisor owns the endpoint until shutdown. Windows named pipes and
// Linux abstract sockets disappear on exit, including after a supervisor crash.
async function lock(directory) {
  const path = realpathSync(directory);
  const id = createHash('sha256').update(windows ? path.toLowerCase() : path).digest('hex');
  const name = 'fyodor-neutrino-' + id;
  const address = windows ? '\\\\.\\pipe\\' + name : process.platform === 'linux' ? '\0' + name :
    { host: HOST, port: 49152 + parseInt(id.slice(0, 4), 16) % 16384, exclusive: true };
  try { return await bind(address); }
  catch (error) {
    if (error.code === 'EADDRINUSE') return null;
    throw error;
  }
}

const stopped = args => ({ running: false, workspace: args.workspace });

async function status(args) {
  if (!existsSync(args.directory)) return stopped(args);
  const probe = await lock(args.directory);
  if (probe) {
    probe.close();
    return stopped(args);
  }
  try {
    return JSON.parse(readFileSync(join(args.directory, 'session.json'), 'utf8'));
  } catch (error) {
    if (error.code === 'ENOENT') throw Error('Neutrino is starting or stopping. Retry shortly.');
    throw error;
  }
}

function webState(info, command) {
  if (!info.url) throw Error('Start a Neutrino web session for this workspace first.');
  const base = 'http://' + HOST + ':' + info.port;
  if (!Number.isInteger(info.port) || info.port < 1 || info.port > 65535 || info.url !== base + '/tau/') {
    throw Error('Invalid workspace web address.');
  }
  return request(base + (command ? '/api/action' : '/api/state'), { web: true, command });
}

async function stop(args) {
  const info = await status(args);
  if (!info.running) return info;
  if (!info.url) throw Error('Close Neutrino in its terminal with Ctrl+Q.');
  if (!args.force && (await webState(info)).busy) {
    throw Error('Neutrino is generating. Wait for the reply or use stop --force.');
  }
  // The supervisor only terminates its own children. Never signal a PID from disk.
  writeFileSync(join(args.directory, 'stop'), info.session, 'ascii');
  for (let i = 0; i < 120; ++i) {
    await delay(100);
    try {
      const now = await status(args);
      if (now.session !== info.session) return now;
    } catch (error) {
      if (!error.message.startsWith('Neutrino is starting')) throw error;
    }
  }
  throw Error('The Neutrino supervisor did not stop in time.');
}

async function simulate(args) {
  const info = await status(args);
  const current = await webState(info);
  if (!current.roleplay || current.busy) throw Error('Open an idle roleplay story in Tau first.');
  const plan = args.plan ? JSON.parse(readFileSync(args.plan, 'utf8').replace(/^\uFEFF/, '')) : {
    neutrino_tool: 'sim_plan', name: 'Cistern', mode: 'hypothetical',
    actions: [{ neutrino_tool: 'fluid', height: 1, tank_area: 2, outlet_area: 0.003, seconds: 10 }],
    queries: [{ id: 'drained', predicate: 'fluid.volume_exceeds', step: 1, threshold: 80 }],
  };
  if (plan?.neutrino_tool !== 'sim_plan') throw Error('Expected one Neutrino sim_plan JSON object.');
  if (plan.mode !== 'hypothetical' && !(args.commit && plan.mode === 'stage')) {
    throw Error('Use mode hypothetical or pass --commit for mode stage.');
  }
  const after = await webState(info, '/sim ' + JSON.stringify(plan));
  const report = after.panel?.text;
  if (!report) throw Error(after.status || 'Neutrino did not return a simulation report.');
  return { ...info, report };
}

const running = child => child.exitCode === null && child.signalCode === null && !child.failure;

async function ready(child, label, url, token) {
  for (let i = 0; i < 80; i++) {
    if (!running(child)) throw child.failure || Error('Neutrino ' + label + ' exited. Check workspace and ports.');
    try {
      const data = await request(url, { token, web: !token, timeout: 500 });
      if (token && data.service !== 'neutrino') throw Error('Unexpected gateway response.');
      if (!token && !('roleplay' in data)) throw Error('Unexpected workspace response.');
      return;
    } catch (error) {
      if (!['ECONNREFUSED', 'ECONNRESET', 'ABORT_ERR', 'ETIMEDOUT', 'EPIPE'].includes(error.code)) throw error;
      await delay(80);
    }
  }
  throw Error('Neutrino ' + label + ' did not become ready.');
}

async function finish(child) {
  if (!running(child)) return;
  child.kill();
  for (let i = 0; running(child) && i < 30; ++i) await delay(100);
  if (running(child)) child.kill('SIGKILL');
}

function publish(data) {
  if (process.send && process.connected) {
    process.send(data, () => { if (process.connected) process.disconnect(); });
  } else console.log(JSON.stringify(data));
}

async function serve(args) {
  const info = await doctor(args);
  const directory = args.directory;
  mkdirSync(directory, { recursive: true, mode: 0o700 });
  const guard = await lock(directory);
  if (!guard) throw Error('This workspace already has a Neutrino session.');
  const state = join(directory, 'session.json'), marker = join(directory, 'stop');
  const pending = join(directory, 'starting.json');
  const env = { ...childEnvironment(), NEUTRINO_SERVER_TOKEN: hex(24) };
  const children = [];
  let closing = false;
  function launch(command, childEnv = env, interactive = false) {
    if (closing) throw Error('Session interrupted.');
    const child = spawn(info.engine, command, {
      env: childEnv, cwd: directory, stdio: interactive ? 'inherit' : 'ignore', windowsHide: !interactive,
    });
    child.on('error', error => { child.failure = error; });
    children.push(child);
    return child;
  }
  function shutdown() {
    closing = true;
    for (const child of children) if (running(child)) child.kill();
  }
  function save() {
    writeFileSync(pending, JSON.stringify(info), { mode: 0o600 });
    renameSync(pending, state);
  }
  const clear = () => [state, marker, pending].forEach(path => rmSync(path, { force: true }));
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
  try {
    clear();
    const gatewayEnv = { ...env };
    const gatewayPort = await freePort(args['gateway-port']);
    const gatewayBase = 'http://' + HOST + ':' + gatewayPort + '/v1';
    const command = ['--serve', '--port', String(gatewayPort), '--provider', info.endpoint, '--model', info.model];
    if (process.env.FYODOR_API_KEY) {
      gatewayEnv.FYODOR_API_KEY = process.env.FYODOR_API_KEY;
      command.push('--api-key-env', 'FYODOR_API_KEY');
    }
    const gateway = launch(command, gatewayEnv);
    await ready(gateway, 'gateway', gatewayBase + '/status', env.NEUTRINO_SERVER_TOKEN);
    Object.assign(info, { running: true, session: hex(16), gateway_port: gatewayPort });
    const clientArgs = ['--server', gatewayBase, '--workspace', args.workspace];
    if (args.action === 'tui') {
      save();
      const tui = launch(clientArgs, env, true);
      while (!closing && running(tui) && running(gateway)) await delay(150);
      if (!closing && tui.exitCode !== 0) throw Error('Neutrino terminal failed. Use an interactive VT terminal.');
      return stopped(args);
    }
    const isNew = !existsSync(args.workspace);
    const port = await freePort(args.port);
    const browser = launch([...clientArgs, '--web', '--port', String(port)]);
    const base = 'http://' + HOST + ':' + port;
    await ready(browser, 'browser', base + '/api/state');
    Object.assign(info, { url: base + '/tau/', port });
    if (isNew || args.story) {
      const result = await webState(info, '/story ' + (args.story || 'First light'));
      if (!result.roleplay) throw Error('Neutrino could not create a roleplay story.');
      await webState(info, '/stats on');
    }
    save();
    publish({ ok: true, ...info });
    while (!closing && running(browser) && running(gateway)) {
      if (existsSync(marker) && readFileSync(marker, 'ascii') === info.session) break;
      await delay(150);
    }
  } finally {
    try {
      for (const child of children.reverse()) await finish(child);
      clear();
    } finally {
      guard.close();
      process.off('SIGINT', shutdown);
      process.off('SIGTERM', shutdown);
    }
  }
}

async function start(args) {
  if ((await status(args)).running) throw Error('Neutrino already running. Use status to see this workspace.');
  const flags = ['workspace', 'endpoint', 'port', 'gateway-port', 'engine', 'model', 'story'];
  const command = ['_serve', ...flags.filter(key => args[key]).map(key => '--' + key + '=' + args[key])];
  const child = fork(script, command, {
    execArgv: [], windowsHide: true, detached: true, stdio: ['ignore', 'ignore', 'ignore', 'ipc'],
  });
  const response = await new Promise((accept, reject) => {
    child.once('message', accept);
    child.once('error', reject);
    child.once('exit', () => reject(Error('The Neutrino supervisor exited before startup.')));
  });
  child.unref();
  if (!response.ok) throw Error(response.error);
  return response;
}

async function run(args) {
  switch (args.action) {
    case 'doctor': return { ...await doctor(args), running: (await status(args)).running };
    case 'start': return start(args);
    case 'status': return status(args);
    case 'stop': return stop(args);
    case 'sim': return simulate(args);
    case 'tui': case '_serve': return serve(args);
  }
}

let args;
try {
  args = parse();
  if (args.help) console.log(usage);
  else {
    const info = await run(args);
    if (info) {
      if (args.json) publish({ ...info, ok: true });
      else if (info.report) console.log(info.report);
      else {
        if (info.engine) console.log(info.version + '  ' + info.model + ' at ' + info.endpoint);
        console.log(info.url || (info.running ? 'Terminal running' : 'Stopped'));
        console.log(info.workspace);
      }
    }
  }
} catch (error) {
  const message = error.message || String(error);
  if (args?.json || process.send || process.argv.includes('--json') || args?.action === '_serve') {
    publish({ ok: false, error: message });
  } else console.error(message);
  process.exitCode = args ? 1 : 2;
}
