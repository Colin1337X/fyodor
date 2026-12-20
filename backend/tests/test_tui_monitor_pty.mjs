// Recover from invalid input, preserve Unicode paths and restore a private PTY.
import { pty } from './tui_test.mjs';
if (process.platform === 'win32') process.exit(77);
const [tui, helper] = process.argv.slice(2);
pty(helper, tui, ['--monitor', '--color', 'none'], [
  ['', 'WORKSPACE'],
  [':wrong\x1b:open /nonexistent/fyodor-input-test.gguf\r', '/nonexistent/fyodor-input-test.gguf'],
  [Buffer.from(':overview\xe2\r', 'latin1'), 'WORKSPACE'],
  [':mod\x1b[3~el\r', 'MODEL / CONTAINER INSPECTION'],
  [':open /nonexistent/文.gguf\r', '/nonexistent/文.gguf'],
  [':quit\r', '\x1b[?1049l'],
]);
console.log('POSIX PTY input recovery, Unicode, unsupported keys and restoration passed');
