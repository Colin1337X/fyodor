// CMake, command files, shaders and GPU assembly.
import { win32, extname } from 'node:path';
import { read, graph } from './syntax.mjs';

export function scan(files) {
  const result = graph(),
    { add, defs } = result,
    cm = [];
  for (const p of files) {
    const ext = extname(p),
      text = read(p),
      rows = text.replace(/\n$/, '').split('\n');
    if (['.sass', '.ptx'].includes(ext)) {
      const sass = ext === '.sass';
      const re = sass
        ? /^\s*Function\s*:\s*(\S+)/dgm
        : /^\s*(?:\.visible\s+|\.weak\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s+)?([\w$.]+)\s*\(/dgm;
      const entries = Array.from(text.matchAll(re), (m) => ({
        name: m[1],
        line: text.slice(0, m.indices[1][0]).split('\n').length,
      }));
      for (const [i, { name, line }] of entries.entries()) {
        let stop = (entries[i + 1]?.line ?? rows.length + 1) - 1;
        for (let j = line; j <= stop; j++) {
          if (!sass && rows[j - 1].trimStart().startsWith('}')) {
            stop = j;
            break;
          }
          const call = rows[j - 1].match(/\bcall(?:\.uni)?\s+(?:\([^)]+\),\s*)?([\w$.]+)/i);
          if (call) add(defs.length, ['Unresolved', call[1]], j, 'unresolved');
        }
        defs.push([p, line, stop, name, sass ? 'GPU function' : 'kernel']);
      }
      continue;
    }
    let owner = p;
    for (const [i, row] of rows.entries()) {
      const line = i + 1;
      if (ext === '.cmd') {
        if (/^\s*(?:@?rem\b|::|echo|set\b|if not exist)/i.test(row)) continue;
        const call = row.match(/^\s*call\s+"?([^"]+?\.bat)\b/i),
          app = row.match(/\bfyodor(?:-(tui|gui))?\.exe\b/i);
        if (call) add(p, ['Windows batch', win32.basename(call[1])], line, 'external');
        else if (app) add(p, ['Fyodor ' + (app[1] || 'cli').toUpperCase(), app[0]], line, 'external');
      } else if (ext === '.comp') {
        const fn = row.match(/^\s*void\s+(\w+)\s*\(/);
        if (fn) {
          owner = defs.length;
          defs.push([p, line, rows.length, fn[1], 'shader']);
        } else if (owner !== p)
          for (const [, name] of row.split('//')[0].matchAll(/\b([A-Za-z_]\w*)\s*\(/g)) {
            if (!['if', 'while', 'for', 'switch'].includes(name))
              add(owner, ['GLSL builtins', name], line, 'external');
          }
      } else {
        const call = row.match(/^\s*([A-Za-z_]\w*)\s*\((.*)/);
        if (!call) continue;
        const name = call[1].toLowerCase();
        if (name === 'function' || name === 'macro') {
          owner = defs.length;
          defs.push([p, line, rows.length, call[2].trim().split(/[\s)]/)[0], name]);
        } else if ((name === 'endfunction' || name === 'endmacro') && owner !== p) {
          defs[owner][2] = line;
          owner = p;
        } else if (
          !/^(if|elseif|else|endif|endwhile|while|foreach|endforeach|return|break|continue|endblock|block)$/.test(
            name,
          )
        )
          cm.push([p, owner, line, name]);
      }
    }
  }
  for (const [p, owner, line, name] of cm) {
    const ids = [];
    defs.forEach(([file, , , sym], j) => {
      if (
        sym.toLowerCase() === name &&
        (file === p || (file.endsWith('CMakeLists.txt') && p.startsWith(file.slice(0, -14))))
      )
        ids.push(j);
    });
    if (ids.length === 1) add(owner, ids[0], line, 'call');
    else add(owner, ['CMake', name], line, 'external');
  }
  return result;
}
