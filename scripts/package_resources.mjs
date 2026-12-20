import { readdirSync } from 'node:fs';
import { basename, join } from 'node:path';

// Both packaging paths can reuse a previous output directory. Reject unknown
// remnants without deleting them, including modules inside nested packages.
export function checkResource(path) {
  const name = basename(path);
  if (/\.(?:py[cdiowxz]?|whl)$/i.test(name) ||
      /^(?:\.?venv|__pycache__|site-packages|pyvenv\.cfg)$/i.test(name) ||
      /^(?:lib)?(?:pythonw?|pypy)[\d.]*(?:_d)?(?:\.(?:exe|dll|zip|dylib|so(?:\.\d+)*))?$/i.test(name)) {
    throw new Error(`Move this Python resource outside the package before staging: ${path}`);
  }
}

export function checkResourceTree(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    checkResource(path);
    if (entry.isDirectory()) checkResourceTree(path);
  }
}
