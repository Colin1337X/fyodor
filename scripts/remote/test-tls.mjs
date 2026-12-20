import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

// Fresh test-only certificate with an IP SAN. Clients verify it explicitly.
export function testTLS(dir) {
  const key = join(dir, 'test.key'), cert = join(dir, 'test.crt')
  const config = join(dir, 'openssl.cnf')
  writeFileSync(config, '[req]\ndistinguished_name=dn\nprompt=no\nx509_extensions=ext\n' +
    '[dn]\nCN=localhost\n[ext]\nsubjectAltName=IP:127.0.0.1\n')
  execFileSync('openssl', ['req', '-x509', '-nodes', '-newkey', 'rsa:2048', '-days', '1',
    '-config', config, '-keyout', key, '-out', cert], { windowsHide: true, stdio: 'pipe' })
  return { key, cert, ca: readFileSync(cert) }
}
