// Preserve line numbers through preprocessor alternatives and generated kernel variants.
import { posix as path } from 'node:path';
import { read, field, txt, line, end, named, graph, parser, cell } from './syntax.mjs';
const cpp = (p) => /\.(cpp|cu)$/.test(p) || /^(integration\/llama|CUDA\/cutlass)\/.*\.h$/.test(p);
const archived = (p) => /^(backend\/benchmarks|saved-results)\//.test(p);
const vendor = (p) => p.startsWith('backend/vendor/');
const test = (p) => p.includes('/tests/') || /^(test[_-]|mock_)/.test(path.basename(p));
const mask = (s) => s.replace(/[^\n]/g, ' ');
function preprocess(file, src, macros, aliases) {
  const expansions = new Map(),
    rows = src.split('\n');
  for (let i = 0; i < rows.length; i++) {
    if (/^\s*#/.test(rows[i])) {
      const start = i;
      while (i < rows.length - 1 && rows[i].trimEnd().endsWith('\\')) i++;
      const raw = rows
        .slice(start, i + 1)
        .join('\n')
        .replace(/\\\n/g, ' ')
        .trim();
      const m = raw.match(/^#\s*define\s+(\w+)\(([^)]*)\)\s*([\s\S]*)$/);
      if (m) {
        macros.add(m[1]);
        if (m[3].includes('__global__')) expansions.set(m[1], [m[2].split(',').map((x) => x.trim()), m[3]]);
      }
      rows.fill('', start, i + 1);
    } else
      for (const [name, [params, body]] of expansions) {
        if (!rows[i].includes(name + '(')) continue;
        rows[i] = rows[i].replace(new RegExp('\\b' + name + '\\s*\\(([^()]+)\\)', 'g'), (_, s) => {
          const args = s.split(',').map((x) => x.trim());
          return body.replace(/\b\w+\b/g, (v) => args[params.indexOf(v)] ?? v).replace(/\s*##\s*/g, '');
        });
      }
  }
  let code = rows.join('\n');
  if (aliases) code = code.replace(/\bNYA_\w+\b/g, (s) => aliases.get(s) ?? s);
  if (vendor(file))
    code = code
      .replace(
        /\bSQLITE_(?:PRIVATE|API|CDECL|STDCALL|SYSAPI|APICALL|CALLBACK|NOINLINE|NORETURN|DEPRECATED|EXPERIMENTAL|EXTERN|WSD|CORE)\b/g,
        mask,
      )
      .replace(/\bSQLITE_(?:NOINLINE|INLINE|SMALL_STACK|INT_TO_PTR|WSD)\s+(?=\w+\s+\w+\()/g, mask);
  if (file.endsWith('.cu'))
    code = code.replace(
      /\b(?:__launch_bounds__|__align__)\s*\([^)]*\)|\b(?:__global__|__device__|__shared__|__constant__|__forceinline__|__host__|__noinline__|__restrict__?|__inline__)\b|extern\s*"C"|<<<[^\n;]*?>>>/g,
      mask,
    );
  code = code.replace(
    /\b__declspec\s*\((?:[^()]|\([^()]*\))*\)|\b__attribute__\s*\(\([^()\n]*\)\)|\b(?:__stdcall|__cdecl|CUDAAPI|NVRTCAPI|WINAPI|NTAPI|CALLBACK|APIENTRY|WSAAPI|WINAPIV|NYA_TARGET|NYA_EXPORT|NYA_API|NYA_PUBLIC|NYA_VENDOR_API|NYA_TRAIN_API|FYODOR_API|FYODOR_EXPORT|NYA_CALL|NYA_INLINE|ORT_API_CALL|ROC_API|API|NYA_CUTLASS_API|NYA_CUTLASS_EXPORT|_Thread_local|EXPORT|SQLITE_EXTENSION_INIT1)\b/g,
    mask,
  );
  return { code, rows };
}
function identifier(n) {
  while (n) {
    if (
      [
        'identifier',
        'field_identifier',
        'type_identifier',
        'operator_name',
        'destructor_name',
        'qualified_identifier',
      ].includes(n.type)
    )
      return n.text;
    n =
      field(n, 'declarator') ||
      field(n, 'name') ||
      named(n).find((x) => !['type_qualifier', 'attribute_specifier'].includes(x.type));
  }
  return '';
}
function upper(a, pos, key = (x) => x) {
  let l = 0,
    r = a.length;
  while (l < r) {
    const m = (l + r) >> 1;
    if (key(a[m]) <= pos) l = m + 1;
    else r = m;
  }
  return l;
}
function captures(p, code, rows, isa, caps, out, index, internal, calls) {
  const decls = [],
    refs = [];
  let errors = 0,
    recovered = 0;
  for (const { node: n, name: k } of caps) {
    if (k === 'error') {
      errors++;
      continue;
    }
    if (k === 'call') {
      refs.push(n);
      continue;
    }
    const body = field(n, 'body');
    if (body?.type !== 'compound_statement') continue;
    let kind = k,
      name = identifier(field(n, 'declarator'));
    if (k === 'lambda')
      name =
        n.parent?.type === 'init_declarator'
          ? identifier(field(n.parent, 'declarator'))
          : 'λ @' + line(n) + ':' + (n.startPosition.column + 1);
    else if (
      !/^(?:\w+::)*(?:~?\w+|operator\s*\S+)$/.test(name) ||
      /^(while|if|for|switch|do|goto|__attribute__|decltype|typeof|return|assert)$/.test(name)
    )
      continue;
    if (cpp(p))
      for (let parent = n.parent; parent; parent = parent.parent) {
        if (
          ['class_specifier', 'struct_specifier', 'namespace_definition'].includes(parent.type) &&
          field(parent, 'name')
        ) {
          name = field(parent, 'name').text + '::' + name;
          if (parent.type !== 'namespace_definition' && k !== 'lambda') kind = 'method';
        }
      }
    if (p.endsWith('.cu')) {
      const prefix = rows.slice(line(n) - 1, line(body)).join('\n');
      if (prefix.includes('__global__')) kind = 'kernel';
      else if (prefix.includes('__device__')) kind = 'device';
    }
    decls.push({
      start: n.startIndex,
      body: body.startIndex,
      stop: body.endIndex,
      row: line(n),
      last: end(body),
      name,
      kind: isa || kind,
      local: /\bstatic\b/.test(code.slice(n.startIndex, body.startIndex)),
    });
  }
  if (errors || vendor(p)) {
    // Recover signatures missed when mutually exclusive branches contain unmatched braces.
    const safe = code.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/g, mask);
    const eol = Array.from(safe.matchAll(/\n/g), (m) => m.index + 1),
      existing = new Set(decls.map((d) => d.body));
    const sig =
      /^[ \t]*((?:[A-Za-z_]\w*(?:[ \t]+|[ \t]*\*+[ \t]*)){1,10})([A-Za-z_]\w*)[ \t]*\((?:[^;{}()"']|\((?:[^;{}()"']|\([^(){};]*\))*\))*\)\s*(?:const\s*)?\{/gm;
    for (const m of safe.matchAll(sig)) {
      const body = m.index + m[0].length - 1,
        name = m[2];
      if (
        existing.has(body) ||
        /^(?:case|new|return|if|else|for|while|do|switch|goto|typedef|structural)\b/.test(m[1]) ||
        /^(while|if|for|switch|do|goto|__attribute__)$/.test(name)
      )
        continue;
      if (
        decls.some(
          (d) => Math.abs(body - d.body) < 1200 && d.name.endsWith(name) && d.start <= body && body < d.stop,
        )
      )
        continue;
      let stop = safe.indexOf('\n}', body + 1);
      if (stop < 0) stop = safe.indexOf('}', body + 1) - 1;
      if (stop <= body) continue;
      decls.push({
        start: m.index,
        body,
        stop: stop + 2,
        row: upper(eol, m.index) + 1,
        last: upper(eol, stop + 2) + 1,
        name,
        kind: 'function',
        local: /\bstatic\b/.test(m[1]),
      });
      recovered++;
    }
  }
  if (errors)
    out.issues.push([
      p,
      'Syntax recovery at ' +
        errors +
        ' locations across preprocessor alternatives' +
        (recovered ? ' with ' + recovered + ' extra signatures recovered' : '') +
        '.',
    ]);
  decls.sort((a, b) => a.start - b.start);
  const offset = out.defs.length;
  for (const [i, d] of decls.entries()) {
    const next = decls[i + 1];
    if (!cpp(p) && next && d.stop > next.start) {
      const pos = code.lastIndexOf('}', next.start - 1);
      d.stop = pos > d.body ? pos + 1 : next.start;
      d.last = pos > d.body ? code.slice(0, pos).split('\n').length : Math.max(d.row, next.row - 1);
    }
    const j = out.defs.length;
    out.defs.push([p, d.row, d.last, d.name, d.kind]);
    cell(index, d.name.split('::').at(-1)).push(j);
    if (d.local) internal.add(j);
  }
  for (const n of refs) {
    const fn = field(n, 'function');
    if (!fn) continue;
    let f = ['template_function', 'template_method'].includes(fn.type) ? txt(field(fn, 'name')) : fn.text;
    if (f.length > 200) f = '…' + f.slice(-120);
    let j = upper(decls, n.startIndex, (d) => d.start) - 1;
    const exact = decls[j]?.start === n.startIndex;
    while (j >= 0 && !(decls[j].body <= n.startIndex && n.startIndex < decls[j].stop))
      j = cpp(p) ? j - 1 : -1;
    if (j < 0 && (exact || (p.endsWith('.h') && fn.type !== 'identifier'))) continue;
    const args = named(field(n, 'arguments')).map((a) => (a.endIndex - a.startIndex < 110 ? a.text : ''));
    calls.push([j < 0 ? p : j + offset, line(n), f.replace(/\s+/g, ''), args, isa]);
  }
}
export async function scan(files) {
  const out = graph(),
    index = new Map(),
    internal = new Set(),
    macros = new Map(),
    calls = new Map();
  const source = new Map(files.map((p) => [p, read(p)]));
  const simd = source.get('backend/core/cpu_kernels.c')?.split('#include "cpu_simd.inc"').slice(0, 2) ?? [];
  const q = '(function_definition) @function (call_expression) @call (ERROR) @error';
  const parsers = [await parser('c', q), await parser('cpp', q + ' (lambda_expression) @lambda')];
  for (const [file, src] of source) {
    const variants =
      file === 'backend/core/cpu_simd.inc' && simd.length === 2
        ? simd.map((v, i) => [
            new Map(Array.from(v.matchAll(/#define\s+(NYA_\w+)\s+(cpu_\w+)/g), (m) => m.slice(1))),
            i ? 'AVX-512' : 'AVX2',
          ])
        : [[null, '']];
    for (const [aliases, isa] of variants) {
      const { code, rows } = preprocess(
        file,
        src,
        cell(macros, file, () => new Set()),
        aliases,
      );
      parsers[+cpp(file)](code, (_, caps) =>
        captures(file, code, rows, isa, caps, out, index, internal, cell(calls, file)),
      );
    }
  }
  link(out, index, internal, macros, calls, source, simd);
  return out;
}

const stdlib = new Set(
  'abs labs llabs imaxabs div ldiv lldiv imaxdiv rand srand abs abort _Exit exit quick_exit atexit at_quick_exit system bsearch qsort getenv mbtowc mblen mbstowcs wcstombs wctomb atof atoi atol atoll strtod strtof strtold strtol strtoll strtoul strtoull malloc calloc realloc free aligned_alloc memset memcpy memmove memcmp memchr memccpy strcat strncat strcpy strncpy strlen strcmp strncmp strdup strndup strtok strftime strcspn strerror strspn strstr strpbrk strchr strrchr strcoll strxfrm wcscpy wcslen wcscmp wcsncmp wcschr wcsrchr wcsstr wmemcpy wcstol wcstoul wmemset wcscat signal raise va_end va_copy va_arg va_start assert setjmp longjmp clock time clock_gettime gmtime localtime ctime asctime mktime difftime timespec_get setlocale printf fprintf dprintf fputs fputc putc putchar puts perror sprintf snprintf vsnprintf vprintf vfprintf vsprintf swprintf wprintf fwprintf scanf sscanf fscanf vsscanf vfscanf vswprintf putwc fputwc fputws getc getchar ungetc fgetc fgets fread fseek ftell rewind feof ferror clearerr fwrite fclose fopen freopen fflush fgetpos fsetpos rename remove tmpfile tmpnam setbuf setvbuf isalnum isalpha isascii isblank iscntrl isdigit isgraph islower isprint ispunct isspace isupper isxdigit tolower toupper iswspace iswalpha iswdigit towlower towupper thrd_create thrd_join thrd_sleep thrd_yield mtx_lock mtx_unlock cnd_wait cnd_signal'.split(
    ' ',
  ),
);
const posix = new Set(
  'execv confstr fstatfs statfs strerror_r strlcpy strlcat futimes utimes random ftruncate ftruncate64 truncate fstat fstat64 lstat stat stat64 getpid getppid getuid getgid geteuid getegid getpagesize statvfs fstatvfs fsync fdatasync mkdir rmdir symlink link unlink rename close open read readlink write pread pwrite pread64 pwrite64 lseek lseek64 lockf flock fcntl sysconf pathconf sysctl sysctlbyname getcwd chdir realpath setenv unsetenv getenv mktemp mkstemp snprintf asprintf vasprintf getenv strchrnul strcasecmp strncasecmp strdup strndup strtok_r localtime_r gmtime_r gettimeofday utime sleep usleep nanosleep poll select system fork vfork execl execvp wait waitpid pipe fileno fdopen fseeko ftello dup dup2 ioctl isatty mmap mmap64 munmap madvise mlock munlock msync getrusage getrlimit access chmod fchmod fchown fchownat umask opendir readdir closedir dlopen dlsym dlclose dlerror signal sigaction kill tcgetattr tcsetattr uname socket bind listen accept connect recv recvfrom send sendto shutdown closesocket setsockopt getsockopt getsockname htonl htons ntohl ntohs inet_pton inet_ntop inet_addr getaddrinfo freeaddrinfo gai_strerror gethostname clock_gettime sched_yield _NSGetExecutablePath'.split(
    ' ',
  ),
);
const cppmembers = new Set(
  'get find_first_not_of get_future set_value clear data begin end c_str empty size reserve push_back emplace_back pop_back front back resize reset release erase append substr find find_first_of find_last_of insert what operator[] wait count compare swap at str assign capacity length detach join load store exchange future wait_for valid write read close seekg good tellg open flush is_open'.split(
    ' ',
  ),
);
const casts = new Set(
  'void short int long double float signed unsigned char bool size_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t llama_pos uintptr_t reinterpret_cast static_cast dynamic_cast const_cast sizeof alignof __alignof__ decltype typeof __typeof__ _Alignof _Alignas __attribute__ __declspec return while for if switch'.split(
    ' ',
  ),
);
const pointer_names = new Set(
  'visit inject function error_callback mallocProc freeProc scan query task reader op installed live get_api_base get_device init shutdown_nvml count info entry provider fn callback call cb handler destructor access_fn end_fn parse_fn get_function reserve release writer dot decode transpose runner compare xNext xCallback xOpen xCreate xDestroy xDel xFree xClose xFinal xFunc xStep xMalloc xRealloc xSync xFilter xUpdate xColumn xRowid xFindFunction xRename xDisconnect xBestIndex xBegin xCommit xRollback xRelease xSavepoint xRollbackTo'.split(
    ' ',
  ),
);
const math =
  /^(?:pow|sin|cos|tan|sinh|cosh|tanh|atan|acos|asin|asinh|acosh|atanh|atan2|exp|exp2|expm1|log|logb|log1p|log2|log10|fmod|modf|fabs|sqrt|cbrt|hypot|fma|ldexp|frexp|scalbn|floor|ceil|trunc|round|lround|llround|rint|lrint|llrint|nearbyint|fmax|fmin|fdim|erf|erfc|tgamma|lgamma|copysign|signbit|isfinite|isinf|isnan|isnormal|fpclassify|nextafter|nexttoward|remainder|remquo|nan)[fl]?$/;
const callbacks = {
  qsort: [3],
  bsearch: [4],
  signal: [1],
  _beginthreadex: [2],
  pthread_create: [2],
  atexit: [0],
  thrd_create: [1],
  g_timeout_add: [1],
  g_idle_add: [0],
  g_thread_new: [1],
  g_main_context_invoke: [1],
  g_task_new: [2],
  g_task_run_in_thread: [1],
  sqlite3_exec: [2],
  sqlite3_busy_handler: [1],
  sqlite3_progress_handler: [2],
  sqlite3_set_authorizer: [1],
  sqlite3_create_function: [5, 6, 7],
  sqlite3_create_function_v2: [5, 6, 7, 8],
  sqlite3_trace_v2: [2],
  SetConsoleCtrlHandler: [0],
  CreateThread: [2],
  llama_log_set: [0],
  ggml_log_set: [0],
  mlx_set_error_handler: [0],
  'std::async': [0, 1],
  'std::sort': [2],
  call_once: [1],
  sqlite3_auto_extension: [0],
  sqlite3_wal_hook: [1],
};

const packages = [
  [/^cublas/, 'cuBLAS'],
  [/^nvrtc/, 'NVRTC'],
  [/^nvml/, 'NVML'],
  [/^cu[A-Z]/, 'CUDA Driver'],
  [/^cuda/, 'CUDA Runtime'],
  [/^hip/, 'HIP'],
  [/^rocblas/, 'rocBLAS'],
  [/^mlx_/, 'MLX'],
  [/^Ort/, 'ONNX Runtime'],
  [/^(nya_cutlass_|cutlass::)/, 'CUTLASS'],
  [/^(llama_|fyodor_cpu_)/, 'llama.cpp'],
  [/^ggml_/, 'GGML'],
  [/^mtmd_/, 'MTMD'],
  [/^sqlite3_/, 'SQLite'],
  [/^gtk_/, 'GTK'],
  [/^gdk_/, 'GDK'],
  [/^g_(signal|object|type)_/, 'GObject'],
  [/^g_(application|file|subprocess|task|cancellable)_/, 'GIO'],
  [/^g_/, 'GLib'],
  [/^vk[A-Z]/, 'Vulkan'],
];
const api = (f) => packages.find(([pattern]) => pattern.test(f))?.[1];
function classify(p, f) {
  const pkg = api(f);
  if (pkg) return pkg;
  if (
    f.startsWith('std::') ||
    (cpp(p) && /^(string|runtime_error|make_unique|make_shared|vector|unique_ptr|move|max|min)$/.test(f))
  )
    return 'C++ standard library';
  if (/^(_mm|__cpuid|_Interlocked|_xgetbv|__rdtsc)/.test(f)) return 'x86 intrinsics';
  if (p.endsWith('.cu') && /^(__|atomic|make_float|make_uint|rsqrt)/.test(f)) return 'CUDA intrinsics';
  if (/^(__builtin_|_byteswap_|__umulh|_ReadWriteBarrier|__sync_synchronize)/.test(f))
    return 'Compiler intrinsics';
  if (stdlib.has(f) || math.test(f) || f.startsWith('atomic_')) return 'C standard library';
  if (/^(u|ubrk|ucol|uregex|icu)_/.test(f)) return 'ICU';
  if (f.startsWith('Tcl_')) return 'Tcl';
  if (
    /^(MemoryBarrier|MoveFileW|QueryPerformanceCounter|RaiseException|_beginthreadex|_endthreadex|localtime_s|IDXGI|ioctlsocket|GetProcAddress)/.test(
      f,
    )
  )
    return 'Windows API';
  if (posix.has(f) || /^(pthread|sem|posix)_/.test(f)) return 'POSIX';
  if (
    vendor(p) &&
    !/^(Get|Set|Read|Write|Close|Open|Interlocked|Flush|Create|Lock|Load|Free|Find|Release|Wait|WideChar|MultiByte|Map|Unlock|Output|Format|Heap|FileTime|Local|Sleep|Delete|Unmap|Initialize|Leave|Enter|TryEnter|System|Terminate|Virtual|_w|_str|__|_s|_mk|_f|_v|_get)/.test(
      f,
    )
  )
    return;
  if (
    /^(?:[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*|_[a-z]\w*)$/.test(f) &&
    !/^(SQL|Expr|Is|Table|Vdbe|Db|Mem|OP_|Array|Fts|Bt|Token|YY|Bit|Parse|Pager|Has|Reg|Trace|Lang|Key|String|BMS|IdList|ROW|Byte|SetFlag|If|Where|Select|Name|COL|Col|Row|Cte|Opt|Thread|From|Reset|SetProperty|Index|Min|Max|Always|Never|Walker|TF_|FuncDef|Upsert)/.test(
      f,
    )
  )
    return 'Windows API';
}
const unquote = (s) => s?.trim().match(/^"([\w:.]+)"$/)?.[1];
const key = (s) => {
  const f = s
    .trim()
    .replace(/^&+/, '')
    .replace(/\[[^\[\]]*\]/g, '');
  if (/->(sgemm|batched)$/.test(f)) return 'blas.' + f.split('->').at(-1);
  if (f.endsWith('->gemm') && !f.includes('cutlass')) return 'q->gemm';
  return /->|\./.test(f)
    ? (f.includes('cutlass.') ? 'cutlass.' : f.includes('blas.') ? 'blas.' : '->') + f.split(/->|\./).at(-1)
    : f;
};
const family = (p) => (/^(CUDA|rocm|mlx)\//.test(p) ? p.split('/')[0] : p);
const dynamic = /^(DRIVER|COMPILER|HIP|BLAS|MLX|NYA_OFFLOAD_API)$/;
function loader(f, args) {
  const sym = unquote(args[1]);
  if (dynamic.test(f) && sym) return [(sym.startsWith('cublas') ? 'blas.' : '->') + args[0], sym];
  if (['nya_cuda_symbol', 'nya_vendor_symbol'].includes(f) && sym && args[2]) return [key(args[2]), sym];
  if (['GetProcAddress', 'dlsym'].includes(f) && sym) return [null, sym];
  if (f === 'LOAD' && args[0]?.startsWith('cu')) return ['api_' + args[0], args[0]];
}
function link({ defs, add }, index, internal, macros, calls, source, simd) {
  const reach = new Map(),
    byName = new Map(),
    aliases = new Map(),
    syscalls = new Map();
  const ids = (name) => index.get(name) || [];
  const sql = 'backend/vendor/sqlite/sqlite3.c';
  for (const p of source.keys()) {
    reach.set(p, new Set());
    cell(byName, path.basename(p)).push(p);
  }
  for (const [p, s] of source) {
    for (const [, inc] of s.matchAll(/^\s*#\s*include\s*[<"]([^">]+)[>"]/gm)) {
      const dest = path.join(path.dirname(p), inc);
      if (source.has(dest)) reach.get(p).add(dest);
      else {
        const choices = byName.get(path.basename(inc))?.filter((x) => !archived(x));
        if (choices?.length === 1) reach.get(p).add(choices[0]);
      }
    }
    const names = new Map();
    for (const [, a, b] of s.matchAll(/^\s*#\s*define\s+([a-z]\w*)[ \t]+([A-Za-z_]\w*)\s*$/gm))
      if (index.has(b) || stdlib.has(b)) names.set(a, b);
    aliases.set(p, names);
  }
  for (const deps of reach.values()) for (const p of deps) for (const inc of reach.get(p)) deps.add(inc);
  for (const [p, deps] of reach)
    if (!archived(p) && /\.(cpp|c)$/.test(p))
      for (const inc of deps) {
        if (inc.endsWith('.inc') || inc === 'backend/core/train_entry.h') {
          reach.get(inc).add(p);
          for (const other of deps) reach.get(inc).add(other);
        }
      }
  function candidates(p, name) {
    const matches = ids(name);
    let hits = matches.filter((j) => defs[j][0] === p);
    if (!hits.length) hits = matches.filter((j) => reach.get(p).has(defs[j][0]));
    if (hits.length || vendor(p)) return hits;
    if (archived(p)) hits = matches.filter((j) => path.dirname(p) === path.dirname(defs[j][0]));
    if (hits.length) return hits;
    return matches.filter((j) => {
      const other = defs[j][0];
      if (archived(other)) return false;
      if (vendor(other)) return name.startsWith('sqlite3_');
      if (test(other) && (!test(p) || path.basename(other).startsWith('mock_'))) return false;
      if (internal.has(j) && !test(p) && !p.endsWith('.cu') && !/\.(h|inc)$/.test(other)) return false;
      return p.endsWith('.cu') === other.endsWith('.cu') || other.endsWith('.h');
    });
  }
  const dispatch = new Map(),
    apis = new Map(),
    kernels = new Map();
  function put(map, k, v) {
    cell(map, k, () => new Set()).add(v);
  }
  const fields = (file) =>
    Array.from((source.get(file) || '').matchAll(/\(\s*\*\s*(\w+)\s*\)\s*\(/g), (m) => m[1]);
  const train = fields('backend/core/training_device_backend.h'),
    backend = fields('backend/include/compute_backend.h');
  for (const [p, s] of source) {
    if (archived(p) || vendor(p)) continue;
    for (const [, type, body] of s.matchAll(
      /static\s+const\s+nya_(train_device_interface|backend_interface)\s+api\s*=\s*\{([^{}]+)\}/g,
    )) {
      const isTrain = type.startsWith('train');
      const vtable = isTrain ? 'backend/core/training_device.c' : 'backend/core/compute.c';
      const linkField = (field, name) => {
        for (const j of ids(name))
          if (defs[j][0] === p || reach.get(p).has(defs[j][0])) put(dispatch, vtable + '/' + field, j);
      };
      if (/\.\s*\w+\s*=/.test(body))
        for (const [, a, b] of body.matchAll(/\.(\w+)\s*=\s*(\w+)/g)) linkField(a, b);
      else
        body
          .split(',')
          .slice(isTrain ? 0 : 3)
          .forEach((n, i) => linkField((isTrain ? train : backend)[i], n.trim()));
      if (!isTrain) {
        for (const [, a, b] of s.matchAll(/^#define\s+(NYA_\w+)\s+(\w+)/gm))
          if (body.includes(a)) linkField('attention_f32', b);
        linkField('factory', 'nya_' + path.parse(p).name.replace('_backend', '') + '_backend');
      }
    }
    for (const [, , f, args] of calls.get(p)) {
      const load = loader(f, args);
      if (load?.[0]) put(apis, family(p) + '/' + load[0], load[1]);
      if (f.endsWith('->function_get') && unquote(args[2]) && args[0].includes('->'))
        put(kernels, key(args[0]), unquote(args[2]));
    }
  }
  put(apis, 'backend/core/execution.c/get_api_base', 'OrtGetApiBase');
  put(apis, 'integration/llama/parity_driver.cpp/read', 'fyodor_cpu_four_calls');
  for (const [n, prefix] of Object.entries({
    dot: 'dot',
    gemm: 'gemm',
    gemm_large: 'gemm64',
    forward: 'train_forward',
    dx: 'train_dx',
    expand: 'expand',
    expand_transposed: 'expand_t',
  })) {
    for (const t of [0, 1, 2, 8, 12, 14, 30]) {
      const sym = 'nya_' + prefix + '_' + t;
      if (index.has(sym)) put(kernels, '->' + n, sym);
    }
  }
  const sqlText = source.get(sql) || '';
  for (const m of sqlText.matchAll(/^#define\s+(os\w+)\s+\(\(/gm)) {
    const sym = Array.from(
      sqlText.slice(Math.max(0, m.index - 650), m.index).matchAll(/\{\s*"(\w+)"\s*,/g),
    ).at(-1)?.[1];
    if (sym?.toLowerCase() === m[1].slice(2).toLowerCase()) syscalls.set(m[1], sym);
  }
  const intrinsics = simd.map(
    (s) => new Map(Array.from(s.matchAll(/^#define\s+(\w+)\([^\n)]*\)\s*([^\n]+)/gm), (m) => m.slice(1))),
  );

  for (const [p, records] of calls) {
    const own = new Set(macros.get(p));
    for (const inc of reach.get(p)) for (const name of macros.get(inc)) own.add(name);
    if (vendor(p)) for (const name of macros.get(sql) ?? []) own.add(name);
    for (const [owner, row, raw, args, isa] of records) {
      const ref = (j, k = 'call') => add(owner, j, row, !vendor(p) && vendor(defs[j][0]) ? 'external' : k);
      const ambiguous = (s) => add(owner, ['Ambiguous', s], row, 'ambiguous');
      function local(n, k = 'call') {
        const hits = candidates(p, n);
        if (!hits.length) return false;
        if (hits.length === 1) ref(hits[0], k);
        else if (hits.length <= 8 && hits.every((j) => defs[j][0] === defs[hits[0]][0]))
          for (const j of hits) ref(j, 'dispatch');
        else ambiguous(n);
        return true;
      }
      function ext(pkg, name = f, kind = 'external') {
        const target = [pkg, name];
        add(owner, target, row, kind);
        if (!Object.hasOwn(callbacks, name)) return;
        for (const i of callbacks[name]) {
          if (i >= args.length) continue;
          const cb = args[i].trim().match(/^(?:\([^)]*\))?\s*&?([A-Za-z_]\w*)$/)?.[1];
          if (!cb) {
            if (name === 'std::async' || name === 'llama_log_set')
              defs.forEach(([file, start, , , kind], j) => {
                if (file === p && start === row && kind === 'lambda') add(target, j, row, 'callback');
              });
            continue;
          }
          for (const j of candidates(p, cb)) {
            const [file, start] = defs[j];
            if (
              file === 'backend/core/thread.c' &&
              ((name === '_beginthreadex' && start > 150) || (name === 'pthread_create' && start < 150))
            )
              continue;
            if (!vendor(file) || vendor(p)) add(target, j, row, 'callback', p);
          }
        }
      }
      function kernel(sym) {
        const hits = ids(sym).filter((j) => defs[j][4] === 'kernel' && !archived(defs[j][0]));
        if (hits.length === 1) ref(hits[0], 'dispatch');
        else if (hits.length > 1) ambiguous(sym);
        else if (sym.startsWith('nya_')) add(owner, ['Unresolved', sym], row, 'unresolved');
      }
      function loaded(sym, isLoad) {
        if (/^(nya_cutlass_|nya_mock_|fyodor_cpu_)/.test(sym) && ids(sym).length === 1)
          ref(ids(sym)[0], 'dispatch');
        else if (!isLoad || api(sym))
          ext(api(sym) || 'Dynamic library', sym, isLoad ? 'dispatch' : 'external');
      }
      let f = index.has(raw) ? raw : (aliases.get(p).get(raw) ?? raw);
      // GTK signal handlers may be passed directly or through a button helper.
      if (f === 'G_CALLBACK' && args[0]) {
        local(args[0].trim(), 'callback');
        continue;
      }
      if (vendor(p) && syscalls.has(f)) {
        const sym = syscalls.get(f);
        ext(classify(p, sym) || (/^[A-Z]/.test(sym) ? 'Windows API' : 'POSIX'), sym, 'dispatch');
        continue;
      }
      if (
        !f ||
        casts.has(f) ||
        /^(NULL|true|false|auto|static|do|case|default|static_assert|_Static_assert)$/.test(f) ||
        /^"?[A-Z_]+="\w+/.test(f)
      )
        continue;
      if (f.startsWith('(') && f.endsWith(')')) {
        if (/^\([\w ]+\)$/.test(f)) continue;
        if (f.includes('?')) {
          const hits = (f.match(/\bfyodor_store\w+/g) || []).filter((n) => index.has(n));
          if (hits.length) {
            for (const n of hits) local(n, 'dispatch');
            continue;
          }
        }
        f = f.match(/\(\*\s*(\w+)\)$/)?.[1] ?? f;
      }
      const builtin = isa && intrinsics[isa === 'AVX2' ? 0 : 1]?.get(f);
      if (builtin) {
        for (const [, sym] of builtin.matchAll(/\b(_mm\w+)\s*\(/g)) ext('x86 intrinsics', sym);
        continue;
      }
      if (/^__imp_(cos|sin)$/.test(f)) {
        ext('C standard library', f.slice(6));
        continue;
      }
      if (p.startsWith('CUDA/cutlass/') && /^op(\.|$)/.test(f)) {
        ext('CUTLASS', 'Gemm::' + (f.split('.')[1] || 'operator()'));
        continue;
      }
      if (f === 'CALL' && args[0]?.startsWith('cu') && p === 'CUDA/bandwidth_probe.c') {
        ext('CUDA Driver', args[0]);
        continue;
      }
      if (!vendor(p) && !archived(p)) {
        const bound = loader(f, args);
        if (bound) {
          loaded(bound[1], true);
          if (f === 'LOAD') continue;
          if (dynamic.test(f)) {
            local(p.startsWith('CUDA/') ? 'nya_cuda_symbol' : 'nya_vendor_symbol');
            continue;
          }
        }
        if (f.endsWith('->function_get') && unquote(args[2])) kernel(unquote(args[2]));
        if (p.startsWith('CUDA/') && ['plan_launch', 'nya_ct_launch', 'nya_ct_dispatch'].includes(f)) {
          for (const field of args[1]?.match(/->\w+/g) ?? [])
            for (const sym of kernels.get(field) ?? []) {
              if (sym.startsWith('nya_train_') === p.includes('training')) kernel(sym);
            }
        }
        const syms = apis.get(family(p) + '/' + key(f));
        if (syms) {
          for (const sym of syms) loaded(sym, false);
          continue;
        }
        if (p === 'backend/core/execution.c' && /^(nya_ort_api|api_base)->/.test(f)) {
          ext('ONNX Runtime', f.split('->').at(-1));
          continue;
        }
        const methods = dispatch.get(p + '/' + f.split(/->|\./).at(-1));
        if (methods && (f.includes('->') || f.endsWith('.factory'))) {
          for (const j of methods) ref(j, 'dispatch');
          continue;
        }
      }
      if (/->|\./.test(f)) {
        const method = f.split(/->|\./).at(-1);
        if (cpp(p) && cppmembers.has(method)) {
          ext('C++ standard library', 'std::' + method);
          continue;
        }
        if (cpp(p) && local(method)) continue;
        const short =
          f.includes('(') || f.length > 90 ? (f.match(/(?:->|\.)(\w+)$/)?.[1] ?? 'function pointer') : f;
        add(owner, ['Indirect', short], row, 'indirect');
        continue;
      }
      if ((index.has(f) && local(f)) || own.has(f)) continue;
      if (f.startsWith('std::')) {
        ext('C++ standard library', f.split('<')[0]);
        continue;
      }
      if (!/[a-z]/.test(f) || /^(FY_REPEAT|NYA_)/.test(f) || !/^\w+(?:::\w+)*$/.test(f)) continue;
      if (f.startsWith('api_cu') && p.startsWith('CUDA/')) f = f.slice(4);
      const pkg = vendor(p) && f.startsWith('sqlite3') ? null : classify(p, f);
      if (pkg) ext(pkg);
      else if (pointer_names.has(f) || (vendor(p) && /^x[A-Z]/.test(f)))
        add(owner, ['Indirect', f], row, 'indirect');
      else add(owner, ['Unresolved', f], row, 'unresolved');
    }
  }
}
