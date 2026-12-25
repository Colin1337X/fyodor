// Build the packaged CPU and optional CUDA companions from the same reviewed patch as the
// four-model integration. Neither a checkout nor a local SDK is embedded.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync, copyFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { probeCuda } from './taffy_cuda.mjs';

const { values } = parseArgs({ options: {
  gpu: { type: 'string', default: 'auto' }, probe: { type: 'boolean' },
  output: { type: 'string' }, jobs: { type: 'string', default: '2' }, portable: { type: 'boolean' },
} });
const cuda = probeCuda(values.gpu);
if (values.probe) {
  console.log(JSON.stringify(cuda));
  process.exit(0);
}
if (values.gpu === 'cuda' && !cuda.enabled) throw Error(cuda.reason);
console.log('Taffy:', cuda.reason);
if (!values.output || !/^[1-9][0-9]?$/.test(values.jobs)) {
  throw Error('Usage: node integration/llama/build_taffy.mjs --output DIR [--jobs N] [--portable] [--gpu auto|cpu|cuda]');
}
const output = resolve(values.output);
const tools = import.meta.dirname;
const decode = resolve(tools, '../../backend/decode');
const manifest = JSON.parse(readFileSync(join(tools, 'manifest.json'), 'utf8'));
const revision = '0c4e8c850d34eaa7e6db4760ed764a3ade667f28';
const sha256 = '264c8b3ddd9af1faf55fd02141b9df6c9b9fd2a7548faf319a76a83733a8676d';
const url = 'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/' + revision;
const hash = data => createHash('sha256').update(data).digest('hex');
const patch = readFileSync(join(tools, 'fyodor.patch'), 'utf8').replaceAll('\r\n', '\n');
if (manifest.base !== revision || hash(patch) !== manifest.fork_patch_sha256) {
  throw Error('The Taffy source revision or patch differs from the pinned integration.');
}
const windows = process.platform === 'win32';
const library = { win32: 'taffy.dll', linux: 'libtaffy.so', darwin: 'libtaffy.dylib' }[process.platform];
if (!library) throw Error('Unsupported Taffy platform.');
// Avoid silently retaining a previous accelerator build when reusing a directory.
if (existsSync(output)) {
  const files = new Set([library,'LICENSE.txt']);
  if (cuda.enabled) {
    files.add(windows ? 'taffy-cuda.dll' : 'libtaffy-cuda.so');
    for (const dll of Object.keys(cuda.runtime)) files.add(dll);
  }
  if (readdirSync(output,{withFileTypes:true}).some(f=>!f.isFile() || !files.has(f.name))) {
    throw Error('Use a clean Taffy output folder. Existing files differ from the selected runtime.');
  }
}
const work = mkdtempSync(join(tmpdir(), 'taffy-'));
const source = join(work, 'llama.cpp-' + revision);
const cudaLibrary = windows ? 'taffy-cuda.dll' : 'libtaffy-cuda.so';
const env = { ...process.env, GIT_CEILING_DIRECTORIES: work };
// Never let a parent checkout or a repository hook redirect git apply.
for (const name of ['GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE']) delete env[name];
function run(cwd, program, ...args) {
  execFileSync(program, args, { cwd, env, stdio: 'inherit', windowsHide: true });
}

try {
  const archive = join(work, 'source.tar.gz');
  if (env.FYODOR_TAFFY_ARCHIVE) {
    copyFileSync(resolve(env.FYODOR_TAFFY_ARCHIVE), archive);
  } else {
    console.log('Downloading pinned llama.cpp sources for Taffy…');
    writeFileSync(join(work, 'fetch.cmake'), `
      file(DOWNLOAD "${url}" "source.tar.gz" EXPECTED_HASH SHA256=${sha256}
           TLS_VERIFY ON TIMEOUT 600 INACTIVITY_TIMEOUT 90)
    `);
    run(work, 'cmake', '-P', 'fetch.cmake');
  }
  if (hash(readFileSync(archive)) !== sha256) throw Error('Taffy source archive SHA-256 mismatch.');
  run(work, 'cmake', '-E', 'tar', 'xzf', archive);
  const patchFile = join(work, 'fyodor.patch');
  writeFileSync(patchFile, patch);
  run(source, 'git', '-c', 'core.autocrlf=false', 'apply', '--check', patchFile);
  run(source, 'git', '-c', 'core.autocrlf=false', 'apply', patchFile);

  // Compile GGML and fyodor-decode as private static libraries. Enable the
  // shared-library export annotations only for the patched llama target.
  const config = join(source, 'src', 'CMakeLists.txt');
  writeFileSync(config, 'set(BUILD_SHARED_LIBS ON)\n' + readFileSync(config, 'utf8') + `
    if(GGML_CUDA)
      if(NOT TARGET ggml-cuda)
        message(FATAL_ERROR "The selected CUDA toolkit could not build GGML CUDA")
      endif()
      set_target_properties(llama PROPERTIES OUTPUT_NAME taffy-cuda)
    else()
      set_target_properties(llama PROPERTIES OUTPUT_NAME taffy)
    endif()
    set_property(TARGET llama PROPERTY VERSION)
    set_property(TARGET llama PROPERTY SOVERSION)
    if(MINGW)
      set_target_properties(llama PROPERTIES PREFIX "")
      target_link_options(llama PRIVATE -static -static-libgcc -static-libstdc++ -s -Wl,--no-insert-timestamp)
    endif()
  `);
  // GGML_NATIVE=OFF alone defaults to AVX2 on x64. Also turn off explicit
  // instruction-set options for portable builds used on older Intel PCs.
  const flags = values.portable ? ['SSE42', 'AVX', 'AVX2', 'FMA', 'F16C', 'BMI2'].map(name => '-DGGML_' + name + '=OFF') : [];
  function compile(gpu) {
    const build = join(work, gpu ? 'cuda' : 'cpu');
    const options = gpu ? [
      '-DGGML_CUDA=ON', '-DGGML_CUDA_NCCL=OFF', '-DGGML_CUDA_FA=ON', '-DGGML_CUDA_FA_ALL_QUANTS=OFF',
      '-DCUDAToolkit_ROOT:PATH=' + cuda.root, '-DCMAKE_CUDA_COMPILER:FILEPATH=' + cuda.nvcc,
      '-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared',
      '-DCMAKE_CUDA_ARCHITECTURES=' + cuda.arch + '-real',
    ] : ['-DGGML_CUDA=OFF'];
    if (windows) {
      if (gpu) {
        options.push('-G','Ninja','-DCMAKE_C_COMPILER=cl.exe','-DCMAKE_CXX_COMPILER=cl.exe');
      } else {
        // In a Visual Studio developer shell CMake can select cl.exe even
        // with MinGW Makefiles. The CPU intrinsics require the GNU toolchain.
        options.push('-G','MinGW Makefiles','-DCMAKE_C_COMPILER=gcc.exe','-DCMAKE_CXX_COMPILER=g++.exe');
      }
    }
    if (gpu && !windows) {
      options.push('-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON', '-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON',
        '-DCMAKE_INSTALL_RPATH=' + join(cuda.root,'lib64'));
    }
    run(work, 'cmake', '-S', source, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
      '-DNYA_C_STANDARD=17', '-DCMAKE_POSITION_INDEPENDENT_CODE=ON', '-DBUILD_SHARED_LIBS=OFF',
      // This is an archive, not a clone. Pin build metadata even if a parent
      // directory happens to be a separate Git checkout.
      '-DGIT_EXE=OFF', '-DGIT_EXECUTABLE=OFF', '-DCMAKE_DISABLE_FIND_PACKAGE_Git=ON',
      '-DLLAMA_BUILD_COMMIT=' + revision, '-DLLAMA_BUILD_NUMBER=0',
      '-DLLAMA_BUILD_COMMON=OFF', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_TOOLS=OFF',
      '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=OFF',
      '-DGGML_OPENMP=OFF', '-DGGML_CCACHE=OFF', '-DGGML_BLAS=OFF', '-DGGML_METAL=OFF',
      '-DGGML_ACCELERATE=OFF', '-DGGML_NATIVE=' + (values.portable ? 'OFF' : 'ON'),
      '-DLLAMA_FYODOR_DECODE=' + decode, ...flags, ...options);
    run(work, 'cmake', '--build', build, '--config', 'Release', '--parallel', values.jobs, '--target', 'llama');
    return join(build,'bin',gpu ? cudaLibrary : library);
  }
  const accelerated = cuda.enabled && compile(true);
  const cpu = compile(false);

  const sgemmNotice = readFileSync(join(source, 'ggml/src/ggml-cpu/llamafile/sgemm.cpp'), 'utf8')
    .split(/\r?\n\r?\n/, 1)[0].replace(/^\/\/ ?/gm, '');
  const notice = [
    'Taffy companion for Fyodor',
    'Based on https://github.com/ggml-org/llama.cpp/tree/' + revision,
    'Fyodor patch SHA-256 ' + manifest.fork_patch_sha256,
    'GGML CPU ops include MIT-licensed work. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.',
    '', readFileSync(join(source, 'LICENSE'), 'utf8').trim(),
    '', 'llamafile SGEMM', '', sgemmNotice,
    '', 'Fyodor modifications and decode library', '', readFileSync(resolve(tools, '../../LICENSE'), 'utf8').trim(), '',
  ].join('\n');
  mkdirSync(output, { recursive: true });
  copyFileSync(cpu, join(output, library));
  if (accelerated) {
    for (const [dll,path] of Object.entries(cuda.runtime)) copyFileSync(path,join(output,dll));
    copyFileSync(accelerated,join(output,cudaLibrary));
    console.log('Built Taffy CUDA split companion:',join(output,cudaLibrary));
  }
  writeFileSync(join(output, 'LICENSE.txt'), notice);
  console.log('Built Taffy CPU companion:', join(output, library));
} finally {
  rmSync(work, { recursive: true, force: true, maxRetries: 3 });
}
