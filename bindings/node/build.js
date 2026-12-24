// Builds the addon with CMake (3.20 or later) and a C++20 compiler: node build.js
// HNSW_LITE_SOURCE_DIR: the library's sources (by default, the repository this package is in).
// NODE_INCLUDE_DIR: the directory of node_api.h (by default, beside this node).
'use strict';
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

if (process.platform === 'win32') {
  console.error('hnsw-lite: the Node.js binding builds on Linux and macOS; on Windows, use WSL.');
  process.exit(1);
}
const source = path.resolve(process.env.HNSW_LITE_SOURCE_DIR || path.join(__dirname, '..', '..'));
if (!fs.existsSync(path.join(source, 'include', 'hnsw_lite_c.h'))) {
  console.error(`hnsw-lite's sources are not in ${source}: set HNSW_LITE_SOURCE_DIR to a checkout of https://github.com/praknig/hnsw_lite`);
  process.exit(1);
}
const include = [process.env.NODE_INCLUDE_DIR, path.join(path.dirname(fs.realpathSync(process.execPath)), '..', 'include', 'node'), '/usr/include/node', '/usr/include/nodejs/src'].find(
  (dir) => dir && fs.existsSync(path.join(dir, 'node_api.h')),
);
if (!include) {
  console.error('node_api.h was not found: install the development files of Node.js (such as libnode-dev), or set NODE_INCLUDE_DIR');
  process.exit(1);
}
const build = path.join(__dirname, 'build');
const run = (...args) => execFileSync('cmake', args, { stdio: 'inherit' });
run('-S', __dirname, '-B', build, '-DCMAKE_BUILD_TYPE=Release', `-DHNSW_LITE_SOURCE_DIR=${source}`, `-DNODE_INCLUDE_DIR=${include}`);
run('--build', build, '--config', 'Release', '--target', 'addon', '--parallel', String(os.availableParallelism()));
