const { getDefaultConfig, mergeConfig } = require('@react-native/metro-config');
const exclusionList = require('metro-config/src/defaults/exclusionList');
const path = require('path');
const pak = require('../package.json');

const root = path.resolve(__dirname, '..');

// Setting projectRoot to the monorepo root ensures that `models/*.onnx` (which
// live at root level) are INSIDE the project root. This is critical for release
// builds: Metro's `--assets-dest` only copies assets that are within
// projectRoot, so models outside it silently disappear from the .app bundle.
//
// With projectRoot = root:
//   - assets at  root/models/*.onnx  → asset path "models/age.onnx" (clean)
//   - entry file: root/index.js      → re-exports example/index.js
//   - node_modules: resolved from file's location up to root as usual
const defaultConfig = getDefaultConfig(root);

// Shared peer deps that must resolve from THIS app's node_modules (not the
// library's node_modules) to prevent duplicate-React "invalid hook call" bugs.
const sharedModules = [
  ...new Set(['react', 'react-native', ...Object.keys(pak.peerDependencies || {})]),
];

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const config = {
  projectRoot: root,
  // Watch the example directory explicitly (projectRoot watches root already,
  // but Metro needs to know about example/ as a secondary source root).
  watchFolders: [__dirname],
  resolver: {
    // Bundle .onnx model files as Metro assets.
    assetExts: [...(defaultConfig.resolver.assetExts ?? []), 'onnx'],
    // Prevent the library's root node_modules from shadowing example's.
    blockList: exclusionList(
      sharedModules.map(
        (m) =>
          new RegExp(`^${escapeRegExp(path.join(root, 'node_modules', m))}\\/.*$`),
      ),
    ),
    // Always use the example app's node_modules for shared deps.
    extraNodeModules: sharedModules.reduce((acc, name) => {
      acc[name] = path.join(__dirname, 'node_modules', name);
      return acc;
    }, {}),
  },
};

module.exports = mergeConfig(defaultConfig, config);
