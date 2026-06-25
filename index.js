/**
 * Monorepo root entry point.
 *
 * Metro's projectRoot is set to this directory so that `models/` assets are
 * within the project root and reliably bundled in release builds.
 * react-native-xcode.sh uses `--entry-file index.js` relative to projectRoot,
 * so this file must exist here and forward to the actual app entry point.
 */
import './example/index.js';
