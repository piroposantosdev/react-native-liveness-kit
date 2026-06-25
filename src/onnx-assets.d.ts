/**
 * Allows static `require('../models/<name>.onnx')` calls to type-check.
 *
 * When Metro bundles the package, the consumer must add `'onnx'` to
 * `config.resolver.assetExts` so these requires resolve to a numeric asset
 * module id (the same mechanism used for images). At runtime the value is a
 * number that `Image.resolveAssetSource()` accepts.
 */
declare module '*.onnx' {
  const asset: number;
  export default asset;
}
