import { Image } from 'react-native';
import ImageEditor from '@react-native-community/image-editor';
import RNFS from 'react-native-fs';

import type { BoundingBox, RGBTriplet, Size } from '../types';
import { base64ToBytes } from './base64';
import { decodePNG } from './pngDecoder';

export { softmax } from './tensorUtils';
export { cosineSimilarity } from './cosineSimilarity';

function stripScheme(path: string): string {
  return path.startsWith('file://') ? path.replace('file://', '') : path;
}

/** Promisified `Image.getSize`. */
export function getImageSize(uri: string): Promise<Size> {
  return new Promise((resolve, reject) => {
    Image.getSize(
      uri,
      (width, height) => resolve({ width, height }),
      (err) => reject(new Error(`getImageSize failed for ${uri}: ${String(err)}`)),
    );
  });
}

/**
 * Writes a base64 image (with or without a `data:` prefix) to a temp file and
 * returns a `file://` URI. `@react-native-community/image-editor` and
 * `Image.getSize` work reliably with file URIs but not with `data:` URIs, so
 * any base64 input (e.g. an enrollment photo) must be materialized first.
 */
export async function base64ToImageFile(base64: string, ext = 'jpg'): Promise<string> {
  const comma = base64.indexOf(',');
  const clean = base64.startsWith('data:') && comma !== -1 ? base64.slice(comma + 1) : base64;
  const dest = `${RNFS.CachesDirectoryPath}/lk-img-${Date.now()}-${Math.round(
    Math.random() * 1e6,
  )}.${ext}`;
  await RNFS.writeFile(dest, clean, 'base64');
  return `file://${dest}`;
}

/** Normalizes whatever `@react-native-community/image-editor` returns to a URI. */
function resultUri(result: unknown): string {
  if (typeof result === 'string') {
    return result;
  }
  const r = result as { uri?: string; path?: string };
  const uri = r.uri ?? r.path;
  if (!uri) {
    throw new Error('imagePreprocessor: image-editor returned no uri');
  }
  return uri;
}

/**
 * Crops `imageUri` to `boundingBox` (in pixels of the source image) and resizes
 * the crop to `targetSize`. Returns a new file URI. Pure RN CLI via
 * `@react-native-community/image-editor` (no Expo).
 *
 * The bounding box is clamped to the image bounds, so callers may pass a box
 * with margin that overflows the edges.
 */
export async function cropAndResize(
  imageUri: string,
  boundingBox: BoundingBox,
  targetSize: Size,
): Promise<string> {
  const { width: srcW, height: srcH } = await getImageSize(imageUri);

  const x = Math.max(0, Math.min(Math.round(boundingBox.x), srcW - 1));
  const y = Math.max(0, Math.min(Math.round(boundingBox.y), srcH - 1));
  const w = Math.max(1, Math.min(Math.round(boundingBox.width), srcW - x));
  const h = Math.max(1, Math.min(Math.round(boundingBox.height), srcH - y));

  const result = await ImageEditor.cropImage(imageUri, {
    offset: { x, y },
    size: { width: w, height: h },
    displaySize: { width: targetSize.width, height: targetSize.height },
    resizeMode: 'stretch',
    format: 'png',
  });

  return resultUri(result);
}

/**
 * Loads an image, resizes it to `width`x`height`, decodes the pixels on-device
 * and returns a normalized NCHW float32 tensor as a flat Float32Array of length
 * `3 * height * width`.
 *
 * Normalization: `(pixel/255 - mean) / std` per channel. Defaults to mean=0,
 * std=1 (plain 0-1 scaling).
 */
export async function imageUriToFloat32Array(
  imageUri: string,
  width: number,
  height: number,
  mean: RGBTriplet = [0, 0, 0],
  std: RGBTriplet = [1, 1, 1],
  bgrOrder = false,
  layout: 'nchw' | 'nhwc' = 'nchw',
): Promise<Float32Array> {
  let srcW: number;
  let srcH: number;
  try {
    ({ width: srcW, height: srcH } = await getImageSize(imageUri));
  } catch (e) {
    throw new Error(`imageUriToFloat32Array: getImageSize failed — ${String(e)}`);
  }

  let result: unknown;
  try {
    result = await ImageEditor.cropImage(imageUri, {
      offset: { x: 0, y: 0 },
      size: { width: srcW, height: srcH },
      displaySize: { width, height },
      resizeMode: 'stretch',
      format: 'png',
      includeBase64: true,
    });
  } catch (e) {
    throw new Error(`imageUriToFloat32Array: ImageEditor.cropImage failed — ${String(e)}`);
  }

  const inlineBase64: string | undefined =
    typeof result === 'object' && result !== null
      ? (result as { base64?: string }).base64
      : undefined;

  let base64: string;
  try {
    base64 = inlineBase64 ?? (await RNFS.readFile(stripScheme(resultUri(result)), 'base64'));
  } catch (e) {
    throw new Error(`imageUriToFloat32Array: RNFS.readFile failed — ${String(e)}`);
  }

  let decoded: ReturnType<typeof decodePNG>;
  try {
    const bytes = base64ToBytes(base64);
    decoded = decodePNG(bytes);
  } catch (e) {
    throw new Error(`imageUriToFloat32Array: PNG decode failed — ${String(e)}`);
  }

  if (decoded.width !== width || decoded.height !== height) {
    throw new Error(
      `imageUriToFloat32Array: decoded size ${decoded.width}x${decoded.height} ` +
        `does not match requested ${width}x${height}`,
    );
  }

  return layout === 'nhwc'
    ? rgbaToHWC(decoded.data, width, height, mean, std, bgrOrder)
    : rgbaToNCHW(decoded.data, width, height, mean, std, bgrOrder);
}

/**
 * Converts a tightly-packed RGBA byte buffer into a normalized HWC
 * (channel-interleaved) Float32Array of length `height*width*3`. For NHWC
 * model inputs (e.g. the channels-last MediaPipe Face Mesh export).
 */
export function rgbaToHWC(
  rgba: Uint8Array,
  width: number,
  height: number,
  mean: RGBTriplet = [0, 0, 0],
  std: RGBTriplet = [1, 1, 1],
  bgrOrder = false,
): Float32Array {
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  const [mc0, mc1, mc2] = bgrOrder ? [mean[2], mean[1], mean[0]] : mean;
  const [sc0, sc1, sc2] = bgrOrder ? [std[2], std[1], std[0]] : std;
  for (let i = 0; i < plane; i += 1) {
    const ch0 = (rgba[bgrOrder ? i * 4 + 2 : i * 4] as number) / 255;
    const ch1 = (rgba[i * 4 + 1] as number) / 255;
    const ch2 = (rgba[bgrOrder ? i * 4 : i * 4 + 2] as number) / 255;
    out[i * 3] = (ch0 - mc0) / sc0;
    out[i * 3 + 1] = (ch1 - mc1) / sc1;
    out[i * 3 + 2] = (ch2 - mc2) / sc2;
  }
  return out;
}

/**
 * Converts a tightly-packed RGBA byte buffer into a normalized NCHW
 * (channel-planar) Float32Array.
 */
export function rgbaToNCHW(
  rgba: Uint8Array,
  width: number,
  height: number,
  mean: RGBTriplet = [0, 0, 0],
  std: RGBTriplet = [1, 1, 1],
  bgrOrder = false,
): Float32Array {
  const plane = width * height;
  const out = new Float32Array(3 * plane);

  const [mc0, mc1, mc2] = bgrOrder ? [mean[2], mean[1], mean[0]] : mean;
  const [sc0, sc1, sc2] = bgrOrder ? [std[2], std[1], std[0]] : std;

  for (let i = 0; i < plane; i += 1) {
    // RGBA bytes are always R=0, G=1, B=2 regardless of output order.
    const ch0 = (rgba[bgrOrder ? i * 4 + 2 : i * 4] as number) / 255;
    const ch1 = (rgba[i * 4 + 1] as number) / 255;
    const ch2 = (rgba[bgrOrder ? i * 4 : i * 4 + 2] as number) / 255;

    out[i] = (ch0 - mc0) / sc0;
    out[plane + i] = (ch1 - mc1) / sc1;
    out[2 * plane + i] = (ch2 - mc2) / sc2;
  }

  return out;
}
