import { Tensor } from 'onnxruntime-react-native';

/**
 * Numerically-stable softmax over a 1-D logits array.
 */
export function softmax(logits: Float32Array): Float32Array {
  const out = new Float32Array(logits.length);
  if (logits.length === 0) {
    return out;
  }

  let max = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    const v = logits[i] as number;
    if (v > max) {
      max = v;
    }
  }

  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp((logits[i] as number) - max);
    out[i] = e;
    sum += e;
  }

  if (sum === 0) {
    return out;
  }
  for (let i = 0; i < out.length; i += 1) {
    out[i] = (out[i] as number) / sum;
  }
  return out;
}

/**
 * Index of the maximum value in an array (argmax).
 */
export function argmax(values: ArrayLike<number>): number {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i] as number;
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Builds an NCHW float32 ONNX tensor of shape [1, 3, height, width] from an
 * already-laid-out planar Float32Array.
 */
export function makeNCHWTensor(
  data: Float32Array,
  height: number,
  width: number,
): Tensor {
  const expected = 3 * height * width;
  if (data.length !== expected) {
    throw new Error(
      `makeNCHWTensor: expected ${expected} elements for [1,3,${height},${width}], got ${data.length}`,
    );
  }
  return new Tensor('float32', data, [1, 3, height, width]);
}

/**
 * Wraps a channel-interleaved HWC Float32Array as an NHWC tensor [1,H,W,3].
 * Used by models exported channels-last (e.g. MediaPipe Face Mesh / tf2onnx).
 */
export function makeNHWCTensor(
  data: Float32Array,
  height: number,
  width: number,
): Tensor {
  const expected = height * width * 3;
  if (data.length !== expected) {
    throw new Error(
      `makeNHWCTensor: expected ${expected} elements for [1,${height},${width},3], got ${data.length}`,
    );
  }
  return new Tensor('float32', data, [1, height, width, 3]);
}

/**
 * Normalizes an interleaved HWC RGB uint8 buffer to an HWC float32 buffer
 * (channel order preserved), `(v/255 - mean)/std`. For NHWC model inputs.
 */
export function hwcUint8ToFloat(
  hwc: ArrayLike<number>,
  size: number,
  mean: readonly [number, number, number] = [0, 0, 0],
  std: readonly [number, number, number] = [1, 1, 1],
): Float32Array {
  const out = new Float32Array(size * size * 3);
  const [mr, mg, mb] = mean;
  const [sr, sg, sb] = std;
  for (let i = 0; i < size * size; i += 1) {
    const j = i * 3;
    out[j] = ((hwc[j] as number) / 255 - mr) / sr;
    out[j + 1] = ((hwc[j + 1] as number) / 255 - mg) / sg;
    out[j + 2] = ((hwc[j + 2] as number) / 255 - mb) / sb;
  }
  return out;
}

/**
 * Reads a model output as a flat Float32Array regardless of the backing
 * typed-array type that onnxruntime returns.
 */
export function toFloat32Array(data: Tensor['data']): Float32Array {
  if (data instanceof Float32Array) {
    return data;
  }
  const out = new Float32Array(data.length);
  for (let i = 0; i < data.length; i += 1) {
    out[i] = Number(data[i]);
  }
  return out;
}

/**
 * Converts an interleaved HWC RGB uint8 buffer (as produced by
 * vision-camera-resize-plugin) into a normalized planar NCHW Float32Array of
 * shape [1,3,size,size]. Normalization: `(v/255 - mean)/std` per channel.
 */
export function hwcToNCHW(
  hwc: ArrayLike<number>,
  size: number,
  mean: readonly [number, number, number] = [0, 0, 0],
  std: readonly [number, number, number] = [1, 1, 1],
): Float32Array {
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  const [mr, mg, mb] = mean;
  const [sr, sg, sb] = std;
  for (let i = 0; i < plane; i += 1) {
    const j = i * 3;
    out[i] = ((hwc[j] as number) / 255 - mr) / sr;
    out[plane + i] = ((hwc[j + 1] as number) / 255 - mg) / sg;
    out[2 * plane + i] = ((hwc[j + 2] as number) / 255 - mb) / sb;
  }
  return out;
}

/**
 * Nearest-neighbour crop + resize of a region out of an interleaved HWC RGB
 * uint8 buffer. Returns a new HWC RGB uint8 buffer of `dst`×`dst`. The crop box
 * is in source-pixel coordinates and is clamped to the buffer bounds.
 */
export function cropResizeHWC(
  hwc: ArrayLike<number>,
  srcW: number,
  srcH: number,
  box: { x: number; y: number; width: number; height: number },
  dst: number,
): Uint8Array {
  const out = new Uint8Array(dst * dst * 3);
  const bx = box.x;
  const by = box.y;
  const bw = Math.max(1, box.width);
  const bh = Math.max(1, box.height);
  for (let dy = 0; dy < dst; dy += 1) {
    let sy = Math.round(by + (dy / dst) * bh);
    if (sy < 0) sy = 0;
    else if (sy >= srcH) sy = srcH - 1;
    for (let dx = 0; dx < dst; dx += 1) {
      let sx = Math.round(bx + (dx / dst) * bw);
      if (sx < 0) sx = 0;
      else if (sx >= srcW) sx = srcW - 1;
      const si = (sy * srcW + sx) * 3;
      const di = (dy * dst + dx) * 3;
      out[di] = hwc[si] as number;
      out[di + 1] = hwc[si + 1] as number;
      out[di + 2] = hwc[si + 2] as number;
    }
  }
  return out;
}

/**
 * Rotates a square HWC uint8 RGB buffer 90° counter-clockwise.
 *
 * iOS camera sensors always deliver landscape-oriented frames to the frame
 * processor (width > height) regardless of device orientation. When the user
 * holds the phone portrait, faces appear sideways (rotated 90° CW in the raw
 * frame). Rotating 90° CCW corrects this so the face detector receives an
 * upright portrait image.
 *
 * Only call this when `frame.width > frame.height` (i.e. the frame is
 * landscape). For portrait frames no rotation is needed.
 */
export function rotate90CCW(src: Uint8Array, N: number): Uint8Array {
  const dst = new Uint8Array(N * N * 3);
  for (let r = 0; r < N; r += 1) {
    for (let c = 0; c < N; c += 1) {
      // 90° CCW: (r, c) → (N-1-c, r)
      const si = (r * N + c) * 3;
      const di = ((N - 1 - c) * N + r) * 3;
      dst[di] = src[si] as number;
      dst[di + 1] = src[si + 1] as number;
      dst[di + 2] = src[si + 2] as number;
    }
  }
  return dst;
}

/**
 * L2-normalizes a vector in place and returns it. Used to normalize embeddings
 * whose models do not already emit unit vectors.
 */
export function l2Normalize(vec: Float32Array): Float32Array {
  let norm = 0;
  for (let i = 0; i < vec.length; i += 1) {
    const v = vec[i] as number;
    norm += v * v;
  }
  norm = Math.sqrt(norm);
  if (norm === 0) {
    return vec;
  }
  for (let i = 0; i < vec.length; i += 1) {
    vec[i] = (vec[i] as number) / norm;
  }
  return vec;
}
