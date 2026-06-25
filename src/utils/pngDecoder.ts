import { unzlibSync } from 'fflate';

export interface DecodedImage {
  width: number;
  height: number;
  /** RGBA, 8 bits per channel, row-major, length = width * height * 4. */
  data: Uint8Array;
}

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

function readUInt32BE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] as number) << 24) |
    ((bytes[offset + 1] as number) << 16) |
    ((bytes[offset + 2] as number) << 8) |
    (bytes[offset + 3] as number)
  ) >>> 0;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) {
    return a;
  }
  if (pb <= pc) {
    return b;
  }
  return c;
}

/**
 * Decodes a non-interlaced, 8-bit PNG (color type 2 = RGB or 6 = RGBA) into
 * RGBA pixels. image-editor emits exactly this format (format: 'png'), so we only
 * support what we actually produce — keeping the decoder small and robust.
 */
export function decodePNG(bytes: Uint8Array): DecodedImage {
  for (let i = 0; i < PNG_SIGNATURE.length; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      throw new Error('decodePNG: not a PNG file (bad signature)');
    }
  }

  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  const idatChunks: Uint8Array[] = [];

  let offset = 8;
  while (offset < bytes.length) {
    const length = readUInt32BE(bytes, offset);
    const type =
      String.fromCharCode(bytes[offset + 4] as number) +
      String.fromCharCode(bytes[offset + 5] as number) +
      String.fromCharCode(bytes[offset + 6] as number) +
      String.fromCharCode(bytes[offset + 7] as number);
    const dataStart = offset + 8;

    if (type === 'IHDR') {
      width = readUInt32BE(bytes, dataStart);
      height = readUInt32BE(bytes, dataStart + 4);
      bitDepth = bytes[dataStart + 8] as number;
      colorType = bytes[dataStart + 9] as number;
      interlace = bytes[dataStart + 12] as number;
    } else if (type === 'IDAT') {
      idatChunks.push(bytes.subarray(dataStart, dataStart + length));
    } else if (type === 'IEND') {
      break;
    }

    offset = dataStart + length + 4; // skip data + CRC
  }

  if (width === 0 || height === 0) {
    throw new Error('decodePNG: missing IHDR / zero dimensions');
  }
  if (bitDepth !== 8 && bitDepth !== 16) {
    throw new Error(`decodePNG: only 8/16-bit depth supported (got ${bitDepth})`);
  }
  if (interlace !== 0) {
    throw new Error('decodePNG: interlaced PNG not supported');
  }
  if (colorType !== 2 && colorType !== 6) {
    throw new Error(
      `decodePNG: only RGB(2)/RGBA(6) color types supported (got ${colorType})`,
    );
  }

  const channels = colorType === 6 ? 4 : 3;
  // Bytes per sample: 16-bit PNGs store two big-endian bytes per channel.
  const sampleBytes = bitDepth === 16 ? 2 : 1;
  const bytesPerPixel = channels * sampleBytes;
  const stride = width * bytesPerPixel;

  // Concatenate IDAT chunks.
  let totalIdat = 0;
  for (const chunk of idatChunks) {
    totalIdat += chunk.length;
  }
  const compressed = new Uint8Array(totalIdat);
  let pos = 0;
  for (const chunk of idatChunks) {
    compressed.set(chunk, pos);
    pos += chunk.length;
  }

  // Decompress the concatenated IDAT zlib stream. fflate is a tiny, robust,
  // pure-JS inflate (ImageIO splits IDAT into many chunks and uses block
  // structures a hand-rolled inflate can mishandle). Each scanline in the
  // result is prefixed with a 1-byte filter type.
  const raw = unzlibSync(compressed);

  // Defilter into a tightly-packed buffer (no per-row filter byte).
  const unfiltered = new Uint8Array(stride * height);

  for (let y = 0; y < height; y += 1) {
    const filterType = raw[y * (stride + 1)] as number;
    const rowStart = y * (stride + 1) + 1;
    const outStart = y * stride;
    const prevStart = outStart - stride;

    for (let x = 0; x < stride; x += 1) {
      const rawByte = raw[rowStart + x] as number;
      const a = x >= bytesPerPixel ? (unfiltered[outStart + x - bytesPerPixel] as number) : 0;
      const b = y > 0 ? (unfiltered[prevStart + x] as number) : 0;
      const c =
        y > 0 && x >= bytesPerPixel
          ? (unfiltered[prevStart + x - bytesPerPixel] as number)
          : 0;

      let value: number;
      switch (filterType) {
        case 0:
          value = rawByte;
          break;
        case 1:
          value = rawByte + a;
          break;
        case 2:
          value = rawByte + b;
          break;
        case 3:
          value = rawByte + ((a + b) >> 1);
          break;
        case 4:
          value = rawByte + paeth(a, b, c);
          break;
        default:
          throw new Error(`decodePNG: unknown filter type ${filterType}`);
      }
      unfiltered[outStart + x] = value & 0xff;
    }
  }

  // Expand to 8-bit RGBA. For 16-bit samples we take the high (first) byte of
  // each big-endian channel, which is ≈ value / 256 — good enough for the
  // 0-255 model inputs.
  const data = new Uint8Array(width * height * 4);
  const s = sampleBytes;
  for (let i = 0, p = 0, q = 0; i < width * height; i += 1) {
    data[q] = unfiltered[p] as number;
    data[q + 1] = unfiltered[p + s] as number;
    data[q + 2] = unfiltered[p + 2 * s] as number;
    data[q + 3] = channels === 4 ? (unfiltered[p + 3 * s] as number) : 255;
    p += bytesPerPixel;
    q += 4;
  }

  return { width, height, data };
}
