const B64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

const B64_LOOKUP = ((): Int16Array => {
  const table = new Int16Array(256).fill(-1);
  for (let i = 0; i < B64_CHARS.length; i += 1) {
    table[B64_CHARS.charCodeAt(i)] = i;
  }
  return table;
})();

/**
 * Decodes a base64 string (with or without a `data:` URI prefix) into bytes.
 * Pure JS so it works identically on iOS, Android and Hermes.
 */
export function base64ToBytes(input: string): Uint8Array {
  let str = input;
  const comma = str.indexOf(',');
  if (str.startsWith('data:') && comma !== -1) {
    str = str.slice(comma + 1);
  }
  // Strip whitespace/newlines that some encoders insert.
  str = str.replace(/[\r\n\s]/g, '');

  let padding = 0;
  if (str.endsWith('==')) {
    padding = 2;
  } else if (str.endsWith('=')) {
    padding = 1;
  }

  const outLength = Math.floor((str.length * 3) / 4) - padding;
  const out = new Uint8Array(outLength);

  let outIdx = 0;
  let buffer = 0;
  let bits = 0;

  for (let i = 0; i < str.length; i += 1) {
    const code = str.charCodeAt(i);
    const value = B64_LOOKUP[code] as number;
    if (value === -1) {
      continue; // skip '=' padding and any stray chars
    }
    buffer = (buffer << 6) | value;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (outIdx < outLength) {
        out[outIdx] = (buffer >> bits) & 0xff;
        outIdx += 1;
      }
    }
  }

  return out;
}
