import { ASSET_INTEGRITY, type VerifiedAssetMeta } from '../generated/asset-integrity';
import { AppError } from '../types/errors';

/**
 * Computes lowercase hexadecimal SHA-256 digest of an ArrayBuffer using Web Crypto.
 */
export async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', buffer);
  const bytes = new Uint8Array(digest);
  let hex = '';
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i] ?? 0;
    hex += b.toString(16).padStart(2, '0');
  }
  return hex;
}

/**
 * Constant-time string comparison (no early exit on mismatch).
 */
export function constantTimeEqual(a: string, b: string): boolean {
  const len = Math.max(a.length, b.length);
  let diff = a.length ^ b.length;
  for (let i = 0; i < len; i++) {
    const ca = i < a.length ? a.charCodeAt(i) : 0;
    const cb = i < b.length ? b.charCodeAt(i) : 0;
    diff |= ca ^ cb;
  }
  return diff === 0;
}

function isRelativeSameOriginUrl(url: string): boolean {
  if (url.length === 0) {
    return false;
  }
  // Reject protocol-relative URLs, backslashes, and explicit external schemes;
  // allows relative paths including cache-busting query strings (e.g. `./assets/foo.wasm?v=...`).
  if (url.startsWith('//') || url.includes('\\') || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(url)) {
    return false;
  }
  return true;
}

/**
 * Fetches a self-hosted asset and verifies exact byteLength + SHA-256 digest in constant time.
 * Zero external network calls: rejects non-relative URLs.
 */
export async function fetchVerifiedAsset(
  assetKey: string,
  manifest: Readonly<Record<string, VerifiedAssetMeta>> = ASSET_INTEGRITY,
): Promise<ArrayBuffer> {
  const meta = manifest[assetKey];
  if (!meta) {
    throw new AppError('ERR_ASSET_INTEGRITY_MISMATCH');
  }

  if (!isRelativeSameOriginUrl(meta.url)) {
    throw new AppError('ERR_ASSET_INTEGRITY_MISMATCH');
  }

  let response: Response;
  try {
    response = await globalThis.fetch(meta.url, {
      credentials: 'same-origin',
      referrerPolicy: 'no-referrer',
    });
  } catch (err) {
    throw new AppError('ERR_ASSET_FETCH_FAILED', { cause: err });
  }

  if (!response.ok) {
    throw new AppError('ERR_ASSET_FETCH_FAILED');
  }

  const buffer = await response.arrayBuffer();

  if (buffer.byteLength !== meta.byteLength) {
    throw new AppError('ERR_ASSET_INTEGRITY_MISMATCH');
  }

  const actualHash = await sha256Hex(buffer);
  const expectedHash = meta.sha256.toLowerCase();
  if (!constantTimeEqual(actualHash, expectedHash)) {
    throw new AppError('ERR_ASSET_INTEGRITY_MISMATCH');
  }

  return buffer;
}
