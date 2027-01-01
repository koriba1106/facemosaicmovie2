import { afterEach, describe, expect, it, vi } from 'vitest';
import { CHECKPOINT_CONFIG, MEDIA_LIMITS, MOSAIC_DEFAULTS } from '../../src/config/constants';
import { constantTimeEqual, fetchVerifiedAsset, sha256Hex } from '../../src/security/assetIntegrity';
import { assertCleanMp4OrThrow, verifyCleanMp4 } from '../../src/security/mp4MetadataVerifier';
import {
  validateMediaBufferPreflight,
  validateMediaFilePreflight,
  validateVideoDimensionsAndDuration,
} from '../../src/security/preflightValidator';
import { evaluatePrivacy } from '../../src/security/privacyEvaluator';
import {
  checkStorageQuota,
  createSession,
  sweepOrphanSessions,
  wipeAllSessions,
} from '../../src/storage/opfsSession';
import { WakeLockController } from '../../src/storage/wakeLock';
import { acquireExclusiveJobLock } from '../../src/storage/webLock';
import type { MosaicSettings } from '../../src/types/domain';
import { AppError } from '../../src/types/errors';

// ============================================================================
// Binary Container Helpers for Unit Tests
// ============================================================================

function concatBytes(...parts: Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) {
    total += p.byteLength;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.byteLength;
  }
  return out;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const ab = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(ab).set(bytes);
  return ab;
}

function fourCCBytes(code: string): Uint8Array {
  if (code.length !== 4) {
    throw new Error(`Invalid 4CC: ${code}`);
  }
  return new Uint8Array([
    code.charCodeAt(0) & 0xff,
    code.charCodeAt(1) & 0xff,
    code.charCodeAt(2) & 0xff,
    code.charCodeAt(3) & 0xff,
  ]);
}

function makeBox(type: string, payload: Uint8Array): Uint8Array {
  const size = 8 + payload.byteLength;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  view.setUint32(0, size, false);
  out.set(fourCCBytes(type), 4);
  out.set(payload, 8);
  return out;
}

function makeFtypBox(majorBrand = 'isom', compatBrands: string[] = ['isom', 'mp42']): Uint8Array {
  const parts: Uint8Array[] = [fourCCBytes(majorBrand), new Uint8Array([0, 0, 2, 0])];
  for (const b of compatBrands) {
    parts.push(fourCCBytes(b));
  }
  return makeBox('ftyp', concatBytes(...parts));
}

function makeMvhdV0(creationTime = 0, modificationTime = 0): Uint8Array {
  // version=0 (1), flags (3), creation(4), mod(4), timescale(4), duration(4) -> 20 bytes minimum
  const payload = new Uint8Array(96);
  const view = new DataView(payload.buffer);
  view.setUint8(0, 0);
  view.setUint32(4, creationTime, false);
  view.setUint32(8, modificationTime, false);
  view.setUint32(12, 1000, false);
  view.setUint32(16, 5000, false);
  return makeBox('mvhd', payload);
}

function makeMvhdV1(creationTime = 0n, modificationTime = 0n): Uint8Array {
  const payload = new Uint8Array(108);
  const view = new DataView(payload.buffer);
  view.setUint8(0, 1);
  view.setBigUint64(4, creationTime, false);
  view.setBigUint64(12, modificationTime, false);
  view.setUint32(20, 1000, false);
  view.setBigUint64(24, 5000n, false);
  return makeBox('mvhd', payload);
}

function makeTkhdV0(creationTime = 0, modificationTime = 0): Uint8Array {
  const payload = new Uint8Array(80);
  const view = new DataView(payload.buffer);
  view.setUint8(0, 0);
  view.setUint32(4, creationTime, false);
  view.setUint32(8, modificationTime, false);
  return makeBox('tkhd', payload);
}

function makeTkhdV1(creationTime = 0n, modificationTime = 0n): Uint8Array {
  const payload = new Uint8Array(92);
  const view = new DataView(payload.buffer);
  view.setUint8(0, 1);
  view.setBigUint64(4, creationTime, false);
  view.setBigUint64(12, modificationTime, false);
  return makeBox('tkhd', payload);
}

function makeMdhdV0(creationTime = 0, modificationTime = 0): Uint8Array {
  const payload = new Uint8Array(24);
  const view = new DataView(payload.buffer);
  view.setUint8(0, 0);
  view.setUint32(4, creationTime, false);
  view.setUint32(8, modificationTime, false);
  return makeBox('mdhd', payload);
}

function makeMdhdV1(creationTime = 0n, modificationTime = 0n): Uint8Array {
  const payload = new Uint8Array(36);
  const view = new DataView(payload.buffer);
  view.setUint8(0, 1);
  view.setBigUint64(4, creationTime, false);
  view.setBigUint64(12, modificationTime, false);
  return makeBox('mdhd', payload);
}

function makeHdlr(handlerType: string): Uint8Array {
  const payload = new Uint8Array(24);
  payload.set(fourCCBytes(handlerType), 8);
  return makeBox('hdlr', payload);
}

function makeDref(selfContained: boolean, urlPayload?: string): Uint8Array {
  const urlBytes = urlPayload ? new TextEncoder().encode(urlPayload) : new Uint8Array(0);
  const entrySize = 12 + urlBytes.byteLength;
  const entry = new Uint8Array(entrySize);
  const entryView = new DataView(entry.buffer);
  entryView.setUint32(0, entrySize, false);
  entry.set(fourCCBytes('url '), 4);
  entry[11] = selfContained ? 0x01 : 0x00;
  if (urlBytes.byteLength > 0) {
    entry.set(urlBytes, 12);
  }

  const payload = new Uint8Array(8 + entry.byteLength);
  const view = new DataView(payload.buffer);
  view.setUint32(4, 1, false); // entry_count = 1
  payload.set(entry, 8);
  return makeBox('dref', payload);
}

function makeStsz(sampleCount: number, sampleSize = 1024, includeTableEntries = 0): Uint8Array {
  const payload = new Uint8Array(12 + includeTableEntries * 4);
  const view = new DataView(payload.buffer);
  view.setUint32(4, sampleSize, false);
  view.setUint32(8, sampleCount, false);
  return makeBox('stsz', payload);
}

function makeTrack(options?: {
  handler?: string;
  tkhd?: Uint8Array;
  mdhd?: Uint8Array;
  dref?: Uint8Array;
  stsz?: Uint8Array;
  extraBoxes?: Uint8Array[];
}): Uint8Array {
  const stbl = makeBox('stbl', options?.stsz ?? makeStsz(120));
  const dinf = makeBox('dinf', options?.dref ?? makeDref(true));
  const minf = makeBox('minf', concatBytes(dinf, stbl));
  const mdia = makeBox(
    'mdia',
    concatBytes(
      options?.mdhd ?? makeMdhdV0(0, 0),
      makeHdlr(options?.handler ?? 'vide'),
      minf,
    ),
  );
  const parts = [options?.tkhd ?? makeTkhdV0(0, 0), mdia, ...(options?.extraBoxes ?? [])];
  return makeBox('trak', concatBytes(...parts));
}

function makeMinimalCleanMp4(options?: {
  majorBrand?: string;
  mvhd?: Uint8Array;
  tracks?: Uint8Array[];
  extraMoovBoxes?: Uint8Array[];
  extraTopBoxes?: Uint8Array[];
}): ArrayBuffer {
  const ftyp = makeFtypBox(options?.majorBrand ?? 'isom');
  const tracks = options?.tracks ?? [makeTrack({ handler: 'vide' })];
  const moov = makeBox(
    'moov',
    concatBytes(
      options?.mvhd ?? makeMvhdV0(0, 0),
      ...tracks,
      ...(options?.extraMoovBoxes ?? []),
    ),
  );
  const mdat = makeBox('mdat', new Uint8Array(128));
  const full = concatBytes(ftyp, moov, mdat, ...(options?.extraTopBoxes ?? []));
  return toArrayBuffer(full);
}

function makeEbmlBuffer(
  docType: string,
  totalSize = 256,
  options?: { includeSegment?: boolean; segmentSize?: number | 'unknown' },
): ArrayBuffer {
  const includeSegment = options?.includeSegment ?? true;
  const docTypeBytes = new TextEncoder().encode(docType);
  // DocType ID = 0x42 0x82, VINT size = 0x80 | len
  const docTypeElem = concatBytes(
    new Uint8Array([0x42, 0x82, 0x80 | docTypeBytes.length]),
    docTypeBytes,
  );
  // EBML ID = 0x1A 0x45 0xDF 0xA3, VINT size = 0x80 | docTypeElem.length
  const ebmlHeader = concatBytes(
    new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0x80 | docTypeElem.length]),
    docTypeElem,
  );

  let prefix = ebmlHeader;
  if (includeSegment) {
    const segSizeMode = options?.segmentSize ?? 'valid';
    // Matroska Segment ID = 0x18 0x53 0x80 0x67
    let segSizeBytes: Uint8Array;
    if (segSizeMode === 'unknown') {
      // 8-byte unknown-size VINT (MediaRecorder live WebM)
      segSizeBytes = new Uint8Array([0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    } else if (typeof segSizeMode === 'number') {
      // 4-byte VINT encoding: 0x10000000 | size
      const b = new Uint8Array(4);
      new DataView(b.buffer).setUint32(0, 0x10000000 | (segSizeMode & 0x0fffffff), false);
      segSizeBytes = b;
    } else {
      const remaining = Math.max(16, totalSize - ebmlHeader.byteLength - 8);
      const b = new Uint8Array(4);
      new DataView(b.buffer).setUint32(0, 0x10000000 | (remaining & 0x0fffffff), false);
      segSizeBytes = b;
    }
    prefix = concatBytes(ebmlHeader, new Uint8Array([0x18, 0x53, 0x80, 0x67]), segSizeBytes);
  }

  const padded = new Uint8Array(Math.max(totalSize, prefix.byteLength));
  padded.set(prefix, 0);
  return toArrayBuffer(padded);
}

function makeRiffAviBuffer(totalSize = 256): ArrayBuffer {
  const out = new Uint8Array(totalSize);
  out.set(fourCCBytes('RIFF'), 0);
  new DataView(out.buffer).setUint32(4, totalSize - 8, true);
  out.set(fourCCBytes('AVI '), 8);
  return toArrayBuffer(out);
}

function expectAppErrorCode(fn: () => unknown, expectedCode: AppError['code']): void {
  try {
    fn();
    expect.unreachable(`Expected AppError(${expectedCode}) to be thrown`);
  } catch (err) {
    expect(err).toBeInstanceOf(AppError);
    expect((err as AppError).code).toBe(expectedCode);
  }
}

async function expectAsyncAppErrorCode(
  fn: () => Promise<unknown>,
  expectedCode: AppError['code'],
): Promise<void> {
  try {
    await fn();
    expect.unreachable(`Expected AppError(${expectedCode}) to be thrown`);
  } catch (err) {
    expect(err).toBeInstanceOf(AppError);
    expect((err as AppError).code).toBe(expectedCode);
  }
}

const DESKTOP_OPTS = { isMobile: false, deviceMemoryGb: 8 };
const MOBILE_OPTS = { isMobile: true, deviceMemoryGb: 4 };

const BASE_SETTINGS: MosaicSettings = {
  scalePct: MOSAIC_DEFAULTS.DEFAULT_SCALE_PCT,
  coarseness: MOSAIC_DEFAULTS.DEFAULT_COARSENESS,
  sizingMode: 'adaptive',
  fixedTilePx: 24,
  style: 'irreversible_mosaic',
  sensitivity: 'standard',
  enableSportsTiling: false,
  keepAudio: true,
  outputResolutionCap: 'original',
  trimToMaxDuration: false,
};

afterEach(() => {
  vi.restoreAllMocks();
});

// ============================================================================
// 1. Preflight Validator Tests
// ============================================================================

describe('preflightValidator', () => {
  it('accepts valid MP4, MOV, WebM, MKV, and AVI magic bytes', () => {
    const mp4 = makeMinimalCleanMp4({ majorBrand: 'isom' });
    const mp4Res = validateMediaBufferPreflight(mp4, mp4.byteLength, DESKTOP_OPTS);
    expect(mp4Res.format).toBe('mp4');
    expect(mp4Res.sampleCount).toBe(120);
    expect(mp4Res.maxDepth).toBeLessThanOrEqual(MEDIA_LIMITS.MAX_CONTAINER_DEPTH);

    const mov = makeMinimalCleanMp4({ majorBrand: 'qt  ' });
    const movRes = validateMediaBufferPreflight(mov, mov.byteLength, DESKTOP_OPTS);
    expect(movRes.format).toBe('mov');

    const webm = makeEbmlBuffer('webm');
    const webmRes = validateMediaBufferPreflight(webm, webm.byteLength, DESKTOP_OPTS);
    expect(webmRes.format).toBe('webm');

    const mkv = makeEbmlBuffer('matroska');
    const mkvRes = validateMediaBufferPreflight(mkv, mkv.byteLength, DESKTOP_OPTS);
    expect(mkvRes.format).toBe('mkv');

    const avi = makeRiffAviBuffer();
    const aviRes = validateMediaBufferPreflight(avi, avi.byteLength, DESKTOP_OPTS);
    expect(aviRes.format).toBe('avi');
  });

  it('rejects polyglot HTML-as-MP4, HTML, SVG, ZIP, PDF, and M3U8 payloads', () => {
    const payloads = [
      '<!DOCTYPE html><html><body><script>alert(1)</script></body></html>'.padEnd(256, ' '),
      '<!--ftypisom\x00\x00\x02\x00isom--><html><script>alert(1)</script></html>'.padEnd(256, ' '),
      '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'.padEnd(256, ' '),
      'PK\x03\x04'.padEnd(256, '\x00'),
      '%PDF-1.7\n1 0 obj\n<<>>\nendobj\n'.padEnd(256, ' '),
      '#EXTM3U\n#EXT-X-VERSION:3\nhttp://evil.example/seg.ts\n'.padEnd(256, ' '),
    ];

    for (const text of payloads) {
      const bytes = new TextEncoder().encode(text);
      const buf = toArrayBuffer(bytes);
      expectAppErrorCode(
        () => validateMediaBufferPreflight(buf, buf.byteLength, DESKTOP_OPTS),
        'ERR_MEDIA_INVALID_MAGIC',
      );
    }
  });

  it('rejects disallowed ISO-BMFF brands and unknown EBML DocTypes', () => {
    const badBrandMp4 = makeMinimalCleanMp4({ majorBrand: 'evil' });
    // Replace compatible brands inside ftyp (offset 16..24) with non-allowlisted brands
    new Uint8Array(badBrandMp4).set(fourCCBytes('bad1'), 16);
    new Uint8Array(badBrandMp4).set(fourCCBytes('bad2'), 20);
    expectAppErrorCode(
      () => validateMediaBufferPreflight(badBrandMp4, badBrandMp4.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_INVALID_MAGIC',
    );

    const badEbml = makeEbmlBuffer('eviltype');
    expectAppErrorCode(
      () => validateMediaBufferPreflight(badEbml, badEbml.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_INVALID_MAGIC',
    );
  });

  it('enforces minimum and adaptive maximum file sizes', () => {
    const validMp4 = makeMinimalCleanMp4();

    // Too small
    expectAppErrorCode(
      () => validateMediaBufferPreflight(validMp4, MEDIA_LIMITS.MIN_FILE_BYTES - 1, DESKTOP_OPTS),
      'ERR_MEDIA_SIZE_EXCEEDED',
    );

    // Exceeds mobile cap (500 MB)
    expectAppErrorCode(
      () => validateMediaBufferPreflight(validMp4, MEDIA_LIMITS.MOBILE_MAX_FILE_BYTES + 1, MOBILE_OPTS),
      'ERR_MEDIA_SIZE_EXCEEDED',
    );

    // Exceeds desktop cap (1.5 GB on 8 GB RAM)
    expectAppErrorCode(
      () => validateMediaBufferPreflight(validMp4, MEDIA_LIMITS.DESKTOP_MAX_FILE_BYTES + 1, DESKTOP_OPTS),
      'ERR_MEDIA_SIZE_EXCEEDED',
    );

    // Exceeds absolute cap (2.0 GB even on high-RAM desktop)
    expectAppErrorCode(
      () =>
        validateMediaBufferPreflight(validMp4, MEDIA_LIMITS.ABSOLUTE_MAX_FILE_BYTES + 1, {
          isMobile: false,
          deviceMemoryGb: 32,
        }),
      'ERR_MEDIA_SIZE_EXCEEDED',
    );
  });

  it('rejects ISO-BMFF container depth bomb (> MAX_CONTAINER_DEPTH)', () => {
    // Build 13 nested container boxes inside top-level moov -> depth exceeds 12
    let nested = makeBox('free', new Uint8Array(8));
    for (let i = 0; i < MEDIA_LIMITS.MAX_CONTAINER_DEPTH + 1; i++) {
      nested = makeBox('edts', nested);
    }
    const bomb = makeMinimalCleanMp4({ extraMoovBoxes: [nested] });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(bomb, bomb.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );
  });

  it('rejects ISO-BMFF box count bomb (> MAX_CONTAINER_BOXES)', () => {
    const count = MEDIA_LIMITS.MAX_CONTAINER_BOXES + 5;
    const freeBoxes = new Uint8Array(count * 8);
    const view = new DataView(freeBoxes.buffer);
    for (let i = 0; i < count; i++) {
      view.setUint32(i * 8, 8, false);
      freeBoxes.set(fourCCBytes('free'), i * 8 + 4);
    }
    const bomb = makeMinimalCleanMp4({ extraTopBoxes: [freeBoxes] });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(bomb, bomb.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );
  });

  it('rejects cmov compressed movie atom bomb', () => {
    const cmov = makeBox('cmov', new Uint8Array(32));
    const mp4WithCmov = makeMinimalCleanMp4({ extraMoovBoxes: [cmov] });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(mp4WithCmov, mp4WithCmov.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );
  });

  it('rejects external dref entries lacking self-contained flag 0x000001 or carrying URL payload', () => {
    const externalTrack = makeTrack({ dref: makeDref(false) });
    const mp4WithExtRef = makeMinimalCleanMp4({ tracks: [externalTrack] });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(mp4WithExtRef, mp4WithExtRef.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_EXTERNAL_REF',
    );

    // Spoofed self-contained flag (0x000001) WITH non-empty external URL string (entrySize > 12)
    const spoofedTrack = makeTrack({ dref: makeDref(true, 'https://evil.example/leak.mp4\0') });
    const mp4WithSpoofedDref = makeMinimalCleanMp4({ tracks: [spoofedTrack] });
    expectAppErrorCode(
      () =>
        validateMediaBufferPreflight(mp4WithSpoofedDref, mp4WithSpoofedDref.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_EXTERNAL_REF',
    );
  });

  it('rejects QuickTime Reference Movie atoms (rmra, rmda, rdrf) with ERR_MEDIA_EXTERNAL_REF', () => {
    for (const refAtom of ['rmra', 'rmda', 'rdrf']) {
      const mp4WithRef = makeMinimalCleanMp4({
        extraMoovBoxes: [makeBox(refAtom, new Uint8Array(16))],
      });
      expectAppErrorCode(
        () => validateMediaBufferPreflight(mp4WithRef, mp4WithRef.byteLength, DESKTOP_OPTS),
        'ERR_MEDIA_EXTERNAL_REF',
      );
    }
  });

  it('accepts constant-size PCM stsz (480k samples) and rejects forged/overflow variable stsz', () => {
    // Constant-size PCM audio (sampleSize > 0, 0 table bytes): 480,000 samples ACCEPTED
    const pcmTrack = makeTrack({ stsz: makeStsz(480_000, 4, 0) });
    const pcmMp4 = makeMinimalCleanMp4({ tracks: [pcmTrack] });
    const pcmRes = validateMediaBufferPreflight(pcmMp4, pcmMp4.byteLength, DESKTOP_OPTS);
    expect(pcmRes.format).toBe('mp4');
    expect(pcmRes.sampleCount).toBe(480_000);

    // Valid variable-size stsz (>25k samples for >5-min trimmable video, within 120k cap & box bounds)
    const longVideoTrack = makeTrack({ stsz: makeStsz(30_000, 0, 30_000) });
    const longMp4 = makeMinimalCleanMp4({ tracks: [longVideoTrack] });
    const longRes = validateMediaBufferPreflight(longMp4, longMp4.byteLength, DESKTOP_OPTS);
    expect(longRes.format).toBe('mp4');
    expect(longRes.sampleCount).toBe(30_000);

    // Forged variable-size stsz exceeding 120k cap -> ERR_MEDIA_CORRUPT_CONTAINER
    const forgedTrack = makeTrack({ stsz: makeStsz(200_000, 0, 0) });
    const forgedMp4 = makeMinimalCleanMp4({ tracks: [forgedTrack] });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(forgedMp4, forgedMp4.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );

    // Truncated/forged variable-size stsz (claims 500 entries, 0 table bytes present) -> ERR_MEDIA_CORRUPT_CONTAINER
    const truncatedTrack = makeTrack({ stsz: makeStsz(500, 0, 0) });
    const truncatedMp4 = makeMinimalCleanMp4({ tracks: [truncatedTrack] });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(truncatedMp4, truncatedMp4.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );
  });

  it('validates EBML Segment presence/bounds and RIFF AVI size sanity', () => {
    // Unknown-size live WebM Segment is accepted
    const liveWebm = makeEbmlBuffer('webm', 256, { includeSegment: true, segmentSize: 'unknown' });
    expect(validateMediaBufferPreflight(liveWebm, liveWebm.byteLength, DESKTOP_OPTS).format).toBe(
      'webm',
    );

    // Missing EBML Segment -> ERR_MEDIA_CORRUPT_CONTAINER
    const noSegWebm = makeEbmlBuffer('webm', 256, { includeSegment: false });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(noSegWebm, noSegWebm.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );

    // Out-of-bounds EBML Segment size -> ERR_MEDIA_CORRUPT_CONTAINER
    const badSegWebm = makeEbmlBuffer('webm', 256, { includeSegment: true, segmentSize: 500_000 });
    expectAppErrorCode(
      () => validateMediaBufferPreflight(badSegWebm, badSegWebm.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );

    // Corrupt RIFF AVI size (exceeds file bounds) -> ERR_MEDIA_CORRUPT_CONTAINER
    const badAvi = makeRiffAviBuffer(256);
    new DataView(badAvi).setUint32(4, 10_000_000, true);
    expectAppErrorCode(
      () => validateMediaBufferPreflight(badAvi, badAvi.byteLength, DESKTOP_OPTS),
      'ERR_MEDIA_CORRUPT_CONTAINER',
    );
  });

  it('enforces resolution/pixel bomb and duration caps', () => {
    // Valid 4K 16:9 within 5 min
    expect(validateVideoDimensionsAndDuration(3840, 2160, 120, false)).toEqual({ needsTrim: false });

    // > 4096 dimension
    expectAppErrorCode(
      () => validateVideoDimensionsAndDuration(8192, 1080, 60, false),
      'ERR_MEDIA_RESOLUTION_BOMB',
    );

    // < 16 dimension
    expectAppErrorCode(
      () => validateVideoDimensionsAndDuration(8, 1080, 60, false),
      'ERR_MEDIA_RESOLUTION_BOMB',
    );

    // 4096x4096 = 16.7M pixels > MAX_FRAME_PIXELS (8,847,360)
    expectAppErrorCode(
      () => validateVideoDimensionsAndDuration(4096, 4096, 60, false),
      'ERR_MEDIA_RESOLUTION_BOMB',
    );

    // Extreme aspect ratio (> 10.0)
    expectAppErrorCode(
      () => validateVideoDimensionsAndDuration(2000, 100, 60, false),
      'ERR_MEDIA_RESOLUTION_BOMB',
    );

    // Duration > 300s without trimAllowed -> ERR_MEDIA_DURATION_EXCEEDED
    expectAppErrorCode(
      () => validateVideoDimensionsAndDuration(1920, 1080, 301, false),
      'ERR_MEDIA_DURATION_EXCEEDED',
    );

    // Duration > 300s with trimAllowed -> { needsTrim: true }
    expect(validateVideoDimensionsAndDuration(1920, 1080, 420, true)).toEqual({ needsTrim: true });
  });
});

// ============================================================================
// 2. MP4 Metadata Verifier Tests
// ============================================================================

describe('mp4MetadataVerifier', () => {
  it('passes a clean MP4 with v0 zeroed timestamps and vide+soun handlers', () => {
    const clean = makeMinimalCleanMp4({
      mvhd: makeMvhdV0(0, 0),
      tracks: [makeTrack({ handler: 'vide' }), makeTrack({ handler: 'soun' })],
    });
    const res = verifyCleanMp4(clean);
    expect(res.ok).toBe(true);
    expect(res.violations).toEqual([]);
    expect(res.trackCount).toBe(2);
    expect(res.handlers).toEqual(['vide', 'soun']);
    expect(() => assertCleanMp4OrThrow(clean)).not.toThrow();
  });

  it('passes a clean MP4 with v1 64-bit zeroed timestamps', () => {
    const cleanV1 = makeMinimalCleanMp4({
      mvhd: makeMvhdV1(0n, 0n),
      tracks: [
        makeTrack({
          handler: 'vide',
          tkhd: makeTkhdV1(0n, 0n),
          mdhd: makeMdhdV1(0n, 0n),
        }),
      ],
    });
    const res = verifyCleanMp4(cleanV1);
    expect(res.ok).toBe(true);
    expect(res.violations).toEqual([]);
  });

  it('rejects udta and ©xyz GPS metadata atoms', () => {
    const xyzBox = makeBox('©xyz', new TextEncoder().encode('+35.6812+139.7671/'));
    const udta = makeBox('udta', xyzBox);
    const dirty = makeMinimalCleanMp4({ extraMoovBoxes: [udta] });

    const res = verifyCleanMp4(dirty);
    expect(res.ok).toBe(false);
    expect(res.violations.some((v) => v.includes('udta'))).toBe(true);
    expect(res.violations.some((v) => v.includes('©xyz'))).toBe(true);

    expectAppErrorCode(() => assertCleanMp4OrThrow(dirty), 'ERR_EXPORT_METADATA_VERIFY_FAILED');
  });

  it('rejects other forbidden metadata atoms (meta, uuid, XMP_, cprt, gpmd, tmcd, loci, Exif, exif, ID32, xyz )', () => {
    for (const tag of [
      'meta',
      'uuid',
      'XMP_',
      'cprt',
      'gpmd',
      'tmcd',
      'loci',
      'Exif',
      'exif',
      'ID32',
      'xyz ',
      '©mak',
      '©too',
    ]) {
      const box = makeBox(tag, new Uint8Array(16));
      const dirty = makeMinimalCleanMp4({ extraMoovBoxes: [box] });
      const res = verifyCleanMp4(dirty);
      expect(res.ok).toBe(false);
      expect(res.violations.some((v) => v.includes(tag))).toBe(true);
      expectAppErrorCode(() => assertCleanMp4OrThrow(dirty), 'ERR_EXPORT_METADATA_VERIFY_FAILED');
    }
  });

  it('rejects non-zero v0 mvhd creation_time and modification_time', () => {
    const dirty = makeMinimalCleanMp4({ mvhd: makeMvhdV0(3789000000, 0) });
    const res = verifyCleanMp4(dirty);
    expect(res.ok).toBe(false);
    expect(res.violations.some((v) => v.includes('mvhd') && v.includes('creation_time'))).toBe(true);
  });

  it('rejects non-zero v1 64-bit timestamps in mvhd, tkhd, and mdhd', () => {
    const dirtyMvhd = makeMinimalCleanMp4({ mvhd: makeMvhdV1(0n, 1n << 40n) });
    expect(verifyCleanMp4(dirtyMvhd).ok).toBe(false);

    const dirtyTkhd = makeMinimalCleanMp4({
      tracks: [makeTrack({ tkhd: makeTkhdV1(1n << 35n, 0n) })],
    });
    expect(verifyCleanMp4(dirtyTkhd).ok).toBe(false);

    const dirtyMdhd = makeMinimalCleanMp4({
      tracks: [makeTrack({ mdhd: makeMdhdV1(0n, 1234567890123n) })],
    });
    expect(verifyCleanMp4(dirtyMdhd).ok).toBe(false);
  });

  it('rejects forbidden hdlr handlers (e.g. gpmd, tmcd, meta) and >2 tracks', () => {
    const dirtyHandler = makeMinimalCleanMp4({
      tracks: [makeTrack({ handler: 'vide' }), makeTrack({ handler: 'gpmd' })],
    });
    const resHandler = verifyCleanMp4(dirtyHandler);
    expect(resHandler.ok).toBe(false);
    expect(resHandler.violations.some((v) => v.includes('gpmd'))).toBe(true);

    const tooManyTracks = makeMinimalCleanMp4({
      tracks: [
        makeTrack({ handler: 'vide' }),
        makeTrack({ handler: 'soun' }),
        makeTrack({ handler: 'vide' }),
      ],
    });
    const resTracks = verifyCleanMp4(tooManyTracks);
    expect(resTracks.ok).toBe(false);
    expect(resTracks.trackCount).toBe(3);
  });
});

// ============================================================================
// 3. Asset Integrity (SHA-256 + Constant-Time Verification) Tests
// ============================================================================

describe('assetIntegrity', () => {
  it('computes known SHA-256 hex digest and compares in constant time', async () => {
    const emptyBuf = new ArrayBuffer(0);
    expect(await sha256Hex(emptyBuf)).toBe(
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    );

    const abc = toArrayBuffer(new TextEncoder().encode('abc'));
    const abcHash = await sha256Hex(abc);
    expect(abcHash).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');

    expect(constantTimeEqual(abcHash, abcHash)).toBe(true);
    expect(constantTimeEqual(abcHash, abcHash.slice(0, -1) + 'e')).toBe(false);
    expect(constantTimeEqual(abcHash, abcHash.slice(0, 10))).toBe(false);
  });

  it('fetches and verifies matching self-hosted asset, and rejects tampered/external assets', async () => {
    const payload = toArrayBuffer(new Uint8Array([10, 20, 30, 40, 50, 60]));
    const hash = await sha256Hex(payload);

    const manifest = {
      'model.onnx': {
        url: './models/model.onnx?v=deadbeef1234',
        sha256: hash,
        byteLength: payload.byteLength,
      },
      'external.onnx': {
        url: 'https://evil.example/model.onnx',
        sha256: hash,
        byteLength: payload.byteLength,
      },
    } as const;

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      return new Response(payload.slice(0), { status: 200 });
    });

    const verified = await fetchVerifiedAsset('model.onnx', manifest);
    expect(verified.byteLength).toBe(payload.byteLength);
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // Tampered single byte with same length -> ERR_ASSET_INTEGRITY_MISMATCH
    fetchSpy.mockImplementationOnce(async () => {
      const tampered = new Uint8Array(payload.slice(0));
      tampered[3] = (tampered[3] ?? 0) ^ 0x01;
      return new Response(tampered, { status: 200 });
    });
    await expectAsyncAppErrorCode(
      () => fetchVerifiedAsset('model.onnx', manifest),
      'ERR_ASSET_INTEGRITY_MISMATCH',
    );

    // Tampered length -> ERR_ASSET_INTEGRITY_MISMATCH
    fetchSpy.mockImplementationOnce(async () => {
      return new Response(new Uint8Array([10, 20]), { status: 200 });
    });
    await expectAsyncAppErrorCode(
      () => fetchVerifiedAsset('model.onnx', manifest),
      'ERR_ASSET_INTEGRITY_MISMATCH',
    );

    // Missing manifest entry -> ERR_ASSET_INTEGRITY_MISMATCH
    await expectAsyncAppErrorCode(
      () => fetchVerifiedAsset('unknown.wasm', manifest),
      'ERR_ASSET_INTEGRITY_MISMATCH',
    );

    // External URL in manifest -> ERR_ASSET_INTEGRITY_MISMATCH (no fetch attempted)
    const callsBefore = fetchSpy.mock.calls.length;
    await expectAsyncAppErrorCode(
      () => fetchVerifiedAsset('external.onnx', manifest),
      'ERR_ASSET_INTEGRITY_MISMATCH',
    );
    expect(fetchSpy.mock.calls.length).toBe(callsBefore);
  });
});

// ============================================================================
// 4. Privacy Evaluator Tests
// ============================================================================

describe('privacyEvaluator', () => {
  it('always returns high privacy for solid_mask', () => {
    const result = evaluatePrivacy(
      { ...BASE_SETTINGS, style: 'solid_mask', coarseness: 1, scalePct: 90 },
      [400, 120],
      1080,
    );
    expect(result.level).toBe('high');
    expect(result.worstBlocksAcrossHead).toBe(1);
  });

  it('returns high privacy for default adaptive settings', () => {
    const result = evaluatePrivacy(BASE_SETTINGS, [120, 260], 1080);
    expect(result.level).toBe('high');
    expect(result.worstBlocksAcrossHead).toBeLessThanOrEqual(MOSAIC_DEFAULTS.SAFE_BLOCKS_HIGH_MAX);
  });

  it('returns standard privacy when coarseness is moderate (5) and scale is adequate', () => {
    const result = evaluatePrivacy({ ...BASE_SETTINGS, coarseness: 5, scalePct: 120 }, [300], 1080);
    expect(result.level).toBe('standard');
  });

  it('returns low privacy when coarseness is too fine (1) or coverage scale is too small (90%)', () => {
    const fine = evaluatePrivacy({ ...BASE_SETTINGS, coarseness: 1, scalePct: 135 }, [300], 1080);
    expect(fine.level).toBe('low');

    const smallScale = evaluatePrivacy(
      { ...BASE_SETTINGS, coarseness: 8, scalePct: 90 },
      [200],
      1080,
    );
    expect(smallScale.level).toBe('low');
  });

  it('evaluates worst-case (largest) head across Scene 1 and Scene 2 in fixed mode', () => {
    // Distant head (60px) looks safe with 24px tiles (2.5 blocks),
    // but close-up head (320px) yields 13.33 blocks -> must be flagged low!
    const result = evaluatePrivacy(
      { ...BASE_SETTINGS, sizingMode: 'fixed', fixedTilePx: 24, scalePct: 135 },
      [60, 320],
      1080,
    );
    expect(result.level).toBe('low');
    expect(result.worstBlocksAcrossHead).toBeGreaterThan(MOSAIC_DEFAULTS.SAFE_BLOCKS_STANDARD_MAX);
  });
});

// ============================================================================
// 5. Exclusive Tab Lock Tests
// ============================================================================

describe('webLock', () => {
  it('throws ERR_TAB_LOCK_CONFLICT when another tab holds the exclusive job lock', async () => {
    const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks');
    let lockHeld = false;

    const mockLocks = {
      request: vi.fn(
        async (
          name: string,
          options: LockOptions,
          callback: (lock: Lock | null) => Promise<void> | void,
        ) => {
          if (options.ifAvailable && lockHeld) {
            return callback(null);
          }
          lockHeld = true;
          try {
            await callback({ name, mode: options.mode ?? 'exclusive' });
          } finally {
            lockHeld = false;
          }
          return undefined;
        },
      ),
    };

    Object.defineProperty(navigator, 'locks', {
      value: mockLocks,
      configurable: true,
    });

    try {
      const onRelease = vi.fn();
      const handle = await acquireExclusiveJobLock(onRelease);
      expect(handle.isHeld).toBe(true);

      await expectAsyncAppErrorCode(() => acquireExclusiveJobLock(), 'ERR_TAB_LOCK_CONFLICT');

      await handle.release();
      expect(handle.isHeld).toBe(false);
      expect(onRelease).toHaveBeenCalledTimes(1);

      // Re-acquiring succeeds after release
      const handle2 = await acquireExclusiveJobLock();
      expect(handle2.isHeld).toBe(true);
      await handle2.release();
    } finally {
      if (originalLocks) {
        Object.defineProperty(navigator, 'locks', originalLocks);
      } else {
        Object.defineProperty(navigator, 'locks', {
          value: undefined,
          configurable: true,
        });
      }
    }
  });
});

// ============================================================================
// 6. Preflight File API, OPFS Ephemeral Storage & WakeLock Tests
// ============================================================================

interface MockFileNode {
  kind: 'file';
  name: string;
  data: Uint8Array;
}

interface MockDirNode {
  kind: 'directory';
  name: string;
  children: Map<string, MockFileNode | MockDirNode>;
}

function createMockOpfsDirHandle(node: MockDirNode): FileSystemDirectoryHandle {
  const handle = {
    kind: 'directory' as const,
    name: node.name,
    async getDirectoryHandle(name: string, options?: { create?: boolean }) {
      const existing = node.children.get(name);
      if (existing && existing.kind === 'directory') {
        return createMockOpfsDirHandle(existing);
      }
      if (!options?.create) {
        throw new DOMException('Not found', 'NotFoundError');
      }
      const created: MockDirNode = { kind: 'directory', name, children: new Map() };
      node.children.set(name, created);
      return createMockOpfsDirHandle(created);
    },
    async getFileHandle(name: string, options?: { create?: boolean }) {
      let existing = node.children.get(name);
      if (!existing) {
        if (!options?.create) {
          throw new DOMException('Not found', 'NotFoundError');
        }
        existing = { kind: 'file', name, data: new Uint8Array(0) };
        node.children.set(name, existing);
      }
      if (existing.kind !== 'file') {
        throw new DOMException('Type mismatch', 'TypeMismatchError');
      }
      const fileNode = existing;
      return {
        kind: 'file' as const,
        name: fileNode.name,
        async getFile() {
          return new File([toArrayBuffer(fileNode.data)], fileNode.name);
        },
        async createWritable() {
          let pending = new Uint8Array(0);
          return {
            async write(chunk: unknown) {
              if (typeof chunk === 'string') {
                pending = new TextEncoder().encode(chunk);
              } else if (chunk instanceof ArrayBuffer) {
                pending = new Uint8Array(chunk.slice(0));
              } else if (chunk instanceof Uint8Array) {
                pending = new Uint8Array(chunk);
              } else if (chunk instanceof Blob) {
                pending = new Uint8Array(await chunk.arrayBuffer());
              }
            },
            async close() {
              fileNode.data = pending;
            },
            async abort() {
              pending = new Uint8Array(0);
            },
          };
        },
      };
    },
    async removeEntry(name: string) {
      if (!node.children.has(name)) {
        throw new DOMException('Not found', 'NotFoundError');
      }
      node.children.delete(name);
    },
    async *entries() {
      for (const [entryName, child] of node.children.entries()) {
        if (child.kind === 'directory') {
          yield [entryName, createMockOpfsDirHandle(child)] as const;
        } else {
          yield [entryName, { kind: 'file' as const, name: child.name }] as const;
        }
      }
    },
  };
  return handle as unknown as FileSystemDirectoryHandle;
}

describe('opfsSession and File preflight', () => {
  it('validates a File via validateMediaFilePreflight', async () => {
    const cleanMp4 = makeMinimalCleanMp4();
    const file = new File([cleanMp4], 'sample.mp4', { type: 'video/mp4' });
    const res = await validateMediaFilePreflight(file, DESKTOP_OPTS);
    expect(res.format).toBe('mp4');
    expect(res.sampleCount).toBe(120);
  });

  it('checks quota, manages ephemeral session chunks, sweeps orphans/expired, and wipes all', async () => {
    const originalStorage = Object.getOwnPropertyDescriptor(navigator, 'storage');
    const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks');

    const rootNode: MockDirNode = { kind: 'directory', name: '', children: new Map() };
    const heldLocks = new Set<string>();

    Object.defineProperty(navigator, 'storage', {
      configurable: true,
      value: {
        estimate: vi.fn(async () => ({ quota: 200 * 1024 * 1024, usage: 50 * 1024 * 1024 })),
        getDirectory: vi.fn(async () => createMockOpfsDirHandle(rootNode)),
      },
    });

    Object.defineProperty(navigator, 'locks', {
      configurable: true,
      value: {
        request: vi.fn(
          async (
            name: string,
            options: LockOptions,
            callback: (lock: Lock | null) => Promise<unknown> | unknown,
          ) => {
            if (options.ifAvailable && heldLocks.has(name)) {
              return callback(null);
            }
            heldLocks.add(name);
            try {
              return await callback({ name, mode: options.mode ?? 'exclusive' });
            } finally {
              heldLocks.delete(name);
            }
          },
        ),
      },
    });

    try {
      const okQuota = await checkStorageQuota(50 * 1024 * 1024);
      expect(okQuota.ok).toBe(true);

      const badQuota = await checkStorageQuota(200 * 1024 * 1024);
      expect(badQuota.ok).toBe(false);

      const session = await createSession('job-active');
      await session.writeChunk('seg-000.bin', new Uint8Array([1, 2, 3, 4]));
      await session.writePass1Metadata({ frames: 42 });
      await session.writeOutputMp4(new Uint8Array([9, 8, 7]));

      expect(await session.readChunk('seg-000.bin')).toEqual(new Uint8Array([1, 2, 3, 4]));
      expect(await session.listChunks()).toEqual(['seg-000.bin']);
      expect(await session.readPass1Metadata<{ frames: number }>()).toEqual({ frames: 42 });
      expect(new Uint8Array((await session.readOutputMp4()) ?? new ArrayBuffer(0))).toEqual(
        new Uint8Array([9, 8, 7]),
      );

      // Create an expired unlocked orphan directory directly under ephemeral-sessions
      const sessionsDir = rootNode.children.get(CHECKPOINT_CONFIG.OPFS_ROOT_DIR) as MockDirNode;
      const expiredTime = Date.now() - CHECKPOINT_CONFIG.SESSION_TTL_MS - 10_000;
      sessionsDir.children.set('job-expired', {
        kind: 'directory',
        name: 'job-expired',
        children: new Map([
          [
            'session-meta.json',
            {
              kind: 'file',
              name: 'session-meta.json',
              data: new TextEncoder().encode(
                JSON.stringify({
                  jobId: 'job-expired',
                  createdAt: expiredTime,
                  updatedAt: expiredTime,
                  expiresAt: expiredTime + 1000,
                  recoverable: true,
                }),
              ),
            },
          ],
        ]),
      });

      // Sweep must remove expired orphan while sparing the actively locked `job-active`
      const swept = await sweepOrphanSessions();
      expect(swept).toBe(1);
      expect(sessionsDir.children.has('job-expired')).toBe(false);
      expect(sessionsDir.children.has('job-active')).toBe(true);

      await session.cleanup();
      expect(sessionsDir.children.has('job-active')).toBe(false);

      // Panic wipe removes the root ephemeral-sessions directory cleanly
      await createSession('job-wipe-me');
      await wipeAllSessions();
      expect(rootNode.children.has(CHECKPOINT_CONFIG.OPFS_ROOT_DIR)).toBe(false);
    } finally {
      if (originalStorage) {
        Object.defineProperty(navigator, 'storage', originalStorage);
      } else {
        Object.defineProperty(navigator, 'storage', { value: undefined, configurable: true });
      }
      if (originalLocks) {
        Object.defineProperty(navigator, 'locks', originalLocks);
      } else {
        Object.defineProperty(navigator, 'locks', { value: undefined, configurable: true });
      }
    }
  });
});

describe('WakeLockController', () => {
  it('acquires, tracks state, and releases screen wake lock cleanly', async () => {
    const originalWakeLock = Object.getOwnPropertyDescriptor(navigator, 'wakeLock');
    let released = false;

    const releaseSpy = vi.fn(async () => {
      released = true;
    });

    const mockSentinel = {
      get released() {
        return released;
      },
      type: 'screen' as const,
      release: releaseSpy,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    };

    Object.defineProperty(navigator, 'wakeLock', {
      configurable: true,
      value: {
        request: vi.fn(async () => mockSentinel),
      },
    });

    try {
      const states: boolean[] = [];
      const controller = new WakeLockController((active) => states.push(active));
      expect(controller.isSupported()).toBe(true);
      expect(await controller.acquire()).toBe(true);
      expect(controller.isActive()).toBe(true);

      await controller.release();
      expect(controller.isActive()).toBe(false);
      expect(releaseSpy).toHaveBeenCalledTimes(1);
      expect(states).toEqual([true, false]);
    } finally {
      if (originalWakeLock) {
        Object.defineProperty(navigator, 'wakeLock', originalWakeLock);
      } else {
        Object.defineProperty(navigator, 'wakeLock', { value: undefined, configurable: true });
      }
    }
  });
});
