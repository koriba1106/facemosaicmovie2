import { MEDIA_LIMITS } from '../config/constants';
import type { ContainerFormat } from '../types/domain';
import { AppError } from '../types/errors';

export interface PreflightOptions {
  isMobile: boolean;
  deviceMemoryGb: number;
}

export interface PreflightResult {
  format: ContainerFormat;
  boxCount: number;
  maxDepth: number;
  sampleCount: number;
}

const ALLOWED_ISOBMFF_BRANDS = new Set<string>([
  'isom',
  'iso2',
  'mp41',
  'mp42',
  'avc1',
  'qt  ',
  'M4V ',
  'hev1',
  'hvc1',
  'av01',
  '3gp4',
  '3gp5',
  'mp71',
  'dash',
]);

/** Container box types whose payloads directly contain child boxes */
const ISOBMFF_CONTAINER_BOXES = new Set<string>([
  'moov',
  'trak',
  'mdia',
  'minf',
  'stbl',
  'edts',
  'dinf',
  'mvex',
  'moof',
  'traf',
  'udta',
  'ilst',
  'tref',
  'sinf',
  'schi',
  'iprp',
  'ipco',
  'rinf',
  'strk',
  'strd',
]);

/** QuickTime Reference Movie atoms (external URL / alias reference vectors) */
const EXTERNAL_REF_BOXES = new Set<string>(['rmra', 'rmda', 'rdrf']);

/** Variable-size stsz/stz2 sample cap (allows >5-min trimmable videos to reach DurationGuard) */
const MAX_VARIABLE_STSZ_SAMPLES = 120_000;

/** Maximum ftyp box size (prevents HTML polyglots like `<!--ftyp` where 0x3C212D2D ~ 1GB) */
const MAX_FTYP_BOX_BYTES = 4096;

/** Maximum bytes read directly into memory for single-pass file preflight */
const DIRECT_READ_THRESHOLD_BYTES = 16 * 1024 * 1024;

/** Maximum cumulative metadata bytes inspected when streaming large files */
const MAX_STREAMED_METADATA_BYTES = 32 * 1024 * 1024;

function computeMaxFileBytes(options: PreflightOptions): number {
  if (options.isMobile || (options.deviceMemoryGb > 0 && options.deviceMemoryGb <= 4)) {
    return MEDIA_LIMITS.MOBILE_MAX_FILE_BYTES;
  }
  if (options.deviceMemoryGb > 8) {
    return MEDIA_LIMITS.ABSOLUTE_MAX_FILE_BYTES;
  }
  return Math.min(MEDIA_LIMITS.DESKTOP_MAX_FILE_BYTES, MEDIA_LIMITS.ABSOLUTE_MAX_FILE_BYTES);
}

function readFourCC(view: DataView, offset: number): string {
  return String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3),
  );
}

function readBigUint64Safe(view: DataView, offset: number): number {
  const value = view.getBigUint64(offset, false);
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }
  return Number(value);
}

interface ParsedBoxHeader {
  type: string;
  headerSize: number;
  boxSize: number;
  boxEnd: number;
}

function parseBoxHeader(
  view: DataView,
  offset: number,
  parentEnd: number,
  totalFileSize: number,
  isTopLevel: boolean,
): ParsedBoxHeader {
  if (offset + 8 > parentEnd) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }
  const size32 = view.getUint32(offset, false);
  const type = readFourCC(view, offset + 4);

  let headerSize = 8;
  let boxSize = size32;

  if (size32 === 1) {
    if (offset + 16 > parentEnd) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    headerSize = 16;
    boxSize = readBigUint64Safe(view, offset + 8);
    if (boxSize < 16) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
  } else if (size32 === 0) {
    boxSize = (isTopLevel ? totalFileSize : parentEnd) - offset;
    if (boxSize < 8) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
  } else if (size32 < 8) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  const boxEnd = offset + boxSize;
  if (!Number.isSafeInteger(boxEnd) || boxEnd < offset + headerSize) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  if (isTopLevel) {
    if (boxEnd > totalFileSize) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
  } else if (boxEnd > parentEnd) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  return { type, headerSize, boxSize, boxEnd };
}

interface IsoBmffWalkState {
  boxCount: number;
  maxDepth: number;
  sampleCount: number;
}

function validateDrefBox(
  view: DataView,
  payloadStart: number,
  boxEnd: number,
  depth: number,
  state: IsoBmffWalkState,
): void {
  // FullBox: 4 bytes version+flags, 4 bytes entry_count
  if (payloadStart + 8 > boxEnd) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }
  const entryCount = view.getUint32(payloadStart + 4, false);
  if (entryCount > MEDIA_LIMITS.MAX_CONTAINER_BOXES) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  const entryDepth = depth + 1;
  if (entryDepth > MEDIA_LIMITS.MAX_CONTAINER_DEPTH) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }
  if (entryCount > 0 && entryDepth > state.maxDepth) {
    state.maxDepth = entryDepth;
  }

  let cursor = payloadStart + 8;
  for (let i = 0; i < entryCount; i++) {
    if (cursor + 12 > boxEnd) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    state.boxCount += 1;
    if (state.boxCount > MEDIA_LIMITS.MAX_CONTAINER_BOXES) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    const entrySize = view.getUint32(cursor, false);
    if (entrySize < 12 || cursor + entrySize > boxEnd) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    const entryType = readFourCC(view, cursor + 4);

    // FullBox flags are bytes 9..11 of the entry (24-bit unsigned)
    const flags =
      (view.getUint8(cursor + 9) << 16) |
      (view.getUint8(cursor + 10) << 8) |
      view.getUint8(cursor + 11);

    // Self-contained media data MUST have flag bit 0x000001 set
    if ((flags & 0x000001) === 0) {
      throw new AppError('ERR_MEDIA_EXTERNAL_REF');
    }

    // Reject non-empty external URL/URN payload even if self-contained flag bit 0x1 is spoofed
    if ((entryType === 'url ' || entryType === 'urn ') && entrySize > 12) {
      throw new AppError('ERR_MEDIA_EXTERNAL_REF');
    }

    cursor += entrySize;
  }
}

function validateStszBox(
  boxType: string,
  view: DataView,
  payloadStart: number,
  boxEnd: number,
  state: IsoBmffWalkState,
): void {
  // FullBox: 4 bytes version+flags, 4 bytes sample_size (or reserved+field_size in stz2), 4 bytes sample_count
  if (payloadStart + 12 > boxEnd) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }
  const sampleCount = view.getUint32(payloadStart + 8, false);

  if (boxType === 'stsz') {
    const sampleSize = view.getUint32(payloadStart + 4, false);
    // Only apply per-sample table cap & bounds check when sampleSize === 0 (variable-size table).
    // Constant-size PCM audio has sampleSize > 0 and 0 table bytes.
    if (sampleSize === 0) {
      if (sampleCount > MAX_VARIABLE_STSZ_SAMPLES) {
        throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
      }
      if (payloadStart + 12 + sampleCount * 4 > boxEnd) {
        throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
      }
    }
  } else {
    // stz2 compact sample size box always carries a per-sample table
    if (sampleCount > MAX_VARIABLE_STSZ_SAMPLES) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    const fieldSize = view.getUint8(payloadStart + 7);
    if (fieldSize !== 4 && fieldSize !== 8 && fieldSize !== 16) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    const tableBytes = Math.ceil((sampleCount * fieldSize) / 8);
    if (payloadStart + 12 + tableBytes > boxEnd) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
  }

  if (sampleCount > state.sampleCount) {
    state.sampleCount = sampleCount;
  }
}

function resolveMetaChildrenStart(view: DataView, payloadStart: number, boxEnd: number): number {
  // ISO-BMFF `meta` is a FullBox (4-byte version+flags), whereas QuickTime `meta` has children directly.
  if (payloadStart + 12 <= boxEnd) {
    const version = view.getUint8(payloadStart);
    const possibleChildType = readFourCC(view, payloadStart + 8);
    if (
      version === 0 &&
      (possibleChildType === 'hdlr' ||
        possibleChildType === 'ilst' ||
        possibleChildType === 'keys' ||
        possibleChildType === 'pitm' ||
        possibleChildType === 'iinf' ||
        possibleChildType === 'iloc' ||
        possibleChildType === 'xml ' ||
        possibleChildType === 'bxml')
    ) {
      return payloadStart + 4;
    }
  }
  return payloadStart;
}

function walkIsoBmffRange(
  view: DataView,
  start: number,
  end: number,
  depth: number,
  totalFileSize: number,
  isTopLevel: boolean,
  state: IsoBmffWalkState,
): void {
  if (depth > MEDIA_LIMITS.MAX_CONTAINER_DEPTH) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  let offset = start;
  while (offset < end) {
    if (offset + 8 > end) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    const header = parseBoxHeader(view, offset, end, totalFileSize, isTopLevel);
    state.boxCount += 1;
    if (state.boxCount > MEDIA_LIMITS.MAX_CONTAINER_BOXES) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    if (depth > state.maxDepth) {
      state.maxDepth = depth;
    }

    const payloadStart = offset + header.headerSize;

    // Reject compressed QuickTime movie atoms (decompression bomb vector)
    if (header.type === 'cmov') {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    // Reject QuickTime Reference Movie atoms (external resource fetch vector)
    if (EXTERNAL_REF_BOXES.has(header.type)) {
      throw new AppError('ERR_MEDIA_EXTERNAL_REF');
    }

    // If buffer is a partial slice of a larger file and this top-level non-container box extends past buffer, stop walking
    if (isTopLevel && header.boxEnd > end) {
      if (
        header.type === 'mdat' ||
        header.type === 'free' ||
        header.type === 'skip' ||
        header.type === 'wide'
      ) {
        break;
      }
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    if (header.type === 'dref') {
      validateDrefBox(view, payloadStart, header.boxEnd, depth, state);
    } else if (header.type === 'stsz' || header.type === 'stz2') {
      validateStszBox(header.type, view, payloadStart, header.boxEnd, state);
    } else if (header.type === 'meta') {
      const childStart = resolveMetaChildrenStart(view, payloadStart, header.boxEnd);
      if (childStart < header.boxEnd) {
        walkIsoBmffRange(view, childStart, header.boxEnd, depth + 1, totalFileSize, false, state);
      }
    } else if (ISOBMFF_CONTAINER_BOXES.has(header.type)) {
      walkIsoBmffRange(view, payloadStart, header.boxEnd, depth + 1, totalFileSize, false, state);
    }

    offset = header.boxEnd;
  }
}

function detectIsoBmffFormat(view: DataView, fileSize: number): ContainerFormat | null {
  if (view.byteLength < 16) {
    return null;
  }
  if (readFourCC(view, 4) !== 'ftyp') {
    return null;
  }

  const ftypSize = view.getUint32(0, false);
  // Strict bounds prevent polyglots such as `<!--ftyp...` (0x3C212D2D ~ 1GB)
  if (
    ftypSize < 16 ||
    ftypSize > MAX_FTYP_BOX_BYTES ||
    ftypSize > fileSize ||
    ftypSize > view.byteLength ||
    ftypSize % 4 !== 0
  ) {
    return null;
  }

  const majorBrand = readFourCC(view, 8);
  let hasAllowedBrand = ALLOWED_ISOBMFF_BRANDS.has(majorBrand);

  for (let offset = 16; offset + 4 <= ftypSize; offset += 4) {
    const compatBrand = readFourCC(view, offset);
    if (ALLOWED_ISOBMFF_BRANDS.has(compatBrand)) {
      hasAllowedBrand = true;
    }
  }

  if (!hasAllowedBrand) {
    return null;
  }

  return majorBrand === 'qt  ' ? 'mov' : 'mp4';
}

interface EbmlVint {
  value: number;
  length: number;
  isUnknownSize: boolean;
}

function readEbmlVint(bytes: Uint8Array, offset: number, maskLeadingBit: boolean): EbmlVint | null {
  if (offset >= bytes.length) {
    return null;
  }
  const first = bytes[offset];
  if (first === undefined || first === 0) {
    return null;
  }

  let length = 1;
  let mask = 0x80;
  while (length <= 8 && (first & mask) === 0) {
    mask >>= 1;
    length += 1;
  }
  if (length > 8 || offset + length > bytes.length) {
    return null;
  }

  const firstMasked = first & (mask - 1);
  let allOnes = maskLeadingBit && firstMasked === mask - 1;
  let value = maskLeadingBit ? firstMasked : first;
  for (let i = 1; i < length; i++) {
    const b = bytes[offset + i];
    if (b === undefined) {
      return null;
    }
    if (b !== 0xff) {
      allOnes = false;
    }
    value = value * 256 + b;
    if (!Number.isSafeInteger(value) && !allOnes) {
      return null;
    }
  }

  return { value, length, isUnknownSize: allOnes };
}

function detectAndValidateEbml(bytes: Uint8Array, fileSize: number): PreflightResult | null {
  if (
    bytes.length < 12 ||
    bytes[0] !== 0x1a ||
    bytes[1] !== 0x45 ||
    bytes[2] !== 0xdf ||
    bytes[3] !== 0xa3
  ) {
    return null;
  }

  const headerSizeVint = readEbmlVint(bytes, 4, true);
  if (
    !headerSizeVint ||
    headerSizeVint.isUnknownSize ||
    headerSizeVint.value <= 0 ||
    headerSizeVint.value > 4096
  ) {
    throw new AppError('ERR_MEDIA_INVALID_MAGIC');
  }

  const headerStart = 4 + headerSizeVint.length;
  const headerEnd = headerStart + headerSizeVint.value;
  if (headerEnd > bytes.length || headerStart >= headerEnd) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  let cursor = headerStart;
  let docType: string | null = null;
  let boxCount = 1;

  while (cursor < headerEnd) {
    const idVint = readEbmlVint(bytes, cursor, false);
    if (!idVint) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    cursor += idVint.length;

    const sizeVint = readEbmlVint(bytes, cursor, true);
    if (!sizeVint || sizeVint.isUnknownSize) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    cursor += sizeVint.length;

    if (cursor + sizeVint.value > headerEnd) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    boxCount += 1;
    if (boxCount > MEDIA_LIMITS.MAX_CONTAINER_BOXES) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    // EBML DocType element ID = 0x4282
    if (idVint.value === 0x4282) {
      let str = '';
      for (let i = 0; i < sizeVint.value; i++) {
        const ch = bytes[cursor + i];
        if (ch === undefined || ch === 0) {
          break;
        }
        str += String.fromCharCode(ch);
      }
      docType = str;
    }

    cursor += sizeVint.value;
  }

  if (docType !== 'webm' && docType !== 'matroska') {
    throw new AppError('ERR_MEDIA_INVALID_MAGIC');
  }

  // Verify presence and size bounds of Matroska/WebM Segment element (ID 0x18538067)
  let segCursor = headerEnd;
  let foundSegment = false;
  while (segCursor < bytes.length) {
    const elemId = readEbmlVint(bytes, segCursor, false);
    if (!elemId) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    segCursor += elemId.length;

    const elemSize = readEbmlVint(bytes, segCursor, true);
    if (!elemSize) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }
    segCursor += elemSize.length;

    boxCount += 1;
    if (boxCount > MEDIA_LIMITS.MAX_CONTAINER_BOXES) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    // Matroska Segment ID = 0x18538067
    if (elemId.value === 0x18538067) {
      if (!elemSize.isUnknownSize) {
        if (elemSize.value <= 0 || segCursor + elemSize.value > fileSize) {
          throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
        }
      }
      foundSegment = true;
      break;
    }

    // Allow EBML Void (0xEC) or CRC-32 (0xBF) padding before Segment
    if (elemId.value === 0xec || elemId.value === 0xbf) {
      if (elemSize.isUnknownSize || segCursor + elemSize.value > bytes.length) {
        throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
      }
      segCursor += elemSize.value;
      continue;
    }

    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  if (!foundSegment) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  return {
    format: docType === 'webm' ? 'webm' : 'mkv',
    boxCount,
    maxDepth: 2,
    sampleCount: 0,
  };
}

function detectRiffAvi(view: DataView, fileSize: number): ContainerFormat | null {
  if (view.byteLength < 12) {
    return null;
  }
  if (readFourCC(view, 0) !== 'RIFF' || readFourCC(view, 8) !== 'AVI ') {
    return null;
  }

  const riffSize = view.getUint32(4, true);
  // RIFF chunk size must cover at least the 4-byte 'AVI ' form type and must not exceed file bounds
  if (
    riffSize < 4 ||
    riffSize > MEDIA_LIMITS.ABSOLUTE_MAX_FILE_BYTES ||
    riffSize + 8 > fileSize + 16
  ) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  return 'avi';
}

function enforceFileSizeBounds(fileSize: number, options: PreflightOptions): void {
  const maxBytes = computeMaxFileBytes(options);
  if (
    !Number.isFinite(fileSize) ||
    fileSize < MEDIA_LIMITS.MIN_FILE_BYTES ||
    fileSize > maxBytes ||
    fileSize > MEDIA_LIMITS.ABSOLUTE_MAX_FILE_BYTES
  ) {
    throw new AppError('ERR_MEDIA_SIZE_EXCEEDED');
  }
}

/**
 * Pure, synchronous media buffer preflight validator.
 * Checks size ceiling, magic byte allowlist, and recursive ISO-BMFF container guards.
 */
export function validateMediaBufferPreflight(
  buffer: ArrayBuffer,
  fileSize: number,
  options: PreflightOptions,
): PreflightResult {
  enforceFileSizeBounds(fileSize, options);

  if (buffer.byteLength < 12) {
    throw new AppError('ERR_MEDIA_INVALID_MAGIC');
  }

  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  // 1. ISO-BMFF (MP4 / MOV)
  const isoFormat = detectIsoBmffFormat(view, fileSize);
  if (isoFormat !== null) {
    const state: IsoBmffWalkState = {
      boxCount: 0,
      maxDepth: 0,
      sampleCount: 0,
    };
    walkIsoBmffRange(view, 0, buffer.byteLength, 1, fileSize, true, state);
    return {
      format: isoFormat,
      boxCount: state.boxCount,
      maxDepth: state.maxDepth,
      sampleCount: state.sampleCount,
    };
  }

  // 2. EBML (WebM / Matroska)
  const ebmlResult = detectAndValidateEbml(bytes, fileSize);
  if (ebmlResult !== null) {
    return ebmlResult;
  }

  // 3. RIFF AVI
  const aviFormat = detectRiffAvi(view, fileSize);
  if (aviFormat !== null) {
    return {
      format: aviFormat,
      boxCount: 1,
      maxDepth: 1,
      sampleCount: 0,
    };
  }

  throw new AppError('ERR_MEDIA_INVALID_MAGIC');
}

/**
 * Streams top-level ISO-BMFF boxes of a large File without loading `mdat` into memory.
 */
async function validateLargeIsoBmffFile(
  file: File,
  format: ContainerFormat,
): Promise<PreflightResult> {
  const state: IsoBmffWalkState = {
    boxCount: 0,
    maxDepth: 0,
    sampleCount: 0,
  };

  let offset = 0;
  let inspectedMetadataBytes = 0;

  while (offset < file.size) {
    if (offset + 8 > file.size) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    const headerSliceLen = Math.min(16, file.size - offset);
    const headerBuf = await file.slice(offset, offset + headerSliceLen).arrayBuffer();
    const headerView = new DataView(headerBuf);
    const header = parseBoxHeader(headerView, 0, headerBuf.byteLength, file.size - offset, true);

    const absoluteEnd = offset + header.boxSize;
    if (absoluteEnd > file.size) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    if (
      header.type === 'mdat' ||
      header.type === 'free' ||
      header.type === 'skip' ||
      header.type === 'wide'
    ) {
      state.boxCount += 1;
      if (state.boxCount > MEDIA_LIMITS.MAX_CONTAINER_BOXES) {
        throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
      }
      if (state.maxDepth < 1) {
        state.maxDepth = 1;
      }
      offset = absoluteEnd;
      continue;
    }

    if (header.type === 'cmov') {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    if (EXTERNAL_REF_BOXES.has(header.type)) {
      throw new AppError('ERR_MEDIA_EXTERNAL_REF');
    }

    inspectedMetadataBytes += header.boxSize;
    if (inspectedMetadataBytes > MAX_STREAMED_METADATA_BYTES) {
      throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
    }

    const boxBuf = await file.slice(offset, absoluteEnd).arrayBuffer();
    const boxView = new DataView(boxBuf);
    walkIsoBmffRange(boxView, 0, boxBuf.byteLength, 1, boxBuf.byteLength, true, state);

    offset = absoluteEnd;
  }

  return {
    format,
    boxCount: state.boxCount,
    maxDepth: state.maxDepth,
    sampleCount: state.sampleCount,
  };
}

/**
 * Validates a user-selected File before handing it to WebCodecs / demuxer workers.
 */
export async function validateMediaFilePreflight(
  file: File,
  options: PreflightOptions,
): Promise<PreflightResult> {
  enforceFileSizeBounds(file.size, options);

  if (file.size <= DIRECT_READ_THRESHOLD_BYTES) {
    const buffer = await file.arrayBuffer();
    return validateMediaBufferPreflight(buffer, file.size, options);
  }

  // For large files (> 16 MB), inspect header slice first, then stream top-level boxes if ISO-BMFF
  const probeSize = Math.min(8192, file.size);
  const probeBuf = await file.slice(0, probeSize).arrayBuffer();
  const probeView = new DataView(probeBuf);
  const probeBytes = new Uint8Array(probeBuf);

  const isoFormat = detectIsoBmffFormat(probeView, file.size);
  if (isoFormat !== null) {
    return validateLargeIsoBmffFile(file, isoFormat);
  }

  const ebmlResult = detectAndValidateEbml(probeBytes, file.size);
  if (ebmlResult !== null) {
    return ebmlResult;
  }

  const aviFormat = detectRiffAvi(probeView, file.size);
  if (aviFormat !== null) {
    return {
      format: aviFormat,
      boxCount: 1,
      maxDepth: 1,
      sampleCount: 0,
    };
  }

  throw new AppError('ERR_MEDIA_INVALID_MAGIC');
}

/**
 * Validates decoded video dimensions (pixel/resolution bomb defense) and duration cap.
 */
export function validateVideoDimensionsAndDuration(
  width: number,
  height: number,
  durationSec: number,
  trimAllowed: boolean,
): { needsTrim: boolean } {
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width < MEDIA_LIMITS.MIN_DIMENSION_PX ||
    width > MEDIA_LIMITS.MAX_DIMENSION_PX ||
    height < MEDIA_LIMITS.MIN_DIMENSION_PX ||
    height > MEDIA_LIMITS.MAX_DIMENSION_PX
  ) {
    throw new AppError('ERR_MEDIA_RESOLUTION_BOMB');
  }

  if (width * height > MEDIA_LIMITS.MAX_FRAME_PIXELS) {
    throw new AppError('ERR_MEDIA_RESOLUTION_BOMB');
  }

  const aspectRatio = width / height;
  if (aspectRatio < MEDIA_LIMITS.MIN_ASPECT_RATIO || aspectRatio > MEDIA_LIMITS.MAX_ASPECT_RATIO) {
    throw new AppError('ERR_MEDIA_RESOLUTION_BOMB');
  }

  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    throw new AppError('ERR_MEDIA_CORRUPT_CONTAINER');
  }

  if (durationSec > MEDIA_LIMITS.MAX_DURATION_SEC) {
    if (trimAllowed) {
      return { needsTrim: true };
    }
    throw new AppError('ERR_MEDIA_DURATION_EXCEEDED');
  }

  return { needsTrim: false };
}
