import { MEDIA_LIMITS } from '../config/constants';
import { AppError } from '../types/errors';

export interface Mp4VerificationResult {
  ok: boolean;
  violations: string[];
  trackCount: number;
  handlers: string[];
}

const FORBIDDEN_BOX_TYPES = new Set<string>([
  'udta',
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
  '©xyz',
  '©mak',
  '©mod',
  '©swr',
  '©too',
  '©day',
  '©nam',
]);

const ALLOWED_HANDLER_TYPES = new Set<string>(['vide', 'soun']);

const CONTAINER_BOXES = new Set<string>([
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
  'rinf',
  'strk',
  'strd',
]);

const MAX_ALLOWED_TRACKS = 2;

function readFourCC(view: DataView, offset: number): string {
  return String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3),
  );
}

interface VerifyState {
  violations: string[];
  trackCount: number;
  handlers: string[];
  boxCount: number;
  sawFtyp: boolean;
  sawMoov: boolean;
  sawMvhd: boolean;
}

function checkZeroTimestamps(
  boxType: string,
  view: DataView,
  payloadStart: number,
  boxEnd: number,
  violations: string[],
): void {
  if (payloadStart + 4 > boxEnd) {
    violations.push(`${boxType}: truncated FullBox header`);
    return;
  }

  const version = view.getUint8(payloadStart);
  if (version === 0) {
    if (payloadStart + 12 > boxEnd) {
      violations.push(`${boxType}: truncated v0 header`);
      return;
    }
    const creationTime = view.getUint32(payloadStart + 4, false);
    const modificationTime = view.getUint32(payloadStart + 8, false);
    if (creationTime !== 0) {
      violations.push(`${boxType}: non-zero creation_time (${creationTime})`);
    }
    if (modificationTime !== 0) {
      violations.push(`${boxType}: non-zero modification_time (${modificationTime})`);
    }
  } else if (version === 1) {
    if (payloadStart + 20 > boxEnd) {
      violations.push(`${boxType}: truncated v1 header`);
      return;
    }
    const creationTime = view.getBigUint64(payloadStart + 4, false);
    const modificationTime = view.getBigUint64(payloadStart + 12, false);
    if (creationTime !== 0n) {
      violations.push(`${boxType}: non-zero v1 creation_time (${creationTime.toString()})`);
    }
    if (modificationTime !== 0n) {
      violations.push(`${boxType}: non-zero v1 modification_time (${modificationTime.toString()})`);
    }
  } else {
    violations.push(`${boxType}: unsupported box version (${version})`);
  }
}

function checkHandlerBox(
  view: DataView,
  payloadStart: number,
  boxEnd: number,
  state: VerifyState,
): void {
  // FullBox: 4 bytes version+flags, 4 bytes pre_defined, 4 bytes handler_type
  if (payloadStart + 12 > boxEnd) {
    state.violations.push('hdlr: truncated handler box');
    return;
  }
  const handlerType = readFourCC(view, payloadStart + 8);
  state.handlers.push(handlerType);
  if (!ALLOWED_HANDLER_TYPES.has(handlerType)) {
    state.violations.push(`hdlr: forbidden handler_type "${handlerType}"`);
  }
}

function resolveMetaChildrenStart(view: DataView, payloadStart: number, boxEnd: number): number {
  if (payloadStart + 12 <= boxEnd) {
    const version = view.getUint8(payloadStart);
    const nextType = readFourCC(view, payloadStart + 8);
    if (
      version === 0 &&
      (nextType === 'hdlr' || nextType === 'ilst' || nextType === 'keys' || nextType === 'xml ')
    ) {
      return payloadStart + 4;
    }
  }
  return payloadStart;
}

function walkAndVerify(
  view: DataView,
  start: number,
  end: number,
  depth: number,
  parentType: string | null,
  state: VerifyState,
): void {
  if (depth > MEDIA_LIMITS.MAX_CONTAINER_DEPTH) {
    state.violations.push(`Container depth exceeds maximum (${MEDIA_LIMITS.MAX_CONTAINER_DEPTH})`);
    return;
  }

  let offset = start;
  while (offset < end) {
    if (offset + 8 > end) {
      state.violations.push(`Truncated box header at offset ${offset}`);
      return;
    }

    const size32 = view.getUint32(offset, false);
    const type = readFourCC(view, offset + 4);

    let headerSize = 8;
    let boxSize = size32;

    if (size32 === 1) {
      if (offset + 16 > end) {
        state.violations.push(`${type}: truncated 64-bit box header at offset ${offset}`);
        return;
      }
      headerSize = 16;
      const size64 = view.getBigUint64(offset + 8, false);
      if (size64 < 16n || size64 > BigInt(Number.MAX_SAFE_INTEGER)) {
        state.violations.push(`${type}: invalid 64-bit box size`);
        return;
      }
      boxSize = Number(size64);
    } else if (size32 === 0) {
      boxSize = end - offset;
    } else if (size32 < 8) {
      state.violations.push(`${type}: invalid box size (${size32})`);
      return;
    }

    const boxEnd = offset + boxSize;
    if (boxEnd > end || boxEnd < offset + headerSize) {
      state.violations.push(`${type}: box extends past parent boundary`);
      return;
    }

    state.boxCount += 1;
    if (state.boxCount > MEDIA_LIMITS.MAX_CONTAINER_BOXES) {
      state.violations.push(`Box count exceeds maximum (${MEDIA_LIMITS.MAX_CONTAINER_BOXES})`);
      return;
    }

    const payloadStart = offset + headerSize;

    if (depth === 1 && type === 'ftyp') {
      state.sawFtyp = true;
    } else if (depth === 1 && type === 'moov') {
      state.sawMoov = true;
    }

    if (parentType === 'moov' && type === 'trak') {
      state.trackCount += 1;
    }

    // Forbidden metadata / GPS / proprietary atom check (including any QuickTime ©-prefixed atom)
    if (FORBIDDEN_BOX_TYPES.has(type) || view.getUint8(offset + 4) === 0xa9) {
      state.violations.push(`Forbidden metadata box "${type}"`);
    }

    if (type === 'mvhd') {
      state.sawMvhd = true;
      checkZeroTimestamps('mvhd', view, payloadStart, boxEnd, state.violations);
    } else if (type === 'tkhd') {
      checkZeroTimestamps('tkhd', view, payloadStart, boxEnd, state.violations);
    } else if (type === 'mdhd') {
      checkZeroTimestamps('mdhd', view, payloadStart, boxEnd, state.violations);
    } else if (type === 'hdlr') {
      checkHandlerBox(view, payloadStart, boxEnd, state);
    }

    if (type === 'meta') {
      const childStart = resolveMetaChildrenStart(view, payloadStart, boxEnd);
      if (childStart < boxEnd) {
        walkAndVerify(view, childStart, boxEnd, depth + 1, type, state);
      }
    } else if (CONTAINER_BOXES.has(type)) {
      walkAndVerify(view, payloadStart, boxEnd, depth + 1, type, state);
    }

    offset = boxEnd;
  }
}

/**
 * Verifies that an exported MP4 buffer contains zero forbidden metadata atoms,
 * zeroed creation/modification timestamps (v0 & v1), only vide/soun handlers, and <= 2 tracks.
 */
export function verifyCleanMp4(buffer: ArrayBuffer): Mp4VerificationResult {
  const state: VerifyState = {
    violations: [],
    trackCount: 0,
    handlers: [],
    boxCount: 0,
    sawFtyp: false,
    sawMoov: false,
    sawMvhd: false,
  };

  if (buffer.byteLength < 16) {
    state.violations.push('Buffer too small to be a valid MP4');
    return {
      ok: false,
      violations: state.violations,
      trackCount: 0,
      handlers: [],
    };
  }

  const view = new DataView(buffer);
  walkAndVerify(view, 0, buffer.byteLength, 1, null, state);

  if (!state.sawFtyp) {
    state.violations.push('Missing top-level ftyp box');
  }
  if (!state.sawMoov) {
    state.violations.push('Missing top-level moov box');
  }
  if (!state.sawMvhd) {
    state.violations.push('Missing mvhd box');
  }
  if (state.trackCount === 0) {
    state.violations.push('MP4 contains no media tracks');
  } else if (state.trackCount > MAX_ALLOWED_TRACKS) {
    state.violations.push(`Track count (${state.trackCount}) exceeds maximum (${MAX_ALLOWED_TRACKS})`);
  }

  return {
    ok: state.violations.length === 0,
    violations: state.violations,
    trackCount: state.trackCount,
    handlers: state.handlers,
  };
}

/**
 * Fail-closed gate before allowing user download/share of an exported MP4.
 */
export function assertCleanMp4OrThrow(buffer: ArrayBuffer): void {
  const result = verifyCleanMp4(buffer);
  if (!result.ok) {
    throw new AppError('ERR_EXPORT_METADATA_VERIFY_FAILED', {
      cause: result.violations,
    });
  }
}
