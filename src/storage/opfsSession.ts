import { CHECKPOINT_CONFIG } from '../config/constants';
import { AppError } from '../types/errors';

export interface StorageQuotaResult {
  ok: boolean;
  availableBytes: number;
  requiredBytes: number;
}

export interface OpfsSessionMeta {
  jobId: string;
  createdAt: number;
  updatedAt: number;
  expiresAt: number;
  recoverable: boolean;
}

export interface OpfsSessionHandle {
  readonly jobId: string;
  readonly lockName: string;
  writeChunk(name: string, data: Uint8Array | ArrayBuffer): Promise<void>;
  readChunk(name: string): Promise<Uint8Array | null>;
  listChunks(): Promise<string[]>;
  writePass1Metadata(data: unknown): Promise<void>;
  readPass1Metadata<T>(): Promise<T | null>;
  writeOutputMp4(data: Uint8Array | ArrayBuffer | Blob): Promise<void>;
  readOutputMp4(): Promise<ArrayBuffer | null>;
  getOutputFileHandle(): Promise<FileSystemFileHandle>;
  markRecoverable(): Promise<void>;
  touch(): Promise<void>;
  cleanup(): Promise<void>;
}

interface IterableDirectoryHandle extends FileSystemDirectoryHandle {
  entries(): AsyncIterableIterator<[string, FileSystemHandle]>;
}

const SAFE_SEGMENT_RE = /^[a-zA-Z0-9._-]{1,128}$/;
const SESSION_META_FILE = 'session-meta.json';
const PASS1_META_FILE = 'pass1-metadata.json';
const OUTPUT_MP4_FILE = 'output.mp4';
const CHUNKS_DIR = 'chunks';
const STORAGE_HEADROOM_MULTIPLIER = 1.5;
const STORAGE_HEADROOM_BASE_BYTES = 32 * 1024 * 1024;

function assertSafePathSegment(segment: string): string {
  if (!SAFE_SEGMENT_RE.test(segment) || segment === '.' || segment === '..') {
    throw new AppError('ERR_STORAGE_QUOTA_EXCEEDED', {
      userMessage: '不正な一時ファイル名が検出されたため処理を中断しました。',
    });
  }
  return segment;
}

function generateJobId(): string {
  if (typeof globalThis.crypto?.randomUUID === 'function') {
    return globalThis.crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  let hex = '';
  for (let i = 0; i < bytes.length; i++) {
    hex += (bytes[i] ?? 0).toString(16).padStart(2, '0');
  }
  return `job-${hex}`;
}

function getSessionLockName(jobId: string): string {
  return `facemosaic-session-${jobId}`;
}

async function getOpfsRoot(): Promise<FileSystemDirectoryHandle> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) {
    throw new AppError('ERR_STORAGE_QUOTA_EXCEEDED', {
      userMessage: 'このブラウザは一時ストレージ（OPFS）に対応していません。',
    });
  }
  return navigator.storage.getDirectory();
}

async function getSessionsRootDir(create: boolean): Promise<FileSystemDirectoryHandle | null> {
  const root = await getOpfsRoot();
  try {
    return await root.getDirectoryHandle(CHECKPOINT_CONFIG.OPFS_ROOT_DIR, { create });
  } catch (err) {
    if (!create && err instanceof DOMException && err.name === 'NotFoundError') {
      return null;
    }
    throw err;
  }
}

async function writeFileBytes(
  dir: FileSystemDirectoryHandle,
  fileName: string,
  data: Uint8Array | ArrayBuffer | Blob | string,
): Promise<void> {
  const safeName = assertSafePathSegment(fileName);
  const handle = await dir.getFileHandle(safeName, { create: true });
  const writable = await handle.createWritable();
  try {
    if (data instanceof Uint8Array) {
      const copy = new ArrayBuffer(data.byteLength);
      new Uint8Array(copy).set(data);
      await writable.write(copy);
    } else {
      await writable.write(data);
    }
    await writable.close();
  } catch (err) {
    try {
      await writable.abort();
    } catch {
      // Ignore abort errors after write failure
    }
    if (err instanceof DOMException && err.name === 'QuotaExceededError') {
      throw new AppError('ERR_STORAGE_QUOTA_EXCEEDED', { cause: err });
    }
    throw err;
  }
}

async function readFileBuffer(
  dir: FileSystemDirectoryHandle,
  fileName: string,
): Promise<ArrayBuffer | null> {
  const safeName = assertSafePathSegment(fileName);
  try {
    const handle = await dir.getFileHandle(safeName, { create: false });
    const file = await handle.getFile();
    return await file.arrayBuffer();
  } catch (err) {
    if (err instanceof DOMException && err.name === 'NotFoundError') {
      return null;
    }
    throw err;
  }
}

async function readJsonFile<T>(dir: FileSystemDirectoryHandle, fileName: string): Promise<T | null> {
  const buffer = await readFileBuffer(dir, fileName);
  if (!buffer) {
    return null;
  }
  try {
    const text = new TextDecoder().decode(buffer);
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

function asIterableDir(dir: FileSystemDirectoryHandle): IterableDirectoryHandle {
  return dir as IterableDirectoryHandle;
}

/**
 * Checks whether browser origin storage has enough room for ephemeral Pass 1 & Pass 2 data.
 */
export async function checkStorageQuota(inputSizeBytes: number): Promise<StorageQuotaResult> {
  const safeInput = Number.isFinite(inputSizeBytes) && inputSizeBytes > 0 ? inputSizeBytes : 0;
  const requiredBytes =
    Math.ceil(safeInput * STORAGE_HEADROOM_MULTIPLIER) + STORAGE_HEADROOM_BASE_BYTES;

  if (typeof navigator === 'undefined' || !navigator.storage?.estimate) {
    return {
      ok: true,
      availableBytes: Number.MAX_SAFE_INTEGER,
      requiredBytes,
    };
  }

  try {
    const estimate = await navigator.storage.estimate();
    if (typeof estimate.quota !== 'number' || estimate.quota <= 0) {
      return {
        ok: true,
        availableBytes: Number.MAX_SAFE_INTEGER,
        requiredBytes,
      };
    }
    const usage = typeof estimate.usage === 'number' && estimate.usage > 0 ? estimate.usage : 0;
    const availableBytes = Math.max(0, estimate.quota - usage);
    return {
      ok: availableBytes >= requiredBytes,
      availableBytes,
      requiredBytes,
    };
  } catch {
    return {
      ok: true,
      availableBytes: Number.MAX_SAFE_INTEGER,
      requiredBytes,
    };
  }
}

/**
 * Creates or opens an ephemeral session directory under `ephemeral-sessions/<jobId>/`.
 */
export async function createSession(requestedJobId?: string): Promise<OpfsSessionHandle> {
  const jobId = assertSafePathSegment(requestedJobId ?? generateJobId());
  const lockName = getSessionLockName(jobId);

  const sessionsRoot = await getSessionsRootDir(true);
  if (!sessionsRoot) {
    throw new AppError('ERR_STORAGE_QUOTA_EXCEEDED');
  }

  const sessionDir = await sessionsRoot.getDirectoryHandle(jobId, { create: true });
  const chunksDir = await sessionDir.getDirectoryHandle(CHUNKS_DIR, { create: true });

  const now = Date.now();
  const existingMeta = await readJsonFile<OpfsSessionMeta>(sessionDir, SESSION_META_FILE);
  let meta: OpfsSessionMeta = existingMeta ?? {
    jobId,
    createdAt: now,
    updatedAt: now,
    expiresAt: now + CHECKPOINT_CONFIG.SESSION_TTL_MS,
    recoverable: false,
  };
  await writeFileBytes(sessionDir, SESSION_META_FILE, JSON.stringify(meta));

  // Acquire a non-blocking session lock for the lifetime of this handle (released on cleanup)
  let cleanedUp = false;
  let releaseSessionLock: (() => void) | null = null;
  if (typeof navigator !== 'undefined' && navigator.locks) {
    void navigator.locks.request(
      lockName,
      { mode: 'exclusive', ifAvailable: true },
      (lock) => {
        if (!lock || cleanedUp) {
          return undefined;
        }
        return new Promise<void>((resolve) => {
          releaseSessionLock = resolve;
        });
      },
    );
  }

  const updateMeta = async (partial?: Partial<OpfsSessionMeta>): Promise<void> => {
    const ts = Date.now();
    meta = {
      ...meta,
      ...partial,
      updatedAt: ts,
      expiresAt: ts + CHECKPOINT_CONFIG.SESSION_TTL_MS,
    };
    await writeFileBytes(sessionDir, SESSION_META_FILE, JSON.stringify(meta));
  };

  return {
    jobId,
    lockName,

    async writeChunk(name: string, data: Uint8Array | ArrayBuffer): Promise<void> {
      await writeFileBytes(chunksDir, name, data);
      await updateMeta();
    },

    async readChunk(name: string): Promise<Uint8Array | null> {
      const buf = await readFileBuffer(chunksDir, name);
      return buf ? new Uint8Array(buf) : null;
    },

    async listChunks(): Promise<string[]> {
      const names: string[] = [];
      for await (const [name, handle] of asIterableDir(chunksDir).entries()) {
        if (handle.kind === 'file') {
          names.push(name);
        }
      }
      return names.sort();
    },

    async writePass1Metadata(data: unknown): Promise<void> {
      await writeFileBytes(sessionDir, PASS1_META_FILE, JSON.stringify(data));
      await updateMeta();
    },

    async readPass1Metadata<T>(): Promise<T | null> {
      return readJsonFile<T>(sessionDir, PASS1_META_FILE);
    },

    async writeOutputMp4(data: Uint8Array | ArrayBuffer | Blob): Promise<void> {
      await writeFileBytes(sessionDir, OUTPUT_MP4_FILE, data);
      await updateMeta();
    },

    async readOutputMp4(): Promise<ArrayBuffer | null> {
      return readFileBuffer(sessionDir, OUTPUT_MP4_FILE);
    },

    async getOutputFileHandle(): Promise<FileSystemFileHandle> {
      return sessionDir.getFileHandle(OUTPUT_MP4_FILE, { create: true });
    },

    async markRecoverable(): Promise<void> {
      await updateMeta({ recoverable: true });
    },

    async touch(): Promise<void> {
      await updateMeta();
    },

    async cleanup(): Promise<void> {
      cleanedUp = true;
      try {
        await sessionsRoot.removeEntry(jobId, { recursive: true });
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'NotFoundError')) {
          throw err;
        }
      } finally {
        if (releaseSessionLock) {
          const release = releaseSessionLock;
          releaseSessionLock = null;
          release();
        }
      }
    },
  };
}

/**
 * Deletes expired (>24h) or unlocked orphan session directories under `ephemeral-sessions/`.
 * Uses `navigator.locks` (`ifAvailable: true`) when available to never delete an active tab's session.
 */
export async function sweepOrphanSessions(options?: {
  keepJobIds?: ReadonlySet<string>;
  now?: number;
}): Promise<number> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) {
    return 0;
  }

  const sessionsRoot = await getSessionsRootDir(false);
  if (!sessionsRoot) {
    return 0;
  }

  const now = options?.now ?? Date.now();
  const keepJobIds = options?.keepJobIds;
  let removedCount = 0;

  const candidateDirs: Array<{ name: string; handle: FileSystemDirectoryHandle }> = [];
  for await (const [name, handle] of asIterableDir(sessionsRoot).entries()) {
    if (handle.kind === 'directory') {
      candidateDirs.push({ name, handle: handle as FileSystemDirectoryHandle });
    }
  }

  for (const { name, handle } of candidateDirs) {
    const evaluateAndMaybeDelete = async (): Promise<boolean> => {
      const meta = await readJsonFile<OpfsSessionMeta>(handle, SESSION_META_FILE);
      const isExpired =
        !meta ||
        !Number.isFinite(meta.expiresAt) ||
        now >= meta.expiresAt ||
        now - meta.updatedAt >= CHECKPOINT_CONFIG.SESSION_TTL_MS;

      const isExplicitlyKept = keepJobIds ? keepJobIds.has(name) : meta?.recoverable === true;
      const shouldDelete = isExpired || !isExplicitlyKept;

      if (!shouldDelete) {
        return false;
      }

      try {
        await sessionsRoot.removeEntry(name, { recursive: true });
        return true;
      } catch (err) {
        if (err instanceof DOMException && err.name === 'NotFoundError') {
          return false;
        }
        throw err;
      }
    };

    if (typeof navigator !== 'undefined' && navigator.locks) {
      const deleted = await navigator.locks.request(
        getSessionLockName(name),
        { mode: 'exclusive', ifAvailable: true },
        async (lock) => {
          // Active tab/worker currently holds this session lock -> skip
          if (!lock) {
            return false;
          }
          return evaluateAndMaybeDelete();
        },
      );
      if (deleted) {
        removedCount += 1;
      }
    } else {
      const deleted = await evaluateAndMaybeDelete();
      if (deleted) {
        removedCount += 1;
      }
    }
  }

  return removedCount;
}

/**
 * Panic-clear helper: wipes the entire `ephemeral-sessions/` tree from OPFS immediately.
 */
export async function wipeAllSessions(): Promise<void> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) {
    return;
  }
  const root = await getOpfsRoot();
  try {
    await root.removeEntry(CHECKPOINT_CONFIG.OPFS_ROOT_DIR, { recursive: true });
  } catch (err) {
    if (!(err instanceof DOMException && err.name === 'NotFoundError')) {
      throw err;
    }
  }
}
