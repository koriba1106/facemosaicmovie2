import { CHECKPOINT_CONFIG } from '../config/constants';
import type { JobCheckpoint } from '../types/domain';

const DB_VERSION = 1;

function openCheckpointDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is not available in this environment'));
      return;
    }

    const request = indexedDB.open(CHECKPOINT_CONFIG.IDB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(CHECKPOINT_CONFIG.IDB_STORE)) {
        db.createObjectStore(CHECKPOINT_CONFIG.IDB_STORE, { keyPath: 'jobId' });
      }
    };

    request.onsuccess = () => {
      resolve(request.result);
    };

    request.onerror = () => {
      reject(request.error ?? new Error('Failed to open checkpoint IndexedDB'));
    };
  });
}

function awaitRequest<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('IndexedDB request failed'));
  });
}

function awaitTransaction(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed'));
    tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'));
  });
}

/**
 * Persists a JobCheckpoint with strict 24-hour TTL cap.
 */
export async function saveCheckpoint(checkpoint: JobCheckpoint): Promise<void> {
  if (typeof indexedDB === 'undefined') {
    return;
  }

  const now = Date.now();
  const maxExpiry = now + CHECKPOINT_CONFIG.SESSION_TTL_MS;
  const sanitized: JobCheckpoint = {
    ...checkpoint,
    updatedAt: Number.isFinite(checkpoint.updatedAt) && checkpoint.updatedAt > 0 ? checkpoint.updatedAt : now,
    expiresAt:
      Number.isFinite(checkpoint.expiresAt) && checkpoint.expiresAt > now
        ? Math.min(checkpoint.expiresAt, maxExpiry)
        : maxExpiry,
  };

  const db = await openCheckpointDb();
  try {
    const tx = db.transaction(CHECKPOINT_CONFIG.IDB_STORE, 'readwrite');
    tx.objectStore(CHECKPOINT_CONFIG.IDB_STORE).put(sanitized);
    await awaitTransaction(tx);
  } finally {
    db.close();
  }
}

/**
 * Loads the most recently updated non-expired, incomplete checkpoint.
 * Automatically purges expired (>24h) checkpoints.
 */
export async function loadLatestRecoverableCheckpoint(now = Date.now()): Promise<JobCheckpoint | null> {
  if (typeof indexedDB === 'undefined') {
    return null;
  }

  const db = await openCheckpointDb();
  try {
    const tx = db.transaction(CHECKPOINT_CONFIG.IDB_STORE, 'readwrite');
    const store = tx.objectStore(CHECKPOINT_CONFIG.IDB_STORE);
    const all = (await awaitRequest(store.getAll())) as JobCheckpoint[];

    let latest: JobCheckpoint | null = null;
    for (const cp of all) {
      const isExpired =
        !Number.isFinite(cp.expiresAt) ||
        cp.expiresAt <= now ||
        now - cp.updatedAt >= CHECKPOINT_CONFIG.SESSION_TTL_MS;

      if (isExpired) {
        store.delete(cp.jobId);
        continue;
      }

      if (cp.stage === 'completed') {
        continue;
      }

      if (!latest || cp.updatedAt > latest.updatedAt) {
        latest = cp;
      }
    }

    await awaitTransaction(tx);
    return latest;
  } finally {
    db.close();
  }
}

/**
 * Deletes a single JobCheckpoint by jobId.
 */
export async function deleteCheckpoint(jobId: string): Promise<void> {
  if (typeof indexedDB === 'undefined') {
    return;
  }

  const db = await openCheckpointDb();
  try {
    const tx = db.transaction(CHECKPOINT_CONFIG.IDB_STORE, 'readwrite');
    tx.objectStore(CHECKPOINT_CONFIG.IDB_STORE).delete(jobId);
    await awaitTransaction(tx);
  } finally {
    db.close();
  }
}

/**
 * Clears all stored checkpoints immediately (used by panic-clear / wipe).
 */
export async function clearAllCheckpoints(): Promise<void> {
  if (typeof indexedDB === 'undefined') {
    return;
  }

  const db = await openCheckpointDb();
  try {
    const tx = db.transaction(CHECKPOINT_CONFIG.IDB_STORE, 'readwrite');
    tx.objectStore(CHECKPOINT_CONFIG.IDB_STORE).clear();
    await awaitTransaction(tx);
  } finally {
    db.close();
  }
}
