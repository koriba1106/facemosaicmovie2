export type AppErrorCode =
  | 'ERR_MEDIA_UNSUPPORTED_FORMAT'
  | 'ERR_MEDIA_INVALID_MAGIC'
  | 'ERR_MEDIA_CORRUPT_CONTAINER'
  | 'ERR_MEDIA_DURATION_EXCEEDED'
  | 'ERR_MEDIA_RESOLUTION_BOMB'
  | 'ERR_MEDIA_SIZE_EXCEEDED'
  | 'ERR_MEDIA_EXTERNAL_REF'
  | 'ERR_ASSET_FETCH_FAILED'
  | 'ERR_ASSET_INTEGRITY_MISMATCH'
  | 'ERR_WORKER_TIMEOUT'
  | 'ERR_OOM_PRESSURE'
  | 'ERR_STORAGE_QUOTA_EXCEEDED'
  | 'ERR_GPU_DEVICE_LOST'
  | 'ERR_AI_INFERENCE_FAILED'
  | 'ERR_AUDIO_TRANSCODE_UNAVAILABLE'
  | 'ERR_EXPORT_ENCODE_FAILED'
  | 'ERR_EXPORT_METADATA_VERIFY_FAILED'
  | 'ERR_TAB_LOCK_CONFLICT'
  | 'ERR_FRAMED_ENVIRONMENT'
  | 'ERR_CANCELLED';

export interface SafeDiagnostics {
  appVersion: string;
  errorCode: AppErrorCode;
  stage?: string;
  errorHint?: string;
  pipelineTier: string;
  crossOriginIsolated: boolean;
  webCodecsSupported: boolean;
  webGpuSupported: boolean;
  deviceMemoryBucket: string;
}

const USER_MESSAGES: Record<AppErrorCode, string> = {
  ERR_MEDIA_UNSUPPORTED_FORMAT: 'この動画形式またはコーデックには対応していません。MP4 / MOV / WebM 形式でお試しください。',
  ERR_MEDIA_INVALID_MAGIC: '動画ファイルとして認識できませんでした。ファイル形式をご確認ください。',
  ERR_MEDIA_CORRUPT_CONTAINER: '動画ファイルの構造が破損しているか、安全制限を超過しています。',
  ERR_MEDIA_DURATION_EXCEEDED: '動画の長さが上限（5分）を超えています。先頭5分のみ処理するか、別の動画を選択してください。',
  ERR_MEDIA_RESOLUTION_BOMB: '動画の解像度または画素数が安全上限（4K）を超えています。',
  ERR_MEDIA_SIZE_EXCEEDED: 'ファイルサイズがこの端末の安全上限を超えています。',
  ERR_MEDIA_EXTERNAL_REF: '外部参照を含む動画ファイルはセキュリティ上の理由から処理できません。',
  ERR_ASSET_FETCH_FAILED: 'AIモデルまたは処理モジュールの読み込みに失敗しました。再読み込みしてお試しください。',
  ERR_ASSET_INTEGRITY_MISMATCH: 'AIモデルまたは実行ファイルの整合性検証（SHA-256）に失敗したため処理を停止しました。',
  ERR_WORKER_TIMEOUT: '処理が一定時間応答しなかったため安全に中断しました。別の動画または軽量モードでお試しください。',
  ERR_OOM_PRESSURE: 'メモリ不足を検知したため安全に中断しました。他のタブを閉じるか出力解像度を下げてください。',
  ERR_STORAGE_QUOTA_EXCEEDED: 'ブラウザ内の保存領域が不足しています。一時データを削除してから再試行してください。',
  ERR_GPU_DEVICE_LOST: 'GPU接続がリセットされました。互換モードへ自動で切り替えて継続します。',
  ERR_AI_INFERENCE_FAILED: 'AI頭部検出の実行中にエラーが発生しました。再試行するか別の動画でお試しください。',
  ERR_AUDIO_TRANSCODE_UNAVAILABLE: 'このブラウザでは元の音声形式をMP4互換形式（AAC）へ変換できません。音声なしで続行するか中止を選択してください。',
  ERR_EXPORT_ENCODE_FAILED: 'MP4の書き出し中にエラーが発生しました。出力設定を下げて再試行してください。',
  ERR_EXPORT_METADATA_VERIFY_FAILED: '書き出したMP4のメタデータ除去検証に失敗したため、プライバシー保護のため保存を停止しました。',
  ERR_TAB_LOCK_CONFLICT: '別のタブでモザイク処理が実行中です。重複処理を防ぐためそちらの完了をお待ちください。',
  ERR_FRAMED_ENVIRONMENT: 'セキュリティ保護のため、埋め込みフレーム内ではファイル処理を実行できません。直接ページを開いてください。',
  ERR_CANCELLED: '処理をキャンセルしました。',
};

export class AppError extends Error {
  public readonly code: AppErrorCode;
  public readonly userMessage: string;
  public readonly recoverable: boolean;

  constructor(code: AppErrorCode, options?: { userMessage?: string; recoverable?: boolean; cause?: unknown }) {
    super(options?.userMessage ?? USER_MESSAGES[code], { cause: options?.cause });
    this.name = 'AppError';
    this.code = code;
    this.userMessage = options?.userMessage ?? USER_MESSAGES[code];
    this.recoverable = options?.recoverable ?? true;
  }
}

/** Sanitizes an error into a safe, PII-free ASCII hint (no file paths, URLs, or user data). */
export function extractSafeErrorHint(err: unknown): string | undefined {
  const target = err instanceof AppError && err.cause ? err.cause : err;
  if (!(target instanceof Error)) return undefined;
  const raw = `${target.name}: ${target.message}`;
  const cleaned = raw
    .replace(/https?:\/\/\S+/gi, '[url]')
    .replace(/[A-Za-z]:\\[^\s]+/g, '[path]')
    .replace(/\/[^\s]+\.[a-z0-9]{2,5}/gi, '[path]')
    .replace(/[^\x20-\x7E]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned ? cleaned.slice(0, 120) : undefined;
}

export function getUserErrorMessage(err: unknown): {
  code: AppErrorCode;
  message: string;
  hint?: string;
} {
  const hint = extractSafeErrorHint(err);
  if (err instanceof AppError) {
    return { code: err.code, message: err.userMessage, hint };
  }
  return {
    code: 'ERR_EXPORT_ENCODE_FAILED',
    message: '処理中に予期しないエラーが発生しました。設定を見直すか再試行してください。',
    hint,
  };
}
