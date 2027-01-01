import { copyFileSync, mkdirSync, existsSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';

const ROOT = resolve(process.cwd());
const SRC = join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const DST = join(ROOT, 'public', 'assets', 'ort');

// ort.min.mjs (ORT Web 1.31+) uses the unified JSEP WASM/MJS runtime for both WebGPU and WASM SIMD+MT/ST
const FILES = [
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
];

rmSync(DST, { recursive: true, force: true });
mkdirSync(DST, { recursive: true });
for (const file of FILES) {
  const srcPath = join(SRC, file);
  const dstPath = join(DST, file);
  if (!existsSync(srcPath)) {
    throw new Error(`Missing ONNX Runtime Web asset: ${srcPath}`);
  }
  copyFileSync(srcPath, dstPath);
}
console.log(`[ort] Copied ${FILES.length} ONNX Runtime Web JSEP assets -> ${DST}`);
