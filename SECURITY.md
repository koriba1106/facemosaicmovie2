# Security Policy & Privacy Architecture

## 1. Zero-Upload Client-Side Privacy Guarantee
FaceMosaic executes **100% locally inside the user's browser**:
- Input videos, extracted scenes, AI inference tensors, and exported MP4 files **never leave the user's device**.
- Strict Content Security Policy (`connect-src 'self' blob:`) blocks accidental external network requests or third-party telemetry.
- All ONNX models and WebAssembly runtimes are served from the same origin and verified via **runtime SHA-256 integrity checks** before execution.

## 2. Untrusted Media Input Hardening
- Magic-byte and structural preflight inspection rejects spoofed files (HTML/SVG/polyglots), deeply nested ISO-BMFF container bombs (max depth 12, max boxes 10,000), compressed `cmov` atoms, external `dref` references, huge sample tables (`> 25,000`), and resolution/pixel bombs (`> 4K`).
- Hard 5-minute duration limit (`<= 300s`) is enforced at both container header level and decoded frame PTS level (`<= 301s` / `<= 18,600` frames).

## 3. Anti-De-anonymization & Metadata Sanitization
- **Irreversible Mosaic Shader**: Combines head-relative block sizing, 4×4 stratified area averaging, ROI mean contrast compression, coarse RGB quantization, macro-grid alignment, and 100% opaque interior masking (`alpha = 1.0`) to resist single-frame and multi-frame temporal super-resolution attacks. An optional information-theoretic **Solid Mask** mode is also available.
- **Metadata Stripping & Post-Export Audit Gate**: Exported MP4 files are constructed via whitelist-only muxing (`creation_time = 0`, no `udta`/`meta`/`uuid`/`gpmd`/`tmcd`/GPS atoms) and verified by an automatic binary box scanner before download is unlocked.
- **Audio Privacy**: Original audio is preserved by default for sports/event usability, with an explicit pre-export warning and a prominent one-tap **"音声を削除する" (Remove Audio)** toggle.

## 4. Shared `*.github.io` Origin Notice
When deployed under `https://<username>.github.io/<repo>/`, browsers treat all repositories under `<username>.github.io` as a **shared origin** (sharing OPFS, IndexedDB, and CacheStorage namespaces).
- FaceMosaic restricts its Service Worker (`coi-sw.js`) strictly to its own repository path scope (`scope: './'`), isolates OPFS files in ephemeral 24-hour TTL session folders with automatic orphan sweeping, and provides a one-click **"一時データを完全消去"** wipe button.
- For maximum origin isolation in sensitive deployments, deploying under a **dedicated custom domain** (e.g., Cloudflare Pages / custom domain on GitHub Pages) is recommended.

## 5. Reporting a Vulnerability
Please report security vulnerabilities privately via GitHub Security Advisories (Private Vulnerability Reporting) rather than opening a public issue.
