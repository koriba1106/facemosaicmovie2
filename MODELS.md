# AI Models & Provenance

**Made with DINOv3.**

## Primary 360° Head & Body Detection Model

| Field | Value |
| :--- | :--- |
| **File** | `public/assets/models/deimv2_wholebody34_n.onnx` |
| **Upstream Original** | [PINTO0309/PINTO_model_zoo — 472_DEIMv2-Wholebody34](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/472_DEIMv2-Wholebody34) (`deimv2_hgnetv2_n_wholebody34_680query_640x640.onnx`) |
| **ONNX Repackaging Source** | [paulingalls/deimv2-wholebody34-n-onnx](https://huggingface.co/paulingalls/deimv2-wholebody34-n-onnx) (`model.onnx`, weights untouched; `ceil_mode` fix + RGB `[0..1]` input + YOLOv10 `[1, 680, 6]` layout) |
| **SHA-256** | `901f2b0091e8169632ceb7b7e8781e8ad5681c1adbf649fa278784da410ca0b2` |
| **Input Tensor** | `images`: `float32[1, 3, 640, 640]`, RGB normalized `[0..1]`, stretched |
| **Output Tensor** | `output0`: `float32[1, 680, 6]`, rows `[x1, y1, x2, y2, score, classId]` in `640px` space |
| **Classes Used** | `0` (`body` — occlusion rescue prior), `7` (`head` — 360° union), `8..15` (`front`..`back`..`left-front`), `16` (`face`) |
| **Training Characteristics** | Trained on MS-COCO images + CD-COCO distortions (Motion-Blur, Defocus-Blur, Backlight, Rain, Haze, Compression) with 1,034,735 hand-annotated labels by Katsuya Hyodo (PINTO0309). Does **not** use CrowdHuman. |
| **Licenses** | **Apache License 2.0** (author PINTO0309) **AND** **Meta DINOv3 License** (because DEIMv2 distillation incorporates DINOv3 features; restricts military, weapons, nuclear, and espionage use). |

## Runtime Integrity Verification
At build time, `scripts/generate-integrity.mjs` hashes all `.onnx`, `.wasm`, and `.mjs` files in `public/assets/` into `src/generated/asset-integrity.ts`. At runtime, `src/security/assetIntegrity.ts` verifies the exact byte length and SHA-256 digest before instantiating the ONNX Runtime Web inference session.
