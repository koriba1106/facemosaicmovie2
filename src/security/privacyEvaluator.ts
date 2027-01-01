import {
  MOSAIC_DEFAULTS,
  coarsenessToBlocksAcrossHead,
  computeEffectiveTilePx,
} from '../config/constants';
import type { MosaicSettings, PrivacyAssessment, PrivacyLevel } from '../types/domain';

/**
 * Evaluates anonymization strength across detected heads from Scene 1 & Scene 2.
 * Always evaluates the worst-case (largest) head width.
 * Solid mask (`style === 'solid_mask'`) always returns `high`.
 */
export function evaluatePrivacy(
  settings: MosaicSettings,
  sceneHeadWidthsPx: number[],
  frameHeightPx: number,
): PrivacyAssessment {
  const safeFrameHeight = Number.isFinite(frameHeightPx) && frameHeightPx > 0 ? frameHeightPx : 1080;
  const validHeadWidths = sceneHeadWidthsPx.filter((w) => Number.isFinite(w) && w > 0);

  if (settings.style === 'solid_mask') {
    const worstHeadWidth =
      validHeadWidths.length > 0
        ? Math.max(...validHeadWidths)
        : Math.round(safeFrameHeight * 0.15);
    return {
      level: 'high',
      worstBlocksAcrossHead: 1,
      effectiveTilePxMin: Math.max(MOSAIC_DEFAULTS.MIN_TILE_PX_FLOOR, Math.round(worstHeadWidth)),
      reason: '完全塗りつぶしマスク（情報理論的不可逆）のため最高レベルの匿名性です。',
    };
  }

  const fallbackHeadWidth = Math.max(
    MOSAIC_DEFAULTS.MIN_TILE_PX_FLOOR * 4,
    Math.round(safeFrameHeight * 0.15),
  );
  const evaluatedWidths = validHeadWidths.length > 0 ? validHeadWidths : [fallbackHeadWidth];

  let worstBlocksAcrossHead = 0;
  let effectiveTilePxMin = Number.POSITIVE_INFINITY;

  for (const headWidthPx of evaluatedWidths) {
    const tilePx = computeEffectiveTilePx(
      headWidthPx,
      safeFrameHeight,
      settings.coarseness,
      settings.sizingMode,
      settings.fixedTilePx,
    );
    if (tilePx < effectiveTilePxMin) {
      effectiveTilePxMin = tilePx;
    }

    const blocksAcrossHead =
      validHeadWidths.length === 0 && settings.sizingMode === 'adaptive'
        ? coarsenessToBlocksAcrossHead(settings.coarseness)
        : headWidthPx / tilePx;

    if (blocksAcrossHead > worstBlocksAcrossHead) {
      worstBlocksAcrossHead = blocksAcrossHead;
    }
  }

  const roundedBlocks = Number(worstBlocksAcrossHead.toFixed(2));
  const roundedTileMin = Number.isFinite(effectiveTilePxMin)
    ? effectiveTilePxMin
    : MOSAIC_DEFAULTS.MIN_TILE_PX_FLOOR;

  let level: PrivacyLevel;
  let reason: string;

  const isHighBlocks = roundedBlocks <= MOSAIC_DEFAULTS.SAFE_BLOCKS_HIGH_MAX;
  const isStandardBlocks = roundedBlocks <= MOSAIC_DEFAULTS.SAFE_BLOCKS_STANDARD_MAX;
  const isHighScale = settings.scalePct >= MOSAIC_DEFAULTS.SAFE_SCALE_HIGH_PCT;
  const isStandardScale = settings.scalePct >= MOSAIC_DEFAULTS.SAFE_SCALE_STANDARD_PCT;

  if (isHighBlocks && isHighScale) {
    level = 'high';
    reason = `最大頭部でも横幅 ${roundedBlocks} ブロック以下・カバー範囲 ${settings.scalePct}% のため高い匿名性を確保しています。`;
  } else if (isStandardBlocks && isStandardScale) {
    level = 'standard';
    if (!isHighBlocks) {
      reason = `最大頭部の分割数が ${roundedBlocks} ブロックです。さらに粗くするとより安全です。`;
    } else {
      reason = `カバー範囲が ${settings.scalePct}% です。${MOSAIC_DEFAULTS.SAFE_SCALE_HIGH_PCT}% 以上にすると輪郭漏れを防げます。`;
    }
  } else {
    level = 'low';
    if (!isStandardBlocks && !isStandardScale) {
      reason = `モザイクが細かすぎ（${roundedBlocks} ブロック）かつカバー範囲（${settings.scalePct}%）が狭いため、個人特定の恐れがあります。`;
    } else if (!isStandardBlocks) {
      reason = `最大頭部に対してモザイクが細かすぎます（${roundedBlocks} ブロック）。粗さを上げるか完全塗りつぶしを推奨します。`;
    } else {
      reason = `カバー範囲（${settings.scalePct}%）が狭く、動きのある場面で顔や髪の一部がはみ出す恐れがあります。`;
    }
  }

  return {
    level,
    worstBlocksAcrossHead: roundedBlocks,
    effectiveTilePxMin: roundedTileMin,
    reason,
  };
}
