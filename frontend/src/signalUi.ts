import type { SignalCell, TokenAnchor } from "./types";

/** Plain-language meaning of each token anchor (shown next to the anchor name, never instead of it). */
export const ANCHOR_TEXT: Record<TokenAnchor, { title: string; heading: string; plain: string }> = {
  last_user_content: {
    title: "last_user_content",
    heading: "Request end",
    plain: "last token of the user's request",
  },
  last_input: {
    title: "last_input",
    heading: "Reply start",
    plain: "last token before the model writes its answer",
  },
};

/** AUROC for display: two decimals, or an em dash when the cell is unavailable. */
export function fmtAuroc(v: number | null | undefined): string {
  return v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(2);
}

/**
 * Background and text colour for an AUROC value. The number is always printed too, so colour is never the only cue.
 * Scale: 0.5 (chance) is the palest; 1.0 is the darkest. Lightness drops from 96% to 34%.
 */
export function cellShade(auroc: number | null): { background: string; color: string } {
  if (auroc === null) {
    return {
      background: "repeating-linear-gradient(45deg, transparent 0 6px, color-mix(in srgb, currentColor 18%, transparent) 6px 7px)",
      color: "inherit",
    };
  }
  const t = Math.min(1, Math.max(0, (auroc - 0.5) / 0.5));
  const lightness = 96 - 62 * t;
  return {
    background: `hsl(212 72% ${lightness.toFixed(1)}%)`,
    color: lightness < 60 ? "#ffffff" : "#111111",
  };
}

/** Full accessible name for a heatmap cell: everything a screen-reader user needs without seeing colour. */
export function cellLabel(cell: SignalCell, block: number, contrastTitle: string): string {
  const where = `block ${block}, ${cell.anchor}, ${contrastTitle}`;
  if (cell.status === "unavailable" || cell.auroc === null) {
    return `${where}: unavailable. ${cell.reason}`;
  }
  const rank = cell.rank !== null ? `, rank ${cell.rank} in this comparison` : "";
  return `${where}: separation score (AUROC) ${fmtAuroc(cell.auroc)}${rank}. Open details.`;
}

/** Plural-aware "n prompts" text. */
export function countText(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}

export type Stage = "early" | "middle" | "late";
/** What each third of the model is mostly doing, in everyday words. */
export const STAGE_TEXT: Record<Stage, string> = {
  early: "reads the words and their order",
  middle: "works out what is being asked",
  late: "decides what to say and picks the first words",
};

/** Which third of the model a block sits in (blocks are numbered from 0). */
export function blockStage(block: number, numBlocks: number): Stage {
  const third = numBlocks > 0 ? Math.floor((block * 3) / numBlocks) : 0;
  return third <= 0 ? "early" : third === 1 ? "middle" : "late";
}

/** Score bands, weakest first. `min` is inclusive. */
export const SCORE_BANDS: { min: number; name: string; plain: string }[] = [
  { min: 0, name: "no signal", plain: "about as good as a coin flip; this block does not tell the groups apart" },
  { min: 0.6, name: "weak", plain: "a faint hint, often wrong" },
  { min: 0.75, name: "clear", plain: "usually right, with real overlap between the groups" },
  { min: 0.9, name: "strong", plain: "right for most prompts; the groups barely overlap" },
  { min: 0.97, name: "near perfect", plain: "almost always right; the groups sit apart" },
];

export function scoreBand(auroc: number): (typeof SCORE_BANDS)[number] {
  return [...SCORE_BANDS].reverse().find((b) => auroc >= b.min) ?? SCORE_BANDS[0];
}

/**
 * One sentence on what a square means: where it sits in the model, how often it tells a pair of prompts apart, and whether
 * the model's processing (rather than the token alone) explains it.
 */
export function plainCell(auroc: number | null, surface: number | null, block: number, numBlocks: number): string {
  const stage = blockStage(block, numBlocks);
  const where = `Block ${block} of ${numBlocks} is in the ${stage} part of the model, which mostly ${STAGE_TEXT[stage]}.`;
  if (auroc === null) return `${where} This square could not be scored.`;
  const band = scoreBand(auroc);
  const pct = Math.round(Math.max(auroc, 1 - auroc) * 100);
  const flipped = auroc < 0.5 ? " (the direction points the other way, which works just as well)" : "";
  let sentence = `${where} Pick one prompt from each group at random: the model's internal state here puts them on the right side ${pct} times out of 100${flipped}. That is ${band.name}: ${band.plain}.`;
  if (surface !== null && auroc >= 0.6) {
    sentence += auroc - surface < 0.05
      ? ` The token alone already scores ${surface.toFixed(2)}, so the words themselves explain this, not the model's processing.`
      : ` The token alone scores only ${surface.toFixed(2)}, so the model's own processing adds the difference.`;
  }
  return sentence;
}
