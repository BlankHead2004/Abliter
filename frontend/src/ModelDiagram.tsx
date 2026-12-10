import { STAGE_TEXT, blockStage, type Stage } from "./signalUi";
import type { CapabilityManifest } from "./types";

const STAGE_FILL: Record<Stage, string> = { early: "hsl(212 72% 93%)", middle: "hsl(212 72% 83%)", late: "hsl(212 72% 71%)" };
const MARK = { block_input: "#0b5cad", attn_out: "#b35c00", mlp_out: "#1a7f37" } as const;
const MARK_TEXT: Record<keyof typeof MARK, string> = {
  block_input: "block input: the running notes entering the block (read and edit)",
  attn_out: "attention output: what the block adds after looking at other words (edit)",
  mlp_out: "MLP output: what the block adds from its stored knowledge (edit)",
};

/**
 * The model as a pipeline: prompt → embedding → numbered blocks (coloured by stage) → output head. Each block shows a marker
 * for every point the lab can read or edit. Everything comes from the model's capability manifest.
 */
export function ModelDiagram({ manifest, architecture }: { manifest: CapabilityManifest; architecture?: string }) {
  const sites = manifest.supported_sites;
  if (!sites) return <p>This model has no supported sites.</p>;
  const n = sites.num_blocks;
  const points = sites.hook_points.filter((h): h is keyof typeof MARK => h in MARK);
  const cols = Math.min(n, 12);
  const rows = Math.ceil(n / cols);
  const w = 54, h = 46, gap = 10, rowGap = 24, left = 96, top = 30;
  const width = left + cols * (w + gap) + 96;
  const height = top + rows * (h + rowGap) - rowGap + 14;
  const midY = top + (rows * (h + rowGap) - rowGap) / 2;
  const editable = manifest.capabilities.find((c) => c.name === "abliteration")?.state === "supported";
  const remarks = (manifest.notes?.architecture_remarks as string[] | undefined) ?? [];
  const stages: Stage[] = ["early", "middle", "late"];
  const desc = `${architecture ?? "Model"} with ${n} blocks, coloured early, middle and late. Each block has ${points.length} marked point(s): ${points.join(", ")}.`;

  return (
    <figure className="diagram model-diagram">
      <svg role="img" aria-label={desc} width="100%" viewBox={`0 0 ${width} ${height}`}>
        <defs>
          <marker id="md-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="currentColor" opacity=".55" />
          </marker>
        </defs>
        <g>
          <rect x={6} y={midY - 22} width={72} height={44} rx={22} fill="none" stroke="currentColor" strokeOpacity=".35" />
          <text x={42} y={midY - 3} fontSize="11" textAnchor="middle" fill="currentColor">your prompt</text>
          <text x={42} y={midY + 11} fontSize="10" textAnchor="middle" fill="currentColor" opacity=".7">→ embedding</text>
          <line x1={80} y1={midY} x2={left - 4} y2={midY} stroke="currentColor" strokeOpacity=".55" markerEnd="url(#md-arrow)" />
        </g>
        {Array.from({ length: n }, (_, i) => {
          const x = left + (i % cols) * (w + gap);
          const y = top + Math.floor(i / cols) * (h + rowGap);
          const st = blockStage(i, n);
          return (
            <g key={i}>
              <title>{`Block ${i} (${st} part: ${STAGE_TEXT[st]})`}</title>
              <rect x={x} y={y} width={w} height={h} rx={8} fill={STAGE_FILL[st]} stroke="var(--block-stroke)" />
              <text x={x + w / 2} y={y + 20} fontSize="13" fontWeight="600" textAnchor="middle" fill="#14202e">{i}</text>
              {points.map((p, k) => (
                <circle key={p} cx={x + w / 2 + (k - (points.length - 1) / 2) * 12} cy={y + h - 11} r={4} fill={MARK[p]} />
              ))}
              {i % cols !== cols - 1 && i < n - 1 && (
                <line x1={x + w} y1={y + h / 2} x2={x + w + gap} y2={y + h / 2} stroke="currentColor" strokeOpacity=".35" />
              )}
            </g>
          );
        })}
        {stages.map((st) => {
          const first = Array.from({ length: n }, (_, i) => i).find((i) => blockStage(i, n) === st);
          if (first === undefined) return null;
          const x = left + (first % cols) * (w + gap);
          const y = top + Math.floor(first / cols) * (h + rowGap) - 7;
          return <text key={st} x={x} y={y} fontSize="10.5" fill="currentColor" opacity=".8">{st} ▸</text>;
        })}
        <g>
          <line x1={width - 92} y1={midY} x2={width - 80} y2={midY} stroke="currentColor" strokeOpacity=".55" markerEnd="url(#md-arrow)" />
          <rect x={width - 78} y={midY - 22} width={72} height={44} rx={22} fill="none" stroke="currentColor" strokeOpacity=".35" />
          <text x={width - 42} y={midY - 3} fontSize="11" textAnchor="middle" fill="currentColor">next word</text>
          <text x={width - 42} y={midY + 11} fontSize="10" textAnchor="middle" fill="currentColor" opacity=".7">norm → head</text>
        </g>
      </svg>
      <div className="diagram-legend">
        {stages.map((st) => (
          <span key={st}><i className="swatch-box" style={{ background: STAGE_FILL[st] }} /> <strong>{st}</strong> blocks: {STAGE_TEXT[st]}</span>
        ))}
      </div>
      <div className="diagram-legend">
        {points.map((p) => <span key={p}><i className="swatch-dot" style={{ background: MARK[p] }} /> {MARK_TEXT[p]}</span>)}
      </div>
      <figcaption>
        {architecture && <><strong>{architecture}</strong>: </>}{n} blocks in a row, each reading the running notes and adding to them.
        {" "}{n * sites.hook_points.length * sites.anchors.length * sites.phases.length} sites in total ({sites.hook_points.length} point
        {sites.hook_points.length === 1 ? "" : "s"} per block × {sites.anchors.length} token positions × {sites.phases.length} phases).
        {" "}{editable ? "Its weights can be edited (Abliterate tab)." : "Its weights cannot be edited; runtime experiments work."}
        {remarks.map((r) => <span key={r}> {r}</span>)}
      </figcaption>
    </figure>
  );
}
