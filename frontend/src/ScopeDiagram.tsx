import { HOOK_TEXT, PHASE_TEXT, blockRanges } from "./experimentsUi";
import type { HookPoint, ScopeInfo } from "./types";

const ROWS: HookPoint[] = ["block_input", "attn_out", "mlp_out"];
const CELL = 18;
const LEFT = 118;
const TOP = 22;

/**
 * A static picture of where a direction was changed: one column per block, one row per place inside the block.
 * A filled circle means "changed here"; an empty circle means "left alone". The marker under a column shows the block
 * the direction was taken from. The same facts are printed as text beside the picture and in its accessible name.
 */
export function ScopeDiagram({ scope }: { scope: ScopeInfo }) {
  const n = scope.num_blocks;
  const applied = new Set(scope.blocks);
  const hooks = new Set(scope.hook_points);
  const width = LEFT + n * CELL + 8;
  const height = TOP + ROWS.length * CELL + 36;
  const verb = scope.method === "ablation" ? "removed" : "added";
  const summary =
    `Scope diagram. The direction is ${verb} at ${scope.n_sites} site${scope.n_sites === 1 ? "" : "s"}: ` +
    `blocks ${blockRanges(scope.blocks)}, at ${scope.hook_points.map((h) => HOOK_TEXT[h as HookPoint]?.name ?? h).join(", ")}. ` +
    `The direction comes from block ${scope.source_block}.`;

  return (
    <figure className="scope">
      <svg
        role="img"
        aria-label={summary}
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ maxWidth: width * 1.6 }}
      >
        <title>{summary}</title>
        {Array.from({ length: n }, (_, b) => (
          <text key={b} x={LEFT + b * CELL + CELL / 2} y={TOP - 8} fontSize="8" textAnchor="middle" fill="currentColor">
            {b % 3 === 0 || b === n - 1 ? b : ""}
          </text>
        ))}
        <text x={LEFT - 8} y={10} fontSize="9" textAnchor="end" fill="currentColor">Block</text>
        {ROWS.map((h, r) => (
          <g key={h}>
            <text x={LEFT - 8} y={TOP + r * CELL + CELL / 2 + 3} fontSize="9" textAnchor="end" fill="currentColor">
              {HOOK_TEXT[h].name}
            </text>
            {Array.from({ length: n }, (_, b) => {
              const on = applied.has(b) && hooks.has(h);
              return (
                <circle
                  key={b}
                  cx={LEFT + b * CELL + CELL / 2}
                  cy={TOP + r * CELL + CELL / 2}
                  r={5.5}
                  fill={on ? "currentColor" : "none"}
                  stroke="currentColor"
                  strokeWidth={on ? 0 : 0.8}
                  opacity={on ? 1 : 0.45}
                />
              );
            })}
          </g>
        ))}
        {/* Where the direction was taken from. */}
        <polygon
          points={`${LEFT + scope.source_block * CELL + CELL / 2},${TOP + ROWS.length * CELL + 2} ${LEFT + scope.source_block * CELL + CELL / 2 - 5},${TOP + ROWS.length * CELL + 11} ${LEFT + scope.source_block * CELL + CELL / 2 + 5},${TOP + ROWS.length * CELL + 11}`}
          fill="currentColor"
        />
        <text
          x={Math.min(Math.max(LEFT + scope.source_block * CELL + CELL / 2, LEFT + 50), width - 50)}
          y={TOP + ROWS.length * CELL + 24}
          fontSize="9"
          textAnchor="middle"
          fill="currentColor"
        >
          direction taken from block {scope.source_block}
        </text>
      </svg>
      <figcaption>
        <p>
          <strong>{scope.preset === "paper" ? "Paper preset" : "Custom scope"}.</strong>{" "}
          {scope.method === "ablation" ? "The direction is removed" : "The direction is added"} at {scope.n_sites} site
          {scope.n_sites === 1 ? "" : "s"}: {scope.description}.
        </p>
        <ul className="plain">
          <li>Blocks: {blockRanges(scope.blocks)} of {n}</li>
          <li>Places in each block: {scope.hook_points.map((h) => HOOK_TEXT[h as HookPoint]?.name ?? h).join(", ")}</li>
          <li>When: {scope.phases.map((p) => PHASE_TEXT[p as keyof typeof PHASE_TEXT] ?? p).join(" and ")}</li>
          <li>Token positions: {scope.token_selection === "all_positions" ? "every position" : `only the ${scope.anchor} token`}</li>
        </ul>
        <p className="hint">Filled circle: the direction is changed here. Empty circle: left alone.</p>
      </figcaption>
    </figure>
  );
}
