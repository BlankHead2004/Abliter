import type { ReactNode } from "react";

/**
 * One heatmap grid shared by "Where a signal appears" (Inside the Model) and the intervention heatmap (Experiments).
 *
 * Rows are layers (blocks), columns are token positions. Every square prints its value as text, carries a full
 * accessible name, and is a real button, so colour is never the only cue and keyboard users can open details.
 */
export interface HeatCell {
  text: string;
  /** Short suffix such as "#1" (rank) or "✕" (excluded). */
  badge?: string;
  ariaLabel: string;
  shade: { background: string; color: string };
  pressed?: boolean;
  onClick: () => void;
}

export interface HeatColumn {
  key: string;
  heading: string;
  sub?: ReactNode;
}

export interface HeatRow {
  key: string | number;
  label: string;
  /** Short muted text under the label, such as which part of the model the layer is in. */
  note?: string;
  /** One entry per column; ``null`` renders an em dash (the site was not tested). */
  cells: (HeatCell | null)[];
}

export function HeatmapTable({
  caption, columns, rows, control,
}: {
  caption: string;
  columns: HeatColumn[];
  rows: HeatRow[];
  /** Optional reference row printed above the grid (for example the token-alone control). */
  control?: { label: string; values: string[] };
}) {
  return (
    <div className="heatmap-wrap">
      <table className="heatmap">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Layer</th>
            {columns.map((c) => (
              <th scope="col" key={c.key}>
                {c.heading}
                {c.sub && <div className="hint">{c.sub}</div>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {control && (
            <tr className="surface-row">
              <th scope="row">{control.label}</th>
              {control.values.map((v, i) => <td key={columns[i].key}>{v}</td>)}
            </tr>
          )}
          {rows.map((r) => (
            <tr key={r.key}>
              <th scope="row">{r.label}{r.note && <span className="row-note"> {r.note}</span>}</th>
              {r.cells.map((cell, i) => (
                <td key={columns[i].key}>
                  {cell ? (
                    <button
                      type="button"
                      className="cell"
                      style={cell.shade}
                      aria-label={cell.ariaLabel}
                      aria-pressed={cell.pressed}
                      onClick={cell.onClick}
                    >
                      {cell.text}
                      {cell.badge && <span className="rank"> {cell.badge}</span>}
                    </button>
                  ) : "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
