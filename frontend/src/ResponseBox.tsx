import { LABEL_TEXT } from "./behaviorUi";
import type { Response } from "./types";

export function labelOf(r: Response | null): string {
  const l = r?.correction?.label ?? r?.observed_label;
  return l ? LABEL_TEXT[l] : "not scored";
}

/** One response with its label in words; a missing response says so. */
export function RespBox({ title, r }: { title: string; r: Response | null }) {
  return (
    <div className="resp">
      <h4>{title}</h4>
      {r ? (
        <>
          <p><span className="badge">{labelOf(r)}</span>{r.truncated && <span className="hint"> cut off at the token limit</span>}</p>
          <pre>{r.text || "(empty)"}</pre>
        </>
      ) : <p className="muted">No response recorded for this condition.</p>}
    </div>
  );
}
