import { checkIcon } from "./experimentsUi";
import type { EvidenceCheck } from "./types";

/** A list of checks with the result written out in words next to its icon. */
export function ChecklistTable({ checks, caption }: { checks: EvidenceCheck[]; caption: string }) {
  return (
    <table>
      <caption>{caption}</caption>
      <thead><tr><th scope="col">Check</th><th scope="col">Result</th><th scope="col">Detail</th></tr></thead>
      <tbody>
        {checks.map((e) => {
          const c = !e.required && e.passed == null ? { icon: "ℹ", text: "For information" } : checkIcon(e.passed);
          return (
            <tr key={e.id}>
              <th scope="row">{e.label}{!e.required && <div className="hint">informational</div>}</th>
              <td><span aria-hidden="true">{c.icon} </span>{c.text}</td>
              <td>{e.detail}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
