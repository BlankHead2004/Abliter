"""Load a fitted direction (and its provenance) from an activation scan's artifacts, and guard its use (Stage 4)."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

from .errors import Conflict
from .schemas import Contrast, ContrastInfo, DirectionSource, SignalCell, SignalMap, TokenAnchor
from .schemas.run import Run, RunKind, RunState
from .schemas.sites import HookPoint, Phase, SiteId
from .store import Store


@dataclass
class LoadedDirection:
    unit: np.ndarray  # float32, unit length
    fit_norm: float  # length of the discovery difference-in-means vector (the unit of addition strength)
    cell: SignalCell
    contrast: ContrastInfo
    scan: Run
    source: DirectionSource
    num_blocks: int


def direction_key(contrast: Contrast, block: int, anchor: TokenAnchor) -> str:
    return f"{contrast.value}_b{block}_{anchor.value}"


def get_scan(store: Store, scan_run_id: str, fingerprint: str | None) -> Run:
    """The scan must be a finished activation scan, made with the model that is loaded."""
    scan = store.get_run(scan_run_id)
    if scan.kind != RunKind.ACTIVATION_SCAN:
        raise Conflict(f"Run {scan_run_id} is a {scan.kind.value} run, not an activation scan.",
                       "Choose an activation scan from the Inside the Model tab as the direction source.")
    if scan.state != RunState.SUCCEEDED:
        raise Conflict(f"Activation scan {scan_run_id} is {scan.state.value}, not succeeded.",
                       "Only a finished scan has stored directions. Wait for it or start a new scan.")
    if fingerprint and scan.model_fingerprint != fingerprint:
        raise Conflict(
            f"Activation scan {scan_run_id} was made with model {str(scan.model_fingerprint)[:12]}, but {fingerprint[:12]} is loaded.",
            "Directions only make sense for the model they were fitted on. Load that model, or run a scan with this one.")
    return scan


def scan_num_blocks(store: Store, scan_run_id: str) -> int:
    """Number of blocks of the model the scan was run on (read from its signal map)."""
    return SignalMap.model_validate_json(store.read_artifact(scan_run_id, "signal_map.json")).num_blocks


def load_direction(store: Store, scan_run_id: str, contrast: Contrast, anchor: TokenAnchor, block: int,
                   fingerprint: str | None) -> LoadedDirection:
    scan = get_scan(store, scan_run_id, fingerprint)
    smap = SignalMap.model_validate_json(store.read_artifact(scan_run_id, "signal_map.json"))
    cell = next((c for c in smap.cells if c.contrast == contrast and c.anchor == anchor and c.block == block), None)
    if cell is None:
        raise Conflict(f"Scan {scan_run_id} has no cell for block {block}, anchor {anchor.value}, contrast {contrast.value}.",
                       f"Blocks run from 0 to {smap.num_blocks - 1}.")
    if cell.status != "available" or cell.fit_norm is None:
        raise Conflict(f"The direction at block {block}, {anchor.value}, {contrast.value} is unavailable: {cell.reason}",
                       "Pick a cell that has a value in the signal map.")
    info = next(c for c in smap.contrasts if c.contrast == contrast)
    npz = np.load(io.BytesIO(store.read_artifact(scan_run_id, "directions.npz")))
    key = direction_key(contrast, block, anchor)
    if key not in npz.files:
        raise Conflict(f"Scan {scan_run_id} lists the cell but stored no direction under {key!r}.", "Run the scan again.")
    unit = np.asarray(npz[key], dtype=np.float32)
    source = DirectionSource(
        run_id=scan_run_id, site=SiteId(block=block, hook_point=HookPoint.BLOCK_INPUT, anchor=anchor, phase=Phase.PROMPT),
        contrast=f"{info.title} ({info.positive} minus {info.negative}; fitted on the discovery split)",
        n_positive=info.n_positive_discovery, n_negative=info.n_negative_discovery)
    return LoadedDirection(unit=unit, fit_norm=float(cell.fit_norm), cell=cell, contrast=info, scan=scan, source=source, num_blocks=smap.num_blocks)


def check_heldout_authorised(store: Store, *, scan_run_id: str, contrast: Contrast, anchor: TokenAnchor, block: int,
                             shortlist_run_id: str | None, fingerprint: str | None):
    """Held-out prompts may only evaluate a direction that a validation-only site search did not exclude.

    This is the "preserve the held-out split while tuning" rule made mechanical: the site was chosen on validation data
    before any held-out response exists. Returns the matching shortlist candidate.
    """
    from .schemas import ShortlistResult

    if not shortlist_run_id:
        raise Conflict("The held-out split needs a site search run (shortlist_run_id).",
                       "Run the site search first (it uses validation prompts only), choose a candidate from it, then evaluate that "
                       "candidate on the held-out split. Use the validation split for exploration.")
    run = store.get_run(shortlist_run_id)
    if run.kind != RunKind.SITE_SEARCH or run.state != RunState.SUCCEEDED:
        raise Conflict(f"Run {shortlist_run_id} is not a finished site search ({run.kind.value}, {run.state.value}).",
                       "Pick a succeeded site-search run.")
    if fingerprint and run.model_fingerprint != fingerprint:
        raise Conflict(f"Site search {shortlist_run_id} was made with a different model than the one loaded.", "Run the site search again.")
    res = ShortlistResult.model_validate_json(store.read_artifact(shortlist_run_id, "shortlist.json"))
    if res.scan_run_id != scan_run_id or res.contrast != contrast:
        raise Conflict(f"Site search {shortlist_run_id} screened the directions of scan {res.scan_run_id} ({res.contrast.value}), "
                       f"not scan {scan_run_id} ({contrast.value}).", "Use the scan and contrast that the site search used.")
    cand = next((c for c in res.candidates if c.block == block and c.anchor == anchor), None)
    if cand is None or cand.status in ("excluded", "unavailable"):
        why = "was not screened" if cand is None else f"was {cand.status}: {'; '.join(cand.reasons)}"
        raise Conflict(f"Block {block} at {anchor.value} {why} in site search {shortlist_run_id}, so it cannot be evaluated on the held-out split.",
                       "Choose a shortlisted or kept candidate from that site search.")
    return cand


def load_request_directions(store: Store, req, fingerprint: str | None) -> list[LoadedDirection]:
    """The main direction of an intervention request followed by its ``extra_directions`` (all from the same scan)."""
    out = [load_direction(store, req.scan_run_id, req.contrast, req.anchor, req.block, fingerprint)]
    for ref in getattr(req, "extra_directions", []) or []:
        out.append(load_direction(store, req.scan_run_id, ref.contrast, ref.anchor, ref.block, fingerprint))
    return out


def check_heldout_authorised_all(store: Store, req, fingerprint: str | None) -> None:
    """Every direction of a held-out request must be a non-excluded candidate of a site search for its own contrast."""
    refs = [(req.contrast, req.anchor, req.block, req.shortlist_run_id)] + [
        (r.contrast, r.anchor, r.block, r.shortlist_run_id or req.shortlist_run_id) for r in getattr(req, "extra_directions", []) or []]
    for contrast, anchor, block, shortlist_run_id in refs:
        check_heldout_authorised(store, scan_run_id=req.scan_run_id, contrast=contrast, anchor=anchor, block=block,
                                 shortlist_run_id=shortlist_run_id, fingerprint=fingerprint)
