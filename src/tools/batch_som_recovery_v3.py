#!/usr/bin/env python3
"""
Step 6 (v3): Resumable Set-of-Marks (SoM) Semantic Recovery Batch Runner

Processes ONLY the ~15-25% of pages queued in `som_recovery_queue.jsonl` (from Step 5)
where existing Gemini 2.5 Flash-Lite boxes failed or disagreed with your trained YOLO11m.

For each queued page:
1. Draws crisp numbered red boxes (1..N) from YOLO11m onto a 1024px resized copy.
2. Calls a fast non-reasoning VLM (`qwen/qwen4-35b-a3b` ~$0.00021/p, or
   `bytedance-seed/seed-2.0-mini` ~$0.00050/p for maximum visual detail) with
   `reasoning_effort=none` (0 reasoning loops!).
3. Deterministically binds Panel 1..N descriptions & speakers directly onto the exact
   YOLO11m `box_2d` coordinates (100% locked geometry!) and writes directly into the
   same `--output_vlm_v3/{canonical_id}.json` cache as Step 5.

Features:
- Crash-proof resume (skips any canonical_id whose output JSON already exists)
- Hard budget stop (--max_cost_usd) + exponential backoff retries
- Attaches preserved R-CNN character/face/text boxes from Step 5

Usage (single line):
    python src/tools/batch_som_recovery_v3.py --queue_jsonl data/validated_panel_dataset_v1/som_recovery_queue.jsonl --output_vlm_v3 E:/vlm_cache_v3 --model qwen/qwen4-35b-a3b --workers 8 --max_cost_usd 50.0
"""

import os
import sys
import json
import time
import threading
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "version2"))

from batch_comic_analysis_vlm import analyze_comic_page


def bind_som_response_to_boxes(
    queue_rec: Dict,
    response_content: Dict,
    model_name: str,
    usage: Optional[Dict] = None,
) -> Optional[Dict]:
    """
    Deterministically bind Set-of-Marks VLM descriptions/speakers for numbered
    panels 1..N onto the exact YOLO11m box_2d coordinates.
    """
    if not isinstance(response_content, dict):
        return None

    yolo_boxes = queue_rec.get("yolo_boxes_norm_1000") or []
    n_expected = len(yolo_boxes)
    if n_expected == 0:
        return None

    raw_panels = response_content.get("panels") or []
    if not isinstance(raw_panels, list) or not raw_panels:
        return None

    # Index returned panels by explicit panel_number when valid, fallback to positional order
    by_num: Dict[int, Dict] = {}
    for pos, p in enumerate(raw_panels):
        if not isinstance(p, dict):
            continue
        try:
            pnum = int(p.get("panel_number", pos + 1))
        except (TypeError, ValueError):
            pnum = pos + 1
        if 1 <= pnum <= n_expected and pnum not in by_num:
            by_num[pnum] = p

    rcnn_attached = queue_rec.get("rcnn_attached") or [{} for _ in range(n_expected)]
    bound_panels = []
    for idx in range(n_expected):
        pnum = idx + 1
        src = by_num.get(pnum) or (raw_panels[idx] if idx < len(raw_panels) and isinstance(raw_panels[idx], dict) else {})
        panel_out = {
            "panel_number": pnum,
            "box_2d": [int(v) for v in yolo_boxes[idx]],
            "caption": src.get("caption") or "",
            "description": src.get("description") or "",
            "speakers": src.get("speakers") or [],
            "key_elements": src.get("key_elements") or [],
            "actions": src.get("actions") or [],
            "v3_box_source": "yolo11",
        }
        if idx < len(rcnn_attached) and isinstance(rcnn_attached[idx], dict):
            for k in ("rcnn_characters", "rcnn_faces", "rcnn_texts"):
                if rcnn_attached[idx].get(k):
                    panel_out[k] = rcnn_attached[idx][k]
        bound_panels.append(panel_out)

    return {
        "canonical_id": queue_rec["canonical_id"],
        "image_width": int(queue_rec.get("width", 0)),
        "image_height": int(queue_rec.get("height", 0)),
        "overall_summary": response_content.get("overall_summary") or "",
        "panels": bound_panels,
        "model": model_name,
        "v3_source": "som_recovery",
        "v3_recovery_reason": queue_rec.get("reason", ""),
        "usage": usage or {},
    }


def main():
    parser = argparse.ArgumentParser(description="Resumable Set-of-Marks semantic recovery for unmatched v3 pages.")
    parser.add_argument("--queue_jsonl", type=str, required=True, help="som_recovery_queue.jsonl from Step 5")
    parser.add_argument("--output_vlm_v3", type=str, required=True, help="Unified v3 VLM cache root (same as Step 5)")
    parser.add_argument("--model", type=str, default="qwen/qwen4-35b-a3b",
                        help="SoM VLM: qwen/qwen4-35b-a3b (~$42/200K) or bytedance-seed/seed-2.0-mini (~$100/200K)")
    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--jpeg_quality", type=int, default=85)
    parser.add_argument("--reasoning_effort", type=str, default="none",
                        help="Use 'none' for Qwen4/Inkling/Seed-2.0-mini; pass 'omit' for Meta Muse models")
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_cost_usd", type=float, default=50.0, help="Hard spend guard in USD")
    parser.add_argument("--base_url", type=str, default=None,
                        help="Optional OpenAI-compatible base URL for $0 local solar runs (e.g. http://localhost:8080/v1)")
    parser.add_argument("--api_key", type=str, default=os.environ.get("OPENROUTER_API_KEY"))
    args = parser.parse_args()

    if not args.api_key and not args.base_url:
        parser.error("Provide --api_key / OPENROUTER_API_KEY, or --base_url for a local OpenAI-compatible server")
    effective_api_key = args.api_key or "local"

    out_v3 = Path(args.output_vlm_v3)
    out_v3.mkdir(parents=True, exist_ok=True)
    log_path = out_v3 / "_som_recovery_log.jsonl"

    # Load previous spend + already-completed IDs from log (pure memory, no slow HDD stat loop)
    already_done = set()
    already_spent = 0.0
    if log_path.is_file():
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    already_spent += float(rec.get("cost_usd", 0.0))
                    if rec.get("status") == "success" and rec.get("canonical_id"):
                        already_done.add(rec["canonical_id"])
                except json.JSONDecodeError:
                    continue

    pending: List[Dict] = []
    with open(args.queue_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = rec.get("canonical_id")
            if not cid or cid in already_done:
                continue
            if not rec.get("yolo_boxes_norm_1000"):
                continue
            pending.append(rec)
            if args.limit and len(pending) >= args.limit:
                break

    print(f"SoM Recovery: {len(pending):,} pending pages ({len(already_done):,} done, ${already_spent:.4f} spent so far)")
    if not pending:
        print("Nothing pending. Done!")
        return

    reasoning_arg = None if args.reasoning_effort.lower() == "omit" else args.reasoning_effort
    write_lock = threading.Lock()
    stop_event = threading.Event()
    state = {"spent": already_spent, "ok": 0, "err": 0}

    def _run_one(rec: Dict) -> Optional[Dict]:
        if stop_event.is_set():
            return None
        cid = rec["canonical_id"]
        out_json = out_v3 / (cid.replace("/", os.sep) + ".json")
        if out_json.is_file():
            return {"canonical_id": cid, "status": "skipped_existing", "cost_usd": 0.0}

        img_path = rec["image_path"]
        boxes = rec["yolo_boxes_norm_1000"]
        last_res = {}
        for attempt in range(args.max_retries):
            if stop_event.is_set():
                return None
            last_res = analyze_comic_page(
                image_path=img_path,
                model=args.model,
                api_key=effective_api_key,
                timeout=args.timeout,
                max_tokens=args.max_tokens,
                max_side=args.max_side,
                jpeg_quality=args.jpeg_quality,
                som_boxes_norm_1000=boxes,
                reasoning_effort=reasoning_arg,
                base_url=args.base_url,
            )
            if last_res.get("status") == "success":
                break
            time.sleep(min(2.0 * (2 ** attempt), 20.0))

        usage = last_res.get("usage") or {}
        cost = float(usage.get("cost", 0.0))
        if last_res.get("status") == "success":
            bound = bind_som_response_to_boxes(rec, last_res.get("content"), args.model, usage)
            if bound is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(bound, f, ensure_ascii=False)
                return {
                    "canonical_id": cid,
                    "status": "success",
                    "num_panels": len(bound["panels"]),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "cost_usd": cost,
                }

        return {
            "canonical_id": cid,
            "status": "error",
            "error": str(last_res.get("error") or "bind_failed")[:200],
            "cost_usd": cost,
        }

    with open(log_path, "a", encoding="utf-8") as log_f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_one, rec) for rec in pending]
            pbar = tqdm(as_completed(futs), total=len(futs), desc="SoM Recovery")
            for fut in pbar:
                res = fut.result()
                if res is None:
                    continue
                with write_lock:
                    log_f.write(json.dumps(res) + "\n")
                    log_f.flush()
                    state["spent"] += float(res.get("cost_usd", 0.0))
                    if res["status"] in ("success", "skipped_existing"):
                        state["ok"] += 1
                    else:
                        state["err"] += 1
                    pbar.set_postfix(ok=state["ok"], err=state["err"], spent=f"${state['spent']:.3f}")
                    if state["spent"] >= args.max_cost_usd:
                        print(f"\n[BUDGET CAP] Reached ${state['spent']:.4f} >= --max_cost_usd ${args.max_cost_usd:.2f}. Stopping cleanly.")
                        stop_event.set()

    print(f"\nSoM recovery finished: ok={state['ok']:,}, err={state['err']:,}, total_spent=${state['spent']:.4f}")


if __name__ == "__main__":
    main()
