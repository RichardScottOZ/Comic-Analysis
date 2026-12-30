#!/usr/bin/env python3
r"""
Clean V4 Step 2 (Cloud): Set-of-Marks VLM Analysis Orchestrator (AWS Lambda + Lithops)

Modeled directly on `batch_vlm_analysis_lithops_v2.py` (S3-to-S3, zero home image upload!),
taking the compact local `v4_yolo11m_boxes.jsonl` produced by `batch_yolo_detect_v4.py`:

For each page inside AWS Lambda:
  1. Fetches the comic page straight from S3 (`s3://calibrecomics-extracted/...`)
  2. Resizes to `--max-side 1024` (default) in-memory and draws numbered red Set-of-Marks
     boxes `1..N` using your exact trained YOLO11m v3 `yolo_boxes_norm_1000`
  3. Calls OpenRouter (`qwen/qwen4-35b-a3b` ~$233/972K, or `bytedance-seed/seed-2.0-mini`)
     with `reasoning_effort=none` (zero reasoning loops!)
  4. Deterministically binds Panel `1..N` descriptions, captions, speakers, key_elements,
     and actions onto the LOCKED YOLO11m `box_2d` coordinates (100% crisp geometry!)
  5. Writes clean Stage-3-compatible JSON directly to:
     `s3://{output_bucket}/{output_prefix}/{canonical_id}.json`

Features:
  - Resumable via S3 `list_objects_v2` skip check (identical to Lithops v2)
  - Hard budget stop (`--max-cost-usd`) checked after every chunk
  - `--dry-run` path mapping & box audit before spending $0.01

Usage (single line):
    python src/version2/batch_som_v4_lithops.py --boxes-jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl --output-bucket calibrecomics-extracted --output-prefix vlm_analysis_v4 --model qwen/qwen4-35b-a3b --workers 200 --batch-size 1000 --max-cost-usd 250.0 --dry-run
"""

import os
import argparse
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def resolve_s3_uri(local_path: str, bucket_name: str = "calibrecomics-extracted") -> str:
    """Convert local E:\\ paths to S3 URIs (matching batch_vlm_analysis_lithops_v2.py)."""
    path_str = str(local_path).replace("\\", "/")
    if path_str.startswith("s3://"):
        return path_str
    if "amazon/" in path_str:
        rel_parts = path_str.split("amazon/")[-1]
        return f"s3://{bucket_name}/CalibreComics_extracted/amazon/{rel_parts}"
    if "CalibreComics_extracted_20251107/" in path_str:
        rel_parts = path_str.split("CalibreComics_extracted_20251107/")[-1]
        return f"s3://{bucket_name}/CalibreComics_extracted_20251107/{rel_parts}"
    if "CalibreComics_extracted/" in path_str:
        rel_parts = path_str.split("CalibreComics_extracted/")[-1]
        return f"s3://{bucket_name}/CalibreComics_extracted/{rel_parts}"
    if "NeonIchiban/" in path_str:
        rel_parts = path_str.split("NeonIchiban/")[-1]
        return f"s3://{bucket_name}/NeonIchiban/{rel_parts}"
    return path_str


def process_page_som_v4(task_data: Dict) -> Dict:
    """Self-contained AWS Lambda worker: S3 image -> in-memory SoM overlay -> OpenRouter -> S3 JSON."""
    import io
    import re
    import json as _json
    import time as _time
    import random as _random
    import base64 as _base64
    import boto3
    import requests
    from PIL import Image, ImageDraw, ImageFont

    def _repair_json(json_str: str) -> str:
        if not json_str:
            return "{}"
        s = json_str.strip()
        if s.startswith("```"):
            lines = s.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            s = "\n".join(lines).strip()
        s = re.sub(r'(?m)^(\s*)\*+\s*(?=")', r"\1", s)
        start = s.find("{")
        if start != -1:
            s = s[start:]
        s = re.sub(r'\\([^"\\/bfnrtu])', lambda m: "\\\\" + m.group(1), s)
        s = re.sub(r"\\u(?![0-9a-fA-F]{4})", r"\\\\u", s)
        s = re.sub(r'(\d)"(\s*")', r"\1, \2", s)
        s = re.sub(r'(\])"(\s*")', r"\1, \2", s)
        s = re.sub(r'(})"(\s*")', r"\1, \2", s)
        s = re.sub(r'(true)"(\s*")', r"\1, \2", s)
        s = re.sub(r'(false)"(\s*")', r"\1, \2", s)
        s = re.sub(r'(null)"(\s*")', r"\1, \2", s)
        s = re.sub(r'(")("\s*\n\s*")', r"\1,\2", s)

        # Iterative inner-quote & inline-value repair ported from batch_vlm_analysis_lithops_v2.py
        try:
            def _last_unescaped_quote(txt: str, before_pos: int, max_lookback: int = 200) -> int:
                search_from = max(0, before_pos - max_lookback)
                for k in range(min(before_pos, len(txt)) - 1, search_from - 1, -1):
                    if txt[k] == '"':
                        bs = 0
                        j = k - 1
                        while j >= 0 and txt[j] == "\\":
                            bs += 1
                            j -= 1
                        if bs % 2 == 0:
                            return k
                return -1

            def _is_structural_quote(txt: str, q_pos: int) -> bool:
                j = q_pos - 1
                while j >= 0 and txt[j] in " \t":
                    j -= 1
                if j < 0:
                    return True
                return txt[j] in "{[,\n\r"

            for _ in range(100):
                try:
                    _json.loads(s, strict=False)
                    break
                except _json.JSONDecodeError as e:
                    err_msg = str(e)
                    pos = e.pos
                    if "Expecting ',' delimiter" in err_msg:
                        if 0 <= pos < len(s) and s[pos] == '"':
                            s = s[:pos] + '\\"' + s[pos + 1 :]
                        elif 0 <= pos < len(s) and s[pos] not in ':{}[],\\"':
                            last_q = _last_unescaped_quote(s, pos)
                            if last_q >= 0:
                                s = s[:last_q] + '\\"' + s[last_q + 1 :]
                            else:
                                break
                        else:
                            break
                    elif "Expecting property name enclosed in double quotes" in err_msg:
                        if 0 <= pos < len(s) and s[pos] not in ':{}[],\\"':
                            last_q = _last_unescaped_quote(s, pos)
                            if last_q >= 0 and not _is_structural_quote(s, last_q):
                                s = s[:last_q] + '\\"' + s[last_q + 1 :]
                            else:
                                break
                        else:
                            break
                    elif "Expecting ':' delimiter" in err_msg:
                        if 0 <= pos < len(s) and s[pos] == '"':
                            s = s[:pos] + '\\"' + s[pos + 1 :]
                        elif (
                            0 <= pos < len(s)
                            and s[pos] not in ':{}[],\\"'
                            and (len(s) - pos) > 200
                        ):
                            last_q = _last_unescaped_quote(s, pos)
                            if last_q >= 0 and not _is_structural_quote(s, last_q):
                                s = s[:last_q] + '\\"' + s[last_q + 1 :]
                            else:
                                break
                        else:
                            break
                    elif "Expecting value" in err_msg:
                        before = s[:pos].rstrip()
                        if before and before[-1] == ",":
                            s = before[:-1] + s[pos:]
                        elif s[pos : pos + 4] == "None":
                            s = s[:pos] + "null" + s[pos + 4 :]
                        elif s[pos : pos + 9] == "undefined":
                            s = s[:pos] + "null" + s[pos + 9 :]
                        elif s[pos : pos + 3] == "NaN":
                            s = s[:pos] + "null" + s[pos + 3 :]
                        else:
                            break
                    else:
                        break
        except Exception:
            pass

        s = re.sub(r",\s*([}\]])", r"\1", s)
        # Close truncated structures cleanly in stack order
        stk, in_s, esc = [], False, False
        for ch in s:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_s = not in_s
                continue
            if in_s:
                continue
            if ch == "{":
                stk.append("}")
            elif ch == "[":
                stk.append("]")
            elif ch in ("}", "]") and stk and stk[-1] == ch:
                stk.pop()
        if in_s:
            s += '"'
        if stk:
            s += "".join(reversed(stk))
        # Truncate after first balanced outermost JSON object
        depth, in_s, esc = 0, False, False
        for i, ch in enumerate(s):
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_s = not in_s
            elif not in_s:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return s[: i + 1]
        return s

    def _draw_som_data_uri(img_bytes: bytes, boxes_norm_1000: List[List[int]], max_side: int, jpeg_quality: int) -> str:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max_side and max(w, h) > max_side:
                scale = float(max_side) / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
                w, h = im.size
            draw = ImageDraw.Draw(im)
            stroke = max(2, int(round(max(w, h) / 320.0)))
            font_size = max(14, int(round(max(w, h) / 42.0)))
            try:
                font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
            except Exception:
                font = ImageFont.load_default()
            for idx, box in enumerate(boxes_norm_1000, start=1):
                y1, x1, y2, x2 = [float(v) for v in box]
                px1 = int(round(max(0.0, min(1000.0, x1)) / 1000.0 * w))
                py1 = int(round(max(0.0, min(1000.0, y1)) / 1000.0 * h))
                px2 = int(round(max(0.0, min(1000.0, x2)) / 1000.0 * w))
                py2 = int(round(max(0.0, min(1000.0, y2)) / 1000.0 * h))
                draw.rectangle([px1, py1, px2, py2], outline=(235, 30, 30), width=stroke)
                tag = str(idx)
                bw_tag = max(font_size + 8, len(tag) * (font_size // 2 + 6) + 8)
                bh_tag = font_size + 8
                tx2 = min(w - 1, px1 + bw_tag)
                ty2 = min(h - 1, py1 + bh_tag)
                draw.rectangle([px1, py1, tx2, ty2], fill=(235, 30, 30))
                draw.text((px1 + 4, py1 + 2), tag, fill=(255, 255, 255), font=font)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            b64 = _base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{b64}"

    def _som_prompt(n_panels: int) -> str:
        return (
            f"This comic page already has {n_panels} numbered red panel boxes (1 to {n_panels}) drawn on it.\n"
            f"Do NOT output bounding boxes. For each numbered panel 1..{n_panels} in order, describe the visual\n"
            f"action, setting, characters, and transcribe all dialogue/captions/narration verbatim.\n\n"
            f"Return ONLY valid JSON with this exact schema:\n"
            f"{{\n"
            f'  "overall_summary": "1-2 sentence summary of the page",\n'
            f'  "panels": [\n'
            f"    {{\n"
            f'      "panel_number": 1,\n'
            f'      "caption": "Short panel headline",\n'
            f'      "description": "Detailed visual description of characters, poses, setting, and action",\n'
            f'      "speakers": [\n'
            f'        {{"character": "Name or Unknown", "dialogue": "Exact verbatim text", "speech_type": "dialogue|thought|narration|sfx"}}\n'
            f"      ],\n"
            f'      "key_elements": ["element1", "element2"],\n'
            f'      "actions": ["action1", "action2"]\n'
            f"    }}\n"
            f"  ]\n"
            f"}}\n"
            f"STRICT RULES:\n"
            f"- Return exactly {n_panels} entries in `panels`, matching red box numbers 1..{n_panels}.\n"
            f"- Do NOT repeat or duplicate panels. Output raw valid JSON only."
        )

    canonical_id = task_data["canonical_id"]
    s3_uri = task_data["s3_uri"]
    yolo_boxes = task_data["yolo_boxes_norm_1000"]
    width = int(task_data.get("width", 0))
    height = int(task_data.get("height", 0))
    output_bucket = task_data["output_bucket"]
    output_prefix = task_data["output_prefix"].rstrip("/")
    model = task_data["model"]
    api_key = task_data["api_key"]
    max_side = int(task_data.get("max_side", 1024))
    jpeg_quality = int(task_data.get("jpeg_quality", 85))
    max_tokens = int(task_data.get("max_tokens", 4096))
    reasoning_effort = task_data.get("reasoning_effort", "none")
    timeout = int(task_data.get("timeout", 120))
    jitter_max = float(task_data.get("jitter_max", 0.0))

    if jitter_max > 0:
        _time.sleep(_random.uniform(0, jitter_max))

    s3_client = boto3.client("s3")
    try:
        parts = s3_uri[5:].split("/", 1)
        bucket, key = parts[0], parts[1]
        img_bytes = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
        data_uri = _draw_som_data_uri(img_bytes, yolo_boxes, max_side=max_side, jpeg_quality=jpeg_quality)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/RichardScottOZ/Comic-Analysis",
            "X-Title": "Comic Analysis V4 SoM",
        }
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _som_prompt(len(yolo_boxes))},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if reasoning_effort and str(reasoning_effort).lower() != "omit":
            payload["reasoning"] = {"effort": reasoning_effort}

        total_cost_usd = 0.0
        usage = {}
        parsed = None
        raw_panels = None
        parse_err = None

        # Up to 2 attempts for stochastic JSON parse glitches / empty panels
        for parse_attempt in range(2):
            api_res = None
            last_error = "Unknown Error"
            for attempt in range(3):
                try:
                    api_res = requests.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=timeout,
                    )
                    if api_res.status_code == 429:
                        last_error = "HTTP 429 Rate Limit"
                        _time.sleep(15 * (attempt + 1) + _random.uniform(0, 10))
                        continue
                    if api_res.status_code >= 500:
                        last_error = f"HTTP {api_res.status_code}: {api_res.text[:200]}"
                        _time.sleep(5 * (attempt + 1) + _random.uniform(0, 5))
                        continue
                    if api_res.status_code != 200:
                        last_error = f"HTTP {api_res.status_code}: {api_res.text[:400]}"
                        break
                    last_error = None
                    break
                except Exception as e:
                    last_error = f"Request Exception: {e}"
                    _time.sleep(5)

            if last_error:
                return {"status": "error", "canonical_id": canonical_id, "error": last_error, "cost_usd": total_cost_usd}

            res_json = api_res.json()
            usage = res_json.get("usage") or {}
            total_cost_usd += float(usage.get("cost", 0.0))
            choice = (res_json.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))

            parsed = None
            try:
                parsed = _json.loads(content, strict=False)
            except Exception:
                repaired = _repair_json(content)
                try:
                    parsed = _json.loads(repaired, strict=False)
                except Exception as pe:
                    parse_err = f"JSON Parse Failure: {pe}"

            if parsed is not None:
                raw_panels = parsed.get("panels") if isinstance(parsed, dict) else None
                if isinstance(raw_panels, list) and raw_panels:
                    parse_err = None
                    break
                parse_err = "Empty panels array in VLM response"

            if parse_attempt == 0:
                _time.sleep(1.5)

        cost_usd = total_cost_usd
        if parse_err is not None or not isinstance(raw_panels, list) or not raw_panels:
            return {
                "status": "error",
                "canonical_id": canonical_id,
                "error": parse_err or "Empty panels array in VLM response",
                "usage": usage,
                "cost_usd": cost_usd,
            }

        # Deterministically bind descriptions onto exact locked YOLO11m boxes
        by_num = {}
        for pos, p in enumerate(raw_panels):
            if not isinstance(p, dict):
                continue
            try:
                pnum = int(p.get("panel_number", pos + 1))
            except (TypeError, ValueError):
                pnum = pos + 1
            if 1 <= pnum <= len(yolo_boxes) and pnum not in by_num:
                by_num[pnum] = p

        bound_panels = []
        for idx, box in enumerate(yolo_boxes):
            pnum = idx + 1
            src = by_num.get(pnum) or (raw_panels[idx] if idx < len(raw_panels) and isinstance(raw_panels[idx], dict) else {})
            bound_panels.append({
                "panel_number": pnum,
                "box_2d": [int(v) for v in box],
                "caption": src.get("caption") or "",
                "description": src.get("description") or "",
                "speakers": src.get("speakers") or [],
                "key_elements": src.get("key_elements") or [],
                "actions": src.get("actions") or [],
                "v4_box_source": "yolo11m_v3",
            })

        out_data = {
            "canonical_id": canonical_id,
            "image_width": width,
            "image_height": height,
            "overall_summary": parsed.get("overall_summary") or "",
            "panels": bound_panels,
            "model": model,
            "v4_source": "som_v4_lithops",
            "usage": usage,
            "processed_at": _time.time(),
        }
        s3_client.put_object(
            Bucket=output_bucket,
            Key=f"{output_prefix}/{canonical_id}.json",
            Body=_json.dumps(out_data, ensure_ascii=False),
            ContentType="application/json",
        )
        return {"status": "success", "canonical_id": canonical_id, "usage": usage, "cost_usd": cost_usd}

    except Exception as e:
        return {"status": "error", "canonical_id": canonical_id, "error": str(e), "cost_usd": 0.0}


def main():
    parser = argparse.ArgumentParser(description="Clean V4: Lithops S3-to-S3 Set-of-Marks VLM Orchestrator")
    parser.add_argument("--boxes-jsonl", required=True, help="v4_yolo11m_boxes.jsonl from batch_yolo_detect_v4.py")
    parser.add_argument("--output-bucket", default="calibrecomics-extracted")
    parser.add_argument("--output-prefix", default="vlm_analysis_v4")
    parser.add_argument("--model", default="qwen/qwen4-35b-a3b")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", default="none", help="'none' for Qwen4/Seed-2.0-Mini; 'omit' for Muse")
    parser.add_argument("--workers", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--max-cost-usd", type=float, default=250.0, help="Hard spend guard checked between chunks")
    parser.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY"))
    parser.add_argument("--config", default="~/.lithops/config_comic_vlm_v2")
    parser.add_argument("--jitter", type=float, default=20.0)
    parser.add_argument("--chunk-cooldown", type=float, default=60.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    existing = set()
    if not args.dry_run:
        import boto3
        logger.info("Checking S3 for existing V4 progress...")
        s3 = boto3.client("s3")
        paginator = s3.get_paginator("list_objects_v2")
        prefix = args.output_prefix.rstrip("/") + "/"
        for page in paginator.paginate(Bucket=args.output_bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".json"):
                    existing.add(obj["Key"][len(prefix) : -5])

    records: List[Dict] = []
    with open(args.boxes_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = rec.get("canonical_id")
            if not cid or cid in existing:
                continue
            if not rec.get("yolo_boxes_norm_1000"):
                continue
            records.append(rec)
            if args.limit and len(records) >= args.limit:
                break

    if args.dry_run:
        print(f"\n=== V4 LITHOPS DRY RUN ({len(records):,} pending pages in {args.boxes_jsonl}) ===")
        for i, r in enumerate(records[:5], start=1):
            s3_in = resolve_s3_uri(r["image_path"], args.output_bucket)
            out_key = f"{args.output_prefix.rstrip('/')}/{r['canonical_id']}.json"
            print(
                f"Record {i} ({r.get('num_panels')} panels):\n"
                f"  S3 IN : {s3_in}\n"
                f"  S3 OUT: s3://{args.output_bucket}/{out_key}"
            )
        return

    if not args.api_key:
        parser.error("Provide --api-key or set OPENROUTER_API_KEY")

    logger.info(f"To process: {len(records):,} | Skipped existing on S3: {len(existing):,}")
    if not records:
        return

    import lithops
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.HTTPWarning)
    logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)

    fexec = lithops.FunctionExecutor(config_file=os.path.expanduser(args.config), workers=args.workers)
    total_spent = 0.0

    for i in range(0, len(records), args.batch_size):
        chunk = records[i : i + args.batch_size]
        chunk_num = i // args.batch_size + 1
        logger.info(f"Launching V4 SoM chunk {chunk_num} ({len(chunk)} pages)...")

        tasks = [
            {
                "task_data": {
                    "canonical_id": r["canonical_id"],
                    "s3_uri": resolve_s3_uri(r["image_path"], args.output_bucket),
                    "yolo_boxes_norm_1000": r["yolo_boxes_norm_1000"],
                    "width": r.get("width", 0),
                    "height": r.get("height", 0),
                    "output_bucket": args.output_bucket,
                    "output_prefix": args.output_prefix,
                    "model": args.model,
                    "api_key": args.api_key,
                    "max_side": args.max_side,
                    "jpeg_quality": args.jpeg_quality,
                    "max_tokens": args.max_tokens,
                    "reasoning_effort": args.reasoning_effort,
                    "jitter_max": args.jitter,
                }
            }
            for r in chunk
        ]

        futures = fexec.map(process_page_som_v4, tasks)
        results = fexec.get_result(futures)

        success = sum(1 for r in results if r.get("status") == "success")
        failed = sum(1 for r in results if r.get("status") == "error")
        chunk_cost = sum(float(r.get("cost_usd", 0.0)) for r in results)
        total_spent += chunk_cost

        if failed > 0:
            with open("vlm_v4_som_failures.log", "a", encoding="utf-8") as lf:
                for r in results:
                    if r.get("status") == "error":
                        lf.write(f"{r.get('canonical_id')}: {r.get('error')}\n")

        logger.info(
            f"Chunk {chunk_num} done: success={success}, fail={failed}, "
            f"chunk_cost=${chunk_cost:.4f}, total_spent=${total_spent:.4f}"
        )

        if total_spent >= args.max_cost_usd:
            logger.warning(f"[BUDGET CAP] total_spent=${total_spent:.4f} >= --max-cost-usd=${args.max_cost_usd:.2f}. Stopping.")
            break

        if args.chunk_cooldown > 0 and i + args.batch_size < len(records):
            logger.info(f"Cooldown {args.chunk_cooldown}s before next chunk...")
            time.sleep(args.chunk_cooldown)


if __name__ == "__main__":
    main()
