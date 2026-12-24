#!/usr/bin/env python3
"""
Test Integrated Analysis + Grounding
Can VLMs perform narrative analysis AND bounding box detection in a single pass?
"""

import os
import argparse
import base64
import re
import requests
import json
from pathlib import Path

# Paths
ORIGINAL_IMAGE = Path("E:\\amazon\\#Guardian 001\\#Guardian 001 - p003.jpg")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "local_test_output" / "single_page_integrated"

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        header = image_file.read(12)
        image_file.seek(0)
        content = image_file.read()
        
    if header.startswith(b'\x89PNG\r\n\x1a\n'): mime = 'image/png'
    elif header.startswith(b'\xff\xd8\xff'): mime = 'image/jpeg'
    else: mime = 'image/jpeg'

    return f"data:{mime};base64,{base64.b64encode(content).decode('utf-8')}"

def get_integrated_prompt():
    return """Analyze this comic page. Provide a detailed structured analysis in JSON format.

REQUIREMENTS:
1. Identify every panel. For each panel, provide its BOUNDING BOX [ymin, xmin, ymax, xmax] (0-1000).
2. Describe the visual content and action.
3. Transcribe all dialogue and attribute it to characters.

Return ONLY valid JSON with this structure:
{
  "overall_summary": "Brief description of the page",
  "panels": [
    {
      "panel_number": 1,
      "box_2d": [ymin, xmin, ymax, xmax],
      "caption": "Panel title/description",
      "description": "Detailed panel description",
      "speakers": [
        {
          "character": "Character name",
          "dialogue": "What they say",
          "speech_type": "dialogue|thought|narration"
        }
      ],
      "key_elements": ["element1", "element2"],
      "actions": ["action1", "action2"]
    }
  ],
  "summary": {
    "characters": ["Character1", "Character2"],
    "setting": "Setting description",
    "plot": "Plot summary",
    "dialogue": ["Line1", "Line2"]
  }
}
"""

from PIL import Image, ImageDraw

def draw_integrated_boxes(image_path, json_path, output_path):
    try:
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        width, height = img.size
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        panels = data.get('panels', [])
        print(f"Drawing {len(panels)} panels...")
        
        for p in panels:
            box = p.get('box_2d')
            if not box or len(box) != 4: continue
            
            ymin, xmin, ymax, xmax = box
            
            # Normalize
            abs_xmin = (xmin / 1000) * width
            abs_ymin = (ymin / 1000) * height
            abs_xmax = (xmax / 1000) * width
            abs_ymax = (ymax / 1000) * height
            
            # Draw Blue Box
            draw.rectangle([abs_xmin, abs_ymin, abs_xmax, abs_ymax], outline='blue', width=5)
            
            # Label
            label = f"P{p.get('panel_number', '?')}"
            draw.text((abs_xmin+5, abs_ymin+5), label, fill='white')

        img.save(output_path)
        print(f"✅ Saved viz: {output_path}")
        
    except Exception as e:
        print(f"Vis Error: {e}")

def run_test(model, api_key, image_path, output_dir, temperature, max_tokens, timeout):
    print(f"\n--- Testing Integrated Analysis: {model} ---")
    
    try:
        uri = encode_image(image_path)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/RichardScottOZ/Comic-Analysis",
            "X-Title": "Integrated VLM Test"
        }
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": [{"type": "text", "text": get_integrated_prompt()}, {"type": "image_url", "image_url": {"url": uri}}]}],
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=timeout)
        
        if response.status_code == 200:
            res_json = response.json()
            if 'choices' in res_json:
                content = res_json['choices'][0]['message']['content']
            elif 'error' in res_json:
                print(f"API Error: {res_json['error']}")
                return
            else:
                print(f"Unexpected: {str(res_json)[:200]}")
                return

            # Clean JSON (Markdown)
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0]
            elif '```' in content:
                content = content.split('```')[1].split('```')[0]

            # Save Output
            safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._")
            output_stem = f"{image_path.stem}_{safe_model}"
            json_path = output_dir / f"{output_stem}.json"
            with json_path.open("w", encoding="utf-8") as f:
                f.write(content)
            print(f"Saved JSON to {json_path}")
            
            # Visualize
            out_viz = output_dir / f"{output_stem}_boxes.jpg"
            draw_integrated_boxes(image_path, json_path, out_viz)
            
        else:
            print(f"API Error: {response.status_code} - {response.text}")

    except Exception as e:
        print(f"Exception: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run integrated VLM analysis on one comic page.")
    parser.add_argument('--api-key', default=os.environ.get("OPENROUTER_API_KEY"))
    parser.add_argument('--image', type=Path, default=ORIGINAL_IMAGE, help='Page image to analyze')
    parser.add_argument('--model', help='Run only this OpenRouter model; omit to run the default model set')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--max-tokens', type=int, default=8192)
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    
    if not args.api_key:
        parser.error("Provide --api-key or set OPENROUTER_API_KEY")
    if not args.image.is_file():
        parser.error(f"Image file does not exist: {args.image}")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    if args.timeout < 1:
        parser.error("--timeout must be at least 1 second")

    # Keep the existing comparison set unless a single model is selected.
    models = [args.model] if args.model else [
        ##oogle/gemini-2.0-flash-001",
        ##oogle/gemini-2.0-flash-lite-001",
        ##oogle/gemini-2.5-flash-preview-09-2025",
        ##oogle/gemini-2.5-flash-image-preview",
        "google/gemini-2.5-flash-lite-preview-09-2025",
        "google/gemini-3-flash-preview",
        "amazon/nova-lite-v1",
        "z-ai/glm-4.6v",
        "bytedance-seed/seed-1.6",
        # "qwen/qwen3-vl-8b-instruct",
        # "google/gemini-pro-1.5",
        # "anthropic/claude-3-haiku",
        # "meta-llama/llama-4-scout"
    ]
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        run_test(
            model,
            args.api_key,
            args.image,
            args.output_dir,
            args.temperature,
            args.max_tokens,
            args.timeout,
        )
