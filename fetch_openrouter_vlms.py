#!/usr/bin/env python3
"""
Fetch latest VLM models from OpenRouter with pricing analysis.
Helps decide which models to test for comic analysis.
"""

import json
import os
import sys
import argparse
from datetime import datetime
from typing import List, Dict, Tuple
import requests

def fetch_openrouter_models(api_key: str = None, input_modalities: str = None, 
                           output_modalities: str = None, order: str = None) -> List[Dict]:
    """Fetch available models from OpenRouter API with optional filtering."""
    if not api_key:
        api_key = os.getenv('OPENROUTER_API_KEY')
    
    if not api_key:
        print("❌ OPENROUTER_API_KEY not found in environment")
        print("   Set it: export OPENROUTER_API_KEY='your-key'")
        return []
    
    headers = {
        "Authorization": f"Bearer {api_key}",
    }
    
    # Build query parameters
    params = {}
    if input_modalities:
        params['input_modalities'] = input_modalities
    if output_modalities:
        params['output_modalities'] = output_modalities
    if order:
        params['order'] = order
    
    try:
        url = "https://openrouter.ai/api/v1/models"
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        return response.json().get('data', [])
    except Exception as e:
        print(f"❌ Error fetching models: {e}")
        return []

def filter_vision_models(models: List[Dict]) -> List[Dict]:
    """Filter for vision/VLM models only."""
    vision_models = []
    
    for model in models:
        model_id = model.get('id', '').lower()
        # Look for vision-capable models
        if any(keyword in model_id for keyword in [
            'vision', 'gpt-4v', 'claude', 'gemini', 'llava', 'qwen-vl', 'qwen',
            'glm-4v', 'glm', 'minicpm', 'internvl', 'deepseek-v', 'yolo', 'mistral', 'nemotron'
        ]):
            vision_models.append(model)
    
    return vision_models

def extract_pricing(model: Dict) -> Tuple[float, float, str]:
    """Extract input/output pricing per 1M tokens."""
    pricing = model.get('pricing', {})
    
    input_price = float(pricing.get('prompt', 0)) * 1_000_000
    output_price = float(pricing.get('completion', 0)) * 1_000_000
    currency = 'USD'
    
    return input_price, output_price, currency

def estimate_cost_per_1000_pages(input_price: float, output_price: float, 
                                 avg_input_tokens: int = 500,
                                 avg_output_tokens: int = 300) -> float:
    """
    Estimate cost to process 1000 pages.
    Assumes average image → ~500 input tokens, ~300 output tokens per page.
    """
    cost_per_image = (input_price * avg_input_tokens + output_price * avg_output_tokens) / 1_000_000
    return cost_per_image * 1000

def analyze_vlms(models: List[Dict]) -> None:
    """Analyze and display VLM options with pricing."""
    if not models:
        print("❌ No vision models found")
        return
    
    print("\n" + "="*120)
    print(f"OpenRouter VLM Analysis - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*120)
    
    # Sort by input price (cheapest first)
    sorted_models = sorted(models, key=lambda m: extract_pricing(m)[0])
    
    print(f"\n📊 Found {len(sorted_models)} Vision Language Models\n")
    print(f"{'Model ID':<50} {'Input ($/M)':<15} {'Output ($/M)':<15} {'1K Pages Cost':<15} {'Provider':<20}")
    print("-" * 120)
    
    cost_tiers = {
        'ultra_cheap': [],  # < $0.10 per 1000 pages
        'cheap': [],        # < $1.00 per 1000 pages
        'moderate': [],     # < $5.00 per 1000 pages
        'expensive': [],    # >= $5.00 per 1000 pages
    }
    
    for model in sorted_models:
        model_id = model.get('id', 'unknown')
        input_price, output_price, _ = extract_pricing(model)
        cost_per_1k = estimate_cost_per_1000_pages(input_price, output_price)
        
        # Extract provider from model ID
        provider = model_id.split('/')[0] if '/' in model_id else 'unknown'
        
        # Format for display
        input_str = f"${input_price:.2f}" if input_price > 0 else "Free"
        output_str = f"${output_price:.2f}" if output_price > 0 else "Free"
        cost_str = f"${cost_per_1k:.2f}" if cost_per_1k > 0 else "Free"
        
        print(f"{model_id:<50} {input_str:<15} {output_str:<15} {cost_str:<15} {provider:<20}")
        
        # Categorize
        if cost_per_1k < 0.10:
            cost_tiers['ultra_cheap'].append((model_id, cost_per_1k))
        elif cost_per_1k < 1.00:
            cost_tiers['cheap'].append((model_id, cost_per_1k))
        elif cost_per_1k < 5.00:
            cost_tiers['moderate'].append((model_id, cost_per_1k))
        else:
            cost_tiers['expensive'].append((model_id, cost_per_1k))
    
    # Print recommendations
    print("\n" + "="*120)
    print("💰 COST TIERS (estimated cost per 1000 pages)\n")
    
    if cost_tiers['ultra_cheap']:
        print(f"🟢 ULTRA CHEAP (< $0.10 per 1000 pages) - {len(cost_tiers['ultra_cheap'])} models:")
        for model_id, cost in sorted(cost_tiers['ultra_cheap'], key=lambda x: x[1]):
            print(f"   • {model_id}: ${cost:.4f}")
    
    if cost_tiers['cheap']:
        print(f"\n🟡 CHEAP (< $1.00 per 1000 pages) - {len(cost_tiers['cheap'])} models:")
        for model_id, cost in sorted(cost_tiers['cheap'], key=lambda x: x[1])[:5]:  # Show top 5
            print(f"   • {model_id}: ${cost:.2f}")
        if len(cost_tiers['cheap']) > 5:
            print(f"   ... and {len(cost_tiers['cheap']) - 5} more")
    
    if cost_tiers['moderate']:
        print(f"\n🟠 MODERATE (< $5.00 per 1000 pages) - {len(cost_tiers['moderate'])} models:")
        for model_id, cost in sorted(cost_tiers['moderate'], key=lambda x: x[1])[:5]:
            print(f"   • {model_id}: ${cost:.2f}")
        if len(cost_tiers['moderate']) > 5:
            print(f"   ... and {len(cost_tiers['moderate']) - 5} more")
    
    if cost_tiers['expensive']:
        print(f"\n🔴 EXPENSIVE (>= $5.00 per 1000 pages) - {len(cost_tiers['expensive'])} models")
    
    # Full 1.22M page cost estimate
    print("\n" + "="*120)
    print("📈 FULL DATASET ESTIMATES (1.22M pages)\n")
    
    cheapest = sorted_models[0]
    cheapest_id = cheapest.get('id')
    cheapest_cost = estimate_cost_per_1000_pages(*extract_pricing(cheapest)[:2])
    full_dataset_cost = (cheapest_cost / 1000) * 1_220_000
    
    print(f"Cheapest model: {cheapest_id}")
    print(f"  Cost per 1000 pages: ${cheapest_cost:.2f}")
    print(f"  Estimated cost for 1.22M pages: ${full_dataset_cost:,.2f}")
    
    print("\n" + "="*120)
    
    # Save to file
    save_analysis(sorted_models, cost_tiers)

def save_analysis(models: List[Dict], cost_tiers: Dict) -> None:
    """Save analysis to JSON file."""
    output_file = "openrouter_vlm_analysis.json"
    
    analysis = {
        'timestamp': datetime.now().isoformat(),
        'total_vision_models': len(models),
        'models': [],
        'cost_distribution': {
            'ultra_cheap': len(cost_tiers['ultra_cheap']),
            'cheap': len(cost_tiers['cheap']),
            'moderate': len(cost_tiers['moderate']),
            'expensive': len(cost_tiers['expensive']),
        }
    }
    
    for model in models:
        input_price, output_price, _ = extract_pricing(model)
        cost_per_1k = estimate_cost_per_1000_pages(input_price, output_price)
        
        analysis['models'].append({
            'id': model.get('id'),
            'pricing': {
                'input_per_1m': input_price,
                'output_per_1m': output_price,
                'estimated_per_1k_pages': cost_per_1k,
            },
            'context_length': model.get('context_length'),
            'description': model.get('description', ''),
        })
    
    with open(output_file, 'w') as f:
        json.dump(analysis, f, indent=2)
    
    print(f"✅ Analysis saved to: {output_file}")

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Fetch and analyze OpenRouter VLM models with pricing')
    parser.add_argument('--input-modalities', type=str, default='image',
                       help='Input modalities to filter by (default: image)')
    parser.add_argument('--output-modalities', type=str, default='text',
                       help='Output modalities to filter by (default: text)')
    parser.add_argument('--order', type=str, default='pricing-low-to-high',
                       help='Order results by field (default: pricing-low-to-high)')
    parser.add_argument('--no-modality-filter', action='store_true',
                       help='Disable API modality filtering (use keyword matching instead)')
    
    args = parser.parse_args()
    
    print("🔄 Fetching OpenRouter VLM models...")
    
    # Use API filtering if not disabled, otherwise use keyword matching
    if args.no_modality_filter:
        models = fetch_openrouter_models()
        vision_models = filter_vision_models(models)
    else:
        models = fetch_openrouter_models(
            input_modalities=args.input_modalities,
            output_modalities=args.output_modalities,
            order=args.order
        )
        vision_models = models  # API already filtered for us
    
    if not vision_models:
        print("❌ No vision models found")
        sys.exit(1)
    
    analyze_vlms(vision_models)

if __name__ == '__main__':
    main()
