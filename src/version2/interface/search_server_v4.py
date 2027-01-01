"""Flask web UI for Clean V4 Multimodal Comic Search (EmbeddingGemma-2)."""

import argparse
from io import BytesIO
import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from flask import Flask, jsonify, render_template, request, send_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_utils_vlm import (
    find_similar_pages,
    find_similar_panels,
    get_embedding_for_image,
    get_embedding_for_multimodal,
    get_embedding_for_text,
    get_panel_crop,
    get_panel_flat_index,
    load_dataset,
    load_gemma2_model,
    make_json_serializable,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def create_app(
    zarr_path: str,
    metadata_path: str,
    vlm_cache_dir: str,
    manifest_path: str | None = None,
    model_id: str = "google/embeddinggemma-2",
    soft_tokens: int = 140,
    truncate_dim: int | None = None,
    local_files_only: bool = True,
) -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    Path(app.static_folder).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 64, flush=True)
    print("Initializing Clean V4 Multimodal Comic Search Server...", flush=True)
    print("=" * 64, flush=True)
    print(f"• Device       : {device}", flush=True)
    print(f"• Zarr path    : {zarr_path}", flush=True)
    print(f"• Metadata     : {metadata_path}", flush=True)
    print(f"• VLM cache    : {vlm_cache_dir}", flush=True)
    print(f"• Query encoder: {model_id} (soft_tokens={soft_tokens})", flush=True)

    dataset = load_dataset(
        zarr_path=zarr_path,
        metadata_path=metadata_path,
        manifest_path=manifest_path,
        vlm_cache_dir=vlm_cache_dir,
    )

    # Auto-match Zarr dimensionality if truncate_dim wasn't explicitly specified
    zarr_dim = dataset["dim"]
    eff_truncate_dim = truncate_dim if truncate_dim is not None else (zarr_dim if zarr_dim < 768 else None)
    eff_soft_tokens = int(dataset.get("zarr_attrs", {}).get("soft_tokens", soft_tokens))

    model = load_gemma2_model(
        model_id=model_id,
        device=device,
        soft_tokens=eff_soft_tokens,
        truncate_dim=eff_truncate_dim,
        local_files_only=local_files_only,
    )

    app.config["V4_MODEL"] = model
    app.config["V4_DATASET"] = dataset
    app.config["V4_DEVICE"] = device
    app.config["V4_INFO"] = {
        "model_id": model_id,
        "soft_tokens": eff_soft_tokens,
        "dim": zarr_dim,
        "num_pages": len(dataset["metadata"]),
        "num_panels": int(dataset["panel_embs"].shape[0]),
        "zarr_path": str(zarr_path),
    }

    print("=" * 64, flush=True)
    print("Clean V4 Search Server ready.", flush=True)
    print("=" * 64, flush=True)

    @app.route("/")
    def index():
        return render_template("index_v4.html", info=app.config["V4_INFO"])

    @app.route("/stats")
    def stats():
        return jsonify(app.config["V4_INFO"])

    @app.route("/search", methods=["POST"])
    def search():
        query_type = request.form.get("query_type", "text")
        search_mode = request.form.get("search_mode", "panel")
        top_k = max(1, min(100, int(request.form.get("top_k", 12))))

        mdl = app.config["V4_MODEL"]
        ds = app.config["V4_DATASET"]
        dev = app.config["V4_DEVICE"]

        try:
            if query_type == "image":
                if "image_query" not in request.files:
                    return jsonify({"error": "No image file provided"}), 400
                image_file = request.files["image_query"]
                if not image_file or image_file.filename == "":
                    return jsonify({"error": "No image file selected"}), 400
                temp_path = Path(app.static_folder) / "temp_query.jpg"
                image_file.save(temp_path)
                panel_emb, page_emb = get_embedding_for_image(mdl, str(temp_path), dev)
                query_emb = page_emb if search_mode == "page" else panel_emb

            elif query_type == "multimodal":
                if "image_query" not in request.files:
                    return jsonify({"error": "No image file provided"}), 400
                image_file = request.files["image_query"]
                if not image_file or image_file.filename == "":
                    return jsonify({"error": "No image file selected"}), 400
                text_query = request.form.get("text_query", "").strip()
                if not text_query:
                    return jsonify({"error": "No multimodal guidance text provided"}), 400
                temp_path = Path(app.static_folder) / "temp_query.jpg"
                image_file.save(temp_path)
                panel_emb, page_emb = get_embedding_for_multimodal(
                    mdl, str(temp_path), text_query, dev
                )
                query_emb = page_emb if search_mode == "page" else panel_emb

            elif query_type == "text":
                text_query = request.form.get("text_query", "").strip()
                if not text_query:
                    return jsonify({"error": "No text query provided"}), 400
                query_emb = get_embedding_for_text(mdl, text_query, dev)

            else:
                return jsonify({"error": f"Invalid query type: {query_type}"}), 400

            if search_mode == "page":
                results = find_similar_pages(ds, query_emb, top_k=top_k)
            elif search_mode == "panel":
                results = find_similar_panels(ds, query_emb, top_k=top_k)
            else:
                return jsonify({"error": f"Invalid search mode: {search_mode}"}), 400

            return jsonify(make_json_serializable(results))

        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"Internal error: {e}"}), 500

    @app.route("/search_similar", methods=["POST"])
    def search_similar():
        search_mode = request.form.get("search_mode", "panel")
        canonical_id = request.form.get("canonical_id", "")
        panel_idx = request.form.get("panel_idx")
        top_k = max(1, min(100, int(request.form.get("top_k", 12))))

        ds = app.config["V4_DATASET"]
        try:
            if search_mode == "page":
                idx = ds["canonical_to_idx"].get(canonical_id)
                if idx is None:
                    return jsonify({"error": f"Page {canonical_id} not found"}), 404
                query_emb = ds["page_embs"][idx]
                results = find_similar_pages(ds, query_emb, top_k=top_k)
            elif search_mode == "panel":
                if panel_idx is None or panel_idx == "":
                    return jsonify({"error": "No panel index provided"}), 400
                p_idx = int(panel_idx)
                idx = get_panel_flat_index(ds, canonical_id, p_idx)
                if idx is None:
                    return jsonify({"error": f"Panel ({canonical_id}, {p_idx}) not found"}), 404
                query_emb = ds["panel_embs"][idx]
                results = find_similar_panels(ds, query_emb, top_k=top_k)
            else:
                return jsonify({"error": f"Invalid search mode: {search_mode}"}), 400

            return jsonify(make_json_serializable(results))

        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"Internal error: {e}"}), 500

    @app.route("/image/<path:canonical_id>")
    def serve_image(canonical_id):
        image_path = app.config["V4_DATASET"]["image_map"].get(canonical_id)
        if not image_path or not os.path.exists(image_path):
            return jsonify({"error": "Image not found"}), 404
        return send_file(image_path)

    @app.route("/panel_image/<path:canonical_id>/<int:panel_idx>")
    def serve_panel_image(canonical_id, panel_idx):
        panel_image = get_panel_crop(app.config["V4_DATASET"], canonical_id, panel_idx)
        if panel_image is None:
            return jsonify({"error": "Panel image not found"}), 404
        buf = BytesIO()
        panel_image.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        return send_file(buf, mimetype="image/jpeg")

    return app


def main():
    parser = argparse.ArgumentParser(description="Clean V4 Multimodal Comic Search Server (EmbeddingGemma-2)")
    parser.add_argument("--zarr", default=os.environ.get("V4_SEARCH_ZARR", "E:/v4_stage3_embeddings.zarr"))
    parser.add_argument("--metadata", default=os.environ.get("V4_SEARCH_METADATA", "E:/v4_stage3_metadata.json"))
    parser.add_argument("--vlm-cache", default=os.environ.get("V4_SEARCH_VLM_CACHE", "E:/vlm_cache_v4"))
    parser.add_argument(
        "--manifest",
        default=os.environ.get("V4_SEARCH_MANIFEST", str(REPO_ROOT / "manifests" / "master_manifest_20251229.csv")),
    )
    parser.add_argument("--model-id", default=os.environ.get("V4_SEARCH_MODEL", "google/embeddinggemma-2"))
    parser.add_argument("--soft-tokens", type=int, default=int(os.environ.get("V4_SEARCH_SOFT_TOKENS", "140")))
    parser.add_argument("--truncate-dim", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    app = create_app(
        zarr_path=args.zarr,
        metadata_path=args.metadata,
        vlm_cache_dir=args.vlm_cache,
        manifest_path=args.manifest,
        model_id=args.model_id,
        soft_tokens=args.soft_tokens,
        truncate_dim=args.truncate_dim,
        local_files_only=not args.allow_download,
    )
    app.run(host=args.host, debug=False, port=args.port)


if __name__ == "__main__":
    main()
