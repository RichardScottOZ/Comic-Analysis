@echo off
echo Starting Clean V4 Multimodal Comic Search Server (EmbeddingGemma-2) on http://127.0.0.1:5005 ...
call conda activate st-gemma2
set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_DISABLE_XET=1
python "%~dp0search_server_v4.py" --zarr E:/v4_stage3_embeddings.zarr --metadata E:/v4_stage3_metadata.json --vlm-cache E:/vlm_cache_v4 --soft-tokens 140 --port 5005 %*
pause
