# Baseline Reproducibility Manifest

This manifest records the code sources and final inference configurations used
for baseline comparisons in GeoVerdict. The release keeps only the direct VLM
harness (`baseline_vlm.py`) and the lightweight GeoCLIP wrapper
(`run_geoclip.py`) in this directory. Third-party baseline implementations are
not vendored here; they are reproduced from the official public repositories,
commits, and checkpoints listed below.

Release policy: we release our direct-baseline harness and lightweight wrappers;
third-party baseline implementations are reproduced from their official public
repositories at the commits/checkpoints listed in the manifest.

## Shared Evaluation Conditions

- Evaluation set: the same 400 GeoVerdict-Bench images used in the paper.
- Image input: one full image per sample, with EXIF removed.
- Hidden inputs: image titles and ground-truth fields are not supplied to model
  inference.
- Scoring: one final prediction per image; missing, unparsable, or invalid
  coordinates count as misses in the fixed denominator.
- Distance metric: Haversine distance on latitude/longitude predictions.

## Direct VLM Baseline

- Released code: `baseline/baseline_vlm.py`
- Endpoint: OpenAI-compatible chat-completions API through `OPENAI_BASE_URL`
  and `OPENAI_API_KEY`
- Prompt: fixed worldwide geolocation prompt embedded in `baseline_vlm.py`
- Image policy: one full image; JPEG re-encode only when needed to fit the API
  payload budget
- Decoding: temperature 1.0; two retries; default concurrency 16
- Provider thinking control: provider-specific hidden thinking is not comparable
  across APIs, so we disable it wherever the provider allows this for both
  GeoVerdict and direct-baseline runs. Gemini-3 does not support fully disabling
  thinking; `low` is its minimum thinking mode and usually produces no hidden
  thinking except in a small number of harder cases.
  - Qwen: `enable_thinking=False`
  - Doubao: thinking disabled; 16000-token output cap
  - GPT: reasoning effort `none`
  - Gemini: low thinking; no returned `reasoning` field
  - MiniMax: no thinking by default
- Output contract: valid JSON with location fields, latitude, longitude,
  confidence, and confidence band

## GeoCLIP

- Released wrapper: `baseline/run_geoclip.py`
- Official source: `https://github.com/VicenteVivan/geo-clip`
- Package version: `geoclip==1.2.0`; released 2024-03-26
- Access date: 2026-06-28
- Checkpoint: official pretrained GeoCLIP model loaded by `GeoCLIP()`
- Configuration: official preprocessing; one unaugmented full image;
  `top_k=1`; first returned coordinate is scored

## External Baselines

| Method | Official source | Commit/tag and access date | Checkpoint or external asset | Final configuration |
| --- | --- | --- | --- | --- |
| Geo-R1 | `https://github.com/Geo-R1/geo-r1` | `c2f21310ed24d78d74f1588ae557f35bb10bc41b`; accessed 2026-06-28 | `Geo-R1-3B-GRPO-REC-10shot`; original `Qwen2.5-VL-3B-Instruct` processor | batch size 1; `max_new_tokens=384`; deterministic decoding (`do_sample=False`); automatic attention implementation; dataset title disabled; JSON output |
| GeoReasoner | `https://github.com/lingli1996/GeoReasoner` | `c17450ec6bde852b75b7c11462165c2be7fa9d3e`; accessed 2026-06-28 | `Qwen-VL-Chat` plus released `train_reason` and `train_loc` LoRA adapters | one full image; official `model.chat` generation configuration; no conversation history; fixed country/city/reasons JSON prompt; CUDA device map |
| GLOBE | `https://github.com/lingli1996/GLOBE` | `origin/main` ref `cfc439b718c3e63446c3c79d807f9d6932580cb3`; accessed 2026-06-28 | `globe-project/GLOBE-Qwen2.5VL-7B` | vLLM 0.8.5; served model name `qwen2.5-vl`; max context 8096; one full image; chain-of-thought prompt; temperature 0.6; 512 generated tokens; official evaluation script with `--use_cot` |
| SpotAgent | `https://github.com/Dai0-2/Spotagent` | `405dcfec8bff681889cc1c6d92e6df9dae84da2f`; accessed 2026-06-28 | official SpotAgent Qwen2.5-VL-7B checkpoint | maximum six model rounds; at most one tool call per round; crop/zoom, Tavily basic web search, and Google Maps geocoding enabled; Tavily topic `general`; no synthesized search answer; maximum 10 search results; temperature 0.2; 4096 generated tokens; final answer parsed from `<answer>` |
| GeoVista | `https://github.com/ekonwang/GeoVista` | `df32037178778ce7d442a276e910db7e631f3c74`; accessed 2026-06-28 | `LibraTree/GeoVista-RL-12k-7B` | vLLM deployment; max context 32768; temperature 0.7; 2048 generated tokens; maximum six rounds; maximum five crop calls; maximum two Tavily calls; maximum input area `2048x1024`; official Qwen chat template; final answer geocoded when necessary |
| GeoSearch | `https://github.com/tungduong0708/GeoSearch` | `9a150124780ce1f3936c935e9e7124a12eac235a`; accessed 2026-06-28 | official GeoSearch checkpoint; OSV-5M FAISS index; Gemini 2.0 Flash | official pipeline; five diversification runs; five web results per prompt; Google Lens/SerpAPI reverse-image evidence; SuperPoint-LightGlue matching; confidence threshold 0.21; Nominatim geocoding with Gemini fallback; Gemini temperature 1.0 |

## Submission Boundary

The links in this manifest point only to third-party baseline resources that are not controlled by the authors. They are not links to the paper source, paper data, or any author-controlled external code/data repository.
