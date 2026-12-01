# DisasterIQ — Agentic AI-Powered Disaster Assessment & Emergency Response System

**DisasterIQ** is an end-to-end, locally runnable prototype that fuses UAV video + telemetry, multi-temporal pre/post optical satellite imagery, Sentinel-1 style SAR flood masks, population rasters, road graphs, and facility locations using a 5-specialist LangGraph multi-agent system and Google OR-Tools dispatch optimization.

> **Synthetic Data Notice**: The bundled dataset in `data/` (UAV video, telemetry, satellite tiles, SAR VV raster, population raster, road network, and facilities) is **synthetic** (`synthetic: true`) so `make demo` runs locally in seconds with zero paid API keys or external downloads.

## Architecture

```mermaid
flowchart TD
    Data["Multi-Modal Inputs (UAV Video+CSV/SRT, Pre/Post Sat T1/T2, SAR VV, WorldPop, Roads, Facilities)"] --> Coord["LangGraph Coordinator Agent"]
    Coord --> V["1. Vision Agent (YOLOv8 + ByteTrack)"]
    Coord --> D["2. Damage Agent (Siamese U-Net / Heuristic + SAR Otsu Flood)"]
    V --> G["3. Geo Agent (Ray-Ground/DEM + ENU->WGS84 + Per-Track Kalman)"]
    D --> G
    G --> P["4. Priority Agent: w1*Damage + w2*Pop + w3*Facilities - w4*Access"]
    P --> R["5. Planner Agent (OR-Tools CVRP Avoiding Blocked Roads)"]
    R --> Explain["Coordinator Explainability & Uncertainty Flagging"]
    Explain --> Out["Outputs: annotated_uav.mp4, detections.geojson/.csv, map.html, report.md/.pdf"]
```

## Quick Start

```bash
# 1. Create Python 3.11 virtual environment and install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements-full.txt  # or requirements.txt for lightweight Streamlit Cloud deploy

# 2. Run the complete end-to-end demo (data + georef eval + pipeline)
make demo
# Or without make:
python -m scripts.generate_sample_data
python -m evaluation.georef_eval
python -m app.pipeline --config config.yaml

# 3. Run unit & integration tests
make test

# 4. Launch FastAPI backend and 7-page Streamlit dashboard
make api        # http://localhost:8000/docs
make dashboard  # http://localhost:8501
```

## Configurable LLM Provider

DisasterIQ uses LangGraph (`agents/coordinator.py`) with tool-calling support across providers via `DISASTERIQ_LLM_PROVIDER` (or `agent.llm_provider` in `config.yaml`):
- `rule_based` (deterministic offline mode — default fallback when no API key is configured)
- `openai` (`OPENAI_API_KEY`)
- `gemini` (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- `ollama` (`OLLAMA_MODEL`, e.g. `llama3.1`)

## Georeferencing Pipeline & Measured Accuracy

1. **Telemetry**: Parses per-frame GNSS (`lat`, `lon`, `alt_m`) and gimbal/UAV attitude (`yaw`, `pitch`, `roll`) from CSV or DJI-style SRT.
2. **Camera Ray-Cast**: Uses bottom-center bbox anchor for vertical objects (`person`, `car`, `truck`, `bus`, `boat`, `building`) and center for ground regions, undistorts via Brown-Conrady (`cv2.undistortPoints`), rotates into local ENU, and intersects the ground plane or DEM.
3. **Kalman & Deduplication**: Smooths each `track_id` in 2D ENU with a constant-velocity Kalman filter and merges duplicate detections across frames.

Measured results from `python -m evaluation.georef_eval` (synthetic flight across altitudes `60–180 m` and off-nadir angles `0–55°` with `1.8 m` horizontal / `2.0 m` vertical GNSS noise, `0.55°` attitude noise, `2.0 px` bbox noise, and systematic boresight bias):

| Mode | Mean Error | RMSE | Median | P90 | % Within 10 m |
|---|---:|---:|---:|---:|---:|
| Raw Single-Frame | 4.28 m | 5.26 m | 3.52 m | 8.15 m | 94.55% |
| GCP-Calibrated + Kalman | **1.74 m** | **2.26 m** | **1.37 m** | **3.40 m** | **99.64%** |

## Edge Optimization (`edge/`)

- `python -m edge.export --onnx-only`: Exports `SiameseUNet` (and `YOLOv8` when local weights exist) to ONNX; documents `trtexec --fp16/--int8` for TensorRT on Jetson.
- `python -m edge.benchmark`: Measured on local CPU (`SiameseUNet`, `64x64` dual patch):
  - PyTorch CPU: `11.54 ms` (`86.7 FPS`)
  - ONNX Runtime CPU: `3.55 ms` (`281.7 FPS`)
- `python -m edge.jetson_run`: 3-thread Capture -> N-frame Inference + Lucas-Kanade optical flow -> Writer pipeline (`60` frames at `skip=3` processed in `0.60 s` / `100.0 FPS` on local CPU; targets `>= 15 FPS` on Jetson Orin class with YOLOv8 TensorRT FP16).

## Data Sources & Limitations

- See `scripts/download_datasets.md` for instructions on downloading **VisDrone**, **xBD**, **Sentinel-1 SAR**, **WorldPop**, and **OSM** datasets.
- **Limitations**:
  - Bundled sample inputs are synthetic; COCO-pretrained `yolov8n.pt` does not match synthetic overhead graphics, so `AerialHeuristicFallback` is triggered and explicitly logged in the Vision Agent reasoning trace.
  - Without trained xBD weights (`outputs/damage_siamese_unet.pt`), building damage runs in `heuristic_fallback` mode (spectral/structural change). Run `python -m models.train_damage` to train the `SiameseUNet`.
  - Flat-ground intersection is used unless a DEM sampler is configured (`georeferencing.default_ground_elev_m`).
