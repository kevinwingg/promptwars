# Public Disaster Dataset Download Guide

DisasterIQ ships with a deterministic synthetic multi-modal dataset in `data/` so `make demo` never blocks on downloads or API keys. When evaluating on real disaster imagery, download the datasets below and point `config.yaml` to the downloaded files.

## 1. VisDrone2019-VID / VisDrone2019-DET (UAV Object Detection & Tracking)
- **Classes**: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor
- **Source**: https://github.com/VisDrone/VisDrone-Dataset
- **Setup**:
  ```bash
  # Download VisDrone2019-VID-val or VisDrone2019-DET-val from the official GitHub releases
  # Convert annotations to YOLO format using Ultralytics:
  # https://docs.ultralytics.com/datasets/detect/visdrone/
  ```
- **Integration**: Fine-tune YOLOv8 (`yolo detect train data=VisDrone.yaml model=yolov8n.pt epochs=50`) and set `vision.model_path` in `config.yaml`.

## 2. xBD (Pre/Post Satellite Building Damage Assessment)
- **Classes**: `no-damage`, `minor-damage`, `major-damage`, `destroyed`
- **Source**: https://xview2.org/ (free registration required)
- **Integration**:
  ```bash
  # Place extracted pre/post PNGs and label JSONs under data/xbd/
  python -m models.train_damage --data-dir data/xbd --epochs 20 --out outputs/damage_siamese_unet.pt
  ```
- Set `damage.weights_path` in `config.yaml` to the trained checkpoint.

## 3. Sentinel-1 SAR Flood Imagery (VV Backscatter)
- **Sources**:
  - Copernicus Data Space Ecosystem: https://dataspace.copernicus.eu/
  - Alaska Satellite Facility (ASF Vertex): https://search.asf.alaska.edu/
  - Sen1Floods11 Benchmark: https://github.com/cloudtostreet/Sen1Floods11
- **Preprocessing**: Radiometric calibration to Sigma0_VV (dB), terrain correction (EPSG:4326), export single-band GeoTIFF and set `data.sar_vv` in `config.yaml`.

## 4. OpenStreetMap Road Network & Facilities + WorldPop
- **OSM via OSMnx**:
  ```python
  import osmnx as ox
  G = ox.graph_from_point((29.7604, -95.3698), dist=1500, network_type="drive")
  ox.save_graph_geopackage(G, filepath="data/osm_roads.gpkg")
  ```
- **WorldPop**: https://hub.worldpop.org/geodata/listing?id=79 (download 100m unconstrained GeoTIFF and crop to AOI).
