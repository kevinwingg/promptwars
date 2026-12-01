PYTHON ?= python

.PHONY: help setup data demo eval test api dashboard edge-benchmark clean

help:
	@echo "DisasterIQ Targets:"
	@echo "  make setup           - Install dependencies"
	@echo "  make data            - Generate synthetic multi-modal sample data"
	@echo "  make demo            - Run full end-to-end DisasterIQ pipeline & georef eval"
	@echo "  make eval            - Run georeferencing accuracy evaluation"
	@echo "  make test            - Run pytest unit and integration suite"
	@echo "  make api             - Launch FastAPI backend on port 8000"
	@echo "  make dashboard       - Launch Streamlit dashboard on port 8501"
	@echo "  make edge-benchmark  - Export ONNX and benchmark CPU inference"
	@echo "  make clean           - Remove generated outputs"

setup:
	$(PYTHON) -m pip install -r requirements-full.txt

data:
	$(PYTHON) -m scripts.generate_sample_data

demo:
	$(PYTHON) -m scripts.generate_sample_data
	$(PYTHON) -m evaluation.georef_eval
	$(PYTHON) -m app.pipeline --config config.yaml

eval:
	$(PYTHON) -m evaluation.georef_eval

test:
	$(PYTHON) -m pytest tests/ -v

api:
	$(PYTHON) -m uvicorn app.api:app --host 0.0.0.0 --port 8000

dashboard:
	$(PYTHON) -m streamlit run app/dashboard.py --server.port 8501

edge-benchmark:
	$(PYTHON) -m edge.export --onnx-only
	$(PYTHON) -m edge.benchmark

clean:
	rm -rf outputs/*
