config ?= LFM2.5-VL-450M.yaml
n ?= 5
split ?= test
checkpoint ?=
repo ?=

species-metadata:
	uv run python scripts/build_species_metadata.py

# Local prep run (needs the CUB archive at $(cub)); prep also runs on Modal in fine-tune.
prepare-data:
	CUB_DIR=$(cub) uv run python -m field_logbook.data_preparation

fine-tune:
	uv run modal run -m field_logbook.fine_tune --config-file-name $(config)

# Pass checkpoint=<run-dir> for the fine-tuned model; omit it for the baseline.
evaluate:
	uv run modal run -m field_logbook.evaluate --config-file-name $(config) --checkpoint "$(checkpoint)" --n-per-species $(n) --split $(split)

# Merge LoRA + push merged model to HF: make export checkpoint=<run-dir> repo=<user>/<name>
export:
	uv run modal run -m field_logbook.export --checkpoint $(checkpoint) --repo-id $(repo)

test:
	uv run --with pytest pytest -q

lint:
	uv run ruff check --fix .

format:
	uv run ruff format .
