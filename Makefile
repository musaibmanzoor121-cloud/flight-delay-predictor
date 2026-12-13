.PHONY: data data-sample features features-sample train train-sample eval serve test

data:
	python -m flightdelay.ingest --start 2023-01 --end 2024-12

data-sample:
	python -m flightdelay.ingest --start 2023-01 --end 2023-03

features:
	python -m flightdelay.features --config default

features-sample:
	python -m flightdelay.features --config sample

train:
	python -m flightdelay.train --config default

train-sample:
	python -m flightdelay.train --config sample

eval:
	@echo "Evaluation runs as part of train (see docs/MODEL_CARD.md and docs/figures/)"

serve:
	@echo "TODO: Start FastAPI prediction server via uvicorn"

test:
	python -m pytest
