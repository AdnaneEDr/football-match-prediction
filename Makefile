PY ?= env/bin/python

.PHONY: install data pipeline notebooks db test api dashboard docker

install:
	python3 -m venv env
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) scripts/download_data.py

pipeline:
	$(PY) scripts/run_pipeline.py

notebooks:
	cd notebooks && for nb in 0*.ipynb; do ../env/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 $$nb; done

db:
	$(PY) scripts/load_db.py --force

test:
	$(PY) -m pytest

api:
	env/bin/uvicorn api.main:app --reload --port 8000

dashboard:
	env/bin/streamlit run app/streamlit_app.py

docker:
	docker compose up --build
