EXP    ?= demo
MODE   ?= mock
TASKS  ?=                      # optional override, e.g. TASKS=osha_amputation
MODELS ?=                      # optional override, e.g. MODELS=jev,tfidf_logreg
LIMIT  ?= 20                   # items per task for make smoke
RUN     = uv run $(if $(wildcard .env),--env-file .env) recal
ARGS    = experiment=$(EXP) mode=$(MODE) \
          $(if $(TASKS),experiment.tasks=[$(TASKS)]) \
          $(if $(MODELS),experiment.models=[$(MODELS)])

# Local Laya server (conf/model/laya.yaml). Pins match the config; LayaModel checks the
# revision against GET /health before its first call, so drift stops the run. uvx keeps
# torch out of this project's environment. localhost only.
LAYA_PKG ?= laya[serve]==0.5.8
LAYA_REV ?= e0b4d1828fa6b06c18f5d8cf62bc2803bc09d670
LAYA_DEV ?= cuda

.PHONY: all list download prepare estimate smoke score calibrate evaluate experiments report demo test lint clean laya-serve laya-check

all:         ; $(RUN) run $(ARGS)
list:        ; $(RUN) list
download:    ; $(RUN) download $(ARGS)
prepare:     ; $(RUN) prepare $(ARGS)
estimate:    ; $(RUN) score $(ARGS) dry_run=true
smoke:       ; $(RUN) score $(subst mode=$(MODE),mode=live,$(ARGS)) limit=$(LIMIT)   # live, LIMIT items per task, no artifacts
score:       ; $(RUN) score $(ARGS)
calibrate:   ; $(RUN) calibrate $(ARGS)
evaluate:    ; $(RUN) evaluate $(ARGS)
experiments: ; $(RUN) experiments $(ARGS)
report:      ; $(RUN) report $(ARGS)
laya-serve:  ; USE_TF=0 LAYA_HOST=127.0.0.1 LAYA_PORT=8000 LAYA_DEVICE=$(LAYA_DEV) LAYA_PRELOAD=1 LAYA_MODELS=english LAYA_REVISION=$(LAYA_REV) uvx --python 3.12 --from "$(LAYA_PKG)" laya-serve
laya-check:  ; curl -sf http://127.0.0.1:8000/health && echo
demo:        ; uv run $(if $(wildcard .env),--env-file .env) streamlit run app/streamlit_app.py

test:  ; uv run pytest -q
lint:  ; uv run ruff check . && uv run pyright && uv run deptry .
clean: ; rm -rf artifacts_mock reports data/processed   # keeps raw data, the cache and live artifacts
