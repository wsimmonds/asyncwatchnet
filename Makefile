# =============================================================================
# AsyncWatchNet v4.3 — Unified Provider-Agnostic Makefile (local | modal | gcp)
# =============================================================================
# Usage examples:
#   make verify                                     # Verify SHA-256, SBOM, weights, tests
#   make docker-verify                              # Run full verification inside Docker
#   make train PROVIDER=modal GPU=B200              # Train from scratch on Modal B200
#   make train PROVIDER=gcp GPU=A100 SPOT=1         # Train from scratch on GCP Spot A100
#   make eval PROVIDER=local                        # Zero-shot clinical validation locally
#
# Shorthand suffixes (`-native`, `-modal`, `-gcp`) forward to any target below
# (e.g., `make train-gcp GPU=A100`).
# =============================================================================

IMAGE      ?= asyncwatchnet:0.1.1
ENV_FILE   ?= $(CURDIR)/.env
_ENV_PROV  := $(shell [ -f "$(ENV_FILE)" ] && grep -E '^[[:space:]]*PROVIDER[[:space:]]*=' "$(ENV_FILE)" | head -n 1 | cut -d= -f2- | cut -d'\#' -f1 | tr -d '[:space:]"'\''')
PROVIDER   ?= $(if $(strip $(_ENV_PROV)),$(_ENV_PROV),local)
GPU        ?=
SPOT       ?= 0
NO_RESUME  ?= 0
CACHE_DIR  ?= $(CURDIR)/.cache
OUT_DIR    ?= $(CURDIR)/artifacts
UV         ?= uv
RUFF_VERSION      ?= 0.17.8
TY_VERSION        ?= 1.5.0
PIP_AUDIT_VERSION ?= 2.10.1
DOCKER_TTY := $(shell [ -t 1 ] && echo "-t")

# Release & experiment checkpoint directories
WEIGHTS_DIR     ?= $(CURDIR)/weights.v43
EXP_WEIGHTS_DIR ?= $(CURDIR)/weights.v43_experiments

# Data ingestion & training hyperparameters
DATASET              ?= all
INGEST_WORKERS       ?= 16
INGEST_MAX_RECORDS   ?=
INGEST_OVERWRITE     ?= 0
MIN_EPOCHS           ?= 14
MAX_EPOCHS           ?= 28
BATCH_SIZE           ?= 0
COMPILE_MODE         ?= auto
MIMIC_POOL_CAP       ?= 0
EPOCH_BUDGET         ?= 0
PTBXL_WEIGHT         ?= 4.0
BER_HARD_NEG_WEIGHT  ?= 4.5
PERIC_HARD_NEG_WEIGHT ?= 3.5
CONDUCTION_POS_BOOST ?= 2.2
LOGIT_L2_WEIGHT      ?= 0.00015
SLAB_AB_DROP_PROB    ?= 0.15
BEST_SQI_TRAIN_PROB  ?= 0.70
HPF_PROB             ?= 0.60
DRY_WANDER_PROB      ?= 0.70
LEAD_GAIN_LO         ?= 0.72
LEAD_GAIN_HI         ?= 1.42
EXP_EPOCHS           ?= 16
EXP_BATCH_SIZE       ?= 512
EXP_SUBSET           ?=

# Shared provider & flag builders (DRY across local | modal | gcp)
UV_EXTRA             := $(if $(filter modal,$(PROVIDER)),--extra modal,)
RUN_AWN              := $(UV) run --frozen $(UV_EXTRA) asyncwatchnet
PROVIDER_BASE_ARGS    = --provider "$(PROVIDER)" $(if $(filter local,$(PROVIDER)),--cache-dir "$(CACHE_DIR)",--env-file "$(ENV_FILE)") $(if $(filter 1 true yes,$(SPOT)),--spot,)
PROVIDER_GPU_ARGS     = $(PROVIDER_BASE_ARGS) $(if $(strip $(GPU)),--gpu "$(GPU)",)
RESUME_FLAG          := $(if $(filter 1 true yes,$(NO_RESUME)),--no-resume,)
SPLIT_CONFOUNDER_HEAD ?= 1
SPLIT_CONFOUNDER_FLAG := $(if $(filter 1 true yes,$(SPLIT_CONFOUNDER_HEAD)),--split-confounder-head,)
INGEST_CAP_FLAG       := $(if $(strip $(INGEST_MAX_RECORDS)),--max-records "$(INGEST_MAX_RECORDS)",)
INGEST_OVERWRITE_FLAG := $(if $(filter 1 true yes,$(INGEST_OVERWRITE)),--overwrite,)

.PHONY: help build verify docker-verify sbom docs test test-native coverage lint typecheck security licenses \
        ingest ingest-lateral ingest-census \
        train eval virtual-trial eval-supplement retrain-all \
        audit wearables \
        pareto baselines ablations \
        recalibrate window-benchmark pull-modal

help:
	@echo "AsyncWatchNet — Unified Targets (PROVIDER=local|modal|gcp, GPU=L4|A100|A100-80GB|H100|B200, SPOT=1):"
	@echo ""
	@echo "  Testing, Linting, Verification & Supply Chain:"
	@echo "    make test            Run all co-located unit & invariant tests locally (requires uv)"
	@echo "    make coverage        Measure production coverage (excl. tests) and enforce >=90% on core/"
	@echo "    make lint            Run Ruff static analysis & complexity checks (src/, scripts/, notebooks/)"
	@echo "    make typecheck       Run Astral ty static type checks across core/ and ports/"
	@echo "    make security        Run SAST (Ruff S-rules), CVE scan (pip-audit), & license policy check"
	@echo "    make licenses        Verify all installed dependencies use Apache-2.0-compatible licenses"
	@echo "    make verify          Verify SHA-256 checksums, SBOM, frozen weights, and all tests"
	@echo "    make docker-verify   Run offline release verification inside a minimal Wolfi container (only current Docker use)"
	@echo "    make sbom            Regenerate sbom.cdx.json from uv.lock"
	@echo "    make docs            Regenerate docs/commands.md from the live CLI registry"
	@echo ""
	@echo "  Clinical Benchmarks & From-Scratch Training:"
	@echo "    make eval | make virtual-trial | make eval-supplement | make audit | make wearables"
	@echo "    make train [PROVIDER=gcp|modal|local] [GPU=B200] [SPOT=1]"
	@echo "    make pareto | make baselines | make ablations"
	@echo "    make recalibrate | make window-benchmark | make pull-modal"
	@echo ""
	@echo "  Data Ingestion & Preprocessing (CPU):"
	@echo "    make ingest [DATASET=all|ptbxl|georgia|chapman|mimic|nstdb|smartwatches]"
	@echo "    make ingest-lateral [DATASET=all|mimic|ptbxl|georgia]"
	@echo "    make ingest-census   Extract lossless MIMIC cart-statement census (parser verification)"
	@echo ""
	@echo "  Shorthand Suffixes:"
	@echo "    make <target>-gcp | make <target>-modal | make <target>-native"

# =============================================================================
# Clinical Training, Validation, & Audit Targets (`PROVIDER=local|modal|gcp`)
# =============================================================================

train:
	@mkdir -p "$(CACHE_DIR)" "$(WEIGHTS_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) train $(PROVIDER_GPU_ARGS) \
		--out-weights-dir "$(WEIGHTS_DIR)" --out-dir "$(OUT_DIR)" \
		--min-epochs "$(MIN_EPOCHS)" --max-epochs "$(MAX_EPOCHS)" \
		--batch-size "$(BATCH_SIZE)" --compile-mode "$(COMPILE_MODE)" \
		--mimic-pool-cap "$(MIMIC_POOL_CAP)" --epoch-budget "$(EPOCH_BUDGET)" \
		--ptbxl-weight "$(PTBXL_WEIGHT)" \
		--ber-hard-neg-weight "$(BER_HARD_NEG_WEIGHT)" \
		--peric-hard-neg-weight "$(PERIC_HARD_NEG_WEIGHT)" \
		--conduction-pos-boost "$(CONDUCTION_POS_BOOST)" \
		--logit-l2-weight "$(LOGIT_L2_WEIGHT)" \
		--slab-ab-drop-prob "$(SLAB_AB_DROP_PROB)" \
		--best-sqi-train-prob "$(BEST_SQI_TRAIN_PROB)" \
		--hpf-prob "$(HPF_PROB)" \
		--dry-wander-prob "$(DRY_WANDER_PROB)" \
		--lead-gain-lo "$(LEAD_GAIN_LO)" \
		--lead-gain-hi "$(LEAD_GAIN_HI)" $(SPLIT_CONFOUNDER_FLAG) $(RESUME_FLAG)

eval:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) eval $(PROVIDER_GPU_ARGS) \
		--checkpoint "$(WEIGHTS_DIR)/asyncwatchnet_v4_3_clinical.pt" \
		--out-dir "$(OUT_DIR)"

virtual-trial:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) virtual-trial $(PROVIDER_GPU_ARGS) \
		--checkpoint "$(WEIGHTS_DIR)/asyncwatchnet_v4_3_clinical.pt" \
		--out-dir "$(OUT_DIR)" --allow-downloads

eval-supplement:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) eval-supplement $(PROVIDER_GPU_ARGS) \
		--checkpoint "$(WEIGHTS_DIR)/asyncwatchnet_v4_3_clinical.pt" \
		--out-dir "$(OUT_DIR)"

retrain-all: train eval eval-supplement

audit:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) audit $(PROVIDER_GPU_ARGS) \
		--checkpoint "$(WEIGHTS_DIR)/asyncwatchnet_v4_3_clinical.pt" \
		--out-dir "$(OUT_DIR)" --allow-downloads

wearables:
	@mkdir -p "$(CACHE_DIR)/wearable_audits" "$(OUT_DIR)"
	$(UV) run --frozen python scripts/run_real_wearable_and_polarity_audit.py \
		--checkpoint "$(WEIGHTS_DIR)/asyncwatchnet_v4_3_clinical.pt" \
		--pg-ckpt "$(WEIGHTS_DIR)/asyncwatchnet_polarity_guard.pt" \
		--cache-dir "$(CACHE_DIR)/wearable_audits" \
		--out-json "$(OUT_DIR)/asyncwatchnet_v4_3_real_wearable_and_polarity_guard_audit.json"

pareto:
	@mkdir -p "$(CACHE_DIR)" "$(EXP_WEIGHTS_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) pareto $(PROVIDER_GPU_ARGS) \
		--out-weights-dir "$(EXP_WEIGHTS_DIR)" --out-dir "$(OUT_DIR)" \
		--epochs "$(EXP_EPOCHS)" --batch-size "$(EXP_BATCH_SIZE)" \
		--mimic-pool-cap "$(MIMIC_POOL_CAP)" \
		$(if $(strip $(EXP_SUBSET)),--subset "$(EXP_SUBSET)",) $(RESUME_FLAG)

baselines:
	@mkdir -p "$(CACHE_DIR)" "$(EXP_WEIGHTS_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) baselines $(PROVIDER_GPU_ARGS) \
		--out-weights-dir "$(EXP_WEIGHTS_DIR)" --out-dir "$(OUT_DIR)" \
		--epochs "$(EXP_EPOCHS)" --batch-size "$(EXP_BATCH_SIZE)" \
		--mimic-pool-cap "$(MIMIC_POOL_CAP)" \
		$(if $(strip $(EXP_SUBSET)),--subset "$(EXP_SUBSET)",) $(RESUME_FLAG)

ablations:
	@mkdir -p "$(CACHE_DIR)" "$(EXP_WEIGHTS_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) ablations $(PROVIDER_GPU_ARGS) \
		--out-weights-dir "$(EXP_WEIGHTS_DIR)" --out-dir "$(OUT_DIR)" \
		--epochs "$(EXP_EPOCHS)" --batch-size "$(EXP_BATCH_SIZE)" \
		--mimic-pool-cap "$(MIMIC_POOL_CAP)" \
		$(if $(strip $(EXP_SUBSET)),--subset "$(EXP_SUBSET)",) $(RESUME_FLAG)

recalibrate:
	@mkdir -p "$(CACHE_DIR)" "$(WEIGHTS_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) recalibrate $(PROVIDER_GPU_ARGS) \
		--checkpoint "$(WEIGHTS_DIR)/asyncwatchnet_v4_3_clinical.pt" \
		--out-weights-dir "$(WEIGHTS_DIR)" --out-dir "$(OUT_DIR)"

window-benchmark:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) window-benchmark $(PROVIDER_GPU_ARGS) \
		--checkpoint "$(WEIGHTS_DIR)/asyncwatchnet_v4_3_clinical.pt" \
		--out-dir "$(OUT_DIR)"

pull-modal:
	@mkdir -p "$(OUT_DIR)"
	$(UV) run --frozen --extra modal python -c 'from asyncwatchnet.adapters.providers.modal import pull_artifacts_from_modal; pull_artifacts_from_modal("$(OUT_DIR)", "$(ENV_FILE)")'

# =============================================================================
# Data Ingestion & Preprocessing (CPU)
# =============================================================================

ingest:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) ingest $(PROVIDER_BASE_ARGS) --dataset "$(DATASET)" \
		--num-workers "$(INGEST_WORKERS)" --out-dir "$(OUT_DIR)" $(INGEST_CAP_FLAG) $(INGEST_OVERWRITE_FLAG)

ingest-lateral:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) ingest $(PROVIDER_BASE_ARGS) --dataset "$(DATASET)" --lateral \
		--num-workers "$(INGEST_WORKERS)" --out-dir "$(OUT_DIR)" $(INGEST_OVERWRITE_FLAG)

ingest-census:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(RUN_AWN) ingest $(PROVIDER_BASE_ARGS) --dataset mimic --census --out-dir "$(OUT_DIR)"

# =============================================================================
# Provider Shorthand Pattern Rules
# =============================================================================

%-modal:
	@$(MAKE) --no-print-directory $* PROVIDER=modal

%-gcp:
	@$(MAKE) --no-print-directory $* PROVIDER=gcp

%-native:
	@$(MAKE) --no-print-directory $* PROVIDER=local

# =============================================================================
# Reproducible Verification, Docker, & Supply Chain
# =============================================================================

build:
	docker build -t $(IMAGE) .

verify:
	$(UV) run --frozen python scripts/verify_release.py

docker-verify: build
	docker run --rm --init $(DOCKER_TTY) $(IMAGE)

sbom:
	$(UV) run --frozen python scripts/generate_sbom.py

docs:
	$(UV) run --frozen python scripts/generate_commands_doc.py

test:
	$(UV) run --frozen pytest -v

test-native: test

coverage:
	$(UV) run --frozen pytest -q --cov=src/asyncwatchnet --cov-report=term-missing --cov-report=xml:coverage.xml --cov-report=json:coverage.json
	$(UV) run --frozen coverage report --include="src/asyncwatchnet/core/*" --fail-under=90

lint:
	$(UV)x ruff==$(RUFF_VERSION) check src scripts notebooks

typecheck:
	$(UV)x ty==$(TY_VERSION) check --python "$(CURDIR)/.venv/bin/python" src/asyncwatchnet/core src/asyncwatchnet/ports

licenses:
	$(UV) run --frozen --all-extras python scripts/check_licenses.py --list

security:
	$(UV) run --frozen --all-extras python scripts/check_licenses.py
	$(UV)x ruff==$(RUFF_VERSION) check --select S --ignore S101,S108 src scripts
	$(UV) export --frozen --no-emit-project --all-extras | $(UV)x pip-audit==$(PIP_AUDIT_VERSION) --require-hashes --disable-pip -r /dev/stdin
