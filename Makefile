IMAGE      ?= asyncwatchnet:1.0.0
CACHE_DIR  ?= $(CURDIR)/.cache
OUT_DIR    ?= $(CURDIR)/artifacts
ENV_FILE   ?= $(CURDIR)/.env
MODAL_GPU  ?= L4
NO_RESUME  ?= 0
UV         ?= uv
HOST_UID   := $(shell id -u)
HOST_GID   := $(shell id -g)
DOCKER_TTY := $(shell [ -t 1 ] && echo "-t")
RESUME_FLAG := $(if $(filter 1 true yes,$(NO_RESUME)),--no-resume,)

.PHONY: help build test verify reproduce reproduce-fast report report-native train reproduce-native train-native train-modal train-modal-parallel test-native

help:
	@echo "Targets:"
	@echo "  make reproduce            Build Docker image, verify SHA-256 weights, and reproduce ALL evidence (PTB-XL + smartwatches + sync controls + 45,150 Chapman ECGs)"
	@echo "  make reproduce-fast       Reproduce PTB-XL internal validation, smartwatch Bode suite, and matched 250 Hz synchronous controls in Docker (skips 2.5 GB Chapman download)"
	@echo "  make report               Render all 6 manuscript tables (MD/CSV), 4 SVG figures, and traceability_manifest.json from artifacts/ in Docker"
	@echo "  make report-native        Render all tables, figures, and traceability manifest natively via uv"
	@echo "  make test                 Run unit test suite and SHA-256 checkpoint verification inside Docker"
	@echo "  make train                Retrain all model checkpoints from scratch inside Docker -> ./weights.retrained"
	@echo "  make reproduce-native     Run full reproduction natively via uv (uses Apple MPS or NVIDIA CUDA when available)"
	@echo "  make train-native         Retrain all model checkpoints natively via uv on host GPU / Apple MPS -> ./weights.retrained"
	@echo "  make train-modal          Retrain all model checkpoints sequentially on 1x Modal GPU (default MODAL_GPU=L4) -> ./weights.retrained"
	@echo "  make train-modal-parallel Fan out all 8 seeds across parallel Modal GPUs (default MODAL_GPU=L4) -> ./weights.retrained"
	@echo "                            (Pass NO_RESUME=1 to any train* target to ignore cached checkpoints and retrain from epoch 1)"

build:
	docker build -t $(IMAGE) .

verify: build
	docker run --rm --init $(DOCKER_TTY) $(IMAGE) verify-weights --weights-dir /app/weights

test: build
	docker run --rm --init $(DOCKER_TTY) --entrypoint pytest $(IMAGE) -v -o cache_dir=/tmp/pytest_cache /app/tests
	docker run --rm --init $(DOCKER_TTY) $(IMAGE) verify-weights --weights-dir /app/weights

reproduce-fast: build
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	docker run --rm --init $(DOCKER_TTY) --user $(HOST_UID):$(HOST_GID) \
		-v "$(CACHE_DIR):/cache" \
		-v "$(OUT_DIR):/out" \
		$(IMAGE) reproduce --suite fast --cache-dir /cache --weights-dir /app/weights --out-dir /out

reproduce: build
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	docker run --rm --init $(DOCKER_TTY) --user $(HOST_UID):$(HOST_GID) \
		-v "$(CACHE_DIR):/cache" \
		-v "$(OUT_DIR):/out" \
		$(IMAGE) reproduce --suite all --cache-dir /cache --weights-dir /app/weights --out-dir /out

report: build
	@mkdir -p "$(OUT_DIR)"
	docker run --rm --init $(DOCKER_TTY) --user $(HOST_UID):$(HOST_GID) \
		-v "$(OUT_DIR):/out" \
		$(IMAGE) report --artifacts-dir /out --out-dir /out/report

report-native:
	$(UV) run --frozen asyncwatchnet report --artifacts-dir "$(OUT_DIR)" --out-dir "$(OUT_DIR)/report"

train: build
	@mkdir -p "$(CACHE_DIR)" "$(CURDIR)/weights.retrained"
	docker run --rm --init $(DOCKER_TTY) --user $(HOST_UID):$(HOST_GID) \
		-v "$(CACHE_DIR):/cache" \
		-v "$(CURDIR)/weights.retrained:/out" \
		$(IMAGE) train --provider local --target all --cache-dir /cache --out-dir /out $(RESUME_FLAG)

test-native:
	$(UV) run --frozen pytest -v tests
	$(UV) run --frozen asyncwatchnet verify-weights --weights-dir weights

reproduce-native:
	@mkdir -p "$(CACHE_DIR)" "$(OUT_DIR)"
	$(UV) run --frozen asyncwatchnet reproduce --suite all --cache-dir "$(CACHE_DIR)" --weights-dir weights --out-dir "$(OUT_DIR)"

train-native:
	@mkdir -p "$(CACHE_DIR)" "$(CURDIR)/weights.retrained"
	$(UV) run --frozen asyncwatchnet train --provider local --target all --cache-dir "$(CACHE_DIR)" --out-dir "$(CURDIR)/weights.retrained" $(RESUME_FLAG)

train-modal:
	@mkdir -p "$(CURDIR)/weights.retrained"
	$(UV) run --frozen --extra modal asyncwatchnet train --provider modal --gpu "$(MODAL_GPU)" --env-file "$(ENV_FILE)" --target all --out-dir "$(CURDIR)/weights.retrained" $(RESUME_FLAG)

train-modal-parallel:
	@mkdir -p "$(CURDIR)/weights.retrained"
	$(UV) run --frozen --extra modal asyncwatchnet train --provider modal --parallel --gpu "$(MODAL_GPU)" --env-file "$(ENV_FILE)" --target all --out-dir "$(CURDIR)/weights.retrained" $(RESUME_FLAG)
