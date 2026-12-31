VENV_BIN   := $(if $(VIRTUAL_ENV),$(VIRTUAL_ENV)/bin,$(if $(wildcard .venv/bin/python),.venv/bin,))
PYTHON     ?= $(if $(and $(VENV_BIN),$(wildcard $(VENV_BIN)/python)),$(VENV_BIN)/python,python3)
RUFF       ?= $(if $(and $(VENV_BIN),$(wildcard $(VENV_BIN)/ruff)),$(VENV_BIN)/ruff,$(if $(shell command -v ruff 2>/dev/null),ruff,uvx ruff))
PYTEST     ?= $(if $(and $(VENV_BIN),$(wildcard $(VENV_BIN)/pytest)),$(VENV_BIN)/pytest,$(PYTHON) -m pytest)
MODEL      ?= wave_seq_transformer
EVAL_MODEL ?= all

.DEFAULT_GOAL := help
.PHONY: help data train eval serve format ci clean-clearml

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  make %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

data: ## Download MIT-BIH and build processed/sequence datasets
	$(PYTHON) -m src.pipeline data

train: ## Train a model (default: MODEL=wave_seq_transformer)
	$(PYTHON) -m src.pipeline train $(MODEL)

eval: ## Evaluate model(s) (default: all; pass MODEL=<name> for one)
	$(PYTHON) -m src.pipeline evaluate $(if $(filter command line,$(origin MODEL)),$(MODEL),$(EVAL_MODEL))

serve: ## Start the FastAPI server at http://localhost:8000
	$(PYTHON) -m src.pipeline serve

format: ## Auto-fix lint issues and format code with ruff
	$(RUFF) check --fix .
	$(RUFF) format .

ci: ## Run lint, format check, and pytest (same gate as CI)
	$(RUFF) check .
	$(RUFF) format --check .
	$(PYTEST)

clean-clearml: ## Delete all ClearML runs in project HeartWaveML
	$(PYTHON) -c "from clearml import Task; \
n = sum(bool(t.delete(delete_artifacts_and_models=True, skip_models_used_by_other_tasks=True, raise_on_error=False)) for t in Task.get_tasks(project_name='HeartWaveML')); \
print('deleted:', n, 'remaining:', len(Task.get_tasks(project_name='HeartWaveML')))"
