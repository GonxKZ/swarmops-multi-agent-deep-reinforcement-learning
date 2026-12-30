# The orders of the project. The CI gives these same ones: what passes here passes there.

SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.ONESHELL:
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

# What `make setup` leaves installed is used as it is.
RUN := uv run --no-sync
AUDIT := uv run --locked --only-group security

NATIVE_FILES := $(shell find cpp -name '*.cpp' -o -name '*.hpp')
# The folder cpp/<name> builds the module swarmops._<name>.
MODULES := $(patsubst cpp/%/bind/module.cpp,_%,$(wildcard cpp/*/bind/module.cpp))
JOBS ?= $(shell nproc)
COMPILERS ?= g++ clang++
PRESETS ?= release asan tsan
FUZZ ?= -max_total_time=60 -seed=1

# Programs that uv.lock does not have. They only read, and none reports how it is used.
tool = $(or $(shell awk '$$NF == "$(1)" { print $$2 }' .github/tools/Dockerfile),$(error there is no image of $(1)))
# The same path inside and outside, with the folder of git apart, so that they also work in a worktree.
GIT := $(shell git rev-parse --path-format=absolute --git-common-dir)
BOX := docker run --rm --memory 3g --volume "$(CURDIR):$(CURDIR):ro" --volume "$(GIT):$(GIT):ro" --workdir "$(CURDIR)"

.PHONY: help
help: ## Tell what there is
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "%-14s%s\n", $$1, $$2 }' $(MAKEFILE_LIST)

.PHONY: setup
setup: ## Install the package, PyTorch for the processor, the other extras and the tools
	uv sync --locked --extra cpu --extra envs --extra ortools --extra figures --group parity

.PHONY: demo
demo: ## Play an episode and show how it went
	$(RUN) swarmops demo

.PHONY: readme
readme: ## Run the orders that the README marks as bash, as they are written
	@mkdir -p build
	awk '/^```bash$$/ { inside = 1; next } /^```$$/ { inside = 0 } inside' README.md > build/readme.sh
	test -s build/readme.sh
	bash -euxo pipefail build/readme.sh

.PHONY: check
check: lint types test native sanitized fuzz tidy stubs-check ## What a pull request has to pass, with `security` and, if the engine changes, `mutants`

.PHONY: format
format: ## Write the code as Ruff and clang-format want it
	$(RUN) ruff check --fix
	$(RUN) ruff format
	$(RUN) clang-format -i $(NATIVE_FILES)

.PHONY: lint
lint: ## Lock file, rules and format
	uv lock --check
	$(RUN) ruff check
	$(RUN) ruff format --check
	$(RUN) clang-format --dry-run --Werror $(NATIVE_FILES)

.PHONY: types
types: ## Pyright in its strict mode
	$(RUN) pyright

.PHONY: test
test: ## Tests written in Python
	$(RUN) pytest --numprocesses $(JOBS)

.PHONY: native
native: ## Tests written in C++, with each compiler: as published, and with the sanitizers of memory and threads
	@for compiler in $(COMPILERS); do
	  for preset in $(PRESETS); do
	    echo "== $$compiler, $$preset"
	    folder="build/$$compiler-$$preset"
	    cmake --preset "$$preset" -B "$$folder" -D CMAKE_CXX_COMPILER="$$compiler" > /dev/null
	    cmake --build "$$folder"
	    ctest --test-dir "$$folder" --output-on-failure
	  done
	done

.PHONY: fuzz
fuzz: ## Random bytes against the native code, with Clang; FUZZ="-max_total_time=1200" for longer
	cmake --preset fuzz -D "SWARMOPS_FUZZ_OPTIONS=$(FUZZ)" > /dev/null
	cmake --build --preset fuzz
	ctest --preset fuzz --parallel $(JOBS)

# The two that follow put another build of the package in front of the tests, with PYTHONPATH. It only comes first in an
# environment where the package is not installed.
BARE := build/bare/bin/python
.PHONY: bare
bare:
	@UV_PROJECT_ENVIRONMENT=build/bare uv sync --locked --quiet --no-install-project

.PHONY: sanitized
sanitized: bare ## Tests of the engine written in Python, with the sanitizers of memory inside the modules
	cmake --preset asan -B build/sanitized -D CMAKE_CXX_COMPILER=g++ -D SWARMOPS_PYTHON=ON -D SWARMOPS_TESTS=OFF \
	  -D Python_EXECUTABLE="$(CURDIR)/$(BARE)" -D pybind11_DIR="$$($(BARE) -m pybind11 --cmakedir)" > /dev/null
	cmake --build build/sanitized
	mkdir -p build/sanitized/package
	cp --recursive src/swarmops build/sanitized/package
	cmake --install build/sanitized --prefix build/sanitized/package > /dev/null
	# Python comes without the sanitizers, so they have to be there before it starts. It keeps some memory when it ends,
	# and that is no leak of ours.
	env LD_PRELOAD="$$(g++ -print-file-name=libasan.so):$$(g++ -print-file-name=libubsan.so)" \
	  ASAN_OPTIONS=detect_leaks=0 PYTHONPATH=build/sanitized/package \
	  $(BARE) -m pytest --numprocesses $(JOBS) -k "native or engine or everybody" \
	  tests/engine tests/contracts/test_simulators.py tests/simulators/test_copies.py

.PHONY: mutants
mutants: bare ## Six mistakes put into the engine on purpose: some test has to see each of them
	$(BARE) tests/engine/mutants.py

.PHONY: tidy
tidy: ## Static analysis of the native code
	cmake --preset release -B build/tidy -D CMAKE_CXX_COMPILER=clang++ -D SWARMOPS_FUZZ=ON -D SWARMOPS_PYTHON=ON \
	  -D pybind11_DIR="$$($(RUN) python -m pybind11 --cmakedir)" > /dev/null
	printf '%s\n' $(filter %.cpp,$(NATIVE_FILES)) |
	  xargs --max-args 1 --max-procs $(JOBS) $(RUN) clang-tidy -p build/tidy --quiet

STUBS ?= src
.PHONY: stubs
stubs: ## Write the types of the native modules, *.pyi, after changing a signature
	@for module in $(MODULES); do
	  $(RUN) pybind11-stubgen "swarmops.$$module" --output-dir $(STUBS) --exit-code
	  $(RUN) ruff format --quiet "$(STUBS)/swarmops/$$module.pyi"
	done

.PHONY: stubs-check
stubs-check: ## The types of the native modules are those in the repository
	@$(MAKE) stubs STUBS=build/stubs
	for module in $(MODULES); do
	  diff "src/swarmops/$$module.pyi" "build/stubs/swarmops/$$module.pyi" ||
	    { echo "the types are old: run 'make stubs' and commit them" >&2; exit 1; }
	done

.PHONY: dist
dist: ## What a release has: the sources, a wheel for each Python and the list of components. It needs Docker
	@test ! -e dist || { echo "there is a dist/ from another time: move it away, or it would go in too" >&2; exit 1; }
	uv build --quiet --sdist --out-dir dist
	uv run --locked --only-group release cibuildwheel --output-dir dist dist/swarmops-*.tar.gz
	uv export --quiet --locked --no-default-groups --group compiled --no-emit-project --format cyclonedx1.5 \
	  --output-file dist/swarmops.cdx.json

.PHONY: security
security: secrets code advisories licences workflows image ## All that follows. It needs Docker and the network

.PHONY: secrets
secrets: ## Keys and passwords in the whole history
	$(BOX) --network none $(call tool,gitleaks) git --no-banner --redact .

.PHONY: code
code: ## Dangerous code: Bandit and Semgrep
	$(AUDIT) bandit --quiet --recursive src
	$(BOX) $(call tool,semgrep) semgrep scan --metrics off --disable-version-check --quiet --error \
	  --config p/python --config p/security-audit --config p/github-actions .

.PHONY: advisories
advisories: ## Known faults of the dependencies, and unsafe configuration
	@mkdir -p build
	# With the extra of CUDA: PyPI does not know the versions of PyTorch that end in +cpu, and it is the same code.
	uv export --locked --quiet --extra cuda --extra envs --extra ortools --extra figures --all-groups \
	  --no-emit-project --no-hashes --output-file build/requirements.txt
	# What has been accepted is in the list that Trivy reads, and it stops counting when its date passes.
	accepted=$$(awk -v today="$$(date +%F)" \
	  '/^  - id: (CVE|GHSA|PYSEC)-/ { id = $$3 } /^    expired_at:/ && $$2 >= today { print "--ignore-vuln", id }' \
	  .github/trivyignore.yaml)
	$(AUDIT) pip-audit --strict --no-deps --disable-pip $$accepted --requirement build/requirements.txt
	$(BOX) $(call tool,trivy) fs --disable-telemetry --skip-version-check --quiet --scanners vuln,misconfig,secret \
	  --ignorefile .github/trivyignore.yaml --skip-dirs .venv --skip-dirs build --exit-code 1 .

.PHONY: licences
licences: ## Licences that nobody has read yet, among what `make setup` installs
	$(BOX) $(call tool,trivy) rootfs --disable-telemetry --skip-version-check --quiet --scanners license \
	  --severity UNKNOWN,MEDIUM,HIGH,CRITICAL --config .github/trivy.yaml --exit-code 1 .venv

.PHONY: workflows
workflows: ## Mistakes and wide permissions in the workflows
	$(BOX) --network none $(call tool,actionlint) -color
	$(AUDIT) zizmor --offline .github

IMAGE ?= swarmops
.PHONY: image
image: ## The container: build it, play the demo in it with nothing at hand, and look for faults that somebody has fixed
	$(BOX) --network none $(call tool,hadolint) hadolint Dockerfile
	docker build --tag $(IMAGE) .
	docker run --rm --read-only --network none --memory 1g --cap-drop ALL --security-opt no-new-privileges $(IMAGE)
	test "$$(docker run --rm --network none --memory 64m --entrypoint id $(IMAGE) -u)" = 10001
	mkdir -p build
	docker save --output build/image.tar $(IMAGE)
	$(BOX) $(call tool,trivy) image --disable-telemetry --skip-version-check --quiet --scanners vuln,secret --ignore-unfixed \
	  --ignorefile .github/trivyignore.yaml --exit-code 1 --input build/image.tar
	rm build/image.tar
