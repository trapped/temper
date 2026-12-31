SHELL := /bin/sh
.DEFAULT_GOAL := build
PREFIX ?= $(HOME)/.local
BLOOD ?= blood
BUILD_PROFILE ?= --release
TEMPER := .build/temper
AOT := .build/temper-aot
PROGRAM ?= $(TEMPER)
DB := .blood/build
B := $(BLOOD) --db $(DB) --frozen
BLOOD_VERSION := 0.0.25
BUNDLE := .build/temper-macos-arm64
MLX := /opt/homebrew/opt/mlx
MLXC := /opt/homebrew/opt/mlx-c
LEGAL := LICENSE NOTICE.md SECURITY.md
NOTICES := docs/Gradiated-LICENSE docs/Apache-2.0-LICENSE docs/Inferrax-LICENSE docs/MLX-THIRD-PARTY-NOTICES.md
RUNTIME_NOTICES := docs/blood/LICENSE docs/blood/THIRD-PARTY-NOTICES.md docs/blood/UNICODE-LICENSE.txt
WORKER_FILES := temper lib/libmlxc.dylib lib/libmlx.dylib lib/libjaccl.dylib lib/mlx.metallib \
	$(addprefix licenses/,$(LEGAL) $(NOTICES) $(RUNTIME_NOTICES)) \
	licenses/MLX-C-LICENSE licenses/MLX-LICENSE requirements.txt
SOURCES := $(shell find src pkg examples/metal -name '*.blood') workspace.blood package.blood package.lock
KERNELS := src/apple/lanes.blood
LIBRARY := src/apple/library_gen.blood

.PHONY: setup build aot kernels check-kernels doctor lint check test smoke bundle install clean prune

setup:
	@command -v mise >/dev/null || { echo "Install mise first (https://mise.jdx.dev)"; exit 1; }
	mise install github:anomalyco/blood@$(BLOOD_VERSION)
	@if [ "$$(uname -s)" = Darwin ] && [ ! -r /opt/homebrew/lib/libmlxc.dylib ]; then \
		command -v brew >/dev/null || { echo "Homebrew with mlx-c is required"; exit 1; }; \
		brew install mlx-c; \
	fi
	@$(BLOOD) --version | grep -F '$(BLOOD_VERSION)' || { echo "Activate mise in your shell first"; exit 1; }
	$(BLOOD) --frozen pkg fetch
	$(MAKE) build

build: $(TEMPER)

$(TEMPER): $(SOURCES)
	@mkdir -p $(@D)
	$(B) build $(BUILD_PROFILE) -o $@

# Embed only the compiled, host-validated training library. Build from a
# temporary source tree so no generated IR can leak into the repository.
aot: $(AOT)

$(AOT): $(SOURCES) Makefile $(TEMPER)
	@set -eu; umask 077; \
	d=$$(mktemp -d "$$PWD/.build/aot.XXXXXX"); trap 'rm -rf "$$d"' EXIT; \
	COPYFILE_DISABLE=1 tar -cf "$$d/sources.tar" $(SOURCES); \
	tar -C "$$d" -xf "$$d/sources.tar"; \
	$(TEMPER) metal compile $(KERNELS) --emit embedded -o "$$d/$(LIBRARY)"; \
	(cd "$$d" && $(B) build --release -o temper); \
	"$$d/temper" metal info; \
	mv "$$d/temper" "$@"

kernels: $(TEMPER)
	$(TEMPER) metal compile $(KERNELS) --emit bundle -o $(LIBRARY)
	# Darwin make compares mtimes at second precision. The generated
	# library can be newer than the compiler within that same second.
	$(MAKE) -B build

check-kernels: $(TEMPER)
	@$(TEMPER) metal compile $(KERNELS) --emit bundle -o .build/expected.blood
	@cmp $(LIBRARY) .build/expected.blood || { echo 'Run make kernels'; exit 1; }

doctor: $(TEMPER)
	$(TEMPER) doctor

check: check-kernels
	$(B) check
	$(MAKE) test

lint:
	$(B) lint src pkg/metal/src examples/metal

test:
	unset TEMPER_HEADLESS_CI && $(B) test --engine native

smoke: $(TEMPER)
	@sh tests/cli.sh "$(TEMPER)"
	@set -eu; export TEMPER_HOME="$$(mktemp -d "$$PWD/.build/smoke.XXXXXX")"; \
	  trap 'rm -rf "$$TEMPER_HOME"' EXIT; \
	  $(TEMPER) --version | grep -Eq '^temper [0-9]'; \
	  mkdir -m 700 "$$TEMPER_HOME/defaults"; \
	  (cd "$$TEMPER_HOME/defaults" && unset TEMPER_HOME TEMPER_PROJECT && \
	    "$(abspath $(TEMPER))" projects create sandbox --link && \
	    test -d .temper/projects && test -f temper.toml && \
	    "$(abspath $(TEMPER))" projects current | grep -q '^sandbox '); \
	  $(TEMPER) train -f examples/quickstart.yaml --device cpu --plain --timeout 120; \
	  $(TEMPER) runs view support-sft --width 88 --height 24; \
	  $(TEMPER) infer support-sft "Hello" --device cpu --max-tokens 2 --json; \
	  $(TEMPER) fuse support-sft --plan -o "$$TEMPER_HOME/fused"; \
	  test ! -e "$$TEMPER_HOME/fused"; \
	  $(TEMPER) fuse support-sft -o "$$TEMPER_HOME/fused"; \
	  $(TEMPER) infer "$$TEMPER_HOME/fused" "Hello" --device cpu --max-tokens 2 --json; \
	  if $(TEMPER) fuse support-sft -o "$$TEMPER_HOME/fused" 2>/dev/null; then exit 1; fi; \
	  $(TEMPER) fuse support-sft --verify-against "$$TEMPER_HOME/fused" -o "$$TEMPER_HOME/verified"; \
	  if $(TEMPER) fuse support-sft --dtype f16 --verify-against "$$TEMPER_HOME/fused" -o "$$TEMPER_HOME/mismatch" 2>/dev/null; then exit 1; fi; \
	  test ! -e "$$TEMPER_HOME/mismatch"

# Only allow the distributable files and their parent directories. Never
# pick up a local dataset, old library or symlink from a prior build.
define check_worker_tree
	@set -eu; test ! -L "$(BUNDLE)"; \
	if test -e "$(BUNDLE)"; then \
	  cd "$(BUNDLE)"; \
	  extras=$$(find . -mindepth 1 \( -type f $(foreach f,$(WORKER_FILES) SHA256SUMS,! -path './$(f)') \) \
	    -o \( -type d ! -path './lib' ! -path './licenses' ! -path './licenses/docs' ! -path './licenses/docs/blood' \) \
	    -o \( ! -type f ! -type d \)); \
	  test -z "$$extras" || { echo "Move the existing worker folder aside. It contains unexpected files or links."; exit 1; }; \
	fi
endef

# A relocatable, ad-hoc signed worker for another Apple Silicon Mac.
# Keep the MLX kernels adjacent to libmlx so it can resolve its own library.
bundle: $(PROGRAM)
	@test "$$(uname -s)-$$(uname -m)" = Darwin-arm64
	$(check_worker_tree)
	install -d "$(BUNDLE)/lib" "$(BUNDLE)/licenses/docs/blood"
	install -m 755 "$(PROGRAM)" "$(BUNDLE)/temper"
	install -m 755 "$(MLXC)/lib/libmlxc.dylib" "$(MLX)/lib/libmlx.dylib" "$(MLX)/lib/libjaccl.dylib" "$(BUNDLE)/lib/"
	install -m 644 "$(MLX)/lib/mlx.metallib" "$(BUNDLE)/lib/"
	install -m 644 $(LEGAL) "$(BUNDLE)/licenses/"
	install -m 644 $(NOTICES) "$(BUNDLE)/licenses/docs/"
	install -m 644 $(RUNTIME_NOTICES) "$(BUNDLE)/licenses/docs/blood/"
	install -m 644 "$(MLXC)/LICENSE" "$(BUNDLE)/licenses/MLX-C-LICENSE"
	install -m 644 "$(MLX)/LICENSE" "$(BUNDLE)/licenses/MLX-LICENSE"
	install_name_tool -change "$(MLXC)/lib/libmlxc.dylib" @executable_path/lib/libmlxc.dylib "$(BUNDLE)/temper"
	install_name_tool -id @loader_path/libmlxc.dylib -change "$(MLX)/lib/libmlx.dylib" @loader_path/libmlx.dylib "$(BUNDLE)/lib/libmlxc.dylib"
	install_name_tool -id @loader_path/libmlx.dylib -change @rpath/libjaccl.dylib @loader_path/libjaccl.dylib "$(BUNDLE)/lib/libmlx.dylib"
	install_name_tool -id @loader_path/libjaccl.dylib "$(BUNDLE)/lib/libjaccl.dylib"
	@set -e; for bin in "$(BUNDLE)"/lib/*.dylib "$(BUNDLE)/temper"; do \
	  codesign --force --sign - "$$bin"; codesign --verify "$$bin"; \
	  if otool -L "$$bin" | grep -q /opt/homebrew; then echo "Unresolved dependency in $$bin"; exit 1; fi; \
	done
	"$(BUNDLE)/temper" --version
	@set -eu; cd "$(BUNDLE)"; \
	for bin in temper lib/*.dylib; do \
	  version=$$(otool -l "$$bin" | awk '$$1 == "minos" {print $$2; exit}'); \
	  test -n "$$version" || { echo "Missing deployment target in $$bin" >&2; exit 1; }; \
	  printf '%s requires macOS %s or newer\n' "$$bin" "$$version"; \
	done > requirements.txt; \
	cat requirements.txt; \
	shasum -a 256 $(WORKER_FILES) > SHA256SUMS; \
	shasum -a 256 -c SHA256SUMS
	$(check_worker_tree)

install: $(PROGRAM)
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -m 755 "$(PROGRAM)" "$(DESTDIR)$(PREFIX)/bin/temper"
	@set -e; dir="$(DESTDIR)$(PREFIX)/share/temper"; \
	install -d "$$dir/docs/blood"; \
	install -m 644 $(LEGAL) "$$dir/"; \
	install -m 644 $(NOTICES) "$$dir/docs/"; \
	install -m 644 $(RUNTIME_NOTICES) "$$dir/docs/blood/"

# Never remove .temper, saved checkpoints, a user's global mise profile or models.
CLEAN_CMD := $(if $(filter 1,$(DRY_RUN)),echo rm,rm) -rf
clean:
	@$(CLEAN_CMD) .build

prune: clean
	@$(CLEAN_CMD) $(DB)

include tests/verify.mk tests/audit.mk

.PHONY: hooks ci-local invariants
hooks:
	git config core.hooksPath .githooks

invariants:
	sh tests/invariants.sh

ci-local:
	$(MAKE) check
	$(MAKE) lint
	$(MAKE) smoke
	$(MAKE) invariants audit
