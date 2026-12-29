# Local only. No credentials or uploads. Audit the index and every Git ref.
.PHONY: audit
audit:
	@set -eu; umask 077; \
	command -v gitleaks >/dev/null || { echo "Install Gitleaks 8.30 or later with brew install gitleaks"; exit 1; }; \
	test "$$(git rev-parse --is-inside-work-tree)" = true; \
	test "$$(git rev-parse --is-shallow-repository)" = false || { echo "Audit a full clone"; exit 1; }; \
	git diff --quiet && test -z "$$(git ls-files --others --exclude-standard)" || { echo "Review unstaged and untracked files before auditing the index"; exit 1; }; \
	tmp=$$(mktemp -d "$${TMPDIR:-/tmp}/grad-audit.XXXXXXXX"); \
	trap 'rm -rf "$$tmp"' EXIT; \
	mkdir "$$tmp/index"; \
	git checkout-index --all --prefix="$$tmp/index/"; \
	test -z "$$(find "$$tmp/index" -type l -print -quit)" || { echo "Review symlinks before publication"; exit 1; }; \
	git log --all --format='%an <%ae>%n%cn <%ce>%n%B' >"$$tmp/messages"; \
	git ls-files >"$$tmp/names"; \
	git log --all --format= --name-only >>"$$tmp/names"; \
	if grep -Eiq '(^|/)(\.(grad|build|blood|reference|envrc|env|netrc|npmrc|pypirc|ssh|aws|direnv|gitleaks|gitleaksignore)([./]|$$)|(credentials|secrets).*\.json$$|id_(rsa|ed25519)|docs/receipts/)|\.(pem|key|p12|pfx|jks|log|bundle|weights|safetensors|gguf|pt|pth|ckpt|npy|npz|bin|mlmodel|csv|arrow|parquet|dylib|metallib|metallib\.json|tar|tar\.gz|zip)$$' "$$tmp/names" || \
	   grep -Ei '\.jsonl$$' "$$tmp/names" | grep -Evq '^(tests/fixtures|examples)/[^/]+\.jsonl$$'; then \
	  echo "Local data, an archive or a credential filename is present in the index or history"; exit 1; \
	fi; \
	if grep -Erq '(/Users/|/home/)[[:alnum:]_.-]+/|[[:alnum:]_-]+\.(home\.arpa|lan|internal)([ /"]|$$)' "$$tmp/index" "$$tmp/messages"; then \
	  echo "Found a machine-specific path or address. Check the index and commit messages."; exit 1; \
	fi; \
	unset GITLEAKS_CONFIG GITLEAKS_CONFIG_TOML; \
	test ! -f .gitleaks.toml && test ! -f "$$tmp/index/.gitleaks.toml" || { echo "Use stock Gitleaks rules"; exit 1; }; \
	scan() { gitleaks "$$@" --no-banner --redact=100 --ignore-gitleaks-allow --gitleaks-ignore-path "$$tmp" --max-archive-depth 2; }; \
	scan dir "$$tmp"; \
	scan git --log-opts=--all .; \
	echo "Checked the Git index, commit messages and all refs. Review non-secret personal information manually."
