# Local only. No credentials or uploads. Audit the index and every Git ref.
.PHONY: audit
audit:
	@set -eu; umask 077; export LC_ALL=C GIT_NO_REPLACE_OBJECTS=1; \
	command -v gitleaks >/dev/null || { echo "Install Gitleaks 8.30 or later with brew install gitleaks"; exit 1; }; \
	test "$$(git rev-parse --is-inside-work-tree)" = true; \
	test "$$(git rev-parse --is-shallow-repository)" = false || { echo "Audit a full clone"; exit 1; }; \
	git diff --quiet && test -z "$$(git ls-files --others --exclude-standard)" || { echo "Review unstaged and untracked files before auditing the index"; exit 1; }; \
	tmp=$$(mktemp -d "$${TMPDIR:-/tmp}/grad-audit.XXXXXXXX"); \
	trap 'rm -rf "$$tmp"' EXIT; \
	mkdir "$$tmp/index"; \
	git checkout-index --all --prefix="$$tmp/index/"; \
	test -z "$$(find "$$tmp/index" -type l -print -quit)" || { echo "Review symlinks before publication"; exit 1; }; \
	git for-each-ref --format='%(refname)%0a%(taggername) %(taggeremail)%0a%(contents)' >"$$tmp/refs"; \
	git log --all --format='%an <%ae>%n%cn <%ce>%n%B' >"$$tmp/messages"; \
	git rev-list --objects --all --no-object-names >"$$tmp/oids"; \
	git cat-file --batch-check='%(objecttype) %(objectname)' <"$$tmp/oids" >"$$tmp/types"; \
	awk '$$1 == "blob" {print $$2; next} $$1 !~ /^(tree|tag|commit)$$/ {exit 1}' "$$tmp/types" >"$$tmp/contents"; \
	git cat-file --batch='%(objecttype) %(objectsize)' <"$$tmp/contents" >"$$tmp/history"; \
	rm "$$tmp/oids" "$$tmp/types" "$$tmp/contents"; \
	git -c core.quotepath=false ls-files >"$$tmp/names"; \
	git -c core.quotepath=false log --all -m --format= --name-only >>"$$tmp/names"; \
	if grep -q '^"' "$$tmp/names"; then echo "Review quoted filenames before publication"; exit 1; fi; \
	if grep -Eiq '(^|/)(\.(grad|build|blood|reference|envrc|env|netrc|npmrc|pypirc|ssh|aws|direnv|gnupg|docker|kube|git-credentials|ds_store|gitleaks|gitleaksignore)([./]|$$)|(credentials|secrets).*\.json$$|(adapter_config|tokenizer|tokenizer_config|generation_config)\.json$$|id_(rsa|ed25519)|docs/receipts/)|\.(pem|pem\..*|key|p12|pfx|jks|keystore|kdbx|log|db|db-wal|db-shm|sqlite.*|ndjson|bundle|weights|safetensors|gguf|pt|pth|ckpt|npy|npz|bin|mlmodel|csv|arrow|parquet|dylib|metallib|metallib\.json|tar|tgz|gz|xz|7z|zip)$$' "$$tmp/names" || \
	   grep -Ei '\.jsonl$$' "$$tmp/names" | grep -Evq '^(tests/fixtures|examples)/[^/]+\.jsonl$$'; then \
	  echo "Local data, an archive or a credential filename is present in the index or history"; exit 1; \
	fi; \
	if grep -aEirq '(/Users/|/home/)[[:alnum:]_.-]+/|[[:alnum:]_-]+\.(home\.arpa|lan|internal|local)([ /"]|$$)' "$$tmp"; then \
	  echo "Found a machine-specific path or address. Review the index, refs and history."; exit 1; \
	fi; \
	unset GITLEAKS_CONFIG GITLEAKS_CONFIG_TOML; \
	test ! -f .gitleaks.toml && test ! -f "$$tmp/index/.gitleaks.toml" || { echo "Use stock Gitleaks rules"; exit 1; }; \
	scan() { gitleaks "$$@" --no-banner --redact=100 --ignore-gitleaks-allow --gitleaks-ignore-path "$$tmp" --max-archive-depth 2; }; \
	scan dir "$$tmp"; \
	scan git --log-opts=--all .; \
	echo "Checked the Git index and reachable blobs, commits, tags and refs. Review personal information manually."
