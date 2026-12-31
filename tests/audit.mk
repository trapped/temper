# Local only. No credentials or uploads. Audit the index and every Git ref.
.PHONY: audit audit-index
audit audit-index:
	@set -eu; umask 077; export LC_ALL=C GIT_NO_REPLACE_OBJECTS=1; \
	command -v gitleaks >/dev/null || { echo "Install Gitleaks 8.30 or later with brew install gitleaks"; exit 1; }; \
	test "$$(git rev-parse --is-inside-work-tree)" = true; \
	if test "$@" = audit; then \
	  test "$$(git rev-parse --is-shallow-repository)" = false || { echo "Audit a full clone"; exit 1; }; \
	  git diff --quiet && test -z "$$(git ls-files --others --exclude-standard)" || { echo "Review unstaged and untracked files before auditing the index"; exit 1; }; \
	fi; \
	tmp=$$(mktemp -d "$${TMPDIR:-/tmp}/temper-audit.XXXXXXXX"); \
	trap 'rm -rf "$$tmp"' EXIT; \
	git ls-files --stage >"$$tmp/index-modes"; \
	awk '$$1 != "100644" && $$1 != "100755" {exit 1}' "$$tmp/index-modes" || { echo "Review links or submodules before publication"; exit 1; }; \
	rm "$$tmp/index-modes"; \
	mkdir "$$tmp/index"; \
	git checkout-index --all --prefix="$$tmp/index/"; \
	test -z "$$(find "$$tmp/index" -type l -print -quit)" || { echo "Review symlinks before publication"; exit 1; }; \
	git -c core.quotepath=false ls-files >"$$tmp/names"; \
	if test "$@" = audit; then \
	  git log --all --format='%ae%n%ce' >"$$tmp/emails"; \
	  git for-each-ref --format='%(refname)%0a%(taggername) %(taggeremail)%0a%(contents)' >"$$tmp/refs"; \
	  git log --all --format='%an <%ae>%n%cn <%ce>%n%B' >"$$tmp/messages"; \
	  git rev-list --objects --all --no-object-names >"$$tmp/oids"; \
	  git cat-file --batch-check='%(objecttype) %(objectname)' <"$$tmp/oids" >"$$tmp/types"; \
	  awk '$$1 == "blob" {print $$2; next} $$1 !~ /^(tree|tag|commit)$$/ {exit 1}' "$$tmp/types" >"$$tmp/contents"; \
	  git cat-file --batch='%(objecttype) %(objectsize)' <"$$tmp/contents" >"$$tmp/history"; \
	  awk '$$1 == "tag" {print $$2}' "$$tmp/types" >"$$tmp/tags"; \
	  while read -r tag; do \
	    git cat-file tag "$$tag" >"$$tmp/tag"; \
	    sed -n '/^$$/q; /^tagger /{s/^[^<]*<//;s/>.*//;p;}' "$$tmp/tag" >>"$$tmp/emails"; \
	  done <"$$tmp/tags"; \
	  rm "$$tmp/oids" "$$tmp/types" "$$tmp/contents"; \
	  git -c core.quotepath=false log --all -m --format= --name-only >>"$$tmp/names"; \
	else \
	  git var GIT_AUTHOR_IDENT >"$$tmp/ident"; \
	  git var GIT_COMMITTER_IDENT >>"$$tmp/ident"; \
	  sed 's/^[^<]*<//;s/>.*//' "$$tmp/ident" >"$$tmp/emails"; \
	  (cd "$$tmp/index" && sh tests/invariants.sh); \
	fi; \
	if grep -Evq '^[^@<>[:space:]]+@users\.noreply\.github\.com$$' "$$tmp/emails"; then \
	  echo "Use a GitHub noreply address for every author, committer and tagger"; exit 1; \
	fi; \
	if grep -q '^"' "$$tmp/names"; then echo "Review quoted filenames before publication"; exit 1; fi; \
	if grep -Eiq '(^|/)(\.(temper|grad|build|blood|reference|envrc|env|netrc|npmrc|pypirc|ssh|aws|direnv|gnupg|docker|kube|git-credentials|ds_store|gitleaks|gitleaksignore)([./]|$$)|(credentials|secrets).*\.json$$|(adapter_config|tokenizer|tokenizer_config|generation_config)\.json$$|id_(rsa|ed25519)|docs/receipts/)|\.(pem|pem\..*|key|p12|pfx|jks|keystore|kdbx|log|db|db-wal|db-shm|sqlite.*|ndjson|bundle|weights|safetensors|gguf|pt|pth|ckpt|npy|npz|bin|mlmodel|csv|arrow|parquet|dylib|metallib|metallib\.json|tar|tgz|gz|xz|7z|zip)$$' "$$tmp/names" || \
	   grep -Ei '\.jsonl$$' "$$tmp/names" | grep -Evq '^(tests/fixtures|examples)/[^/]+\.jsonl$$'; then \
	  echo "Local data, an archive or a credential filename is present in the index or history"; exit 1; \
	fi; \
	if grep -aEirq '/(Users|home)/[[:alnum:]_.-]+/|[[:alnum:]_-]+\.(home\.arpa|lan|internal|local)([ /"]|$$)' "$$tmp"; then \
	  echo "Found a machine-specific path or address. Review the index, refs and history."; exit 1; \
	fi; \
	unset GITLEAKS_CONFIG GITLEAKS_CONFIG_TOML; \
	test ! -f .gitleaks.toml && test ! -f "$$tmp/index/.gitleaks.toml" || { echo "Use stock Gitleaks rules"; exit 1; }; \
	scan() { gitleaks "$$@" --no-banner --redact=100 --ignore-gitleaks-allow --gitleaks-ignore-path "$$tmp" --max-archive-depth 2; }; \
	scan dir "$$tmp"; \
	if test "$@" = audit-index; then exit 0; fi; \
	scan git --log-opts=--all .; \
	echo "Checked the Git index and reachable blobs, commits, tags and refs. Review personal information manually."

# Package the audited commit without copying any part of the working directory.
.PHONY: source
source: audit
	@set -eu; umask 077; export GIT_NO_REPLACE_OBJECTS=1; \
	rev=$$(git rev-parse --verify HEAD); \
	git diff --cached --quiet "$$rev" -- || { echo "Commit the reviewed index before packaging"; exit 1; }; \
	name="temper-$$(git rev-parse --short=12 "$$rev").tar.gz"; \
	test ! -L .build || { echo "Refusing to write through a .build symlink"; exit 1; }; \
	mkdir -p .build; tmp=$$(mktemp -d .build/source.XXXXXXXX); trap 'rm -rf "$$tmp"' EXIT; \
	git archive --format=tar.gz --prefix=temper/ -o "$$tmp/$$name" "$$rev"; \
	(cd "$$tmp" && shasum -a 256 "$$name" >"$$name.sha256"); \
	for f in "$$name" "$$name.sha256"; do \
	  test ! -L ".build/$$f" || { echo "Refusing to replace release symlink"; exit 1; }; \
	  if test -e ".build/$$f"; then \
	    test -f ".build/$$f" && cmp "$$tmp/$$f" ".build/$$f" || { echo "Move the existing release aside first"; exit 1; }; \
	  else ln "$$tmp/$$f" ".build/$$f"; fi; \
	done; \
	(cd .build && shasum -a 256 -c "$$name.sha256"); \
	echo "Source archive in .build/$$name"
