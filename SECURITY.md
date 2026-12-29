# Security and privacy

grad.blood is an experimental, single-user developer tool for trusted Apple Silicon Macs. It has no accounts, access tokens, roles or built-in TLS listener. The [pinned Blood release](https://github.com/anomalyco/blood/blob/v0.0.25/.github/SECURITY.md) is pre-alpha. Its maintainers identify gaps in the ownership checker and advise against production use of its unaudited cryptography and TLS. Use isolated development environments and non-sensitive inputs.

## Trust boundaries

- **Listeners.** The workspace, inference API and training server bind to IPv4 loopback. Any local process that can connect can read data or use the corresponding service. The worker accepts job submissions, cancellations and artifact downloads. Avoid shared hosts and never publish these ports to the internet, a LAN, a public tunnel or an untrusted container. Loopback Host checks and browser header checks provide additional protection. They do not authenticate a client.
- **Remote jobs.** Prefer the [SSH forwarding instructions](docs/remote.md) with a dedicated worker account and an explicit loopback bind on the client. Verify the SSH host key. Even a remote plan or preflight uploads the selected training and validation rows. The worker stores checkpoints, datasets, events and job state. Use a distinct `GRAD_HOME` for each trust boundary. Stopping the listener leaves detached workers running.
- **Local files.** New processes set a private file-creation mask. Existing files, redirected output, shell history and external tools can have different permissions. Keep workspaces, model directories, exports and caches on private storage. Treat run metadata, chat transcripts, generated reports and adapters as sensitive. Never put credentials in verifier arguments, YAML, model URLs, datasets or command lines.
- **Code execution.** Read recipes before using them. A local policy recipe may specify an executable and arguments. Verifiers receive generated text and the training record, inherit the process environment and run with the user's permissions. Use a dedicated low-privilege environment. A worker operator chooses one fixed verifier. Uploaded jobs can only select `server`. Avoid interpreters that evaluate a model's output. Tool calls returned by the text API are untrusted data and need validation by your client.
- **Models and Metal.** Use checkpoints, tokenizers, model revisions and kernel sources you trust. Pinned file digests check consistency with the catalog. Check the original source and license independently. The native runtime uses memory mapping and native Apple APIs. The compiler's bounds checks do not isolate arbitrary kernels or guarantee termination. The generated trainer bundle uses trusted host-supplied buffer lengths. Keep compiled libraries and weights under your control.

## Before publishing

Publish a reviewed Git tree or a clean worker bundle. Never upload an entire working directory. Exclude local configuration, model files, data, credential stores, run logs, timing receipts and build caches.

1. Review `git status --short` and `git diff --cached`. Include only intended files. Verify your Git author and committer addresses.
2. Install Gitleaks 8.30 or later, for example with `brew install gitleaks`. Run `make audit` in a full clone. It runs stock rules locally on the Git index and history across all refs. It also checks deleted blobs, annotated tags, ref names and commits for local paths and addresses. New JSONL files are ignored everywhere, including under `examples/` and `tests/fixtures/`. Review a new synthetic fixture before adding it explicitly. Review personal identifiers, third-party notices and examples separately. Ignored files and independently uploaded release assets are outside this Git check.
3. Run `make check`, `make smoke` and `make verify-access`. The last check requires `curl` and `jq`. For the worker bundle, check the file list and `SHA256SUMS` before sharing. The local ad-hoc signature and checksums do not establish publisher identity.
4. If a secret ever entered Git, revoke or rotate it first. [Remove sensitive history](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) and coordinate the cleanup of any clones or artifacts before publishing.

## Reporting an issue

Use the repository's private vulnerability reporting option if enabled, or contact the maintainer privately. Include the version, platform, impact and a minimal reproduction with synthetic data. Keep credentials, raw training examples, private paths and full checkpoints out of reports and public issues.
