#!/bin/sh
# Exercise the generated programs in each installed shell, including option
# values which look like verbs. Use the same binary as the rest of make smoke.
set -eu
temper=$1
dir=$(mktemp -d "${TMPDIR:-/tmp}/temper-cli.XXXXXX")
trap 'rm -rf "$dir"' EXIT
export TEMPER_HOME="$dir"
for shell in bash zsh fish; do
    "$temper" completions "$shell" >"$dir/temper.$shell"
    if command -v "$shell" >/dev/null; then
        "$shell" -n "$dir/temper.$shell"
    fi
done

if command -v bash >/dev/null; then
    bash --noprofile --norc -e -c '
        source "$1"
        complete -p temper | grep -q "_temper"
        check_temper() {
            local expected=$1
            shift
            COMP_WORDS=(temper "$@")
            COMP_CWORD=$#
            _temper
            [[ " ${COMPREPLY[*]} " == *" $expected "* ]]
        }
        check_temper train tr
        check_temper --learning-rate train -n runs --lea
        check_temper --top-k distill cache --top
        check_temper --loss distill train --lo
        check_temper --verify quantize --ver
        check_temper hf datasets import h
        check_temper watch -q --home dir runs wa
        check_temper thinkingless edit thi
        check_temper --direct edit thinkingless --dir
        check_temper dflash draft train cache --arch df
        check_temper --tap-layers draft cache --tap
        check_temper metal distill train cache --device m
        check_temper diloco worker di
        check_temper cpu worker diloco node.json --device c
        check_temper wsd train --schedule w
    ' sh "$dir/temper.bash"
fi

if command -v zsh >/dev/null; then
    zsh -f -e -c '
        autoload -Uz compinit
        compinit -i -D
        source "$1"
        [[ $_comps[temper] == _temper ]]
        compadd() { shift; [[ " $* " == *" $expected "* ]] }
        check_temper() {
            local expected=$1
            shift
            words=(temper "$@")
            CURRENT=$(( $# + 1 ))
            PREFIX=$words[-1]
            _temper
        }
        check_temper quantize qu
        check_temper --teacher train --tea
        check_temper --vocab-size tokenize train --voc
        check_temper --dtype fuse --dt
        check_temper watch -q --home dir runs wa
        check_temper thinkingless edit thi
        check_temper --direct edit thinkingless --dir
        check_temper dflash draft train cache --arch df
        check_temper --tap-layers draft cache --tap
        check_temper metal distill train cache --device m
        check_temper diloco worker di
        check_temper cpu worker diloco node.json --device c
        check_temper fp8 quantize --format f
    ' sh "$dir/temper.zsh"
fi

if command -v fish >/dev/null; then
    fish --no-config <<'FISH'
        source "$TEMPER_HOME/temper.fish"
        contains -- distill (complete -C "temper dis"); or exit 1
        contains -- --teacher (complete -C "temper distill cache --te"); or exit 1
        contains -- --loss (complete -C "temper distill train --lo"); or exit 1
        contains -- watch (complete -C "temper -q --home dir runs wa"); or exit 1
        contains -- thinkingless (complete -C "temper edit thi"); or exit 1
        contains -- --direct (complete -C "temper edit thinkingless --dir"); or exit 1
        contains -- dflash (complete -C "temper draft train cache --arch df"); or exit 1
        contains -- --tap-layers (complete -C "temper draft cache --tap"); or exit 1
        contains -- metal (complete -C "temper distill train cache --device m"); or exit 1
        contains -- diloco (complete -C "temper worker di"); or exit 1
        contains -- cpu (complete -C "temper worker diloco node.json --device c"); or exit 1
        contains -- metal (complete -C "temper worker diloco node.json --device "); and exit 1
        contains -- mlx (complete -C "temper quantize --format "); or exit 1
        contains -- --bits (complete -C "temper quantize MODEL --bi"); or exit 1
FISH
fi

# Quiet hides the progress display, never the final report or structured events.
"$temper" train -f examples/quickstart.yaml --device cpu --iters 2 --warmup-steps 0 -q -n cli >"$dir/result"
grep -q 'cli  succeeded  2/2' "$dir/result"
if grep -Eq '^  step |^temper runs |^temper artifacts ' "$dir/result"; then exit 1; fi
"$temper" runs wait cli --quiet --progress-jsonl >"$dir/events"
grep -q '^{"type":"snapshot"' "$dir/events"
grep -q '^{"type":"metric"' "$dir/events"
tail -1 "$dir/events" | grep -q '^{"type":"result"'
"$temper" runs get cli -q --json >"$dir/result.json"
grep -q '^{"ok":true,' "$dir/result.json"
if "$temper" trian -q --json >"$dir/error"; then exit 1; fi
grep -q '^{"ok":false,.*Did you mean train?' "$dir/error"
if "$temper" train --modle tiny --progress-jsonl >"$dir/error"; then exit 1; fi
grep -q '^{"type":"error".*Did you mean --model?' "$dir/error"
