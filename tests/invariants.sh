#!/bin/sh
set -eu
awk -F '"' '
    /^pub const ROUTER_KEYS: str = / { router = $2 }
    /^pub const TRAIN_KEYS: str = / { keys = $2 }
    END {
        if (!router || sub(/\$ROUTER_KEYS$/, router, keys) != 1) exit 1
        n = split(keys, words, " ")
        if (n != 70) exit 1
        for (i = 1; i <= n; i++)
            if (words[i] !~ /^[a-z][a-z0-9-]*$/ || seen[words[i]]++) exit 1
        print "TRAIN_KEYS contains 70 unique keys"
    }
' src/client/options.blood || { echo "Invalid TRAIN_KEYS" >&2; exit 1; }

for file in LICENSE NOTICE.md SECURITY.md docs/Apache-2.0-LICENSE docs/Gradiated-LICENSE \
    docs/Inferrax-LICENSE docs/MLX-THIRD-PARTY-NOTICES.md docs/*LICENSE* docs/blood/LICENSE \
    docs/blood/THIRD-PARTY-NOTICES.md docs/blood/UNICODE-LICENSE.txt docs/blood/* tests/derivatives.jq
do
    test -f "$file" && test -s "$file" || { echo "Missing or empty $file" >&2; exit 1; }
done
jq -n --argjson count 1 -f tests/derivatives.jq >/dev/null
