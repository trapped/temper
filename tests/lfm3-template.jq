# Input order is the complete examples and corresponding generation prompts.
$ref[0][$thinking] as $cases
| select(length == 2 and all(.[]; .ok and (.data|length) == 8) and ($cases|length) == 8)
| .[0].data as $full | .[1].data as $prefix
| select(all(range(8);
    . as $i | $cases[$i] as $r | $full[$i] as $f | $prefix[$i] as $p |
    $f.truncated == false and $p.truncated == false and
    $f.ids == $r.ids and $f.mask == $r.mask and $f.tokens == ($r.ids|length) and
    $f.first_label == ($r.mask|index(true)) and $f.supervised == ([$r.mask[]|select(.)]|length) and
    $p.ids == $r.prefix and $p.tokens == ($r.prefix|length) and $p.first_label == $p.tokens and
    $p.supervised == 0 and ($p.mask|length) == $p.tokens and all($p.mask[]; . == false)))
| {thinking: $thinking, cases: ($cases|length), tokens: ([$full[].tokens]|add), labels: ([$full[].supervised]|add)}
