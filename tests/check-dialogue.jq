select(.ok) | .data[0] as $v | $ref[0] as $r
| select(($r.spans | length) == 3 and $v.ids == $r.ids and ($v.truncated | not))
| select($v.mask == [range(0; $r.ids|length) as $i | any($r.spans[]; .[0] <= $i and $i < .[1])])
| select($v.first_label == $r.spans[0][0] and $v.supervised == ([$r.spans[] | .[1] - .[0]] | add))
| $v | {tokens, first_label, supervised}
