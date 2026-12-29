select(.ok and (.data | length) == 1) | .data[0] as $v | $ref[0] as $r
| ($r.ids | length) as $tokens | $r.first_label as $first
| select($tokens == $first + $labels + $trailing)
| select($v.ids == $r.ids and $v.first_label == $first and $v.supervised == $labels)
| select($v.mask == [range(0; $tokens) | . >= $first and . < $first + $labels])
| $v | {tokens, first_label, supervised}
