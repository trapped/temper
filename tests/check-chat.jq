select(.ok) | .data[0] as $v | $ref[0] as $r
| ($r.prompt | length) as $first
| select($v.ids == $r.ids and $v.first_label == $first and ($v.ids[:$first] == $r.prompt))
| select($v.mask == [range(0; $r.ids|length) | . >= $first])
| $v | {tokens, first_label, supervised}
