# Preserve the direct Metal slope gate for the pinned checkpoints.
# Recompute the entire stencil from ordinary training losses independently
# of the paired reference implementation and its reported slopes.
select(.ok) | .data
| select(.device == "metal" and .layers == ($ARGS.named.layers // 2) and .passed and .paired_forward and .tolerance == 0.01)
| select((.checks | length) == ($ARGS.named.count // 30))
| [.checks[] | . as $d |
    [.losses[] | (.direct_plus-.direct_minus)/(2*.h)] as $s |
    ([range(1;1+($s|length)) as $i | $i*$i*$s[$i-1]]|add) as $num |
    ([range(1;1+($s|length)) | .*.]|add) as $den |
    {first:(($s[0]/$d.analytic-1)|fabs), fit:(($num/$den/$d.analytic-1)|fabs)}
  ] as $errors
| select(all($errors[]; .first <= 0.01 and .fit <= 0.01))
| ([$errors[].first]|max) as $first
| select((.max_direct_first_pair_error-$first|fabs) < 1e-6)
| {model, device, direct_first:$first, direct_fit:([$errors[].fit]|max)}
