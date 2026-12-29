select(.ok) | .data
| select(.device == "metal" and .layers == 2 and .passed and .tolerance == 0.01)
| select((.checks | length) == $count and .max_relative_error <= 0.01)
| select(all(.checks[]; (.module | startswith("layers.")) and .relative_error <= 0.01
    and .analytic > 0 and .observed > 0 and .elements > 0 and .epsilon > 0))
| .loss as $loss
| select(all(.checks[];
    . as $d | .central_differences as $s |
    (.analytic * .epsilon / ([1,$loss]|min)) as $signal |
    (if $signal < 0.00005 then 4 elif $signal < 0.0005 then 2 else 1 end) as $pairs |
    ([range(1;$pairs+1) as $k | $k*$k*$s[$k-1]]|add) as $num |
    ([range(1;$pairs+1) | .*.]|add) as $den |
    ($num/$den) as $slope |
    ($s|length) == $pairs and $d.analytic > 0 and $d.observed > 0 and .elements > 0 and .epsilon > 0 and
    (($slope/$d.observed - 1)|fabs) < 1e-6 and (($slope/$d.analytic - 1)|fabs) <= 0.01 and
    .relative_error <= 0.01))
# Keep the original single-pair check independently of the fitted slope.
| select(all(.checks[]; (.central_differences|length) >= 1 and
    (((.central_differences[0] - .analytic) / .analytic)|fabs) <= 0.01))
| select(.checks | group_by(.module) | all(.[]; (map(.factor) | sort) == ["A","B"]))
| ([.checks[]|((.central_differences[0]/.analytic-1)|fabs)]|max) as $first
| select((.max_first_pair_error|type) == "number" and .max_first_pair_error <= 0.01 and
         ((.max_first_pair_error-$first)|fabs) < 1e-6)
| {model, device, factors: (.checks|length), max_relative_error, max_first_pair_error}
