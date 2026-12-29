select(.ok) | .data
| select(.device == "metal" and .layers == 8 and .passed and .tolerance == 0.01)
| select((.checks | length) == 128 and .max_relative_error <= 0.01)
| select(.checks | group_by(.module) | all(.[]; (map(.factor) | sort) == ["A","B"]))
| select([.checks[].module | split(".")[1] | tonumber] | group_by(.) |
    (map(.[0]) == [range(16;24)]) and all(.[]; length == 16))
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
| select(all(.checks[]; (((.central_differences[0] - .analytic) / .analytic)|fabs) <= 0.01))
| ([.checks[]|((.central_differences[0]/.analytic-1)|fabs)]|max) as $first
| select((.max_first_pair_error|type) == "number" and .max_first_pair_error <= 0.01 and
         ((.max_first_pair_error-$first)|fabs) < 1e-6)
| {model,device,layers,factors:(.checks|length),max_relative_error,max_first_pair_error}
