# Deterministic external reward for a synthetic group with several valid outputs.
if .record.id != "digit-score" or .record.prompt != .prompt or (.token_ids|length) < 1
then error("Unexpected policy example")
else
  (.completion | gsub("^\\s+|\\s+$";"")) as $answer
  | if ($answer | test("^[1-9]$")) then ($answer|tonumber) / 9 else 0 end
end
