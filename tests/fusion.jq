map(.data) | all(.[]; .ids == [184146] and .text == "Rome") and
  ((.[1].predictions[0].logit - .[0].predictions[0].logit | fabs) > 0.001) and
  ((.[2].predictions[0].logit - .[1].predictions[0].logit | fabs) < 0.001)
