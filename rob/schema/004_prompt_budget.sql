-- Lower the global allowance without resetting usage or increasing a stricter cap.
UPDATE prompt_budget SET cap_usd = MIN(cap_usd, 15.0) WHERE id = 1;
