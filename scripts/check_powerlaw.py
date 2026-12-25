"""Independent check of the power-law fit with the `powerlaw` package (Alstott et al. 2014): pip install powerlaw"""

import json, numpy as np, powerlaw

w = np.array(json.load(open("data/pair_weights.json")))
f = powerlaw.Fit(w, discrete=True, estimate_discrete=False, verbose=False)
print(f"alpha = {f.power_law.alpha:.3f}, xmin = {f.power_law.xmin:.0f}, D = {f.power_law.D:.4f}")
for a in ("lognormal", "exponential", "truncated_power_law"):
    print(
        a,
        "normalized log-likelihood ratio and p:",
        f.distribution_compare("power_law", a, normalized_ratio=True, nested=a == "truncated_power_law"),
    )
