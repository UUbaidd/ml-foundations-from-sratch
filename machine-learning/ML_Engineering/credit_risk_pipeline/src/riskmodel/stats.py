import numpy as np

def bootstrap_ci(metric_fn, y_true, y_score,n_boot=2000, seed=42, alpha=0.05):
    boot_strap = []
    rand = np.random.default_rng(seed)
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    for i in range(n_boot):   
        indices = rand.choice(len(y_true), replace=True, size=len(y_true))
        selected_true = y_true[indices]
        selected_score = y_score[indices]
        boot_strap.append(metric_fn( selected_true,selected_score))

    lower = np.quantile(boot_strap, alpha/2)
    upper = np.quantile(boot_strap, 1-alpha/2)
    return lower, upper