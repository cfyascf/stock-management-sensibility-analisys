import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from caas_jupyter_tools import display_dataframe_to_user

# --- context ---
# imagine you need to decide how much of each item to keep in stock
# if an item is missing, you lose sales (this is a hidden cost, called k)
# when you start to stock it, the problem gets better gradually (controlled by beta)
# we test different budgets to see how the best stock levels change

np.random.seed(42)  # make results repeatable

# --- create fake data for 8 items ---
n = 8
items = [f"item_{i+1}" for i in range(n)]
cost = np.round(np.random.uniform(5, 30, size=n), 2)       # cost to buy one unit
demand = np.round(np.random.uniform(20, 200, size=n), 1)   # expected demand
k = np.round(np.random.uniform(50, 300, size=n), 1)        # penalty if missing
beta = np.round(np.random.uniform(0.02, 0.2, size=n), 3)   # how fast penalty decreases with stock

data = pd.DataFrame({
    "item": items,
    "cost": cost,
    "demand": demand,
    "k": k,
    "beta": beta
})

# --- function to calculate total cost ---
def total_cost(x, cost, demand, k, beta):
    # x = how many units we decide to stock for each item
    # penalty = hidden loss when items are missing
    penalty = k * demand * np.exp(-beta * x)
    # total = what we pay to buy items + penalties from missing items
    return np.dot(cost, x) + np.sum(penalty)

# --- function that finds the best stock levels for a given budget ---
def solve_for_budget(B, cost, demand, k, beta):
    n = len(cost)
    # start with a simple guess for stock levels
    x0 = np.minimum(demand, B / (np.sum(cost) / n + 1e-6))
    # we cannot stock less than 0 or more than demand
    bounds = [(0, di) for di in demand]
    # we cannot spend more than our budget
    cons = ({'type': 'ineq', 'fun': lambda x: B - np.dot(cost, x)})
    # find best combination that minimizes total cost
    res = minimize(total_cost, x0, args=(cost, demand, k, beta),
                   method='SLSQP', bounds=bounds, constraints=cons,
                   options={'ftol':1e-9, 'maxiter':500})
    # if optimization fails, use a quick estimate instead
    if not res.success:
        score = (k * demand * beta) / cost
        alloc = score / np.sum(score) * B / cost
        alloc = np.minimum(alloc, demand)
        return alloc, total_cost(alloc, cost, demand, k, beta), False
    return res.x, total_cost(res.x, cost, demand, k, beta), True

# --- test many budget values ---
B_values = np.linspace(0.2 * np.dot(cost, demand) / 10, 1.2 * np.dot(cost, demand) / 10, 25)
# test different levels of sensitivity (beta scales)
beta_scales = [0.5, 1.0, 2.0]

results = []
for scale in beta_scales:
    beta_scaled = beta * scale
    for B in B_values:
        x_opt, obj, success = solve_for_budget(B, cost, demand, k, beta_scaled)
        results.append({
            "beta_scale": scale,
            "B": B,
            "x": x_opt,
            "obj": obj,
            "success": success
        })

# --- organize results in a table ---
rows = []
for r in results:
    row = {"beta_scale": r["beta_scale"], "B": r["B"], "obj": r["obj"], "success": r["success"]}
    for i,item in enumerate(items):
        row[item] = r["x"][i]
    rows.append(row)

df_res = pd.DataFrame(rows)

# show item parameters
display_dataframe_to_user("item parameters", data)

# show solution for one middle budget
mid_B = B_values[len(B_values)//2]
mask = (df_res["B"] == mid_B) & (df_res["beta_scale"] == 1.0)
df_mid = df_res[mask].copy().reset_index(drop=True)
display_dataframe_to_user("example solution (medium budget, beta_scale=1)", df_mid)

# --- calculate how sensitive each item is to budget changes ---
sens_summary = []
for scale in beta_scales:
    sub = df_res[df_res["beta_scale"]==scale].sort_values("B")
    BX = sub["B"].values
    X = np.vstack([sub[item].values for item in items]).T
    # gradient tells how much stock changes when budget changes
    dXdB = np.gradient(X, BX, axis=0)
    mean_abs_sens = np.mean(np.abs(dXdB), axis=0)
    for i,item in enumerate(items):
        sens_summary.append({"beta_scale": scale, "item": item, "mean_abs_dxdB": mean_abs_sens[i]})

df_sens = pd.DataFrame(sens_summary).sort_values(["beta_scale","mean_abs_dxdB"], ascending=[True, False])
display_dataframe_to_user("sensitivity summary (average of |dx/dB| per item)", df_sens)

# --- plot how each item's stock grows with budget ---
plt.figure(figsize=(10,6))
sub = df_res[df_res["beta_scale"]==1.0].sort_values("B")
for item in items:
    plt.plot(sub["B"].values, sub[item].values, label=item)
plt.xlabel("budget (B)")
plt.ylabel("stock amount (x_i)")
plt.title("stock allocation per item vs budget (beta_scale=1)")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
plt.tight_layout()
plt.show()

# --- plot total cost vs budget for different betas ---
plt.figure(figsize=(8,5))
for scale in beta_scales:
    sub = df_res[df_res["beta_scale"]==scale].sort_values("B")
    plt.plot(sub["B"].values, sub["obj"].values, label=f"beta_scale={scale}")
plt.xlabel("budget (B)")
plt.ylabel("total cost")
plt.title("total cost vs budget for different sensitivities (beta_scale)")
plt.legend()
plt.tight_layout()
plt.show()

# show allocations for each beta_scale at medium budget
display_dataframe_to_user("allocation (medium budget) for each beta_scale",
                          df_res[df_res["B"]==mid_B].sort_values("beta_scale").reset_index(drop=True))

# --- calculate marginal score: how valuable is each item at the start ---
marginal_scores = []
for i in range(n):
    mb0 = k[i] * demand[i] * beta[i]
    marginal_scores.append({"item": items[i], "marginal_score_at_0": mb0 / cost[i]})
df_marginal = pd.DataFrame(marginal_scores).sort_values("marginal_score_at_0", ascending=False)
display_dataframe_to_user("initial marginal score (benefit/cost)", df_marginal)

# --- save all results to a csv file ---
df_res.to_csv("/mnt/data/inventory_sensitivity_results.csv", index=False)
print("[download results csv](/mnt/data/inventory_sensitivity_results.csv)")
