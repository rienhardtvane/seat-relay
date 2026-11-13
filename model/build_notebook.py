"""Builds and executes seat_relay_model.ipynb.

Run from this folder:  python build_notebook.py

The notebook is generated from this script so that the committed outputs always
come from a clean top-to-bottom run. The last code cell asserts the headline
figures quoted in the pitch deck, so a change that moves them fails loudly.
"""
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

# ---------------------------------------------------------------- intro
cells.append(md("""# Seat Relay: no-show model

The data side of Seat Relay, a concept entry for the FC Bayern Fan AI-DEATION competition (Ticketing). Independent work, not affiliated with FC Bayern München or Google.

**The question.** Can a club predict, from a season-ticket holder's own turnstile scans and the fixture, which seats are likely to go empty, and send a Gemini nudge to those holders only?

**All data here is synthetic.** FC Bayern publishes no no-show rate, season-ticket count or exchange volume. The generator in `synth.py` encodes behaviour reported in published research on season-ticket no-shows, and every behavioural assumption in the simulation is a named parameter you can change. The notebook shows the method. It does not size the prize.

**What the model may use.** The holder's own scan history and the fixture. No seat neighbours, no friends, no other fan's behaviour, and no personal attributes such as age or home address. Its output decides who gets asked. It never decides who gets penalised.

| Section | What it shows |
|---|---|
| 1 | The synthetic data and where empty seats come from |
| 2 | The features, and a check that none of them leaks the outcome |
| 3 | Train on season 1, test on season 2, against a simple baseline |
| 4 | Calibration: do predicted probabilities match what happened? |
| 5 | Stability: do the results hold on other synthetic draws? |
| 6 | Targeting simulation: who to nudge and what it recovers |
| 7 | From score to the payload Gemini receives |
| 8 | Check of the headline figures, guardrails and limits |"""))

cells.append(code("""import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
import synth

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
                     "axes.titleweight": "bold"})
RED, INK, GREY, GREEN = "#c4122f", "#1b1517", "#b8adb0", "#1f7a4d"
SEED = 7

df = synth.add_history_features(synth.build(n_holders=4000, seed=SEED))
print(f"{df.holder_id.nunique():,} synthetic holders x {df.fixture_id.nunique()} home fixtures = {len(df):,} seats")
print(f"Overall no-show rate: {df.no_show.mean():.1%}")"""))

# ---------------------------------------------------------------- 1 data
cells.append(md("""## 1. The synthetic data

Each row is one holder at one home fixture, with a 0/1 `no_show` outcome. Two seasons of 22 home fixtures each: mostly Bundesliga games, plus Champions League and DFB-Pokal nights, which holders can add to a season ticket. Season 1 trains the model and season 2 tests it.

In the synthetic data, as in the research, empty seats cluster in late midweek kick-offs."""))
cells.append(code("""fixtures = df.drop_duplicates("fixture_id")
mix = (fixtures.groupby(["season", "competition"]).size().unstack(fill_value=0)
       .assign(total=lambda t: t.sum(axis=1)))
rate = df.groupby("season").no_show.mean().mul(100).round(1).rename("no-show rate %")
pd.concat([mix, rate], axis=1)"""))
cells.append(code("""by_slot = (df.groupby("slot").no_show.mean()
           .reindex(list(synth.SLOTS)).mul(100).round(1))
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.barh(by_slot.index, by_slot.values, color=[RED if s == synth.MIDWEEK else GREY for s in by_slot.index])
for y, v in enumerate(by_slot.values):
    ax.text(v + 0.3, y, f"{v:.1f}%", va="center")
ax.set_xlabel("No-show rate (%)"); ax.set_xlim(0, by_slot.max() * 1.15); ax.invert_yaxis()
ax.set_title("No-show rate by kick-off slot (synthetic data)", loc="left")
plt.tight_layout(); plt.savefig("figures/noshow_by_slot.png"); plt.show()
by_slot"""))

# ---------------------------------------------------------------- 2 features
cells.append(md("""## 2. Features: own scans and the fixture, nothing else

| Feature | Source | Meaning |
|---|---|---|
| `attended_last13` | own scans | Home games attended in the previous 13 (the window used in the Bundesliga field study) |
| `attend_rate_prior` | own scans | Share of all earlier home games attended |
| `midweek_attend_rate_prior` | own scans | Same, for late midweek kick-offs only |
| `same_slot_missed_streak` | own scans | Consecutive misses of this kick-off slot, which also gives the plain-language reason |
| `opponent_appeal` | fixture | 0 to 1 score for how attractive the opponent is |
| `slot`, `competition` | fixture | Kick-off slot and competition |

The generator also gives each holder an age, a home region and a tenure, because research finds they predict no-shows, and they do drive behaviour in this synthetic world. **The model is not given them.** A holder's scan history already carries most of that signal, so data minimisation costs almost nothing here. Section 3 measures the cost.

Every history feature is shifted by one match, so a row never sees its own outcome. The cell below tests that directly: it flips the outcome of each holder's final match and confirms that no feature of that match changes."""))
cells.append(code("""NUM = synth.OWN_SCAN_FEATURES + synth.FIXTURE_FEATURES_NUM
CAT = synth.FIXTURE_FEATURES_CAT
assert not set(NUM + CAT) & set(synth.WITHHELD_ATTRIBUTES), "personal attributes must stay out of the model"

# leak check on a sample of holders
raw = synth.build(n_holders=300, seed=SEED)
flipped = raw.copy()
last = flipped.groupby("holder_id").tail(1).index
flipped.loc[last, "no_show"] = 1 - flipped.loc[last, "no_show"]
a = synth.add_history_features(raw).loc[last, synth.OWN_SCAN_FEATURES]
b = synth.add_history_features(flipped).loc[last, synth.OWN_SCAN_FEATURES]
assert a.equals(b), "a feature changed when only the match's own outcome changed"
print(f"Model inputs: {NUM + CAT}")
print(f"Withheld on purpose: {synth.WITHHELD_ATTRIBUTES}")
print("Leak check passed: features of a match do not depend on that match's outcome.")"""))

# ---------------------------------------------------------------- 3 model
cells.append(md("""## 3. Train on season 1, test on season 2

The split is by time, the way the model would be used: learn from last season, score this one. The first five games of the dataset are dropped so every row has some history. That removes rows from season 1 only, so season 2 is tested in full.

Three scorers are compared:

- **Baseline:** rank holders by their prior attendance rate alone. No model.
- **Logistic regression:** the Seat Relay default.
- **Gradient boosting:** a more flexible model, as a ceiling check.

AUC is the chance that a randomly chosen empty seat is ranked above a randomly chosen filled one (0.5 is a coin flip, 1.0 is perfect). The within-fixture AUC answers the question that matters for targeting: inside a single match, can the model rank holders? The interval is a bootstrap over holders."""))
cells.append(code("""data = df[df.games_seen >= 5]
train, test = data[data.season == 1], data[data.season == 2].copy()
assert len(test) == (df.season == 2).sum()

def make_prep(num, cat):
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])

models = {
    "Logistic regression": make_pipeline(make_prep(NUM, CAT), LogisticRegression(max_iter=1000)),
    "Gradient boosting": make_pipeline(make_prep(NUM, CAT), HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, random_state=0)),
}
scores = {"Baseline: prior attendance rate": (1 - test.attend_rate_prior).to_numpy()}
for name, m in models.items():
    m.fit(train[NUM + CAT], train.no_show)
    scores[name] = m.predict_proba(test[NUM + CAT])[:, 1]

y = test.no_show.to_numpy()
n_holders, n_fix = test.holder_id.nunique(), test.fixture_id.nunique()
# rows are sorted by holder, so each holder is one block of n_fix rows
assert (test.holder_id.to_numpy().reshape(n_holders, n_fix) == test.holder_id.to_numpy()[::n_fix, None]).all()

fix = test.fixture_id.to_numpy()
def within_fixture_auc(p):
    return np.mean([roc_auc_score(y[fix == f], p[fix == f]) for f in np.unique(fix)])

def bootstrap_auc(p, n_boot=200, seed=0):
    # resample whole holders, since one holder's matches are not independent
    rng = np.random.default_rng(seed)
    Y, P = y.reshape(n_holders, n_fix), p.reshape(n_holders, n_fix)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, n_holders, n_holders)
        out.append(roc_auc_score(Y[i].ravel(), P[i].ravel()))
    return np.percentile(out, [2.5, 97.5])

rows = []
for name, p in scores.items():
    lo, hi = bootstrap_auc(p)
    rows.append({"Scorer": name, "AUC": roc_auc_score(y, p), "95% interval": f"{lo:.3f} to {hi:.3f}",
                 "Within-fixture AUC": within_fixture_auc(p),
                 "Brier score": brier_score_loss(y, p) if "Baseline" not in name else np.nan})
metrics = pd.DataFrame(rows).set_index("Scorer")
test["p_noshow"] = scores["Logistic regression"]
for name in models:
    print(f"{name:22s} AUC {metrics.loc[name, 'AUC']:.3f}   Brier {metrics.loc[name, 'Brier score']:.4f}")
metrics.round(3)"""))
cells.append(md("""**Reading the table.** Logistic regression is the default: it sits within half a point of the boosted model, and every driver can be explained to a fan, a data protection officer or a judge. That matters more here than a small accuracy gain.

The baseline is the honest yardstick. Ranking by past attendance alone gets most of the way, and inside a single fixture it ranks holders about as well as the model does (see the within-fixture AUC). Habit is the signal. What the model adds is fixture context: it knows which matches are risky, which lifts the overall AUC, lets nudges be concentrated on the fixtures that need them (tested in section 6) and makes the reason in the message specific."""))
cells.append(code("""# What would the withheld personal attributes have added?
NUM_ALL, CAT_ALL = NUM + ["tenure_years", "age"], CAT + ["domicile"]
with_personal = make_pipeline(make_prep(NUM_ALL, CAT_ALL), LogisticRegression(max_iter=1000))
with_personal.fit(train[NUM_ALL + CAT_ALL], train.no_show)
auc_personal = roc_auc_score(y, with_personal.predict_proba(test[NUM_ALL + CAT_ALL])[:, 1])
auc_own = metrics.loc["Logistic regression", "AUC"]
print(f"AUC with age, home region and tenure added: {auc_personal:.4f}")
print(f"AUC on own scans and fixture only:          {auc_own:.4f}")
print(f"Cost of leaving personal attributes out:    {auc_personal - auc_own:+.4f}")"""))
cells.append(md("""**What drives the score.** The chart turns the fitted model into effects a ticketing manager can read. History features show the effect of a one standard deviation increase. Fixture types are shown against a Bundesliga game on Saturday at 15:30. Kick-off slot and competition are combined into one fixture type, because in this data every late midweek game is a cup or European night, so their separate effects cannot be told apart."""))
cells.append(code("""lr = models["Logistic regression"]
raw_coef = pd.Series(lr[-1].coef_[0], index=[n.split("__", 1)[1] for n in lr[0].get_feature_names_out()])
labels = {"attended_last13": "Games attended, last 13", "attend_rate_prior": "Past attendance rate",
          "midweek_attend_rate_prior": "Past late-midweek attendance rate",
          "same_slot_missed_streak": "Misses in a row at this kick-off slot", "opponent_appeal": "Opponent appeal"}
effects = {labels[k]: raw_coef[k] for k in labels}
ref = raw_coef["slot_Sat 15:30"] + raw_coef["competition_Bundesliga"]
for comp, slot in (train[["competition", "slot"]].drop_duplicates()
                   .sort_values(["competition", "slot"]).itertuples(index=False)):
    if (comp, slot) != ("Bundesliga", "Sat 15:30"):
        effects[f"{comp}, {slot}"] = raw_coef[f"slot_{slot}"] + raw_coef[f"competition_{comp}"] - ref
coef = pd.Series(effects).sort_values()
fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.barh(coef.index, coef.values, color=[RED if v > 0 else GREY for v in coef.values])
ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel("Change in the log-odds of a no-show (red = more likely to miss)")
fig.suptitle("What drives the score (synthetic data)", x=0.01, ha="left", fontsize=11, fontweight="bold")
plt.tight_layout(); plt.savefig("figures/coefficients.png"); plt.show()
coef.round(2).to_frame("effect")"""))

# ---------------------------------------------------------------- 4 calibration
cells.append(md("""## 4. Calibration

Ranking is enough to choose who to nudge. Sizing how many seats a nudge will recover needs the probabilities themselves to be right, so this section checks them two ways: predicted against actual no-show rate by risk decile, and a calibration slope (1.0 means predictions are neither too timid nor too extreme)."""))
cells.append(code("""test["decile"] = pd.qcut(test.p_noshow.rank(method="first"), 10, labels=range(1, 11))
cal = test.groupby("decile", observed=True).agg(predicted=("p_noshow", "mean"), actual=("no_show", "mean")) * 100
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.bar(cal.index.astype(int), cal.actual, color=GREY, label="Actual no-show rate")
ax.plot(cal.index.astype(int), cal.predicted, color=RED, marker="o", label="Predicted")
ax.set_xlabel("Risk decile (10 = most likely to miss)"); ax.set_ylabel("No-show rate (%)")
ax.set_xticks(range(1, 11)); ax.legend(frameon=False)
ax.set_title("Season 2 holdout: predicted vs actual no-show rate (synthetic data)", loc="left")
plt.tight_layout(); plt.savefig("figures/calibration.png"); plt.show()
top = test[test.decile == 10]
top_decile_share = top.no_show.sum() / test.no_show.sum()
print(f"Top decile holds {top_decile_share:.0%} of all empty seats in season 2")
cal.round(1)"""))
cells.append(code("""logit = np.log(test.p_noshow / (1 - test.p_noshow)).to_numpy().reshape(-1, 1)
recal = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
slope, intercept = recal.coef_[0, 0], recal.intercept_[0]
base_rate = y.mean()
brier = brier_score_loss(y, test.p_noshow)
brier_ref = brier_score_loss(y, np.full_like(y, base_rate, dtype=float))
print(f"Calibration slope {slope:.2f}, intercept {intercept:+.2f}")
print(f"Mean predicted {test.p_noshow.mean():.1%} vs actual {base_rate:.1%}")
print(f"Brier score {brier:.4f} vs {brier_ref:.4f} for always predicting the base rate "
      f"({1 - brier / brier_ref:.0%} better)")"""))
cells.append(md("""**Reading the check.** The low deciles are close. The top two deciles are under-predicted: the model says about 13% and 29%, and the seats went empty about 16% and 32% of the time. Part of that is a shift between seasons (season 2 has a different fixture mix), which is exactly what a club would face.

For Seat Relay this errs in the safe direction for ranking, since the riskiest holders are still ranked riskiest. For sizing a pilot it means the score should be recalibrated on the club's own latest season before anyone forecasts seat volumes from it."""))

# ---------------------------------------------------------------- 5 stability
cells.append(md("""## 5. Stability across synthetic draws

The figures above come from one random draw of holders and fixtures (seed 7). A different draw gives a different fixture list and different holders, so this section rebuilds the dataset on eight seeds and refits the same model. The spread is the honest error bar on any single number in this notebook."""))
cells.append(code("""def fit_and_score(seed):
    d = synth.add_history_features(synth.build(n_holders=4000, seed=seed))
    d = d[d.games_seen >= 5]
    tr, te = d[d.season == 1], d[d.season == 2].copy()
    m = make_pipeline(make_prep(NUM, CAT), LogisticRegression(max_iter=1000)).fit(tr[NUM + CAT], tr.no_show)
    te["p_noshow"] = m.predict_proba(te[NUM + CAT])[:, 1]
    dec = pd.qcut(te.p_noshow.rank(method="first"), 10, labels=False)
    return {"seed": seed, "No-show rate %": te.no_show.mean() * 100,
            "Midweek fixtures in season 2": te[te.slot == synth.MIDWEEK].fixture_id.nunique(),
            "AUC": roc_auc_score(te.no_show, te.p_noshow),
            "Top-decile share %": te.no_show[dec == 9].sum() / te.no_show.sum() * 100}

stability = pd.DataFrame([fit_and_score(s) for s in [1, 2, 3, 4, 5, 7, 11, 42]]).set_index("seed")
print(f"AUC ranges from {stability.AUC.min():.2f} to {stability.AUC.max():.2f} across seeds "
      f"(median {stability.AUC.median():.2f}); top-decile share from "
      f"{stability['Top-decile share %'].min():.0f}% to {stability['Top-decile share %'].max():.0f}%")
stability.round({"No-show rate %": 1, "AUC": 3, "Top-decile share %": 1})"""))

# ---------------------------------------------------------------- 6 simulation
cells.append(md("""## 6. Who to nudge, and what it recovers

This is a simulation, and its behaviour parameters are **assumptions, not findings**. They are set to match the direction of the Bundesliga field experiment (Schreyer and colleagues, Journal of Business Research, 2025, reported by ESSMA in April 2025): generic reminders had no measurable effect, a reminder plus a high-value incentive reduced no-shows, and holders who had attended 5 to 7 of the previous 13 matches responded most. The study also found no carry-over to later games, which is why Seat Relay asks per fixture.

For each season 2 fixture, three policies are compared: today's exchange with no nudge, a nudge to every holder, and a nudge only to the 15% of holders the model ranks most likely to miss that fixture."""))
cells.append(code("""ASSUME = {
    "baseline_release": 0.10,      # share of no-shows who list on the exchange today, unprompted
    "reminder_only_lift": 0.00,    # extra release from a plain reminder (study: no effect)
    "incentive_release": 0.35,     # release rate among nudged no-shows offered relay credit
    "incentive_release_mid": 0.50, # same, for holders who attended 5 to 7 of last 13
}
rng = np.random.default_rng(1)
test["mid_segment"] = test.attended_last13.between(5, 7)

def simulate(policy, top_share=0.15, assume=ASSUME, u=None):
    t = test.copy()
    if policy == "none":
        t["nudged"] = False
    elif policy == "everyone":
        t["nudged"] = True
    else:
        t["rank"] = t.groupby("fixture_id").p_noshow.rank(ascending=False, pct=True)
        t["nudged"] = t["rank"] <= top_share
    rate = np.where(t.nudged, np.where(t.mid_segment, assume["incentive_release_mid"], assume["incentive_release"]),
                    assume["baseline_release"])
    draw = rng.uniform(size=len(t)) if u is None else u
    released = (t.no_show == 1) & (draw < rate)
    return {"Nudges sent": int(t.nudged.sum()),
            "Nudges to fans who came anyway": int((t.nudged & (t.no_show == 0)).sum()),
            "Seats relayed": int(released.sum()),
            "of which by nudged holders": int((released & t.nudged).sum()),
            "Empty seats left": int(((t.no_show == 1) & ~released).sum())}

table = pd.DataFrame({"Exchange only": simulate("none"),
                      "Nudge everyone": simulate("everyone"),
                      "Seat Relay (top 15% risk)": simulate("targeted")}).T
nudges = table["Nudges sent"].replace(0, np.nan)
exchange_only = table.loc["Exchange only", "Seats relayed"]
table["Seats relayed per 100 nudges"] = (table["Seats relayed"] / nudges * 100).round(1)
table["Extra seats vs exchange only, per 100 nudges"] = ((table["Seats relayed"] - exchange_only) / nudges * 100).round(1)
table["Share of empty seats relayed %"] = (table["Seats relayed"] / test.no_show.sum() * 100).round(1)
table"""))
cells.append(md("""**Two ways to read "per 100 nudges".**

- **Seats relayed per 100 nudges** divides every seat relayed under the policy by the nudges sent. That total includes seats that holders outside the nudged group list on their own, as they do today. This is the figure quoted in the pitch deck (12.7 targeted, 3.3 for everyone).
- **Extra seats vs exchange only, per 100 nudges** counts only what the policy adds on top of today's exchange. This is the stricter measure of what a nudge buys.

On both measures the conclusion is the same: targeting the top 15% recovers roughly three to four times as many seats per message as nudging everyone, and it spares most loyal attendees a message they did not need. Nudging everyone recovers more seats in total, at the cost of roughly 80,000 messages to fans who were coming anyway."""))
cells.append(code("""shares = np.linspace(0.02, 1.0, 25)
u_curve = np.random.default_rng(3).uniform(size=len(test))  # one draw for the whole curve, so it is smooth
curve = pd.DataFrame([{**simulate("targeted", s, u=u_curve), "share": s} for s in shares])
base = simulate("none", u=u_curve)["Seats relayed"]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.plot(curve.share * 100, curve["Seats relayed"] - base, color=RED, label="Extra seats relayed (left axis)")
ax2 = ax.twinx()
ax2.plot(curve.share * 100, curve["Nudges to fans who came anyway"] / 1000, color=GREY, ls="--",
         label="Nudges to fans who came anyway (right axis)")
ax.set_xlabel("Share of holders nudged per fixture (%), ranked by predicted risk")
ax.set_ylabel("Extra seats vs exchange only"); ax2.set_ylabel("Unneeded nudges (thousands)")
ax.axvline(15, color=INK, lw=0.8, ls=":"); ax.text(16.5, ax.get_ylim()[1] * 0.93, "Seat Relay default: 15%", fontsize=9)
ax2.spines["right"].set_visible(True)
ax.set_title("The first nudges recover the most seats per message (synthetic data)", loc="left")
fig.legend(loc="lower right", bbox_to_anchor=(0.87, 0.2), frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig("figures/targeting_curve.png"); plt.show()"""))
cells.append(md("""**How much does the answer depend on the assumptions?** The release rates are the least certain inputs, so the grid below varies them and the share of holders nudged. Each cell is extra seats over today's exchange per 100 nudges. The mid-segment rate stays 15 points above the general rate. The same random draw is reused in every cell so the cells are comparable."""))
cells.append(code("""u = np.random.default_rng(2).uniform(size=len(test))
grid = {}
for release in (0.20, 0.35, 0.50):
    a = {**ASSUME, "incentive_release": release, "incentive_release_mid": release + 0.15}
    b = simulate("none", assume=a, u=u)["Seats relayed"]
    row = {}
    for s in (0.05, 0.15, 0.30):
        r = simulate("targeted", s, assume=a, u=u)
        row[f"nudge top {s:.0%}"] = round((r["Seats relayed"] - b) / r["Nudges sent"] * 100, 1)
    grid[f"release rate {release:.0%}"] = row
sensitivity = pd.DataFrame(grid).T
sensitivity"""))
cells.append(md("""The yield per nudge moves in proportion to the assumed release rate, which is the number a pilot exists to measure. The targeting advantage does not depend on it: at any release rate, the narrower the group, the more seats each message recovers."""))

cells.append(md("""**Does the model beat a simple rule?** A fair reviewer will ask why a club needs a model at all, when "nudge whoever has missed the most games" is free. The cell below gives both the same nudge budget (15% of all seats in the season) and compares two ways of spending it: the same share at every fixture, or wherever the predicted risk is highest across the season."""))
cells.append(code("""test["rule_score"] = 1 - test.attend_rate_prior
b = int(((test.no_show == 1) & (u < ASSUME["baseline_release"])).sum())

def spend(score, across_season):
    ranks = (test[score].rank(ascending=False, pct=True) if across_season
             else test.groupby("fixture_id")[score].rank(ascending=False, pct=True))
    nudged = ranks <= 0.15
    rate = np.where(nudged, np.where(test.mid_segment, ASSUME["incentive_release_mid"], ASSUME["incentive_release"]),
                    ASSUME["baseline_release"])
    released = (test.no_show == 1) & (u < rate)
    return {"Nudges that reached a real no-show %": round(test.no_show[nudged].mean() * 100, 1),
            "Extra seats vs exchange only, per 100 nudges": round((released.sum() - b) / nudged.sum() * 100, 1)}

rule_vs_model = pd.DataFrame({
    ("Simple rule: lowest past attendance", "same share at every fixture"): spend("rule_score", False),
    ("Simple rule: lowest past attendance", "highest risk across the season"): spend("rule_score", True),
    ("Model", "same share at every fixture"): spend("p_noshow", False),
    ("Model", "highest risk across the season"): spend("p_noshow", True),
}).T
rule_vs_model"""))
cells.append(md("""**Reading the comparison.** Inside one fixture the simple rule and the model pick much the same holders, so they recover about the same number of seats. The model pulls ahead when it is allowed to decide *which fixtures* get the nudges: it sends more of the budget to the late midweek games, where the empty seats are, and each message recovers more as a result. The simple rule cannot do that, because a holder's attendance rate is the same number for every fixture.

Two conclusions follow. A club could start with the simple rule and lose little, which lowers the barrier to a pilot. And the case for the model rests on fixture-aware targeting and on the specific reason it gives each holder, so that is what a back-test on real data should measure."""))

# ---------------------------------------------------------------- 7 payload
cells.append(md("""## 7. From score to a Gemini message

Gemini never sees the raw scan log or the score. It receives a short, structured payload of facts about this holder and this fixture, with a plain-language reason, and writes the message in the holder's language. Every number in the message has to come from the payload, and a check after generation rejects any message containing a number that is not in it. The prompt design, with example inputs and outputs in German and English, is in `prompts/nudge_prompt.md`.

The cell below takes a real row from the season 2 test set and builds its payload. The reason comes from the holder's own history. The name, seat and fixture labels are fixed example values that match the clickable prototype, since the synthetic data has no names or opponents."""))
cells.append(code("""def reason(row):
    if row.slot == synth.MIDWEEK and row.same_slot_missed_streak >= 2:
        return f"missed the last {int(row.same_slot_missed_streak)} Tuesday or Wednesday 21:00 home games"
    if row.attended_last13 <= 7:
        return f"attended {int(row.attended_last13)} of the last 13 home games"
    return "has a lower than usual attendance pattern for this kind of fixture"

nudged = test[test.groupby("fixture_id").p_noshow.rank(ascending=False, pct=True) <= 0.15]
ex = (nudged[(nudged.slot == synth.MIDWEEK) & (nudged.same_slot_missed_streak == 3) & nudged.mid_segment]
      .sort_values("p_noshow", ascending=False).iloc[0])
payload = {
    "holder_first_name": "Lukas",            # example value, not from data
    "language": "de",
    "fixture": {"opponent": "Union Berlin", "competition": "Bundesliga", "kickoff": "Tue 21:00"},  # example values
    "seat": "Block 112, Row 18, Seat 9",     # example value
    "reason": reason(ex),                    # from this holder's own scan history
    "reward": "1 relay credit toward away and cup ballots",
    "release_deadline": "24 hours before kick-off",
}
print(f"Holder {ex.holder_id}: in the nudged group for fixture {ex.fixture_id}, "
      f"attended {int(ex.attended_last13)} of last 13. The score ({ex.p_noshow:.0%}) stays on the club side.")
print(json.dumps(payload, indent=2, ensure_ascii=False))"""))

# ---------------------------------------------------------------- 8 check + guardrails
cells.append(md("""## 8. Headline figures, guardrails and limits

The pitch deck and research document quote five figures from this notebook. The cell below recomputes them and fails if any no longer matches."""))
cells.append(code("""headline = {
    "Logistic regression, holdout AUC": f"{metrics.loc['Logistic regression', 'AUC']:.2f}",
    "Gradient boosting, holdout AUC": f"{metrics.loc['Gradient boosting', 'AUC']:.3f}",
    "Share of season 2 empty seats in the top risk decile": f"{top_decile_share:.0%}",
    "Seats relayed per 100 nudges, nudging everyone": f"{table.loc['Nudge everyone', 'Seats relayed per 100 nudges']:.1f}",
    "Seats relayed per 100 nudges, top 15% by risk": f"{table.loc['Seat Relay (top 15% risk)', 'Seats relayed per 100 nudges']:.1f}",
}
quoted = ["0.75", "0.755", "35%", "3.3", "12.7"]
assert list(headline.values()) == quoted, f"headline figures moved: {headline}"
pd.Series(headline, name="value (synthetic data)").to_frame()"""))
cells.append(md("""### Guardrails built into the design

- **Opt-in only.** Holders choose to receive relay messages.
- **Reward-only.** The score can unlock credit, priority and upgrades. It is never an input to cancellations, sanctions or attendance-minimum checks, which keeps it clear of GDPR Article 22 on significant automated decisions.
- **Own data only.** Features come from the holder's own scans and the fixture. No neighbours, no friends, no personal attributes, no cross-fan disclosure. Section 2 enforces this in code.
- **Explainable.** Logistic regression, and every message states the real reason it was sent.
- **Inside the EU.** No fan data leaves the EU or is used to train a model.
- **Measured honestly.** A pilot would run on midweek fixtures against a control group, tracking seat use, seats relayed and opt-out rate after each nudge.

### What this notebook does not show

- **The size of the prize.** Volumes here come from invented holders. Real sizing needs Bayern's own scan and exchange data.
- **How fans respond.** The release rates in section 6 are assumptions taken from the direction of one field experiment at another club. Measuring them is the purpose of the pilot.
- **Real-world difficulty.** Synthetic behaviour is cleaner than real behaviour. Expect a lower AUC on club data, and expect weather, form and travel disruption to matter.
- **Demand on the other side.** The simulation assumes every relayed seat finds a ballot member. With requests several times capacity that is plausible for Bayern, but it is still an assumption."""))

for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"  # stable ids, so a rebuild only changes what changed
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
# record_timing off: no timestamps in the file, so a rebuild only changes what changed
NotebookClient(nb, timeout=900, kernel_name="python3", record_timing=False,
               resources={"metadata": {"path": "."}}).execute()
nbf.write(nb, "seat_relay_model.ipynb")
print("written")
