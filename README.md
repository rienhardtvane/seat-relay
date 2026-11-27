# Seat Relay

**Getting every empty season-ticket seat to a member who lost the ballot, and rewarding the holder who passed it on.**

Concept entry for the FC Bayern Fan AI-DEATION competition (Ticketing category). Independent concept, not affiliated with or endorsed by FC Bayern München or Google. All data in this repository is synthetic or illustrative.

**Live prototype:** https://rienhardtvane.github.io/seat-relay/

![Seat Relay prototype walkthrough](media/seat-relay-walkthrough.gif)

[Walkthrough video (MP4)](media/seat-relay-walkthrough.mp4) · [No-show model notebook](model/seat_relay_model.ipynb) · [Gemini prompt design](prompts/nudge_prompt.md) · [Pilot plan](docs/pilot-plan.md)

## In 30 seconds

| | |
|---|---|
| **Problem** | Bayern home games are oversubscribed several times over, yet season-ticket seats go empty when holders can't attend and don't list the seat. |
| **Mechanism** | Predict likely no-shows from each holder's own scans. Gemini asks them, in their language, to release the seat with one tap. The seat goes at face value to a member who lost the ballot. The holder earns credit or an upgrade. |
| **Evidence** | A Bundesliga field experiment with 13,000+ holders, Brentford's Every Seat Counts scheme, and close to 350,000 requests for one 75,000-seat fixture. |
| **Result (synthetic data)** | Asking only the 15% of holders most likely to miss a fixture relays 12.7 seats per 100 messages, against 3.3 when everyone is asked. |
| **Guardrails** | Opt-in. Own data only. Rewards only, never sanctions. |
| **Next step** | A back-test on last season's scan data, then a midweek pilot against a control group. |

## The problem

Bayern home games sell out many times over. The club's CEO said in August 2026 that the Dortmund home game drew close to 350,000 ticket requests for a 75,000-seat stadium, and that the least popular fixture still drew 135,000 ([Sport1](https://www.sport1.de/news/fussball/bundesliga/2026/08/absurder-ticket-boom-beim-fc-bayern)).

Season-ticket seats still go empty when holders can't attend and don't list the seat. Today's rules give little reason to list:

- The refund is the only reward for listing a seat on the official exchange, and it doesn't prompt anyone.
- Business seats and hospitality can't be listed at all.
- Standing-area holders must attend at least 10 of the 17 Bundesliga home games. Forwarding a ticket to someone who gets in counts toward that. Listing the seat on the exchange does not ([FC Bayern season-ticket information](https://fcbayern.com/de/tickets/jahreskarten), 2026/27).

FC Bayern publishes no no-show rate, season-ticket count or exchange volume. This repository does not estimate them.

## The idea

1. **Predict.** A model scores each holder's chance of missing a fixture, using only their own turnstile history and the fixture (day, kick-off time, competition, opponent).
2. **Ask.** Gemini messages likely no-shows in their own language, days before kick-off, with one-tap release to the official exchange and the real reason they were asked.
3. **Relay.** The seat goes at face value to a member who applied for that match and lost the ballot.
4. **Reward.** The holder earns relay credit toward away and cup ballots, or an upgrade into unused business seats. At season end, Gemini writes each holder a shareable "Your Relay Year" recap from their own data.

## Evidence

**Reminders alone fail. A reminder with a valuable reward works.** A field experiment with more than 13,000 season-ticket holders at a Bundesliga club found that plain reminders had no measurable effect, that a reminder paired with a high-value incentive reduced no-shows for that matchday, and that holders who had attended 5 to 7 of the previous 13 matches responded most ([ESSMA, April 2025](https://essma.eu/news/filling-gaps-how-clubs-can-reduce-no-show-behaviour-their-stadiums/); study: Schreyer, Bickley, Chan, Schmidt and Torgler, [Journal of Business Research, 2025](https://ideas.repec.org/a/eee/jbrese/v193y2025ics0148296325001419.html)). The effect did not carry over to later games, which is why Seat Relay asks per fixture and does not rely on a habit forming.

**A release scheme moves the number at a club.** Brentford's Every Seat Counts lifted average season-ticket holder attendance from 90% in 2022/23 to 96% across 2023/24 and the first half of 2024/25 ([Brentford FC, January 2025](https://www.brentfordfc.com/en/news/club-news-every-seat-counts-mid-season-update-2024-25)). Brentford combines a listing deadline and exchange credit with a sanction: unused tickets earn yellow cards, and four cost the automatic right to renew. Seat Relay tests whether the reward half works alone. That is a deliberate choice for the German context, and it is the main thing a pilot has to prove.

**Demand is there to absorb every released seat.** With close to 350,000 requests for one fixture, a released seat should find a taker. The simulation assumes it does.

## Prior work

No-show prediction at FC Bayern is not new. Smart Pricer, working with Horstmann Strategie & Management Consulting, built the club a machine-learning model that predicts unused tickets per match from factors such as weekday, opponent and weather, used to time resales and manage stadium load through overbooking ([Smart Pricer](https://www.smart-pricer.com/fc-bayern-munchen-counts-on-smart-pricer-to-reduce-the-no-show-rate/), around 2018/19).

Seat Relay does not claim the prediction step as new. It adds the fan-facing layer that a club-side forecast leaves out: it asks the specific holder, in their own language, with the real reason they were asked, gives the seat to a member who lost the ballot, and rewards the holder for passing it on. The model in this repo is a transparent stand-in for whatever predictor the club already runs.

## Model results (synthetic data)

4,000 synthetic holders across two seasons of 22 home fixtures each. Trained on season 1, tested on season 2. Inputs are the holder's own scan history and the fixture. Age, home region and tenure exist in the synthetic data and are deliberately withheld from the model. Leaving them out costs 0.0003 of AUC.

| Measure | Result |
|---|---|
| Logistic regression, holdout AUC | 0.75 |
| Share of season 2 empty seats in the top risk decile | 35% |
| Seats relayed per 100 nudges, nudging everyone | 3.3 |
| Seats relayed per 100 nudges, nudging the top 15% by risk | 12.7 |

I chose logistic regression over gradient boosting (AUC 0.755) because the gap is small and every driver can be explained to a fan or a data protection officer.

**How to read "per 100 nudges".** The figures above divide all seats relayed under a policy by the nudges sent. That total includes seats that holders outside the nudged group list on their own, as they do today. Counting only the seats a policy adds on top of today's exchange gives 6.6 per 100 nudges for the top 15% and 2.3 for everyone. On either measure, targeting recovers roughly three to four times as many seats per message.

![Predicted vs actual no-show rate by risk decile](model/figures/calibration.png)

**What the notebook also checks**

- **Against a simple rule.** Ranking holders by past attendance alone reaches an AUC of 0.72. Inside a single fixture it targets about as well as the model. The model pulls ahead when nudges are concentrated on the riskiest fixtures across a season (7.4 extra seats per 100 nudges against 6.6 for the simple rule). A club could start with the simple rule and lose little.
- **Stability.** Across eight synthetic draws the AUC ranges from 0.73 to 0.77.
- **Calibration.** Predictions track outcomes in the lower deciles and run a few points low in the top two, so the score would be recalibrated on club data before anyone forecasts volumes from it.
- **Sensitivity.** Seats recovered per nudge scale with the assumed release rate. The advantage of targeting holds at every rate tested.

**Every number above comes from synthetic data and stated assumptions.** The behavioural parameters (unprompted release rate, response to an incentive) are named at the top of the simulation so they can be replaced with real figures. The notebook shows the method, not the size of the prize.

## Guardrails

| Seat Relay does | Seat Relay never does |
|---|---|
| Run on opt-in only, explained in plain language | Feed cancellations, sanctions or attendance minimums (GDPR Article 22) |
| Score attendance from the holder's own scans and the fixture | Use seat neighbours, friends, personal attributes or anyone else's behaviour |
| Offer relayed seats at face value to members who lost the ballot | Change ticket prices or create a premium tier |
| Show recipients as "a member", never by name | Send fan data outside the EU or into model training |

A data protection impact assessment comes before any launch. The same rules apply to this repository: the prototype loads no third-party scripts or fonts and sets no cookies.

## Open questions for the club

- The actual no-show rate and exchange volume, which set the size of the prize.
- Whether a relayed seat should count toward the standing-area minimum of 10 home games. Today an exchange listing does not, which works against the behaviour Seat Relay wants.
- Which reward is valuable enough to change behaviour without making ballots feel less fair to other members.
- Whether Gemini can be connected to ticketing and CRM data inside the EU.

The [pilot plan](docs/pilot-plan.md) sets out how to answer them.

## What's in this repo

| Path | What it is |
|---|---|
| `index.html` | Clickable prototype: holder nudge, ballot-member offer, Your Relay Year and a club view with Gemini's match-context read and a plain-language reason for each flag, with a full German and English switch |
| `model/seat_relay_model.ipynb` | No-show model, validation and targeting simulation on synthetic data |
| `model/synth.py` | Synthetic data generator and pre-kick-off feature engineering |
| `model/build_notebook.py` | Rebuilds and executes the notebook from source |
| `prompts/nudge_prompt.md` | Gemini prompt design for the nudge, the offer and the recap, with example payloads and outputs |
| `prompts/check_message.py` | Output check: rejects any message with a number that is not in its payload |
| `docs/pilot-plan.md` | Back-test, pilot design, measures and decision gates |
| `media/` | Walkthrough video and GIF |

## Run it

Prototype: open `index.html` in a browser, or serve the folder.

```bash
python -m http.server 8000   # then open http://localhost:8000
```

Model and prompt check (Python 3.10 or later, tested on 3.13):

```bash
pip install -r requirements.txt
cd model && python build_notebook.py      # regenerates and executes the notebook, about a minute
cd .. && python prompts/check_message.py  # validates the example messages
```

The last code cell of the notebook asserts the figures quoted above, so a change that moves them fails the build.

## Licence

Code is released under the [MIT licence](LICENSE). The concept, written content, prompt text and media are © 2026 Rienhardt van Eeden, all rights reserved. See [NOTICE.md](NOTICE.md) for the split and for font licences.

## About

Built by Rienhardt van Eeden: football business and data, previously CRM, ticketing and fan data at STVV (Belgian Pro League), with an FBA Master's in Football Business. [LinkedIn](https://www.linkedin.com/in/rienhardt-van-eeden/)
