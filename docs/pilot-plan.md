# Seat Relay: pilot plan

How to find out, at low cost and low risk, whether Seat Relay works at FC Bayern. Three steps, each with a gate. Nothing in a later step starts until the gate before it is passed.

All planning figures below come from the synthetic model in this repository and are assumptions. Step 0 exists to replace them with real ones.

## Step 0: back-test on last season. No fan is contacted.

**What it needs.** One season of anonymised turnstile scans per season ticket per home fixture, the fixture list, and exchange listings and sales per fixture.

**What it answers.**

1. How many season-ticket seats go unused per fixture, and at which fixtures?
2. How many of those were listed on the exchange without any prompt?
3. How well does a holder's own scan history predict the misses? Compare the model with the simple rule "lowest past attendance first".
4. Does a small group of holders account for a large share of empty seats?

**Gate.** Go on only if unused seats are large enough to matter and concentrated enough to target. As a starting bar: the top 15% of holders by predicted risk hold at least a third of a fixture's empty seats. On synthetic data the figure is higher than that. On real data it is unknown.

**Effort.** One analyst for two to three weeks, inside the club's own environment. No data leaves the club.

## Step 1: opt-in pilot on two or three midweek fixtures

Midweek evening games are where the research and the synthetic data put the most empty seats, so the effect is easiest to see there.

**Who.** Season-ticket holders who opt in, after a plain-language explanation of what is scored and what it is used for.

**Design.** For each pilot fixture, take the opted-in holders with the highest predicted risk and split them at random:

| Group | What they get | Why |
|---|---|---|
| Control | Today's exchange, no message | The baseline |
| Reminder | A Gemini message with no reward | Tests whether the message alone does anything. The field study says it will not |
| Seat Relay | A Gemini message plus relay credit | The full mechanism |

Random assignment inside the high-risk group is what makes the result trustworthy. Comparing nudged fixtures with earlier ones would mix the effect with opponent, weather and form.

**How many holders.** The outcome is whether a holder releases the seat. In the synthetic model about 24% of the high-risk group are real no-shows and about 10% of no-shows list unprompted, so about 2.4% of the control group release a seat. Holders needed per group for a standard test (5% significance, 80% power):

| If the reward lifts release among no-shows from 10% to | Group release rate becomes | Holders per group |
|---|---|---|
| 35% (the simulation's assumption) | 8.3% | about 220 |
| 20% | 4.8% | about 950 |
| 15% | 3.6% | about 3,200 |

Three fixtures with 350 holders per group per fixture would detect the middle case. If opt-in numbers are lower, the pilot can still detect the larger effect.

**Reward during the pilot.** Relay credit only: priority in away and cup ballots. Business-seat upgrades wait for step 2, because they need a second inventory process.

**Open design choice.** Whether a relayed seat counts toward the standing-area minimum of 10 home games. Today an exchange listing does not count. If a relay does not count either, holders near the minimum have a reason not to release. The pilot should set this rule on purpose and say so in the opt-in text.

## Step 2: full season

All home games, business-seat upgrades as a second reward, and the first "Your Relay Year" recap at season end. The control group continues at a smaller size so the effect can still be measured.

## What gets measured

| Measure | Definition | Why it matters |
|---|---|---|
| Seats relayed to ballot members | Released seats that were sold and scanned at the turnstile | The point of the scheme |
| Season-ticket seat use | Share of season-ticket seats scanned, by the holder or by a recipient | The number the club reports |
| Opt-out rate after each message | Holders who leave the scheme within seven days of a nudge | The cost side. A scheme that annoys loyal fans has failed |
| Nudges to holders who attended | Share of messages sent to someone who came anyway | Measures targeting quality |
| Complaints and data requests | Count, with reasons | Early warning on fan acceptance |

The first three are the ones on the pitch deck. The last two guard against a result that looks good on seats and bad on trust.

## Decision gates

| After | Go on if | Stop or redesign if |
|---|---|---|
| Step 0 | Empty seats are material and concentrated | Unused seats are too few to matter, or cannot be predicted better than chance |
| Step 1 | Seat Relay group releases clearly more than control, and opt-outs stay low | No lift over control, or the plain reminder does as well as the reward (then the reward is not the lever), or opt-outs rise after messages |
| Step 2 | The lift holds across fixture types and does not fade over the season | Holders learn to wait for a nudge before listing, so total releases do not rise |

## Risks and how the design handles them

- **Fans read the message as surveillance.** Opt-in, a stated reason in every message, own data only, and a public statement that the score never feeds sanctions.
- **Gaming.** A holder could skip games on purpose to earn credit. Proposed mitigation: cap relay credit per season, so missing a game is never worth more than attending it.
- **Ballot fairness.** Relay credit shifts priority in away and cup ballots. The size of that shift is a club decision and should be published.
- **Message quality.** Every Gemini message passes the output check in `prompts/check_message.py`, and a sample in each language is read by a native speaker before the pilot.
- **Data protection.** A data protection impact assessment before step 1, EU-hosted processing, and no fan data used to train a model.

## What the club would need to provide

| Step | From the club |
|---|---|
| 0 | Anonymised scan and exchange data for one season, and an analyst environment |
| 1 | Opt-in flow in the app, a message channel, a relay credit rule, and the data protection officer's sign-off |
| 2 | Business-seat inventory feed and a place in the app for the season recap |
