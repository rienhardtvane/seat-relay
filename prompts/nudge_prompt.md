# Gemini prompt design

Seat Relay uses Gemini for three messages: the nudge to a season-ticket holder, the offer to a member who missed out in the ballot, and the season recap. All three follow one rule.

**Gemini receives a short structured payload, never the raw scan log and never the model score. Every fact in the message must come from the payload.**

```
scan history + fixture --> model score --> who gets asked        (club side, never leaves it)
                               |
                               +--> payload of plain facts --> Gemini --> message --> output check --> fan
```

Three things keep the message honest:

1. **The payload is small.** Gemini cannot quote a number it was never given.
2. **The prompt forbids additions.** No extra reasons, guesses or statistics.
3. **The output is checked.** `check_message.py` rejects any message with a number that is not in the payload, with penalty wording, or over the length limit. A rejected message is replaced by a fixed template.

The examples below live in [`examples.json`](examples.json) and are validated by [`check_message.py`](check_message.py). The clickable prototype shows the same messages.

> The example outputs are targets written to the prompt rules. They were not captured from a live Gemini call. Running the prompts against Gemini and reviewing the outputs with native speakers is part of the pilot preparation.

## 1. Nudge to a season-ticket holder

### System instruction

```
You write short messages from FC Bayern's Seat Relay service to season-ticket holders.

Use only the facts in the JSON payload. Do not add reasons, guesses, statistics,
names or dates that are not in it.

Rules:
- Write in the language given in `language`. Use the informal register the club
  uses with members ("du" in German).
- Maximum 60 words.
- Open with a greeting and the holder's first name.
- State the `reason` plainly as the reason they are being asked.
- Name the fixture and ask whether they can make it.
- If not: say that one tap, up to the `release_deadline`, passes the seat to a
  member who missed out in the ballot, and name the `reward`.
- Never imply a penalty, a warning or that their season ticket is at risk.
- Never name or describe the member who would receive the seat.
- No emojis, no exclamation marks.
```

### Payload fields

| Field | Example | Source |
|---|---|---|
| `message_type` | `"nudge"` | fixed |
| `holder_first_name` | `"Lukas"` | club account |
| `language` | `"de"` | holder's app language |
| `fixture` | opponent, competition, kick-off | fixture list |
| `seat` | `"Block 112, Row 18, Seat 9"` | season ticket |
| `reason` | `"missed the last 3 Tuesday or Wednesday 21:00 home games"` | the holder's own scan history, written by the reason function in the notebook |
| `reward` | `"1 relay credit toward away and cup ballots"` | reward rules |
| `release_deadline` | `"24 hours before kick-off"` | exchange rules |

The payload holds no score, no probability and nothing about any other fan.

### Example 1: German, missed a kick-off slot several times

Input:

```json
{
  "message_type": "nudge",
  "holder_first_name": "Lukas",
  "language": "de",
  "fixture": {"opponent": "Union Berlin", "competition": "Bundesliga", "kickoff": "Tue 21:00"},
  "seat": "Block 112, Row 18, Seat 9",
  "reason": "missed the last 3 Tuesday or Wednesday 21:00 home games",
  "reward": "1 relay credit toward away and cup ballots",
  "release_deadline": "24 hours before kick-off"
}
```

Expected output (56 words):

> Servus Lukas, die letzten drei Heimspiele am Dienstag- oder Mittwochabend um 21 Uhr hast du verpasst. Schaffst du es am Dienstag gegen Union? Falls nicht: Bis 24 Stunden vor Anpfiff genügt ein Fingertipp, und dein Platz geht an ein Mitglied, das bei der Verlosung leer ausgegangen ist. Dafür bekommst du einen Relay-Punkt für Auswärts- und Pokalverlosungen.

### Example 2: the same payload with `"language": "en"`

Expected output (52 words):

> Hi Lukas, you've missed the last three Tuesday or Wednesday 9pm home games. Can you make Union on Tuesday? If not, one tap up to 24 hours before kick-off passes your seat to a member who missed out in the ballot, and earns you one relay credit toward away and cup ballots.

### Example 3: English, a different reason and reward

Input:

```json
{
  "message_type": "nudge",
  "holder_first_name": "Marta",
  "language": "en",
  "fixture": {"opponent": "Mainz 05", "competition": "Bundesliga", "kickoff": "Sat 15:30"},
  "seat": "Block 224, Row 7, Seat 14",
  "reason": "attended 6 of the last 13 home games",
  "reward": "a business-seat upgrade at a later home game, if any are unused",
  "release_deadline": "48 hours before kick-off"
}
```

Expected output (59 words):

> Hi Marta, you've been to 6 of the last 13 home games. Can you make Mainz on Saturday at 3:30pm? If not, one tap up to 48 hours before kick-off passes your seat to a member who missed out in the ballot. In return you could get a business-seat upgrade at a later home game, if any are unused.

## 2. Offer to a member who missed out in the ballot

### System instruction

```
You write short ticket offers from FC Bayern's Seat Relay service to club members
who applied for a match and missed out in the ballot.

Use only the facts in the JSON payload.

Rules:
- Write in the language given in `language`, informal register.
- Maximum 60 words.
- Open with a greeting and the member's first name.
- Say they applied for this match and missed out in the ballot.
- Give the seat and say it is offered at the `price`.
- Give the time they have to accept.
- Never name or describe the holder who released the seat, and never say why it came free.
- No emojis, no exclamation marks.
```

### Example

Input:

```json
{
  "message_type": "offer",
  "member_first_name": "Aylin",
  "language": "de",
  "fixture": {"opponent": "Union Berlin", "competition": "Bundesliga", "kickoff": "Tue 21:00"},
  "seat": "Block 112, Row 18",
  "price": "face value",
  "accept_window_minutes": 30
}
```

Expected output, German:

> Hallo Aylin, du hattest Tickets für Bayern gegen Union angefragt und bei der Verlosung kein Glück. Gerade ist ein Jahreskarten-Platz frei geworden: Block 112, Reihe 18, zum Originalpreis. Du hast 30 Minuten, um das Ticket anzunehmen.

Expected output with `"language": "en"`:

> Hi Aylin, you applied for Bayern v Union and missed out in the ballot. A season-ticket seat has just come free: Block 112, Row 18, at face value. You have 30 minutes to accept.

## 3. Season recap: "Your Relay Year"

### System instruction

```
You write a short season recap for one FC Bayern season-ticket holder.

Use only the facts in the JSON payload. If the holder asks a follow-up question,
answer from the same payload. If the answer is not in the payload, say that you
do not have that information and name what the recap is built from.

Rules:
- Write in the language given in `language`, informal register.
- Maximum 80 words.
- Lead with what the holder did for other members: seats relayed and used.
- Never name or describe the members who received the seats.
- No emojis, no exclamation marks.
```

### Example

Input:

```json
{
  "message_type": "recap",
  "holder_first_name": "Lukas",
  "language": "en",
  "season": "2026/27",
  "stand": "Südkurve",
  "home_games": 17,
  "home_games_attended": 14,
  "arrivals_over_60_minutes_early": 6,
  "seats_relayed": 3,
  "relayed_seats_used": 3,
  "goals_seen_live": 31,
  "upgrades": [{"type": "business seat", "match": "DFB-Pokal quarter-final"}],
  "relay_credits": 3
}
```

Expected output, English:

> You made 14 of 17 home games, six of them through the turnstile more than an hour before kick-off. You passed on the three you couldn't make, so three members who had missed out in the ballot sat in your seat instead. That earned you a business-seat upgrade for the cup quarter-final.

Expected output with `"language": "de"`:

> Du warst bei 14 von 17 Heimspielen im Stadion, sechsmal schon mehr als eine Stunde vor Anpfiff. Die drei Spiele, die du nicht geschafft hast, hast du weitergegeben. So saßen drei Mitglieder, die bei der Verlosung leer ausgegangen waren, auf deinem Platz. Dafür gab es im Pokal-Viertelfinale ein Upgrade auf einen Business Seat.

### Follow-up questions

| Question | Expected answer | Why |
|---|---|---|
| Who got my seats? | Three members who had missed out in the ballot. We don't show who they are. All three turned up. | `seats_relayed` and `relayed_seats_used` are in the payload. Identities are not, by design. |
| What are my credits for? | Your 3 relay credits give you priority in the next away or cup ballot. If business seats go unused, you can also spend them on an upgrade. | `relay_credits` plus the reward rules. |
| How much did I spend at the kiosks? | I don't have that. Your Relay Year only uses your own stadium scans and the seats you relayed. | Spending is not in the payload, so the answer is a refusal, not a guess. |

## 4. The output check

Run it with `python prompts/check_message.py`. It validates every example above and confirms that two deliberately bad messages are rejected.

| Rule | What it catches |
|---|---|
| Length | More than 60 words (80 for a recap) |
| Grounding | Any number, as digits or as a word, that is not in the payload. Clock times count in both forms, so 21:00 allows "9pm" |
| Tone | Wording that implies a penalty or a risk to the season ticket |
| Style | Exclamation marks and emojis |
| Greeting | A nudge or offer that does not address the person by first name |

Messages the check rejects:

> Hi Lukas, you've missed the last three Tuesday or Wednesday 9pm home games, **like 40 other holders in your block**. ...

Rejected: 40 is not in the payload, and it discloses other fans' behaviour.

> Hi Lukas, you've missed the last three Tuesday or Wednesday 9pm home games. **If you keep missing games you could lose your season ticket.** ...

Rejected: penalty wording. Seat Relay only ever grants credit or upgrades.

**Limits of the check.** It is a number and wording filter. It does not prove that a sentence is true, it treats the German "ein" as an article and so does not check the number one in German, and it covers German and English only. For a pilot, messages in each language would also be sampled and read by a native speaker.

## 5. Deployment notes

- **EU processing.** Payloads go to a Gemini endpoint hosted in the EU, with no retention for model training.
- **Data minimisation.** The payload is built per message and holds only the fields listed above.
- **Languages.** The `language` field follows the holder's app language. The prompt is language-neutral, so adding a language means adding number words and penalty terms to the check and a native-speaker review.
- **Audit trail.** Each sent message is stored with its payload, so any message can be explained to the fan or to a data protection officer.
