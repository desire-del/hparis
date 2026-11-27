# Annotation guide (≈ 30 min per person)

Our only ground truth. Each speech is rated by **two** people, independently.

## Your sheet
`data/annotation/A<k>.csv` (open it with Excel or LibreOffice, UTF-8). One row per speech:
fill `valence` and `arousal` with an integer from **1 to 5**. `comment` is optional.
Do not talk with the other annotators about a speech before both of you are done.

## Scales
Rate the **tone of the text**, not the topic, and not whether you agree with it.

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| **Valence** (how pleasant / positive is the tone?) | very negative: anger, blame, contempt | rather negative | neutral, factual, procedural | rather positive | very positive: praise, thanks, enthusiasm |
| **Arousal** (how intense / agitated is the tone?) | very calm, flat, administrative | calm | moderate | animated | very intense: indignation, exclamations, urgency |

- A procedural sentence ("I ask unanimous consent that…") is typically valence 3, arousal 1.
- A polite but firm disagreement can be valence 2, arousal 2.
- Very short or unreadable text: rate what you can and write `short` in `comment`.
- Languages: rate French and English texts the same way.

## Rules (contest rules, Art. 7 bis and 13)
- The sheets contain speech texts from the dataset: **keep them on the team's machines or
  shared drive only**. Never paste them into an external tool or website. They are gitignored.
- Rate the text, never the person. Do not look up who the speaker is, and do not write any
  judgement about a named person in `comment`.
- Delete the sheets at the end of the contest, together with the dataset.
