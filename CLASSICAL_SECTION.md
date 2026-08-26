# Die klassische Pipeline im Paper

Stand 23.08.2026. Vorschlag, wie TF-IDF + logistische Regression ins Systempaper kommt —
nicht als Fußnote („wir haben auch eine Baseline"), sondern als der Arm, der die Kernfrage des
Tasks beantwortet.

---

## 1 · Was sie dem Paper bringt

Vier Argumente, in der Reihenfolge ihres Werts für Reviewer:

**① Zwei Level-Leitern, die sich widersprechen — und der Widerspruch ist der Befund.**
Die neuronale Leiter (README §8, neu vermessen) und die klassische Leiter sind jetzt über
denselben leaderboard-verifizierten Scorer und denselben Resampling-Plan gerechnet. Sie sind
sich einig, wo es zählt, und uneinig an genau einer Stelle:

| Schritt | 9-Voter-Ensemble | TF-IDF + LogReg | einig? |
|---|---|---|---|
| **+ Level 2** (Titel, Description, Disclosure-Flag) | **+0.074** [+0.024, +0.106] | **−0.018** [−0.085, +0.030] | **nein** |
| + Level 3 (Kanalname) | +0.005 [−0.011, +0.019] | +0.014 [+0.004, +0.031] | ja: ≤ 0.03 |
| + Level 4 (Produktseite), ST1 | +0.033 [+0.012, +0.070] | +0.066 [−0.012, +0.176] | ja |
| + Level 4, ST2 | +0.061 [+0.010, +0.106] | +0.073 [+0.008, +0.138] | ja |
| + Level 4, **ST3** | **0.000** (exakt) | **−0.062** [−0.187, −0.003] | ja: hilft nicht |

Daraus wird ein Satz, den ein Ein-System-Paper nicht sagen kann: **Was ein Datenlevel wert ist,
ist eine Eigenschaft der Modellklasse, nicht der Daten.** Der Wortsack wird von der langen,
thematisch verrauschten Description verdünnt; das feingetunte LLM zieht Titel und
Paid-Promotion-Flag heraus. Das Intervall der klassischen L2-Messung schließt den Gewinn des
Ensembles (+0.074) aus — es ist kein Rauschunterschied.

Und es hat eine unmittelbare Konsequenz für genau die Leserschaft, auf die der Task zielt: Eine
Behörde, der man „hol immer die Video-Metadaten" empfiehlt, befolgt einen Rat, der für ein
feingetuntes LLM richtig und für den billigen linearen Monitor falsch ist — und der billige
lineare Monitor ist das, was im Plattform-Maßstab überhaupt läuft.

**② Der Abstand zum LLM ist aufgabenabhängig, nicht global.**

| dev | mean | ST1 | ST2 | ST3 |
|---|---|---|---|---|
| Qwen3-4B, LoRA-feingetunt, L1-4 | 0.7121 | 0.8101 | 0.7400 | 0.5862 |
| **TF-IDF + LogReg** (116 s CPU) | 0.6657 | **0.8038** | 0.6787 | 0.5147 |
| Abstand | 0.046 | **0.006** | 0.061 | 0.072 |

Auf ST1 — „was wird hier verkauft" — ist ein Wortsack für zwei Minuten Laptop-CPU praktisch
ebenbürtig. Auf ST3 — „ist diese Kommunikation regelkonform" — nicht. Das ist die
ökonomisch relevante Zerlegung, und sie steht in keinem Mittelwert.

**③ Die Fehlerstruktur erklärt, warum.** ST3 pro Flag (dev, klassisch):

| lexikalisch getragen | F1 | | pragmatisch getragen | F1 |
|---|---|---|---|---|
| `misleading_claim` | 0.734 | | `inadequate_disclosure` | 0.360 |
| `undisclosed_advertising` | 0.637 | | `direct_exhortation` | 0.348 |

`inadequate_disclosure` heißt nicht „Wörter fehlen", sondern „die Offenlegung war da, aber zu
spät, an der falschen Stelle oder zu unauffällig". Ein Bag-of-Words sieht bei adäquater und
inadäquater Offenlegung dieselben Wörter. `direct_exhortation` verlangt laut Taxonomie
Ansprache **an das Kind**, Handlungsaufforderung **und** Druck — der Wortsack sieht `go get it`
und weiß nicht, wem es gilt. **Der gesamte ST3-Abstand zum generativen Modell besteht aus
Pragmatik**, und auf `direct_exhortation` allein sind es +0.16.

Das ist zugleich die Brücke zum Benchmark-Abschnitt: auf 16 kontrafaktischen Minimalpaaren, bei
denen fünf gelöschte Wörter das Gold-Label kippen, lag das klassische Modell **16-mal falsch**.
Es hat gelernt, wie Gaming-Sponsoring klingt, nicht ob Druck auf ein Kind ausgeübt wird.

**④ Reproduzierbarkeit als Messinstrument.** `random_state=0`, deterministisch, jedes Mal exakt
derselbe Wert. Dieselbe Qwen3-4B-Konfiguration streut über sieben Seeds von 0.5243 bis 0.6094.
Das ist der Grund, warum die Level-Leiter überhaupt aus dieser Pipeline stammt: Kein
GPU-System hätte vier Level × drei Subtasks in vertretbarer Zeit **varianzfrei** ausgemessen.
Ein Nebeneffekt, der ins Limitations-Kapitel gehört: Wer Level-Effekte an einem Seed misst,
misst Seeds.

---

## 2 · Wohin es im Manuskript geht

Kein eigenes Großkapitel — die klassische Pipeline trägt an **vier** Stellen, und das ist
stärker als ein Block:

| § | Was dort steht | Umfang |
|---|---|---|
| **3.3 Second system: a linear baseline** | Die Pipeline in einem Absatz + Abbildung; `view` → TF-IDF → LogReg, GroupKFold nach `channelID`, Schwellen auf gruppiertem OOF | ½ Seite |
| **5 What each data level buys** | **beide** Leitern nebeneinander, gepaarte Bootstrap-Intervalle; die Konsequenz aus ① als Abschnittsthese | +⅓ Seite gegenüber der Ein-Leiter-Fassung |
| **7 What the benchmark measures** | die Flag-Zerlegung aus ③ als Beleg, dass die Grenze zwischen Lexik und Pragmatik verläuft; Minimalpaare | ⅓ Seite |
| **8 Cost** | die klassische Zeile in die Kostentabelle: 116 CPU-Sekunden für Training **und** Inferenz gegen 25.8 A100-Stunden Inferenz des Ensembles | 2 Zeilen |
| Anhang | Hyperparameter mit Begründung, Handfeatures, Negativbefunde (Bäume, eingefrorene Embeddings) | 1 Seite Anhang |

**Der Hybrid (LLM-Judges) gehört nicht in denselben Abschnitt.** Er ist ein eigener,
methodisch anderer Befund — sechs binäre Few-Shot-Judges sind **leckfrei per Konstruktion**
(feste Funktion der Eingabe, nie Trainingslabels gesehen), anders als jedes Stacking-Feature,
das wir verwerfen mussten. Er gehört als Absatz in §6 („warum dev nicht auswählen darf"), wo
das Leck-Argument steht: ST3 0.5147 → 0.5625, der Abstand zum feingetunten LoRA-System
schrumpft von 0.072 auf 0.024, bei einmalig ~40 min GPU. Dazu das Negativergebnis, dass
**Thinking**-Judges auf kurzen Binärfragen einbrechen (j_hfss 0.476 → 0.032, 160/504 ohne
parsebare Antwort).

---

## 3 · Was dabei nicht passieren darf

- **Es gibt keinen Testwert für die klassische Pipeline.** Alle Zahlen sind dev oder gruppiertes
  OOF; die Evaluationsphase ist vorbei, die Testlabels bleiben verborgen. Jede Zeile im Paper
  muss ihren Messplatz tragen. Insbesondere darf `0.6657` **nie** neben `0.7079` (test) stehen,
  ohne dass die Spaltenüberschrift den Unterschied macht — dev überschätzt in dieser Aufgabe
  gemessen um ~0.10.
- **Der Vergleich mit dem LoRA-Qwen3-4B ist ein dev-gegen-dev-Vergleich** derselben Arbeitslinie,
  nicht ein Vergleich mit dem eingereichten Ensemble. Sauber beschriften.
- **Die klassische Leiter ist auswahlfrei, die neuronale nicht** — pro Level genau ein
  deterministisches System, Schwellen aus dem gruppierten OOF, dev nur abgelesen. Das ist ein
  Vorteil und sollte als solcher genannt werden; es ist zugleich der Grund, warum die beiden
  Leitern überhaupt vergleichbar sind, nachdem die neuronale auf den auswahlfreien Schätzer
  umgestellt wurde (`LADDER_REMEASURED.md`).
- **`insufficient_context` (n=7) und `hfss_food_marketing` (n=5)** dürfen nicht als Ergebnisse
  zitiert werden, ohne dass n danebensteht.

---

## 4 · Textentwurf (englisch, einsetzbar)

### 3.3 A linear system, for contrast and for measurement

Alongside the ensemble we built a deliberately plain system: one string per instance, TF-IDF,
one-vs-rest logistic regression. The instance is serialised with its field names left in the
text, so that a categorical field such as YouTube's paid-promotion flag becomes the single
token `OFFICIAL_DISCLOSURE_true` and the vectoriser can weight it like any other word. Features
range from 33k (transcript only) to 119k (all four levels) and the matrix is 0.7 % dense.
`min_df=3` is a leak guard rather than a size control: with 632 training channels, a term
appearing in one or two documents is almost certainly a creator name or a discount code, and
the official splits are channel-disjoint. Class weights are inverse-frequency, which is not
optional under a macro-F1 that gives a flag with five development instances the same weight as
one with 260. All probabilities are out-of-fold under `GroupKFold` over `channelID`, and every
threshold is tuned on those out-of-fold probabilities; the development set is only ever read.

Training and inference together take **116 seconds on a laptop CPU** and are deterministic. The
same configuration returns the same number every time, whereas a LoRA-tuned Qwen3-4B on this
task ranges from 0.5243 to 0.6094 across seven seeds. That property is why the level ablation
below comes from this system: it is the only one of ours that can be run at every level of
every subtask without the result being a draw from a seed lottery.

The system reaches a development mean of 0.6657 (ST1 0.8038, ST2 0.6787, ST3 0.5147), against
0.093 for the official majority baseline. The comparison that matters is not the mean but its
decomposition: against a LoRA-tuned Qwen3-4B (0.7121 / 0.8101 / 0.7400 / 0.5862) the linear
system is **0.006 behind on ST1 and 0.072 behind on ST3**. Where the question is *what is being
sold*, vocabulary is enough. Where it is *whether this communication is compliant*, it is not.

The per-flag breakdown locates the boundary precisely. Flags carried by word choice work —
`misleading_claim` 0.734, `undisclosed_advertising` 0.637. Flags carried by an act in context do
not — `inadequate_disclosure` 0.360, `direct_exhortation` 0.348. `inadequate_disclosure` does not
mean that words are missing; it means the disclosure was present but late, misplaced or too
inconspicuous, and a bag of words sees the same words either way. `direct_exhortation` requires,
by the task's own taxonomy, address to the child, a call to act, and pressure; the model sees
`go get it` and cannot tell who is being addressed. Almost the entire ST3 gap to the generative
model is pragmatics, and on `direct_exhortation` alone it is 0.16.

### 5 What each data level buys *(Ergänzung zur neuen Leiter)*

Running the same ladder through the linear system costs minutes rather than GPU-days, and it
does not agree with the ensemble. Both ladders are scored with the same leaderboard-verified
implementation and bootstrapped the same way — 2,000 paired resamples of the 154 development
channels.

| Step | nine-voter ensemble | TF-IDF + logistic regression |
|---|---|---|
| + Level 2 (title, description, disclosure flag) | **+0.074** [+0.024, +0.106] | **−0.018** [−0.085, +0.030] |
| + Level 3 (channel name) | +0.005 [−0.011, +0.019] | +0.014 [+0.004, +0.031] |
| + Level 4 (product page), ST1 | +0.033 [+0.012, +0.070] | +0.066 [−0.012, +0.176] |
| + Level 4, ST2 | +0.061 [+0.010, +0.106] | +0.073 [+0.008, +0.138] |
| + Level 4, ST3 | 0.000 (exactly) | **−0.062** [−0.187, −0.003] |

Three of the four steps agree, and one does not. Level 3 buys at most 0.03 in either model
class. Level 4 pays on ST1 and ST2 in both, and helps ST3 in neither — for the ensemble its ST3
delta is exactly zero, because no Level-4 voter reaches the top of the ST3 cross-validation
ranking at all, and for the linear system it is significantly negative: the product page
describes the product, while compliance is a property of the communication, so its vocabulary
enters as noise.

Level 2 is where the two systems part. It is the ensemble's largest single gain and the linear
system's only loss, and the linear system's interval excludes the ensemble's gain. The
description is long and topically noisy; a bag of words is diluted by it, while a fine-tuned
decoder extracts the title and the paid-promotion flag out of it. The disclosure flag is
available to both — the linear system encodes it as an explicit token — so this is not a
question of access but of the ability to isolate a short signal inside a long field.

**What a data level is worth is therefore a property of the model class, not of the data.** For
a regulator costing out a crawl this is the operative finding, and it cuts against the advice
either system would give on its own: fetch video metadata if you can afford a fine-tuned
decoder per segment, skip it if your monitor has to be a linear model at platform scale; skip
channel context in both cases; fetch product pages only when commercial type and category
matter, never for the compliance flags.

---

## 5 · Reproduktion

```bash
.venv/bin/python scripts/run_best.py                       # klassischer Endstand, 116 s
.venv/bin/python scripts/run_classical.py                  # Level-Ablation, vier Läufe
.venv/bin/python scripts/ladder_bootstrap_classical.py      # Intervalle, 2000 Ziehungen
```

Rohdaten: `results/classical/` (Vorhersagen je Level), `results/ladder/boot_classical.json`
(Intervalle), `results/best4/scores.json` (Hybrid-Stand). Volle Herleitung mit allen
Ablationen: `PIPELINE_KLASSISCH.md`.
