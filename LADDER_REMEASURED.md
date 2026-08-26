# Level-Leiter, neu vermessen (23.08.2026)

Antwort auf den Caveat in README §8 („the ladder was measured before the retraining in §9 …
Re-running it is the first thing we will add here") und auf die drei Stellen, an denen ein
NLLP-Reviewer die Leiter angreifen würde.

**Kurzfassung:** Die Ordnung der Leiter hält, zwei der drei Sprünge reproduzieren fast auf
die dritte Stelle, der L2-Sprung schrumpft um ein Drittel. Neu ist, dass die Aussagen jetzt
Konfidenzintervalle haben — inklusive der wichtigsten: **Level 3 ist nicht nur „inside
noise", sondern auf ±0.02 eingegrenzt null.**

---

## 1 · Was an der alten Leiter angreifbar war

| # | Problem | Beleg |
|---|---|---|
| **A** | **Die vier Sprossen stammen aus zwei verschiedenen Verfahren.** L1/L12/L123 kommen aus `search_9v.py --allow-levels`; die L1234-Zeile (.7675 / .8459 / .7795 / .6770) ist die **Dev-Leaderboard-Submission 873826**, nicht der zugehörige Suchlauf. Der like-for-like-Suchlauf vom 02.08. steht bei **.7320** (`analysis/9v_search.json`). | `system_dev_official` in allen `analysis/9v_search*.json` durchsucht — .7675 kommt in keinem vor |
| **B** | **Jede Sprosse ist ein Maximum über fünf auf dev gescorte Trios.** `search_9v.py` sortiert `combos_dev` nach `dev` und nimmt `rows[0]`. Das ist Auswahl auf der Menge, auf der berichtet wird — genau die Kategorie „auf dev ausgewählt" aus unserer BEFUNDE §0, und es widerspricht der eigenen Regel in `CLAUDE.md` („Kein dev in der Auswahl"). §8 beschreibt das Verfahren als reine CV-Auswahl. | `search_9v.py:409` `rows.sort(key=lambda r: -r["dev"])` |
| **C** | **Kein Streuungsmaß.** Ein Punkt pro Sprosse. §9 setzt die Rauschgrenze auf dev selbst bei ~0.03 an — damit steht der L4-Sprung (+0.033) formal auf der Kippe. | README §8/§9 |

Die alte L1234-Zeile gegen L123 gerechnet vergleicht also ein Leaderboard-optimiertes System
gegen ein sprossenbeschränktes. Mit dem like-for-like-Wert (.7320) wäre Δ(L4) = **−0.003**
gewesen — die Konklusion „Level 4 pays" hing an dieser Inkonsistenz. Die Neumessung unten
rettet sie, aber aus einem anderen Grund als dem ursprünglich berichteten.

---

## 2 · Was neu gemessen wurde

Vier Läufe von `scripts/analysis/search_9v.py` **unverändert**, ein identisches Verfahren pro
Sprosse, auf dem heutigen Bank-Stand (Full-Text-Voter enthalten):

```
--allow-levels L1 | L1 L12 | L1 L12 L123 | L1 L12 L123 L1234      --dev-all 200
```

Verfügbare Voter mit 5/5 Folds: 86 / 171 / 255 / 315. Metrik vorher gegen das Leaderboard
verifiziert (`verify_metric.py`, Δ 0.0000).

Drei Schätzer auf denselben Läufen, um den Auswahleffekt sichtbar zu machen:

| Schätzer | Auswahl | Charakter |
|---|---|---|
| **dev-argmax** | bestes von 200 Trios **auf dev** | wie im Report — nach oben verzerrt |
| **oof-argmax** | bestes Trio **auf CV5** | ehrlich, aber ein einziger Zug aus der Transfer-Lotterie |
| **Top-50-Mittel** | Mittel der dev-Scores der **50 CV-besten** Trios | auswahlfrei — der Wert hängt nicht daran, welches Trio die dev-Lotterie gewinnt |

Konfidenzintervalle: **Cluster-Bootstrap über die 154 Kanäle** (nicht über Instanzen — dev ist
kanaldisjunkt, Instanzen desselben Kanals sind korreliert), 2000 Ziehungen, **gepaart**: dieselbe
Ziehung für alle vier Sprossen, damit die Deltas ihre echte Streuung bekommen und nicht die
Überlappung zweier Rand-CIs.

Code: `scripts/ladder_bootstrap.py`, `scripts/ladder_bootstrap_topk.py` (im Arbeits-Repo),
Rohdaten `results/ladder/`.

---

## 3 · Der Auswahleffekt, quantifiziert

Derselbe Lauf, nur anders ausgewertet (mean macro-F1 auf dev):

| Sprosse | dev-argmax | oof-argmax | Top-50-Mittel | Aufschlag durch dev-Auswahl |
|---|---:|---:|---:|---:|
| L1 | 0.6597 | 0.6317 | 0.6156 | +0.044 |
| ≤ L12 | 0.7415 | 0.7178 | 0.6899 | +0.052 |
| ≤ L123 | 0.7396 | 0.6748 | 0.6946 | +0.045 |
| ≤ L1234 | 0.7772 | 0.6998 | 0.7258 | +0.051 |

**Ein Maximum über 200 Kandidaten auf 504 dev-Instanzen kauft rund +0.05, ohne dass ein
System besser wird.** Der Aufschlag ist über alle vier Sprossen fast konstant — deshalb
überlebt die *Form* der Leiter die Verzerrung, auch wenn ihr *Niveau* es nicht tut. Das ist
genau die Größenordnung, die wir in BEFUNDE §0 an anderen Verfahren gemessen haben, und ein
belegbarer Satz fürs Paper.

Der oof-argmax-Schätzer ist nicht monoton (L123 fällt um 0.043, weil dort ein ST3-Trio
gewinnt, das auf dev einbricht: .6418 → .5424). Ein einzelnes CV-bestes Trio ist auf dieser
Datenmenge keine stabile Größe — das ist der Grund, warum das Top-50-Mittel der richtige
Schätzer für eine Level-Frage ist.

---

## 4 · Die neue Leiter

Top-50-Mittel, Kanal-Bootstrap, 95 %-Perzentil-Intervalle:

| System | mean | ST1 | ST2 | ST3 |
|---|---|---|---|---|
| L1 — transcript only | **0.6156** [0.566, 0.642] | 0.6797 | 0.6380 | 0.5290 |
| ≤ L12 — + video context | **0.6899** [0.620, 0.722] | 0.7523 | 0.7014 | 0.6160 |
| ≤ L123 — + channel | **0.6946** [0.618, 0.731] | 0.7812 | 0.6964 | 0.6062 |
| ≤ L1234 — + product page | **0.7258** [0.649, 0.762] | 0.8141 | 0.7572 | 0.6062 |

Gepaarte Deltas — das ist die Zeile, auf die es ankommt:

| Schritt | Δ mean [95 %] | P(Δ>0) | alt (§8) | Urteil |
|---|---|---:|---:|---|
| **+ Level 2** | **+0.074** [+0.024, +0.106] | 1.00 | +0.119 | gesichert, aber ein Drittel kleiner |
| **+ Level 3** | **+0.005** [−0.011, +0.019] | 0.72 | +0.006 | **null, und zwar eng** |
| **+ Level 4** | **+0.031** [+0.013, +0.050] | 1.00 | +0.033 | gesichert |

Pro Subtask (Δ, gepaart):

| Schritt | ST1 | ST2 | ST3 |
|---|---|---|---|
| + L2 | +0.073 [+0.003, +0.114] | +0.063 [+0.030, +0.098] | +0.087 [−0.017, +0.164] |
| + L3 | +0.029 [−0.005, +0.064] | −0.005 [−0.024, +0.010] | −0.010 [−0.034, +0.017] |
| + L4 | +0.033 [+0.012, +0.070] | +0.061 [+0.010, +0.106] | **0.000** (exakt) |

Vier Befunde:

1. **Level 2 bleibt der Sprung**, fällt aber von +0.119 auf +0.074. Der Rest steckte in der
   Truncation: L1 gewinnt durch das Full-Text-Retraining am meisten (+0.049 gegen +0.010 bei
   L1234). **Der Caveat in §8 hatte damit recht** — L1 litt am stärksten unter dem Cap.
2. **Level 3 ist auf ±0.02 eingegrenzt null.** Das ist stärker als „inside noise": Es ist eine
   Obergrenze. Für eine Behörde, die Crawl-Kosten abwägt, ist das die belastbarste Aussage der
   ganzen Leiter.
3. **Level 4 hält**, +0.031 mit p = 1.00, und zwar auf ST1 **und** ST2 — die Formulierung in §8
   stimmt unverändert.
4. **ST3 sättigt bei L12**, und der L4-Schritt ist dort **exakt** null, weil in den Top-50 der
   ST3-CV-Rangliste kein einziger L1234-Voter auftaucht. Das ist keine Rundung, sondern
   dieselbe Trio-Menge.

**Auflösungsvermögen dieses Messplatzes** (Nebenprodukt, gehört ins Paper): Für ein *einzelnes*
Trio beträgt das kleinste per gepaartem Bootstrap unterscheidbare Δ auf dev **0.044** (mean),
0.080 (ST1), 0.046 (ST2), 0.066 (ST3). Über 50 Trios gemittelt schrumpft das Δ-Intervall auf
**±0.015** — der Grund, warum die Level-Frage überhaupt beantwortbar ist, obwohl einzelne
Systemvergleiche auf dev es nicht sind.

---

## 5 · Fertiger Ersatztext für README §8

> ## 8 · What each data level buys
>
> Four cumulative access levels, ordered by collection cost. **The grid was trained at every
> level**, so the ladder compares like with like. Per rung we take the fifty highest-ranked
> nine-voter systems by three-best-fold cross-validation — restricted to voters reading no
> level above the cap — and report the **mean of their development scores**. Averaging instead
> of taking the cross-validation argmax matters: on 504 development instances a single trio is
> a draw from a lottery, and picking the best of two hundred on the development set itself buys
> about +0.05 without any system getting better.
>
> Confidence intervals are a paired cluster bootstrap over the 154 development channels
> (2,000 draws, the same resample applied to all four rungs).
>
> | System | mean | ST1 | ST2 | ST3 | Δ mean [95 %] |
> |---|---|---|---|---|---|
> | L1 — transcript only | 0.6156 | 0.6797 | 0.6380 | 0.5290 | — |
> | ≤ L12 — + video context | 0.6899 | 0.7523 | 0.7014 | 0.6160 | **+0.074** [+0.024, +0.106] |
> | ≤ L123 — + channel | 0.6946 | 0.7812 | 0.6964 | 0.6062 | +0.005 [−0.011, +0.019] |
> | ≤ L1234 — + product page | **0.7258** | 0.8141 | 0.7572 | 0.6062 | **+0.031** [+0.013, +0.050] |
>
> Against the median added tokens (L2 ≈ 290, L3 ≈ 7, L4 ≈ 375):
>
> - **Level 2 is the whole game.** Title, description and the platform's paid-promotion flag
>   buy +0.074 for about 290 tokens, and the interval excludes zero on every subtask but ST3.
> - **Level 3 is free and worthless — and we can now bound it.** Seven tokens, +0.005, with a
>   95 % interval of ±0.02. This is not "too small to see"; it is small.
> - **Level 4 pays, and only on ST1 and ST2.** +0.031 overall, +0.033 on ST1 and +0.061 on ST2.
>   **ST3 is saturated at L12**: its Level-4 delta is exactly zero, because no Level-4 voter
>   enters the top fifty of the ST3 cross-validation ranking at all.
>
> For an authority weighing crawl cost: fetch video metadata always, skip channel context,
> fetch product pages only if commercial type and category matter.
>
> *An earlier version of this ladder, measured before the retraining in §9, reported
> +0.119 / +0.006 / +0.033. The Level-3 and Level-4 steps replicate; the Level-2 step was
> inflated by input truncation, which cost the transcript-only rung the most (+0.049 from
> full-text retraining, against +0.010 at L1234).*

---

## 6 · Die anderen beiden Reviewer-Punkte

**Der Truncation-Caveat war richtig, ist aber falsch begründet.** Der Satz „every rung sits on
capped inputs and L1 suffers most" liest sich, als sei die Produktseiten-Truncation (16.9 %)
der Grund — die trifft aber L4, nicht L1. Der gemessene Grund ist ein anderer: das Transkript
ist das längste Einzelfeld, das Cap schneidet dort am meisten Substanz weg, und bei L1 gibt es
kein anderes Feld, das den Verlust auffängt. Vorschlag: Caveat durch die Kursivzeile oben
ersetzen, die den Effekt beziffert statt ihn zu behaupten.

**§8 gegen §9.** Solange §8 keine Intervalle hatte, stand der +0.033-Sprung im Widerspruch zur
selbst gesetzten Rauschgrenze von 0.03 in §9. Mit dem gepaarten Bootstrap löst sich der
Widerspruch auf, und zwar sauber: die 0.03 aus §9 gelten für **unabhängige Systemvergleiche**
(Split-Half-Korrelation über Konfigurationen), das gepaarte Δ derselben Instanzen ist ein
anderer und viel präziserer Schätzer. Der Satz gehört ins Paper, weil er erklärt, warum wir
auf demselben dev nicht selektieren, aber sehr wohl ablatieren dürfen.

---

## 7 · Grenzen dieser Messung

- Gerechnet auf dem **lokal gespiegelten Bank-Stand** (331 Voter mit 5/5 Folds in `val_bank`).
  README §8 nennt 170–174 vollständige Konfigurationen *pro Level*; der Spiegel deckt das nicht
  ab. Vor der Einreichung auf dem Cluster gegen den vollen Bestand nachrechnen — die Skripte
  laufen unverändert dort.
- Weiter eine **dev-Messung**. Sie beantwortet „was bringt ein Level dem Auswahlverfahren", nicht
  „was bringt es auf test". Für test gibt es pro Level keine Submission, also bleibt es dabei.
- Der Bootstrap resampelt Kanäle, nicht Label-Verteilungen. Die Instabilität, die aus *welche
  seltenen Klassen zufällig im Referenzsatz stehen* entsteht (BEFUNDE §4b), ist damit **nicht**
  abgedeckt und bleibt der größere Unsicherheitsposten.

## 8 · Reproduktion

```bash
cd _kollege_steigerwaldph
for L in "L1" "L1 L12" "L1 L12 L123" "L1 L12 L123 L1234"; do
  python scripts/analysis/search_9v.py --allow-levels $L --dev-all 200 \
    --out ../results/ladder/rung_$(echo $L | tr -d ' ' | sed 's/.*\(L[0-9]*\)$/\1/').json
done
python ../scripts/ladder_bootstrap_topk.py ../results/ladder --topk 50 --draws 2000
python ../scripts/ladder_bootstrap.py     ../results/ladder --select dev
python ../scripts/ladder_bootstrap.py     ../results/ladder --select oof
```
