# Merge-Vorschlag: aus zwei Arbeitslinien ein Systempaper

Stand 23.08.2026. Adressiert an den Stand von `README.md` (Commit `c19ed09`) und an
`BEFUNDE.md` aus dem Arbeits-Repo der zweiten Linie.

---

## 0 · Die Entscheidung, die vor allem anderen steht

Es gibt zwei Systeme, zwei Codabench-Konten und zwei Ergebnisreihen auf demselben verborgenen
Testsatz:

| | Architektur | test mean | ST1 | ST2 | ST3 |
|---|---|---:|---:|---:|---:|
| **broxy** (README) | 9-Voter-Mehrheit über Scope × Methode × Backbone, CV5 | **.7079** | .6464 | .8243 | .6530 |
| **zweite Linie** (BEFUNDE §4c) | Seed-Voting über generative Modelle + klassische Pipeline | .6699 | .6581 | .7364 | .6153 |

Daraus folgen zwei mögliche Rahmen:

| | Rahmen | Was das Paper behauptet |
|---|---|---|
| **A** | Ein System (broxy), die zweite Linie liefert Analyse und Negativbefunde | „So haben wir den Task gelöst, und so haben wir gemessen, ob das stimmt." |
| **B** | Zwei unabhängig gebaute Systeme, der Vergleich ist selbst Gegenstand | „Zwei Architekturen, dieselbe Aufgabe — was übertragbar ist und was nicht." |

**Empfehlung: B, mit A als Rückfallposition.** Zwei Befunde tragen das, und keiner von beiden
wäre aus einer Linie allein entstanden:

- **Das naive Zusammenlegen beider Voter-Pools verschlechtert das Ergebnis** — elf mittelmäßige
  Stimmen überstimmen eine starke, ST3 fiel von .6770 auf .5943 (BEFUNDE §12).
- **Die beiden Level-Leitern widersprechen sich an genau einer Sprosse**, und der Widerspruch
  ist erklärbar: Level 2 ist der größte Gewinn des Ensembles (+0.074) und der einzige Verlust
  des linearen Modells (−0.018 [−0.085, +0.030] — das Intervall schließt den Ensemble-Gewinn
  aus). Damit ist der Wert eines Datenlevels
  keine Eigenschaft der Daten, sondern der Modellklasse — die direkteste Antwort auf die
  Forschungsfrage des Tasks, die dieses Paper geben kann (`CLASSICAL_SECTION.md`).

Rahmen B kostet etwa eine Seite mehr und verlangt, dass die zweite Linie knapp beschrieben wird
(nicht symmetrisch ausgebaut).

Was Rahmen B **nicht** heißt: zwei Ergebnistabellen nebeneinanderzustellen und den Leser
wählen zu lassen. Das eingereichte System ist broxy; die zweite Linie erscheint als
Kontrastarm und als Quelle der Diagnostik.

> **Offen und nur von euch zu klären:** ob beide Konten als ein Team-Auftritt im Paper
> erscheinen dürfen (Codabench-Regel „ein Konto pro Team") und wie die Autorenliste aussieht.
> Das entscheidet mit über den Rahmen und sollte vor dem ersten Absatz geklärt sein.

---

## 1 · Zielformat

- NLLP @ EMNLP 2026, ACL-Vorlage. **Seitenlimit im CfP nachschlagen** — Systempapers liegen
  dort üblicherweise bei 4–8 Seiten plus Referenzen und Anhang. Die Gliederung unten ist auf
  **8 Seiten** gerechnet; bei 4 Seiten fällt alles mit Priorität P3 weg und §6/§7 werden zu je
  einem Absatz.
- Die vier TikZ-Abbildungen liegen als PDF vor (`figures/src/*.pdf`) und sind ohne Neuzeichnen
  einbindbar. Für 8 Seiten passen **zwei** davon in den Fließtext (Vorschlag: `fig-ensemble`,
  `fig-scopes`), die anderen in den Anhang; `voter-grid.png` ist Anhang.
- **`paper/main.tex` steht und ist ausgeschrieben** (8 Seiten, `make` im Ordner `paper/`).
  Die Gliederung unten ist dort umgesetzt; abweichend davon sind §3.2 (generativer
  Kontrastarm) und der Anhang bewusst nicht enthalten — siehe die Notiz am Ende.

---

## 2 · Vorgeschlagene Gliederung

| § | Inhalt | Quelle | Prio |
|---|---|---|---|
| 1 | **Einleitung.** Aufgabe, die Design-Frage des Tasks (*was bringt jedes Datenlevel?*), drei Beiträge: (i) das Ensemble, (ii) die Level-Leiter mit Intervallen, (iii) was der Benchmark tatsächlich misst | neu | P1 |
| 2 | **Aufgabe und Daten.** 3.360 Instanzen, kanaldisjunkt, vier Level; Metrik = macro-F1 über die **vorkommenden** Klassen, und warum daraus alles folgt | README §Task + `DATA.md` + BEFUNDE §1 | P1 |
| 3 | **System.** Scope (G/S/MCS), Methoden-Spalten, CV5 → Branch → neun Stimmen, Voting-Regeln inkl. Taxonomie-Zwang | README §1–§5, Abb. `fig-scopes`, `fig-ensemble` | P1 |
| 3.2 | **Kontrastarm** (nur Rahmen B): generatives Seed-Voting, 15 Voter | BEFUNDE §2 | P2 |
| 3.3 | **Der lineare Arm.** TF-IDF + LogReg, 116 CPU-Sekunden, deterministisch; ST1 auf 0.006 an ein feingetuntes LLM heran, ST3 0.072 dahinter; Lexik-gegen-Pragmatik-Zerlegung | `CLASSICAL_SECTION.md`, `PIPELINE_KLASSISCH.md` | **P1** |
| 4 | **Ergebnisse.** fünf Submissions, Testtabelle, Rang; die Komposition in Sub 5 offenlegen | README §6 | P1 |
| 5 | **Was jedes Level kauft.** **zwei** Leitern nebeneinander, gepaarte Bootstrap-Intervalle, gleicher Scorer; die Modellklasse entscheidet mit, was ein Level wert ist | `LADDER_REMEASURED.md` + `CLASSICAL_SECTION.md` §1① | **P1** |
| 6 | **Warum dev nicht auswählen darf.** Split-Half r = .06/.03/.37; Auswahl auf dev kauft +0.05 ohne Systemgewinn; Stacking-Leck 0.8299 → 0.5074; leckfreie Few-Shot-Judges als Gegenbeispiel | BEFUNDE §0 + `LADDER_REMEASURED.md` §3 + `PIPELINE_KLASSISCH.md` §11 | **P1** |
| 7 | **Was der Benchmark misst.** regelgenerierte Labels, inkonsistente HFSS-Klasse, Taxonomie-Beispiel kommt nicht vor, kontrafaktische Minimalpaare (16/16 falsch) | BEFUNDE §9 + `CLASSICAL_SECTION.md` §1③ | **P2** |
| 8 | **Kosten.** s/Segment und GPU-h je Submission, gemessen; dazu die lineare Zeile (116 CPU-s für Training **und** Inferenz) | README §7 + `CLASSICAL_SECTION.md` | P2 |
| 9 | **Negativbefunde.** Truncation-Bug, Augmentation = 0, OPRO-Decke, mehr Daten ≠ besser, `other` | README §9 + BEFUNDE §4b/§10 | P1 |
| 10 | **Limitationen und Ethik** | README §10 + `DATA.md` | P1 |
| A | **Anhang.** Namenskonvention, Voter-Listen je Submission, restliche Abbildungen, Voter-Grid | README §3, §6-Tabellen | P3 |

Der rote Faden, den diese Gliederung trägt: **Ein Ensemble ist nur so gut wie das Verfahren,
das es auswählt — und auf 504 Instanzen ist dieses Verfahren die eigentliche Fehlerquelle.**
§5, §6 und §9 sagen dasselbe aus drei Richtungen; §7 sagt, dass auch das Gold-Label eine
Fehlerquelle ist.

---

## 3 · Was aus BEFUNDE dazukommt (priorisiert)

**P1 — ohne diese Punkte fehlt dem Paper der Analyseteil**

1. **Auswahl-Overfitting, beziffert** (§0). Stacker über 50 Merkmale: 0.8299 gefittet gegen
   0.5074 ehrlich, Lücke **0.322**; Meta-Ensemble 18 Systeme 0.7380 → 0.6854. Dazu die
   Split-Half-Reliabilität von dev (r = 0.06 / 0.03 / 0.37), die der README bereits in §9
   zitiert — die Herleitung steht bei uns.
2. **Die Metrik-Arithmetik** (§1, §4b). Macro-F1 über die **in der Referenz vorkommenden**
   Klassen, exakt rekonstruiert (Baseline auf drei Nachkommastellen). Daraus: eine Klasse mit
   5 Instanzen ist 12.5 % des ST3-Scores wert, Accuracy-Optimierung ist aktiv schädlich.
3. **Der dev→test-Einbruch und seine Zerlegung** (§4b). mean −0.108, fast vollständig in ST1;
   ausgeschlossen per adversarial validation (AUC 0.455 / 0.522 / 0.607 — Eingaben
   ununterscheidbar) und per Importance Sampling auf den veränderten Disclosure-Mix
   (0.7749 ± 0.019, unverändert). Der Einbruch ist **Metrik-, nicht Verteilungseffekt**.
4. **Voting unterdrückt seltene Klassen** (§4b). Einzelne ST1-Seeds sagen `none` 3–9-mal voraus
   (Mittel 5.2), die Plurality über zehn Seeds nur 4-mal. Ein Recall-Defizit, das die
   Aggregation selbst erzeugt — direkt relevant für ein Paper, dessen System eine Mehrheit ist,
   und die mechanistische Erklärung für die ST1-Schwäche in README §9.
5. **Das kontrollierte A/B auf dem verborgenen Testsatz** (§4c). Zwei geflippte Instanzen,
   ST2/ST3 bitgenau gleich, ΔST1 = +0.0143 — daraus folgt zwingend, dass genau einer der beiden
   Flips richtig war. Sauberer kann man auf einem verborgenen Testsatz nicht messen.

**P2 — starke Abschnitte, fallen bei 4 Seiten weg**

6. **Was der Benchmark misst** (§9): `official_disclosure=true` und `undisclosed_advertising`
   treten in 1.565 Fällen **ohne eine einzige Ausnahme** nie gemeinsam auf (als Regel F1 0.772
   gegen 0.626 des trainierten Modells); `hfss_food_marketing` ist domänenintern inkonsistent
   (gfuel.com 9× geflaggt / 22× nicht bei identischem Produkt); das wörtliche Taxonomie-Beispiel
   „ask your parents" kommt in **keinem** der 304 echten Positiven vor; auf 16 kontrafaktischen
   Minimalpaaren lag das klassische Modell 16-mal falsch. Für ein Legal-NLP-Publikum ist das
   der interessanteste Abschnitt des ganzen Papers: **das Modell lernt, wie Gaming-Sponsoring
   klingt, nicht ob Druck auf ein Kind ausgeübt wird.**
7. **Synthetische Daten** (§10): naive Generierung degeneriert messbar (Paarähnlichkeit 0.221
   gegen 0.087), kontrafaktische Paare lösen die Oberfläche, aber die generierten Positiven
   tragen ihre Exhortation über Wendungen, die in echten Positiven praktisch nicht vorkommen
   („go grab yourself" 35.7 % gegen 0.7 %). Ergänzt README §9 („augmentation did nothing") um
   das *Warum* und berührt InstaSynth (Bertaglia et al., ICWSM 2024) — vom Task-Organisator.

**P3 — Anhang oder Fußnote**

8. Bootstrap-Vorsprungsanalyse (§5), Gate/Modellgröße/Rank-Nullresultate (§6), Fehlerstruktur
   ST3 (§8), Infrastruktur/Kosten der Cluster (§13).

---

## 4 · Was aus dem README gekürzt oder umgebaut wird

| Abschnitt | Vorschlag |
|---|---|
| §1 + §2 (Scope, Methoden) | zu **einem** Methodenabschnitt zusammenziehen; die Methoden-Tabelle bleibt, die Prosa halbiert sich |
| §3 (Namenskonvention) | in den Anhang. Im Fließtext genügt ein Beispielname mit einem Satz |
| §6 (fünf Submissions) | Ergebnistabelle bleibt im Text, die drei Branch-Tabellen mit Fold-Listen wandern in den Anhang. Ein Absatz zur Interpretation ersetzt die fünf Beschreibungen |
| §7 (Kosten) | bleibt, gekürzt. Wenige Systempapers berichten Inferenzkosten — das ist ein Alleinstellungsmerkmal, aber es braucht keine halbe Seite |
| §8 (Level-Leiter) | **ersetzen** durch die neue Fassung (`LADDER_REMEASURED.md` §5) |
| §9 (Negativbefunde) | bleibt als Struktur, wird mit den BEFUNDE-Punkten aufgefüllt; der `other`-Punkt muss vorher entschieden werden (siehe unten) |
| §10 (Ethik) | wandert in Limitations + Ethics Statement, Formulierungen können wörtlich übernommen werden |

---

## 5 · Vier Konflikte, die vor dem Schreiben aufzulösen sind

**① `other` — die beiden Dokumente widersprechen sich direkt.** Blocker, nicht Detail.

- README §9: „the hidden test metric contained the class. Predicting it zero times fixes one of
  five macro-F1 terms at zero."
- BEFUNDE §4c: „**`other` steht NICHT im Referenzsatz.**" Begründung: Team `runner` erreicht auf
  test ST1 **0.7923**. Bei fünf Klassen und F1 = 0 für `other` bleiben 3.9615 auf vier Klassen;
  gehen ~0.95 an die beiden Kopfklassen, müssten `physical_services` und `none` im Mittel
  **1.031** erreichen — über dem Maximum. Also vier Klassen.
- Dieselbe Fehldiagnose stand am 12.08. auch in BEFUNDE §4b und wurde am 17.08. zurückgezogen.
  Die Vermutung liegt nahe, dass §9 sie von dort geerbt hat.
- **Konsequenz:** Stimmt die Widerlegung, ist der ST1-Rückstand kein struktureller Deckel,
  sondern ein echter Rückstand auf zwei seltenen Klassen (`none` ~0.21 gegen ~0.60 bei
  `runner`) — eine ganz andere Geschichte als die im README. Vor dem Schreiben klären, notfalls
  beim Organisator.

**② `0.7675` ist kein Testwert.** Die Zahl ist die **Dev-Phasen**-Leaderboard-Submission (Platz 1
auf dev). Der Testwert ist `.7079`. In BEFUNDE §12 steht sie als „Board-System … Platz 1" ohne
Phasenangabe — genau die Verwechslung, die im Paper tödlich wäre. Regel fürs Manuskript: **jede
Zahl trägt ihren Messplatz** (cv5-oof / dev / test).

**③ Die alte Level-Leiter mischt zwei Auswahlverfahren.** L1/L12/L123 kommen aus
`search_9v --allow-levels`, die L1234-Zeile ist die Dev-Board-Submission. Details und Ersatz:
`LADDER_REMEASURED.md`.

**④ „170–174 vollständige Konfigurationen pro Level" ist lokal nicht verifizierbar.** Der
gespiegelte `val_bank` enthält 331 Voter mit 5/5 Folds insgesamt. Entweder auf dem Cluster
nachzählen oder die Zahl im Paper relativieren.

---

## 6 · Nächste Schritte

| # | Schritt | wer |
|---|---|---|
| 1 | Rahmen A oder B entscheiden; Autorenliste und Team-Auftritt klären | beide |
| 2 | `other`-Frage entscheiden (Konflikt ①) | beide |
| 3 | `main.tex` + ACL-Vorlage + `.bib` anlegen, Abbildungen einbinden, Seitenlimit aus dem CfP eintragen | eine Person, mechanisch |
| 4 | §8 durch die neue Leiter ersetzen; Nachrechnen auf dem Cluster gegen den vollen Bank-Stand | zweite Linie (Skripte liegen vor) |
| 5 | §6 (dev-Reliabilität) und §7 (Benchmark-Befunde) als Rohtext schreiben — beides liegt in BEFUNDE fertig belegt vor, es fehlt nur die englische Fassung | zweite Linie |
| 5b | §3.3 und die Zwei-Leitern-Fassung von §5 einsetzen — englischer Entwurf liegt fertig in `CLASSICAL_SECTION.md` §4 | zweite Linie |
| 6 | README §1–§5 auf Methodenabschnitt eindampfen | broxy |
| 7 | Code-Release (README §10 verspricht ihn): Metrik, Voting, Split-Builder, Selektionsskripte | broxy |

Punkte 3–5 sind unabhängig voneinander und können parallel laufen. Punkt 1 und 2 blockieren
den Einleitungs- und den Negativbefund-Abschnitt, sonst nichts.

---

## 7 · Was beim Ausschreiben weggefallen ist

Das Manuskript ist auf „aus einem Guss, wenig Overhead" geschrieben. Drei Dinge aus der
Gliederung oben stehen deshalb **nicht** drin und lassen sich jederzeit nachrüsten:

- **§3.2, der generative Kontrastarm als eigener Abschnitt.** Der tragende Befund daraus —
  naives Zusammenlegen beider Voter-Pools ließ ST3 von .6770 auf .5943 fallen — steht jetzt
  als zwei Sätze am Ende von §6. Rahmen B ist damit inhaltlich vertreten, ohne ein zweites
  System symmetrisch beschreiben zu müssen.
- **Der Anhang** (Namenskonvention, Voter-Listen je Submission). Für ein Systempaper ist die
  Voter-Liste das einzige, was jemand zur Reproduktion wirklich braucht; sie steht im
  README dieses Repos. Wenn Reviewer sie im Paper wollen, ist es eine Tabelle aus README §6.
- **Drei der vier Abbildungen.** Im Text steht nur `fig-ensemble`. `fig-cv5`, `fig-methods`
  und `fig-scopes` liegen unverändert in `figures/src/`.

Offen bleiben genau zwei Entscheidungen, beide aus §0 und §5: **Autorenschaft/Team-Auftritt**
(im Review-Modus verdeckt, vor der Camera-ready nötig) und die **`other`-Frage**. Für letztere
folgt das Manuskript in §4 der besser belegten Fassung — vier ST1-Klassen im Referenzsatz, die
Unterdrückung hat nichts gekostet, der Rückstand sitzt in `none`. Wenn Philipp bei der Lesart
aus README §9 bleibt, ist das ein Absatz in §4, der neu geschrieben werden muss.
