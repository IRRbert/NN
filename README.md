# NN-Projekt – nn.js + 3 Simulationen (v1.39, 2026-12-12)

Ein allgemeines `nn.js`, das drei Simulationen gemeinsam nutzen. Kein
Irrmeisen-Code, keine alte Demo – die drei Simulationen sind die Demos.

**Version:** Alle 8 Dateien tragen dieselbe Version (oben in jeder
Datei, `NNLib.FILE_VERSION` in `nn.js`). Bei jeder Änderung wird die
Version in allen Dateien hochgezählt – so sieht man sofort, ob alle
Dateien denselben Stand haben. Die Version steht nur im Dateikopf,
nicht in der Info-Zeile des Editors. Die `VERSION: 1` in `nn.js` ist
dagegen die Version des Netz-Formats in der JSON-Datei und ändert
sich nicht.

## Prinzip

Die Simulation stellt den Input-Layer zur Verfügung. Das NN nimmt ihn
entgegen, verarbeitet ihn und gibt den Output-Layer zurück.

Ein Layer ist wie eine Liste. Jeder Eintrag kann sein:

- nichts (`null`) – zählt als ein Neuron mit festem Wert 0, damit die
  Positionen stabil bleiben; beim Zurückformen wird wieder `null` daraus.
- ein einzelner Wert (Zahl),
- ein mehrdimensionales Array von Werten (z.B. eine Bitmap).

Verknüpfungen zwischen aufeinanderfolgenden Layern sind voll vernetzt;
das Programm erledigt sie automatisch – auch wenn ein Layer kleiner ist
als der vorherige.

## Dateien

| Datei | Was |
|---|---|
| `nn.js` | Kern: Layer-Modell, Vorwärtslauf, Backpropagation (`train`), Hidden-Layer einfügen/entfernen, Elemente einfügen (`insertElement`, vor/nach/über/unter) und Größe am Element ändern (`resizeElement`), `mutate` (Evolution), Speichern/Laden (JSON + localStorage). Läuft im Browser und unter Node. Jeder Eintrag im Input- und Output-Layer hat einen Namen (`inputNames`/`outputNames`, Standard: „Eintrag 0", „Ausgang 0", …). |
| `nn-editor.js` | WinBox-Editor: `window.openNNEditor(nn, { onChange })`. Nur 3D-Ansicht (THREE.js): Jedes Element steht in einer eigenen Helperbox (ein Element = ein Eintrag der Layer-Liste; ein Hidden-Layer hat eine Liste von Elementen, anfangs eines), die Namen der Input-/Output-Einträge stehen als Text oben auf der jeweiligen Box, der Layername oben auf dem Layer. Alle Rahmen sind fast durchsichtig, nur der des ausgewählten Elements ist vollfarbig. Option „Aktualisieren" (Häkchen): wenn an, aktualisiert sich die Ansicht bei jedem Durchgang. Kamera: ziehen = drehen, rechte Maustaste ziehen = verschieben, Mausrad = zoomen. |
| `buchstaben.html` | Buchstaben-Erkennung (A–Z, ganzes Alphabet, three.js-Kamera, 16×16-Bitmap, Backprop oder nur Mutation – Schalter). |
| `autoparcour.html` | Autoparcour (Blick-Bitmap 8×8 + Geschwindigkeit, Evolution). |
| `ballfangen.html` | Ball fangen (5 Einzelwerte, Evolution). |
| `index.html` | Startseite mit Links und Erklärung. |
| `test-node.js` | Node-Tests für `nn.js` (siehe unten). |

## Lokal öffnen

Den Ordner herunterladen (alle Dateien müssen nebeneinander liegen) und
`index.html` im Browser öffnen. **Internet ist nötig für zwei CDNs:**
WinBox 0.2.82 und THREE.js r128 – beide werden von den Simulationsseiten
geladen. `nn.js` und `nn-editor.js` selbst brauchen kein Internet.
Getestet wird lokal, nicht in Google Drive.

## Der Editor

In jeder Simulation: Button „NN-Editor öffnen". Das WinBox-Fenster zeigt
nur die 3D-Ansicht (Layer entlang z, Neuronen als Punkte, grün = positiv,
rot = negativ). Jedes Element steht in einer eigenen Helperbox (Farbe:
Input türkis, Hidden grau, Output grün), der Layername steht oben auf
dem Layer. Alle Rahmen sind fast durchsichtig (Deckkraft 0,15), nur der
Rahmen des ausgewählten Elements ist vollfarbig (Deckkraft 1,0); Klick
ins Leere hebt die Auswahl auf, dann sind alle Rahmen wieder blass. Ein
XYZ-Helper (X rot, Y grün, Z blau) zeigt die Achsen am Ursprung. Oben
gibt es nichts mehr: Die Info-Zeile („Layer: 65 – 16 – 2 · Gewichte:
1090 · Aktivierung: tanh") ist seit v1.15 raus, der Schalter
„Aktualisieren" seit v1.16 – die 3D-Ansicht füllt das ganze Fenster
und aktualisiert sich bei jedem Durchgang (gedrosselt auf 100 ms).
Aktualisieren ist immer an (erstmal).
Die Namen der
Input-/Output-Einträge stehen als Text an den Einträgen – bei den
Simulationen z. B. „Bitmap 16×16" und „A"–„Z" (Buchstaben), „Blick 8×8",
„Geschwindigkeit", „Lenken", „Gas" (Autoparcour) oder „Ball X", „Ball Y",
„Ball VX", „Ball VY", „Schläger X", „links", „still", „rechts" (Ball fangen).
Kamera: ziehen = drehen, rechte Maustaste ziehen = verschieben, Mausrad = zoomen (kein automatisches Drehen).

**Element anklicken (seit 2026-12-10, vorher Layer):** Ein Klick auf
ein Element in der 3D-Ansicht öffnet ein eigenes WinBox-Fenster
(seit v1.11, vorher eine feste Box in der 3D-Ansicht) für dieses
Element: verschiebbar, mit dem Element-Namen im Titel, am Klick
positioniert, geht mit dem Editor zu. Kein eigenes Design (seit
v1.12): WinBox-Standard wie im Beispiel `new WinBox("Custom
Border", { border: "0.3em" })` – Rahmen 0.3em, Rahmen blau
(#155e75, wie vorher); nur der Inhalt ist schwarz (seit v1.14,
vorher in v1.13 war fälschlich das ganze Fenster schwarz), Text
hell, damit er lesbar ist, sonst Browser-Standard. Das
Editor-Fenster selbst hat die gleiche Darstellung (Rahmen 0.3em,
Rahmen blau; Inhalt dunkel wie vorher).
Es enthält:
**Layer entfernen** und **Einfügen** (klappt auf: **Vor** / **Nach** –
ein neuer Hidden-Layer vor bzw. nach dem Layer des Elements, immer
Größe 16; **Über** / **Unter** – ein neues Element in denselben
Layer, relativ zum angeklickten Element, neue Zeile darüber/darunter.
Neues Element: Hidden 16 Neuronen, Input/Output 1 Neuron, Name
„Neu"). Ein neues Input-Element muss die Simulation danach
mitliefern, sonst passt die Input-Form nicht mehr. Vor dem Input und
nach dem Output kann kein Layer eingefügt werden (Button gesperrt).
Oben im Menü steht die **Größe** des Elements als Zahl (Neuronen) –
beim Hidden-Element editierbar: neue Zahl eingeben, und die Größe
wird übernommen (bestehende Gewichte und Biases bleiben, soweit sie
passen; neue Neuronen bekommen frische Gewichte nach der Regel der
Verknüpfung). Die Größe von Input und Output kommt aus der
Simulation und ist dort nicht änderbar.
Außerdem die Option **„Inputs an/aus (Linien)"**: Sie hält die
Verknüpfungen des Elements auch nach dem Schließen des Menüs als
Linien an (grün = positives Gewicht, rot = negatives; Gewicht 0 =
keine Linie, z. B. nach einer Stride-Regel nur noch die verbundenen)
– beim Input-Element die ausgehenden Linien, sonst die eingehenden.
Ein aktives Element – Menü offen oder Teil des Verbindungen-Paars –
zeigt seine Linien immer, auch ohne Häkchen (seit v1.24).
Input-/Output-Layer können nicht entfernt werden. Hinter
„Inputs an/aus" ist seit v1.17 nichts mehr: Der Button
**„Neuronen automatisch neuverbinden"** mit Regel-Auswahl
(**1 zu 1**, **Stride**, **Stride mit Streuung**) ist raus –
die Regeln gibt es weiter in `nn.js` (siehe „Verbindungs-Regeln"
unten, `reconnectLayer`), nur das Menü zeigt sie nicht mehr.
Einfügen/Entfernen vernetzt vollständig. Für Elemente kommen
später andere Einstellungen.

**Entfernen (seit v1.9):** Der Button heißt nur noch
**„Entfernen"** und klappt auf: **Element entfernen** (nur das
angeklickte Element; seine Neuronen fallen weg, der Rest rutscht
nach) oder **Layer entfernen** (der ganze Layer). Das letzte
Element eines Layers lässt sich nicht einzeln entfernen – dafür
gibt es „Layer". Ein Input-Element zu entfernen ändert die
Input-Form: Die Simulation muss den Eintrag danach mitliefern.
Entfernen meldet sich an die Simulation (onChange, siehe oben).

**Namen (seit v1.8):** Jeder Layer und jedes Element hat einen
Namen – Layer: „Input", „Hidden 1", „Hidden 2", …, „Output";
Element: der Eintrags-Name (z. B. „Blick 8×8", „links") bzw. beim
Hidden-Element „Element 1", „Element 2", … Im Element-Menü stehen
zwei Felder, **„Name Element"** und **„Name Layer"** – einfach den
Namen ändern, Titel und 3D-Ansicht zeigen ihn sofort. Ein neuer
Name ändert nur den Namen: Die Simulation startet nicht neu. Namen
werden in der JSON-Datei gespeichert und bleiben bei Klon und
Mutation erhalten. Ein neu eingefügter Layer bekommt den
Standard-Namen seiner Position („Hidden 2" für den zweiten
Hidden-Layer).

Funktionen:

- **Aktualisieren** – immer an (seit v1.16 ohne Schalter): Die
  3D-Ansicht aktualisiert sich bei jedem Durchgang.
- **Element-Menü (Klick auf ein Element)** – Einfügen (Vor/Nach =
  neuer Layer, Über/Unter = neues Element), Entfernen (Element oder
  Layer), Linien nur für dieses Element. (Die Verbindungs-Regel
  mit Neuverbinden-Button ist seit v1.17 raus.)

Wichtig: Einfügen/Entfernen initialisiert die betroffenen Gewichte neu
(frisches Zufallsgewicht, nach der gewählten Regel maskiert). Gelerntes
an diesen Stellen geht verloren, alle anderen Gewichte bleiben erhalten.
Der Editor bearbeitet das live übergebene Netz direkt.

**Netz geändert – Simulation startet neu (seit v1.4):** Der Editor
meldet jede Netzänderung an die Simulation (`openNNEditor(netz,
{ onChange: netzGeaendert })` – nach Einfügen, Entfernen, Größe
ändern und Verbindungen ändern (seit v1.18), nicht bei Linien an/aus.
Die Simulation
stattet dann alle Agenten neu mit dem geänderten Netz aus und
startet eine neue Simulation: Bei Autoparcour und Ball fangen wird
die Population neu aufgebaut (das geänderte Netz selbst plus
mutierte Kopien davon), die Generation geht auf 0 zurück, eine
laufende Fahrt bzw. ein laufendes Spiel wird gestoppt. Bei
Buchstaben gibt es nur ein Netz – das Training läuft mit dem
geänderten Netz weiter, die Anzeige wird zurückgesetzt.

**Bestes Netz (seit v1.6):** Beim Öffnen nimmt der Editor immer das
aktuell beste Netz. Ist der Editor schon offen und eine Generation
liefert ein neues bestes Netz, stellt die Simulation den offenen
Editor automatisch darauf um (`NNEditor.istOffen()` /
`NNEditor.aktuellesNetz()`); ist der Editor zu, passiert nichts und
er öffnet sich erst beim nächsten Klick mit dem besten Netz.

## Verbindungen zwischen zwei Elementen (seit v1.18)

Ist ein Element aktiv (Menü offen), kann ein zweites Element mit
**Strg** angeklickt werden. Das erste Menü geht zu, stattdessen öffnet
sich ein eigenes WinBox-Fenster **„Verbindungen"** für das Paar
(Quelle im früheren Layer, Ziel im späteren – auch über Layer hinweg,
seit v1.22; nur im selben Layer geht es nicht, sonst ein Hinweis).
Beide Elemente des Paars sind in der 3D-Ansicht vollfarbig
eingerahmt. Das Fenster zeigt das Paar, den jetzigen Stand und die
Ziel-Neuronen – und:

- **Löschen:** löscht alle Verbindungen zwischen den beiden Elementen
  (die Einträge fallen aus der Gewichts-Liste, die Neuronen bleiben).
- **Verbinden, Typ „voll vernetzt":** stellt alle Verbindungen
  zwischen den beiden Elementen her.
- **Verbinden, Typ „verengend":** Anker ab der Ecke (0,0) der Quelle
  in Schritten von **Schrittweite** (Standard 2); jeder Anker erzeugt ein
  Ziel-Neuron und verbindet sein Feld (**Bereich** × **Bereich** bei
  2D-Quellen wie einer Bitmap, **Bereich** lang bei flachen Quellen;
  Standard Bereich 1) ab dem Anker. Verbindungen, die über den Rand
  zeigen (ins Leere), entfallen. Die Anzahl der Ziel-Neuronen ergibt
  sich aus den Ankern – sie wird nicht direkt berechnet, sondern man
  sieht in der Info-Zeile, wie viele es geworden sind (z.B. Blick
  8×8, Schrittweite 2, Bereich 2 → 16 Neuronen als 4×4; Schrittweite 4 →
  4 Neuronen als 2×2). **Schrittweite** und **Bereich** sieht man nur bei
  Typ „verengend". Bei „verengend" lässt sich die Größe des
  Ziel-Elements im Element-Menü nicht mehr von Hand ändern (das Feld
  ist gesperrt) – sie ergibt sich aus Quelle und Schrittweite; ändert
  sich die Quelle später, wächst/schrumpft das Ziel mit. „Verengend"
  geht nur in ein Hidden-Element (der Output kommt aus der
  Simulation). Ein Ziel mit zwei verengenden Eingängen geht nur, wenn
  beide dieselbe Größe ergeben. Verengte Elemente merken sich ihre
  2D-Anordnung, sodass eine weitere verengende Verbindung von dort
  aus in 2D weitergeht.

- **Verbinden, Typ „Convolution" (seit v1.26):** Wie „verengend",
  aber das Feld ist der **Kernel** (**Kernel** × **Kernel** bei
  2D-Quellen, **Kernel** lang bei flachen; Standard Kernel 3) und nur
  Anker, deren Kernel-Feld ganz in die Quelle passt, erzeugen ein
  Ziel-Neuron – kein Beschneiden am Rand (z.B. Blick 8×8,
  **Schrittweite** 2, Kernel 3 → 9 Neuronen als 3×3; Schrittweite 1,
  Kernel 3 → 36 als 6×6). Die Ziel-Größe ergibt sich aus Quelle,
  Kernel und Schrittweite; die Größe ist im Element-Menü gesperrt
  und folgt der Quelle mit. Dazu kommt die **Anzahl**: Der Ziel-Layer
  bekommt so viele **Feature-Maps** (Elemente) mit dieser Regel, wie
  Anzahl sagt (Standard 1) – jede Karte hat ihren **eigenen Kernel**,
  der über alle ihre Positionen geteilt ist (ein Muster, das über die
  ganze Quell-Map wandert; nicht mit den anderen Karten geteilt).
  Der Kernel wird einmal zufällig erzeugt und beim Training gemeinsam
  geändert. Ebenso hat jede Karte **einen geteilten Bias** (seit v1.36)
  statt je Ziel-Neuron einen – am schwarzen Rand ist die Aktivierung
  darum für alle Positionen gleich (tanh des Karten-Bias), wie bei
  einem echten CNN; alte Dateien übernehmen den Bias ihres ersten
  Ziel-Neurons. **Achtung (v1.37):** Der Bias wird mit dem
  **Mittelwert** der Gradienten aktualisiert, nicht mit der Summe –
  die Summe trieb ihn in einem Schritt in die Sättigung und das Netz
  lernte kaum noch (v1.36-Fehler). Zwei **unabhängige** Conv-Elemente im selben Layer (gleiche
  Quelle, gleiche Einstellungen) sind zwei Läufe: Jeder Lauf hat einen
  Anker (das Element, an dem die Convolution angelegt wurde), Anzahl
  ergeben. Kernel größer als die Quelle geht nicht. **Padding**
  (seit v1.38): Standard ist **Padding 0** – kein Padding, der Kernel
  geht einfach über die Neuronen (seit v1.39). Mit **Padding** 1
  bekommt die Quelle einen Rand aus Nullen dazu – der Anker startet
  dann bei -Padding, und die Ziel-Größe bleibt bei Schritt 1 und
  Kernel 3 erhalten (z.B. Blick 8×8, Schrittweite 1, Kernel 3,
  Padding 1 → 64 Neuronen als 8×8; ohne Padding 36 als 6×6). Das
  Padding trägt nichts bei: Am Rand ist die Aktivierung überall
  gleich (tanh des Karten-Bias), weil der Kernel dort nur Nullen
  sieht. **Schrittweite**, **Kernel**, **Anzahl** und **Padding**
  sieht man nur bei Typ „Convolution".

- **Verbinden, Typ „Max-Pooling" (seit v1.38):** Wie „verengend",
  aber das Ziel-Neuron nimmt den **größten** Wert seines Fensters
  (**Fenster** × **Fenster** bei 2D-Quellen, **Fenster** lang bei
  flachen; Standard Fenster 2, **Schrittweite** 2) – das halbiert
  Breite und Höhe (z.B. Blick 8×8, Schrittweite 2, Fenster 2 → 16
  Neuronen als 4×4). Pooling hat **keine Gewichte und keinen Bias**:
  Es gibt nichts zu lernen und nichts, was man einstellen könnte –
  das Ziel-Neuron ist einfach das Fenster-Max seiner Quelle (danach
  noch die Aktivierung, im Moment tanh). Beim Training fließt der
  Fehler nur zum **Argmax** weiter – also zu dem Quell-Neuron, das
  den größten Wert hatte; die anderen im Fenster bekommen nichts.
  Darum lernt eine Convolution **vor** dem Pooling weiter (der
  Gradient erreicht ihren Kernel), auch wenn das Pooling selbst
  nichts lernt. **Schrittweite** und **Fenster** sieht man nur bei
  Typ „Max-Pooling". Wie „verengend" und „Convolution" geht Pooling
  nur in ein Hidden-Element; die Ziel-Größe ist gesperrt und folgt
  der Quelle mit. Fenster größer als die Quelle geht nicht. In der
  3D-Ansicht zeichnet ein Pool-Element seine Fenster-Linien wie ein
  Convolution-Element (grün = das Max ist positiv, rot = negativ).
  nur in ein Hidden-Element; ein Ziel mit zwei abgeleiteten Eingängen
  (verengend oder Convolution) geht nur, wenn beide dieselbe Größe
  ergeben. Kernel größer als die Quelle geht nicht. **3D-Ansicht
  (seit v1.28):** Links neben jeder Feature-Map steht eine eigene
  **Kernel-Box** („Kernel") mit dem geteilten Kernel der Karte
  (Kernel × Kernel bei 2D, Kernel lang bei flach), grün = positiv,
  rot = negativ wie die Linien – also Kernel, Feature-Map, so oft
  nebeneinander wie Anzahl. Ein Klick auf eine Kernel-Box öffnet
  das Menü ihrer Feature-Map. Alle Karten einer Convolution sind
  **ein Element**: ein Rahmen um alle Kernel und Maps, ein Klick
  öffnet das Menü der ersten Karte (die Regel gilt für alle Karten
  des Laufs), und bei aktivem Element zeichnet die ganze Gruppe
  ihre Linien. Zwei unabhängige Conv-Elemente im selben Layer sind
  zwei Gruppen (je eigener Rahmen, je eigenes Menü).

In `nn.js` sind das die **Paar-Regeln**: Die Regel gehört zum
Ziel-Element – jedes Element merkt sich seine Eingänge selbst
(`el.eingaenge`, eine Liste `[{ quelle: <id>, regel }, …]`).
`setzePaarRegel(srcLi, srcEi, dstLi, dstEi, regel)` mit `'none'`
(Löschen), `'dense'` (voll vernetzt), `{ rule: 'narrow', stride,
range }` (verengend), `{ rule: 'conv', stride, kernel, count, padding }`
(Convolution, `convZielGroesse` leitet die Größe ab; `padding` fehlt
in der Regel, wenn es 0 ist) oder `{ rule: 'pool', stride, fenster }`
(Max-Pooling, `poolZielGroesse` leitet die Größe ab);
`paarRegel(...)` liest sie, `istGroesseGesperrt(li, ei)` sagt, ob
die Größe von Hand gesperrt ist. Paare ohne Regel nehmen bei
benachbarten Layern die Regel des Übergangs; ein Sprung ohne Regel
gibt es gar nicht (die Info-Zeile zeigt dann „keine Verbindungen").
Die Regeln stehen in der JSON-Datei bei den Elementen (`elemente`)
und überleben Speichern/Laden und Klonen.

## Sprung-Verbindungen (seit v1.22)

Ein Element kann jetzt auch mit Elementen in früheren Layern
verbunden werden, die **nicht** direkt davor liegen – die Verbindung
überspringt die Layer dazwischen. Im Editor: Menü des ersten
Elements öffnen, zweites Element mit **Strg** anklicken (egal, wie
viele Layer dazwischen liegen) – das Fenster „Verbindungen" regelt
das Paar wie bisher (Löschen, voll vernetzt, verengend; verengend
geht nur in ein Hidden-Element). In der 3D-Ansicht zeichnen die
Linien eines Elements auch seine Sprünge (eingehend aus allen
früheren Layern, ausgehend vom Input in alle späteren Layer).

In `nn.js` trägt jeder Gewichts-Eintrag seinen Quell-Layer bei sich:
`weights[l][j] = [{ layer, k, w }, …]` – `weights[l]` sind die
Eingänge von Layer l+1, aus dem direkten Vorgänger (`layer === l`)
und aus früheren Layern (`layer < l`, Sprünge). `forward()` und
`train()` (Backpropagation) laufen über alle Eingänge, egal aus
welchem Layer sie kommen. `gewichtVon(srcLi, k, dstLi, j)` /
`istVerbundenVon(srcLi, k, dstLi, j)` lesen Verbindungen zwischen
beliebigen Layern; `gewicht(l, j, k)` / `istVerbunden(l, j, k)`
bleiben für den Übergang l (Quelle in Layer l). Alte Dateien
(v1.21 und älter, Einträge ohne `layer`) laden weiter: Der
Übergang selbst wird als Quelle genommen. Ein Layer-Einfügen
dazwischen macht eine Paar-Regel nicht mehr inaktiv (so war es in
v1.20) – sie wird einfach ein Sprung und bleibt aktiv, Größe und
Sperre des Ziels bleiben wie sie waren; ein Layer-Entfernen macht
aus dem Sprung wieder eine Nachbar-Verbindung.

## Die Regel gehört zum Element (seit v1.20)

Die Regel ist an die Element-IDs gebunden, nicht an Listen-Positionen.
Einfügen oder Entfernen von Elementen verschiebt keine Regeln; die
Regel folgt dem Element. Ändert sich ein unterer Layer (Anzahl
Neuronen), werden die folgenden Layer neu berechnet: verengende Ziele
folgen der Quelle (Kaskade), die Verbindungs-Blöcke werden nach der
gemerkten Regel neu aufgebaut. Ein Layer-Einfügen zwischen zwei
verbundenen Elementen löscht die Regel nicht – seit v1.22 wird sie
einfach ein Sprung und bleibt aktiv (vorher v1.20: nur gemerkt,
inaktiv, bis die Elemente wieder benachbart waren). Wird das
Quell-Element entfernt, fällt sein Eintrag aus den Eingängen des
Ziels weg. Alte Dateien (v1.19 und älter, Regeln je Übergang als
`{"srcEi:dstEi": Regel}` in `verbindungen`) werden beim Laden in die
Eingänge der Elemente umgezogen.

## Verbindungs-Regeln (`nn.js`)

Jede Verknüpfung zwischen zwei Elementen hat eine Regel (`connections`,
eine je Übergang). Verbindungen, die nach der Regel nicht bestehen,
haben keinen Eintrag in der Gewichts-Liste – auch nach Training und
Mutation.

- `dense` (vollständig, Standard): jedes Ziel bekommt alle Quellen.
- `oneToOne` (1 zu 1): Ziel j bekommt nur Quelle j.
- `{ rule: 'stride', stride: 2 }`: Ziel j bekommt nur Quelle j×2
  (Ziele 0..4 bekommen Quellen 0, 2, 4, 6, 8).
- `{ rule: 'strideScatter', stride: 2, range: 1 }`: Ziel j bekommt
  die Quellen j×2−1 .. j×2+1 (Fenster um die Stride-Position).

`insertHiddenLayer(index, größe, regel)` und
`removeHiddenLayer(index, regel)` nehmen die Regel für die neu
entstehenden Verknüpfungen; ohne Angabe gilt `dense`.
`resizeLayer(layer, neueGröße)` ändert die Größe eines Hidden-Layers
(bestehende Gewichte/Biases bleiben, soweit sie passen; neue Neuronen
bekommen frische Gewichte nach der Regel, neue Biases starten bei 0).
`setConnectionRule(übergang, regel)` setzt die Regel einer einzelnen
Verknüpfung neu, `reconnectLayer(layer, regel)` die beider
Verknüpfungen eines Layers (hinein und heraus). Dabei behalten
Gewichte, die verbunden bleiben, ihren Wert; neu hinzukommende
Verknüpfungen bekommen frische Zufallswerte, wegfallende fallen
aus der Liste.

## Gewichte als Listen (seit v1.19)

Jedes Ziel-Neuron hat eine Liste seiner Eingangs-Verbindungen:
`weights[l][j] = [{ k: Quell-Neuron, w: Gewicht }, …]`. Eine
Verbindung, die es nicht gibt, hat keinen Eintrag – keine 0 als
Platzhalter. „Löschen" entfernt den Eintrag aus der Liste; gelöscht
ist gelöscht. Ein Gewicht kann durch Training den Wert 0 haben –
dann existiert der Eintrag (die Verbindung), sein Gewicht ist eben 0.
Lesen: `gewicht(l, j, k)` liefert 0, wenn es die Verbindung nicht
gibt (nur Lesewert, gespeichert wird nur, was verbunden ist);
`istVerbunden(l, j, k)` sagt, ob der Eintrag existiert. In der
JSON-Datei steht `gewichtFormat: 'liste'`; alte Dateien mit dichten
Matrizen (v1.18 und älter) werden beim Laden über die Maske in
Listen umgewandelt – eine Zelle wird nur dann ein Eintrag, wenn die
Maske sie verbindet.

## Training je Simulation

- **Buchstaben:** „Training: Start" lässt Backprop-Blöcke zu je 100
  Schritten ununterbrochen laufen (zufälliger Buchstabe, zufällige
  Drehung −0,4..0,4, zufälliger Versatz; Lernrate 0,1), bis „Stopp"
  gedrückt wird. Nach jedem Block wird die Genauigkeit auf 25 frischen
  Beispielen gemessen. Der Schalter **„Backpropagation: an/aus"**
  stellt das Lernen um: **aus** heißt, das Netz lernt nur durch
  Mutation (Evolution, wie Autoparcour) – eine Population von 20
  Netzen, bewertet auf denselben 25 frischen Beispielen (Genauigkeit
  = Fitness), die besten 4 bleiben, der Rest sind mutierte Kopien
  (Rate 0,2, Stärke 0,3). Die **Buchstaben-Anzahl (2–26)** stellt ein,
  wie viele Buchstaben trainiert werden (die ersten N des Alphabets);
  das Netz bekommt so viele Ausgangs-Neuronen und fängt frisch an.
  Eine Generation zählt wie ein 100-Schritte-
  Block; das beste Netz wird angezeigt, der Editor folgt ihm, wenn er
  offen ist. Mutation lernt langsamer als Backpropagation.
- **Autoparcour:** „Training (1 Generation)" lässt 20 Netze je 400 Schritte
  fahren. Fitness = Checkpoints × 200 + Schritte auf der Straße. Die besten
  4 bleiben, der Rest sind mutierte Kopien (Rate 0,2, Stärke 0,3).
  „Training endlos" lässt Generationen laufen, bis „Stopp" gedrückt wird.
- **Ball fangen:** Gleiches Evolutions-Prinzip (Population 20, Hidden 12,
  600 Schritte je Episode). Fitness = gefangene Bälle. „Training endlos"
  lässt Generationen laufen, bis „Stopp" gedrückt wird.

## Training ununterbrochen + Rekorde (seit v1.21)

Alle drei Simulationen trainieren ununterbrochen weiter, bis „Stopp"
gedrückt wird (Buchstaben: 100-Schritte-Blöcke; Autoparcour/Ball
fangen: Generationen im 50-ms-Takt). Ein laufendes Training läuft
auch nach einer Netzänderung im Editor weiter – mit dem geänderten
Netz bzw. der neuen Population.

Jede Seite zeigt eine **Rekorde**-Statistik: den besten Wert gesamt,
den besten Wert dieses Netzes und die früheren Netze als Verlauf.
Buchstaben: beste Genauigkeit und kleinster Verlust; Autoparcour:
beste Fitness und Checkpoints; Ball fangen: beste Fitness
(gefangene Bälle). Wird das Netz im Editor geändert, kommt der
bisherige Stand in den Verlauf und ein neues Netz fängt frisch an –
die Statistik bleibt mit den vorigen sichtbar. Ein Lauf ohne
Training seit der letzten Änderung erzeugt keinen Verlaufseintrag.
Seit v1.23 ist der Verlauf ein **Chart**: die Rekord-Kurve (bester
Wert über die Zeit – Buchstaben: Genauigkeit über die
Trainings-Schritte, Autoparcour/Ball fangen: Fitness über die
Generationen), dieses Netz grün, frühere Netze grau; jeder Punkt
ist ein neuer Rekord.

## Tests (Node, 2026-12-09, alle bestanden)

`node test-node.js` prüft: Formen (Bitmap 4×4 + Einzelwert + `null` = 18
Neuronen), forward mit strukturiert korrektem Output, train senkt den
Fehler bei 2 Mustern deutlich (in den Testläufen von ca. 0,4–1,9 auf unter
0,001), insert/remove Hidden-Layer mit korrekten Layergrößen und
lauffähigem forward danach, mutate verändert Gewichte (Original bleibt),
toJSON/fromJSON-Roundtrip exakt, clone ist unabhängig, localStorage-Guard
unter Node (kein Crash).
Außerdem: `node --check nn.js` und `node --check nn-editor.js` fehlerfrei.

## Offen / bekannt

- Die Simulationsseiten sind nicht headless getestet (sie brauchen
  Browser + CDN). Die Logik von `nn.js` ist per Node-Test abgedeckt.
- Beim Autoparcour kann ein Netz in den ersten Generationen noch oft
  von der Straße abkommen – das gehört zum Evolutions-Training dazu.


## Geschwindigkeit (v1.33)

- **forward/train:** Convolution-Karten werden einmal je Durchgang gesammelt (statt je Neuron gesucht); Formprüfung ohne neue Objekte; ohne Convolution kein Mehraufwand. Ergebnisse bit-genau wie vorher (geprüft gegen die alte Fassung).
- **train:** kein applyMasks() mehr je Schritt (war ein No-op, aber der größte Zeitfresser).
- **clone/mutate:** direkte Kopie statt JSON-Umweg und Konstruktor; mutate stört Gewichte beim Kopieren.
- **Editor:** Namens-Schilder (Texturen) werden gecacht, Rahmen/Klickflächen nur bei Strukturwechsel neu gebaut, geteilte Materialien, adaptive Drosselung, nichts zeichnen bei minimiertem Fenster/Hintergrund-Tab, WebGL-Kontext wird beim Schließen freigegeben.
- **Simulationen:** Pause zwischen Trainingsrunden 50 ms -> 0 ms; Mini-Canvas mit willReadFrequently.
