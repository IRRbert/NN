// ============================================================================
// nn.js – Allgemeines neuronales Netz (v1.39, 2026-12-12)
// Kein DOM, kein Framework: läuft im Browser und unter Node.
//
// PRINZIP (vom Nutzer festgelegt):
//   Die Simulation stellt den Input-Layer zur Verfügung. Das NN nimmt ihn
//   entgegen, verarbeitet ihn und gibt den Output-Layer zurück. Dasselbe
//   nn.js wird von mehreren Simulationen gemeinsam genutzt.
//
// LAYER-MODELL:
//   Ein Layer ist wie eine Liste. Jeder Eintrag kann sein:
//     - nichts (null),
//     - ein einzelner Wert (Zahl),
//     - ein mehrdimensionales Array von Werten (z.B. eine Bitmap).
//   Verknüpfungen zwischen aufeinanderfolgenden Layern sind voll vernetzt;
//   das Programm erledigt sie automatisch – auch wenn ein Layer kleiner
//   ist als der vorherige (jedes Ziel-Neuron bekommt dann eben weniger
//   Eingänge, dafür alle vom vorherigen Layer).
//
//   null-EINTRÄGE: Ein null-Eintrag zählt als EIN Neuron mit festem Wert 0.
//   So bleiben die Positionen aller anderen Einträge stabil, egal ob ein
//   Eintrag leer ist oder nicht. Beim Zurückformen (unflatten) wird aus
//   einem null-Eintrag wieder null – die Form bleibt also erhalten.
//
//   NAMEN: Jeder Eintrag im Input- und Output-Layer hat einen Namen
//   (inputNames / outputNames, je ein String pro Listen-Eintrag).
//   Ohne Angabe bekommt jeder Eintrag einen Standardnamen
//   ("Eintrag 0", "Ausgang 0", …). Der Editor zeigt die Namen in der
//   3D-Ansicht an.
//
//   VERBINDUNGS-REGELN: Zwischen zwei Layern muss nicht alles mit allem
//   verbunden sein. Jede Verknüpfung (Übergang) hat eine Regel:
//     - 'dense' (vollständig, Standard): jedes Ziel-Neuron bekommt alle
//       Neuronen des vorherigen Layers als Eingänge.
//     - 'oneToOne' (1 zu 1): Ziel-Neuron j bekommt nur Quelle j
//       (wenn es sie gibt – sonst nur seinen Bias).
//     - 'stride' (Schrittweite s): Ziel-Neuron j bekommt nur Quelle j*s.
//       Beispiel s=2: Ziele 0..4 bekommen Quellen 0, 2, 4, 6, 8.
//     - 'strideScatter' (Schrittweite s, Bereich r): Ziel-Neuron j bekommt
//       die Quellen j*s-r .. j*s+r (also ein Fenster um die
//       Schrittweite-Position). Mit r=0 dasselbe wie 'stride', mit s=1
//       und r=1 die Nachbarn ±1.
//   Die Regel steht pro Übergang in this.connections. Verbindungen,
//   die nach der Regel nicht bestehen, haben keinen Eintrag in der
//   Gewichts-Liste – auch nach train() und mutate().
//   insertHiddenLayer/removeHiddenLayer nehmen eine Regel für
//   die neu entstehenden Verknüpfungen (Standard: 'dense').
//
//   GEWICHTE ALS LISTEN (seit 2026-12-11, v1.19): Jedes Ziel-Neuron
//   hat eine Liste seiner Eingangs-Verbindungen:
//   weights[l][j] = [{ layer: Quell-Layer, k: Quell-Neuron, w: Gewicht }, …].
//   Eine Verbindung, die es nicht gibt, hat keinen Eintrag – keine
//   0 als Platzhalter. „Löschen" im Editor entfernt den Eintrag
//   aus der Liste; gelöscht ist gelöscht. Ein Gewicht kann durch
//   Training den Wert 0 haben – dann existiert der Eintrag (die
//   Verbindung), sein Gewicht ist eben 0. Lesen: gewicht(l, j, k)
//   liefert 0, wenn es die Verbindung nicht gibt (nur Lesewert,
//   gespeichert wird nur, was verbunden ist); istVerbunden(l, j, k)
//   sagt, ob der Eintrag existiert. gewichtVon / istVerbundenVon
//   lesen Verbindungen zwischen beliebigen Layern (auch Sprünge).
//   JSON: gewichtFormat 'liste'; alte Dateien mit dichten Matrizen
//   werden beim Laden über die Maske in Listen umgewandelt, alte
//   Listen ohne Quell-Layer bekommen den Übergang als Quelle.
//
//   SPRUNG-VERBINDUNGEN (seit 2026-12-11, v1.22): Ein Element kann
//   auch mit Elementen in früheren Layern verbunden werden, die
//   nicht direkt davor liegen – die Verbindung überspringt Layer.
//   Die Regel dafür steht wie immer auf dem Ziel-Element
//   (eingaenge, gebunden an die ID des Quell-Elements); ohne Regel
//   gibt es keinen Sprung. forward() und train() laufen über alle
//   Eingänge, egal aus welchem Layer sie kommen. Ein Layer-Einfügen
//   dazwischen macht eine solche Regel nicht mehr inaktiv – sie wird
//   einfach ein Sprung (vorher v1.20: inaktiv, bis der Layer weg ist).
//
//   Die FORM eines Layers (welcher Eintrag ist null / Zahl / Array welcher
//   Größe) wird aus einem Beispiel-Layer abgeleitet und gemerkt. forward()
//   und train() prüfen, dass der übergebene Layer dieselbe Form hat.
//   NAMEN (seit 2026-12-11): Jeder Layer hat einen Namen (layerNames:
//   Input, Hidden 1, …, Output) und jedes Element einen Namen
//   (inputNames/outputNames bzw. Hidden-Element name, sonst
//   „Element N"). Im Editor änderbar: renameLayer / renameElement.
//   Namen stehen in der JSON-Datei und bleiben bei Klon/Mutation.
// ============================================================================
(function (global) {
  'use strict';

  var VERSION = 1; // Netz-Format-Version in der JSON-Datei (nicht ändern!)
  // Datei-Version (in allen 8 Dateien gleich, bei jeder Änderung hochzählen):
  var DATEI_VERSION = 'v1.39 (2026-12-12)';

  var ACTIVATIONS = {
    tanh: {
      fn: function (x) { return Math.tanh(x); },
      dfn: function (y, x) { return 1 - y * y; } // y = tanh(x), Ableitung 1 - y²
    },
    sigmoid: {
      fn: function (x) { return 1 / (1 + Math.exp(-x)); },
      dfn: function (y, x) { return y * (1 - y); }
    },
    relu: {
      fn: function (x) { return Math.max(0, x); },
      dfn: function (y, x) { return x > 0 ? 1 : 0; }
    }
  };

  function randWeight() { return (Math.random() * 2 - 1) * 0.5; }

  function isNumber(v) { return typeof v === 'number' && isFinite(v); }

  // --- Form eines Layers -----------------------------------------------------
  // shapeOf(layer) liefert eine Liste mit einem Form-Eintrag je Listen-Eintrag.
  // Ein Form-Eintrag ist:
  //   { t: 'null' } | { t: 'scalar' } |
  //   { t: 'array', len, child } – child ist die Form EINES Elements
  //   (alle Elemente eines Arrays müssen dieselbe Form haben).
  function shapeOfEntry(v) {
    if (v === null || v === undefined) return { t: 'null' };
    if (isNumber(v)) return { t: 'scalar' };
    if (Array.isArray(v)) {
      if (v.length === 0) throw new Error('Leere Arrays sind als Layer-Eintrag nicht erlaubt.');
      return { t: 'array', len: v.length, child: shapeOfEntry(v[0]) };
    }
    throw new Error('Layer-Eintrag muss null, eine Zahl oder ein Array sein, war: ' + typeof v);
  }

  function shapeOf(layer) {
    if (!Array.isArray(layer)) throw new Error('Ein Layer muss eine Liste sein.');
    return layer.map(shapeOfEntry);
  }

  function shapeSizeEntry(s) {
    if (s.t === 'null' || s.t === 'scalar') return 1;
    return s.len * shapeSizeEntry(s.child);
  }

  function shapeSize(shape) {
    var n = 0;
    shape.forEach(function (s) { n += shapeSizeEntry(s); });
    return n;
  }

  function shapesEqualEntry(a, b) {
    if (a.t !== b.t) return false;
    if (a.t === 'array') return a.len === b.len && shapesEqualEntry(a.child, b.child);
    return true;
  }

  function shapesEqual(a, b) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (!shapesEqualEntry(a[i], b[i])) return false;
    }
    return true;
  }

  function shapeToStringEntry(s) {
    if (s.t === 'null') return 'null';
    if (s.t === 'scalar') return 'Zahl';
    return 'Array[' + s.len + ' x ' + shapeToStringEntry(s.child) + ']';
  }

  function shapeToString(shape) {
    return '[' + shape.map(shapeToStringEntry).join(', ') + ']';
  }

  // --- Abflachen / Zurückformen ----------------------------------------------
  // flattenLayer: null -> [0], Zahl -> [Zahl], Array -> Einträge hintereinander.
  function flattenLayer(layer) {
    var flat = [];
    (function walk(entry) {
      if (entry === null || entry === undefined) { flat.push(0); return; }
      if (isNumber(entry)) { flat.push(entry); return; }
      if (Array.isArray(entry)) { entry.forEach(walk); return; }
      throw new Error('Layer-Eintrag muss null, eine Zahl oder ein Array sein.');
    })(layer);
    return flat;
  }

  // Schneller Formvergleich ohne neue Objekte: prüft Layer direkt gegen die
  // gespeicherte Form (gleiche Regeln wie shapesEqual(shapeOf(layer), shape):
  // bei Arrays zählt die Form des ersten Elements). Bei jedem Zweifel false –
  // dann läuft der alte Weg und wirft die gewohnte Fehlermeldung.
  function passtZurForm(v, s) {
    if (v === null || v === undefined) return s.t === 'null';
    if (typeof v === 'number') return isFinite(v) && s.t === 'scalar';
    if (Array.isArray(v)) {
      if (s.t !== 'array' || v.length === 0 || v.length !== s.len) return false;
      return passtZurForm(v[0], s.child);
    }
    return false;
  }
  function flattenInto(entry, flat) {
    if (entry === null || entry === undefined) { flat.push(0); return; }
    if (typeof entry === 'number' && isFinite(entry)) { flat.push(entry); return; }
    if (Array.isArray(entry)) {
      for (var i = 0; i < entry.length; i++) flattenInto(entry[i], flat);
      return;
    }
    throw new Error('Layer-Eintrag muss null, eine Zahl oder ein Array sein.');
  }

  function flattenWithShape(layer, shape) {
    if (Array.isArray(layer) && layer.length === shape.length) {
      var ok = true;
      for (var i = 0; i < shape.length; i++) {
        if (!passtZurForm(layer[i], shape[i])) { ok = false; break; }
      }
      if (ok) {
        var flat = [];
        for (var j = 0; j < layer.length; j++) flattenInto(layer[j], flat);
        return flat;
      }
    }
    if (!shapesEqual(shapeOf(layer), shape)) {
      throw new Error('Layer-Form passt nicht. Erwartet: ' + shapeToString(shape) +
        ', bekommen: ' + shapeToString(shapeOf(layer)));
    }
    return flattenLayer(layer);
  }

  // unflatten: baut aus einem flachen Vektor wieder die Listen-Form auf.
  // null-Einträge werden wieder null (nicht 0) – die Form bleibt erhalten.
  function unflatten(flat, shape) {
    var pos = 0;
    function buildEntry(s) {
      if (s.t === 'null') { pos += 1; return null; }
      if (s.t === 'scalar') { return flat[pos++]; }
      var arr = [];
      for (var i = 0; i < s.len; i++) arr.push(buildEntry(s.child));
      return arr;
    }
    var out = shape.map(buildEntry);
    if (pos !== flat.length) throw new Error('Flacher Vektor hat falsche Länge für diese Form.');
    return out;
  }

  function deepCopy(v) { return JSON.parse(JSON.stringify(v)); }

  // --- Verbindungs-Regeln ------------------------------------------------------
  // Eine Regel beschreibt, welche Quellen ein Ziel-Neuron bekommt.
  // Als String ('dense', 'oneToOne') oder als Objekt
  // ({ rule: 'stride', stride: 2 } / { rule: 'strideScatter', stride: 2, range: 1 }).
  function normalizeRule(rule) {
    if (rule === undefined || rule === null) return { rule: 'dense' };
    if (typeof rule === 'string') rule = { rule: rule };
    if (typeof rule !== 'object' || typeof rule.rule !== 'string') {
      throw new Error('Verbindungs-Regel muss ein Name oder ein Objekt mit "rule" sein.');
    }
    if (rule.rule === 'dense' || rule.rule === 'oneToOne') return { rule: rule.rule };
    if (rule.rule === 'stride' || rule.rule === 'strideScatter') {
      var stride = Math.floor(rule.stride === undefined ? 2 : rule.stride);
      if (stride < 1) throw new Error('Stride (Schrittweite) muss >= 1 sein.');
      if (rule.rule === 'stride') return { rule: 'stride', stride: stride };
      var range = Math.floor(rule.range === undefined ? 1 : rule.range);
      if (range < 0) throw new Error('Bereich (Streuung) muss >= 0 sein.');
      return { rule: 'strideScatter', stride: stride, range: range };
    }
    throw new Error('Unbekannte Verbindungs-Regel: ' + rule.rule);
  }

  // connectionsFor: ein Regel-Objekt je Übergang. Entweder eine Liste
  // (spec.connections, Länge = Anzahl Übergänge), eine einzelne Regel
  // für alle Übergänge (spec.connectionRule) oder Standard 'dense'.
  function connectionsFor(connections, connectionRule, count) {
    var out = [];
    if (connections !== undefined && connections !== null) {
      if (!Array.isArray(connections) || connections.length !== count) {
        throw new Error('connections braucht genau ' + count + ' Regeln (eine je Übergang).');
      }
      return connections.map(normalizeRule);
    }
    var eine = normalizeRule(connectionRule);
    for (var i = 0; i < count; i++) out.push(JSON.parse(JSON.stringify(eine)));
    return out;
  }

  // --- Paar-Regeln (Verbindungen zwischen zwei Elementen) -------------------
  // Eine Paar-Regel gilt nur für den Gewichts-Block zwischen zwei
  // Elementen (Quelle in Layer l, Ziel in Layer l+1). Paare ohne Regel
  // nehmen die Regel des Übergangs (connections[l]).
  // 'none' = Löschen (keine Verbindung), 'dense' = voll vernetzt,
  // 'narrow' = verengend (Schrittweite + Bereich; die Ziel-Größe
  // ergibt sich aus Quelle und Schrittweite),
  // 'conv' = Convolution (Schrittweite + Kernel + Anzahl; die
  // Ziel-Größe ergibt sich aus Quelle, Kernel und Schrittweite,
  // und der Ziel-Layer bekommt so viele Feature-Maps – Elemente –
  // wie Anzahl sagt).
  //
  // DIE REGEL GEHÖRT ZUM ELEMENT (seit 2026-12-11, v1.20): Jedes
  // Ziel-Element merkt sich seine Eingänge selbst – el.eingaenge ist
  // eine Liste [{ quelle: <id des Quell-Elements>, regel }, …].
  // Die Regel ist an die Element-IDs gebunden, nicht an Listen-
  // Positionen: Einfügen/Entfernen von Elementen verschiebt keine
  // Regeln, und ein Layer-Einfügen dazwischen löscht sie nicht –
  // sie ist dann nur inaktiv (Quelle nicht im unteren Layer) und
  // wirkt wieder, sobald die Elemente wieder benachbart sind
  // (Layer wieder entfernt). Wird das Quell-Element entfernt,
  // fällt sein Eintrag aus den Eingängen des Ziels weg.
  // Die Eingänge stehen in der JSON-Datei bei den Elementen
  // (elemente.hiddenElements/inputLayout/outputLayout).
  function normalizePairRule(rule) {
    if (typeof rule === 'string') rule = { rule: rule };
    if (typeof rule !== 'object' || typeof rule.rule !== 'string') {
      throw new Error('Paar-Regel muss ein Name oder ein Objekt mit "rule" sein.');
    }
    if (rule.rule === 'none' || rule.rule === 'dense') return { rule: rule.rule };
    if (rule.rule === 'narrow') {
      var stride = Math.floor(rule.stride === undefined ? 2 : rule.stride);
      if (stride < 1) throw new Error('Schrittweite muss >= 1 sein.');
      var range = Math.floor(rule.range === undefined ? 1 : rule.range);
      if (range < 1) throw new Error('Bereich muss >= 1 sein.');
      return { rule: 'narrow', stride: stride, range: range };
    }
    if (rule.rule === 'conv') {
      var cStride = Math.floor(rule.stride === undefined ? 1 : rule.stride);
      if (cStride < 1) throw new Error('Schrittweite muss >= 1 sein.');
      var kernel = Math.floor(rule.kernel === undefined ? 3 : rule.kernel);
      if (kernel < 1) throw new Error('Kernel muss >= 1 sein.');
      var count = Math.floor(rule.count === undefined ? 1 : rule.count);
      if (count < 1) throw new Error('Anzahl muss >= 1 sein.');
      // Padding (seit v1.38): Nullen um die Quelle – Standard 0 (kein
      // Padding, wie bisher); P = 1 bei Kernel 3 hält die Größe (Anleitung).
      // Nur gesetzt, wenn > 0 – so bleiben alte Regeln/Tests unverändert.
      var padding = Math.floor(rule.padding === undefined ? 0 : rule.padding);
      if (padding < 0) throw new Error('Padding muss >= 0 sein.');
      var out = { rule: 'conv', stride: cStride, kernel: kernel, count: count };
      if (padding > 0) out.padding = padding;
      return out;
    }
    if (rule.rule === 'pool') {
      // Max-Pooling (seit v1.38): Fenster x Fenster (2D) bzw. Fenster
      // lang (flach), Schrittweite – Standard 2x2, Schritt 2 (Anleitung):
      // halbiert Breite und Höhe, keine lernbaren Gewichte.
      var pStride = Math.floor(rule.stride === undefined ? 2 : rule.stride);
      if (pStride < 1) throw new Error('Schrittweite muss >= 1 sein.');
      var fenster = Math.floor(rule.fenster === undefined ? 2 : rule.fenster);
      if (fenster < 1) throw new Error('Fenster muss >= 1 sein.');
      return { rule: 'pool', stride: pStride, fenster: fenster };
    }
    throw new Error('Unbekannte Paar-Regel: ' + rule.rule);
  }

  // form2D(shape): { r, c }, wenn die Form genau ein 2D-Array ist
  // (Array aus Arrays aus Zahlen) – sonst null (flach behandeln).
  function form2D(shape) {
    if (!shape || shape.t !== 'array' || !shape.child || shape.child.t !== 'array') return null;
    if (!shape.child.child || shape.child.child.t !== 'scalar') return null;
    return { r: shape.len, c: shape.child.len };
  }

  // paarMaske(quellForm, quellGroesse, zielGroesse, regel): Maske
  // [Ziel x Quelle] für den Block zwischen zwei Elementen.
  // 'narrow': Anker ab der Ecke (0,0) in Schritten von stride; jeder
  // Anker erzeugt ein Ziel-Neuron und verbindet sein Feld (range x
  // range bei 2D, range lang bei flach) ab dem Anker. Verbindungen,
  // die über den Rand zeigen (ins Leere), entfallen. Die Anzahl der
  // Ziel-Neuronen ergibt sich aus den Ankern – sie wird nicht direkt
  // berechnet, sondern beim Setzen der Regel abgeleitet
  // (verengendZielGroesse).
  // 'conv': Wie 'narrow', aber das Feld ist der Kernel (kernel x
  // kernel bei 2D, kernel lang bei flach) und nur Anker, deren Feld
  // ganz in die Quelle passt, erzeugen ein Ziel-Neuron (kein
  // Beschneiden am Rand). Mit Padding (seit v1.38) startet der Anker
  // bei -Padding – Feld-Positionen außerhalb der Quelle sind Nullen
  // (Padding) und haben keine Verbindung. Die Ziel-Größe ergibt sich
  // aus Quelle, Kernel, Schrittweite und Padding (convZielGroesse).
  function paarMaske(quellForm, quellGroesse, zielGroesse, regel) {
    var mask = [];
    for (var j = 0; j < zielGroesse; j++) {
      var row = [];
      for (var k = 0; k < quellGroesse; k++) row.push(false);
      mask.push(row);
    }
    if (regel.rule === 'none') return mask;
    if (regel.rule === 'pool') return mask; // Max-Pooling: keine Listen-Einträge
    if (regel.rule === 'dense') {
      for (var a = 0; a < zielGroesse; a++) {
        for (var b = 0; b < quellGroesse; b++) mask[a][b] = true;
      }
      return mask;
    }
    if (regel.rule === 'conv') {
      var s = regel.stride, kernel = regel.kernel, pad = regel.padding || 0;
      if (quellForm) {
        var zielSpalten = Math.floor((quellForm.c - kernel + 2 * pad) / s) + 1;
        for (var j2 = 0; j2 < zielGroesse; j2++) {
          var ankerR = Math.floor(j2 / zielSpalten) * s - pad;
          var ankerC = (j2 % zielSpalten) * s - pad;
          for (var dr = 0; dr < kernel; dr++) {
            for (var dc = 0; dc < kernel; dc++) {
              var qr = ankerR + dr, qc = ankerC + dc;
              if (qr >= 0 && qr < quellForm.r && qc >= 0 && qc < quellForm.c) mask[j2][qr * quellForm.c + qc] = true;
            }
          }
        }
      } else {
        for (var j3 = 0; j3 < zielGroesse; j3++) {
          var anker = j3 * s - pad;
          for (var d = 0; d < kernel; d++) {
            if (anker + d >= 0 && anker + d < quellGroesse) mask[j3][anker + d] = true;
          }
        }
      }
      return mask;
    }
    var s2 = regel.stride, bereich = regel.range;
    if (quellForm) {
      var zielSpalten = Math.ceil(quellForm.c / s2);
      for (var j2 = 0; j2 < zielGroesse; j2++) {
        var ankerR = Math.floor(j2 / zielSpalten) * s2;
        var ankerC = (j2 % zielSpalten) * s2;
        for (var dr = 0; dr < bereich; dr++) {
          for (var dc = 0; dc < bereich; dc++) {
            var qr = ankerR + dr, qc = ankerC + dc;
            if (qr < quellForm.r && qc < quellForm.c) mask[j2][qr * quellForm.c + qc] = true;
          }
        }
      }
    } else {
      for (var j3 = 0; j3 < zielGroesse; j3++) {
        var anker = j3 * s2;
        for (var d = 0; d < bereich; d++) {
          if (anker + d < quellGroesse) mask[j3][anker + d] = true;
        }
      }
    }
    return mask;
  }

  // GETEILTER KERNEL (seit v1.29): Eine Convolution-Karte hat EINEN Kernel –
  // ein kleines Muster (Kernel x Kernel bei 2D-Quellen, Kernel lang bei
  // flachen), das über die ganze Quell-Map wandert. Alle Ziel-Neuronen
  // der Karte benutzen denselben Kernel an ihrer Anker-Position. Der
  // Kernel liegt auf dem Eingang des Ziel-Elements (e.kernel, flache
  // Liste) und wird einmal zufällig erzeugt und beim Training gemeinsam
  // geändert. In den Gewichts-Listen stehen für Convolution KEINE
  // Einträge mehr – sonst würde jedes Ziel-Neuron sein eigenes Muster
  // lernen. kernelOffsetFuer(karte, j, k): Index im flachen Kernel für
  // die Verbindung Ziel-Neuron j <- Quell-Neuron k – oder -1, wenn die
  // Verbindung kein Kernel-Eintrag ist (Anker-Rechnung wie in paarMaske).
  function kernelOffsetFuer(karte, j, k) {
    var jInEl = j - karte.dstStart, kInEl = k - karte.srcStart;
    var K = karte.regel.kernel, s = karte.regel.stride, p = karte.regel.padding || 0;
    if (karte.srcForm) {
      var zielSpalten = Math.floor((karte.srcForm.c - K + 2 * p) / s) + 1;
      var ankerR = Math.floor(jInEl / zielSpalten) * s - p;
      var ankerC = (jInEl % zielSpalten) * s - p;
      var srcR = Math.floor(kInEl / karte.srcForm.c);
      var srcC = kInEl % karte.srcForm.c;
      var dr = srcR - ankerR, dc = srcC - ankerC;
      if (dr < 0 || dr >= K || dc < 0 || dc >= K) return -1;
      return dr * K + dc;
    }
    var anker = jInEl * s - p;
    var d = kInEl - anker;
    if (d < 0 || d >= K) return -1;
    return d;
  }
  // kernelQuellNeuron(karte, j, o): Quell-Neuron (flach) für Ziel-Neuron
  // j und Kernel-Position o – oder -1, wenn die Position im Padding
  // liegt (kein Quell-Neuron, trägt 0 bei).
  function kernelQuellNeuron(karte, j, o) {
    var jInEl = j - karte.dstStart;
    var K = karte.regel.kernel, s = karte.regel.stride, p = karte.regel.padding || 0;
    if (karte.srcForm) {
      var zielSpalten = Math.floor((karte.srcForm.c - K + 2 * p) / s) + 1;
      var ankerR = Math.floor(jInEl / zielSpalten) * s - p;
      var ankerC = (jInEl % zielSpalten) * s - p;
      var dr = Math.floor(o / K), dc = o % K;
      var qr = ankerR + dr, qc = ankerC + dc;
      if (qr < 0 || qr >= karte.srcForm.r || qc < 0 || qc >= karte.srcForm.c) return -1;
      return karte.srcStart + qr * karte.srcForm.c + qc;
    }
    var q = karte.srcStart + jInEl * s - p + o;
    if (karte.srcN !== undefined && (q < karte.srcStart || q >= karte.srcStart + karte.srcN)) return -1;
    return q;
  }

  // maskFor: true, wo Ziel-Neuron j mit Quelle k verbunden ist.
  function maskFor(prevSize, nextSize, rule) {
    var mask = [];
    for (var j = 0; j < nextSize; j++) {
      var row = [];
      for (var k = 0; k < prevSize; k++) {
        var ok = false;
        if (rule.rule === 'dense') ok = true;
        else if (rule.rule === 'oneToOne') ok = (j === k);
        else if (rule.rule === 'stride') ok = (k === j * rule.stride);
        else if (rule.rule === 'strideScatter') ok = (k >= j * rule.stride - rule.range && k <= j * rule.stride + rule.range);
        row.push(ok);
      }
      mask.push(row);
    }
    return mask;
  }

  // GEWICHTE ALS LISTEN (seit 2026-12-11, v1.19): Eine Ziel-Neuron-Liste
  // enthält nur die Verbindungen, die es gibt – je Eintrag
  // { layer: Quell-Layer, k: Quell-Neuron, w: Gewicht }. Kein Eintrag =
  // keine Verbindung. weights[l] sind die Eingänge von Layer l+1 –
  // aus dem direkten Vorgänger (layer === l, Übergangs-Regel) und
  // aus früheren Layern (layer < l, Sprung-Verbindungen über
  // Paar-Regeln, seit v1.22). Listen sind sortiert nach (layer, k).
  // listeAusMaskenZeile(zeile, schicht): Liste aus einer Masken-Zeile –
  // ein Eintrag je verbundener Quelle, mit frischem Zufallsgewicht.
  function listeAusMaskenZeile(zeile, schicht) {
    var liste = [];
    for (var k = 0; k < zeile.length; k++) {
      if (zeile[k]) liste.push({ layer: schicht, k: k, w: randWeight() });
    }
    return liste;
  }
  // frischeListen(zeilen, spalten, regel, schicht): Gewichts-Listen
  // für einen ganzen Übergang – je Ziel-Neuron eine Liste aus der
  // Regel-Maske (Quell-Layer = schicht).
  function frischeListen(zeilen, spalten, regel, schicht) {
    var mask = maskFor(spalten, zeilen, regel);
    var out = [];
    for (var j = 0; j < zeilen; j++) out.push(listeAusMaskenZeile(mask[j], schicht));
    return out;
  }
  // zeileNeuAufbauen(altListe, schicht, maskenZeile): Die Einträge
  // aus Quell-Layer schicht in einer Ziel-Neuron-Liste neu aus der
  // Maske – verbundene Einträge behalten ihr Gewicht, neu verbundene
  // bekommen frische Zufallswerte, wegfallende fallen weg (kein
  // Eintrag mehr, keine 0). Einträge aus anderen Layern (Sprünge)
  // bleiben unangetastet.
  function zeileNeuAufbauen(altListe, schicht, maskenZeile) {
    var alt = {};
    var rest = [];
    altListe.forEach(function (e) {
      if (e.layer === schicht) alt[e.k] = e.w;
      else rest.push(e);
    });
    var neu = rest.slice();
    for (var k = 0; k < maskenZeile.length; k++) {
      if (!maskenZeile[k]) continue;
      neu.push({ layer: schicht, k: k, w: (alt[k] !== undefined ? alt[k] : randWeight()) });
    }
    neu.sort(function (a, b) { return (a.layer - b.layer) || (a.k - b.k); });
    return neu;
  }
  // blockNeuAufbauen(zeile, schicht, srcStart, blockZeile): Nur den
  // Block [srcStart, srcStart+blockZeile.length) der Einträge aus
  // Quell-Layer schicht in einer Ziel-Neuron-Liste neu aufbauen –
  // alle anderen Einträge (andere Layer, außerhalb des Blocks)
  // bleiben unangetastet.
  function blockNeuAufbauen(zeile, schicht, srcStart, blockZeile) {
    var ausserhalb = [], innerhalb = [];
    zeile.forEach(function (e) {
      if (e.layer === schicht && e.k >= srcStart && e.k < srcStart + blockZeile.length) {
        innerhalb.push({ layer: schicht, k: e.k - srcStart, w: e.w });
      } else ausserhalb.push(e);
    });
    var neuInnen = zeileNeuAufbauen(innerhalb, schicht, blockZeile).map(function (e) {
      return { layer: schicht, k: e.k + srcStart, w: e.w };
    });
    var neu = ausserhalb.concat(neuInnen);
    neu.sort(function (a, b) { return (a.layer - b.layer) || (a.k - b.k); });
    return neu;
  }

  // Namen prüfen/ergänzen: genau ein Name je Listen-Eintrag, sonst Fehler.
  // Ohne Angabe: Standardnamen ("Eintrag 0", "Ausgang 0", …).
  function namesFor(names, count, prefix) {
    if (names === undefined || names === null) {
      var auto = [];
      for (var i = 0; i < count; i++) auto.push(prefix + ' ' + i);
      return auto;
    }
    if (!Array.isArray(names) || names.length !== count) {
      throw new Error('Namen: Es braucht genau ' + count + ' Namen, es waren ' +
        (Array.isArray(names) ? names.length : 'keine Liste') + '.');
    }
    return names.map(function (n) { return String(n); });
  }
  // Layer-Namen: Input, Hidden 1, Hidden 2, …, Output. Falsche
  // Anzahl oder leere Namen = Standard-Namen für die Position.
  function layerNamesFor(names, hiddenAnzahl) {
    var standard = ['Input'];
    for (var i = 0; i < hiddenAnzahl; i++) standard.push('Hidden ' + (i + 1));
    standard.push('Output');
    if (!Array.isArray(names) || names.length !== standard.length) return standard;
    return names.map(function (n, i) {
      return (typeof n === 'string' && n.trim()) ? n : standard[i];
    });
  }

  function randomVector(n) {
    var v = [];
    for (var i = 0; i < n; i++) v.push(randWeight());
    return v;
  }

  // --- Das Netz ----------------------------------------------------------------
  function NN(spec) {
    spec = spec || {};
    if (!spec.inputExample) throw new Error('NN braucht ein inputExample (Beispiel-Input-Layer).');
    if (!spec.outputExample) throw new Error('NN braucht ein outputExample (Beispiel-Output-Layer).');
    this.inputShape = shapeOf(spec.inputExample);
    this.outputShape = shapeOf(spec.outputExample);
    this.inputSize = shapeSize(this.inputShape);
    this.outputSize = shapeSize(this.outputShape);
    // Namen je Listen-Eintrag (Input/Output). Falsche Anzahl = Fehler,
    // damit ein vergessener oder verrutschter Name sofort auffällt.
    this.inputNames = namesFor(spec.inputNames, this.inputShape.length, 'Eintrag');
    this.outputNames = namesFor(spec.outputNames, this.outputShape.length, 'Ausgang');
    this.hiddenSizes = (spec.hiddenSizes || []).map(function (n) {
      n = Math.floor(+n || 0);
      if (n < 1) throw new Error('Hidden-Layer brauchen Größe > 0.');
      return n;
    });
    this.activation = ACTIVATIONS[spec.activation || 'tanh'] ? (spec.activation || 'tanh') : 'tanh';
    this.layerSizes = [this.inputSize].concat(this.hiddenSizes, [this.outputSize]);
    this.name = spec.name || 'Netz';
    // LAYER-NAMEN (seit 2026-12-11): Jeder Layer hat einen Namen
    // (Input, Hidden 1, …, Output). Im Editor änderbar (renameLayer);
    // alte Dateien ohne layerNames bekommen die Standard-Namen.
    this.layerNames = layerNamesFor(spec.layerNames, this.hiddenSizes.length);
    // ELEMENTE (seit 2026-12-10): Jeder Layer besteht aus Elementen
    // (Einträgen der Layer-Liste). Input/Output haben ihre Einträge
    // schon (inputShape/outputShape + Namen), Hidden-Layer bekommen
    // ihre Elemente hier: je Hidden-Layer eine Liste mit je einem
    // Element { id, size, row, col, name, eingaenge }. Ein Element ist
    // eine Gruppe von Neuronen. row/col ist nur die Anordnung in der
    // 3D-Ansicht (Zeile/Spalte); die Reihenfolge in der Liste bestimmt
    // die Reihenfolge der Neuronen im flachen Vektor.
    // eingaenge (seit v1.20): die Eingangs-Verbindungen des Elements
    // als Liste [{ quelle: <id>, regel }, …] – das Element merkt
    // sich selbst, mit welchen anderen Elementen es wie verknüpft
    // ist (Typ und Typ-Einstellungen der Paar-Regel).
    // nextElementId: fortlaufende Nummer für neue Elemente.
    // Aus einer gespeicherten Datei (spec.elemente) übernehmen, sonst
    // neu aufbauen.
    this.nextElementId = 1;
    var self = this;
    function neuesElement(size, row, col, name) {
      return { id: self.nextElementId++, size: size, row: row, col: col, name: name || null, eingaenge: [] };
    }
    if (spec.elemente && spec.elemente.hiddenElements) {
      // Eigene Kopie – sonst würden Klon und Original dieselben
      // Element-Objekte (inkl. Kernel) teilen und sich gegenseitig ändern.
      this.hiddenElements = deepCopy(spec.elemente.hiddenElements);
      this.inputLayout = deepCopy(spec.elemente.inputLayout);
      this.outputLayout = deepCopy(spec.elemente.outputLayout);
      this.nextElementId = spec.elemente.nextElementId || 1;
      // IDs aus der Datei übernehmen, damit neue IDs nicht kollidieren.
      this.hiddenElements.forEach(function (liste) {
        liste.forEach(function (el) { if (el.id >= self.nextElementId) self.nextElementId = el.id + 1; });
      });
      this.inputLayout.forEach(function (el) { if (el.id >= self.nextElementId) self.nextElementId = el.id + 1; });
      this.outputLayout.forEach(function (el) { if (el.id >= self.nextElementId) self.nextElementId = el.id + 1; });
    } else {
      this.hiddenElements = this.hiddenSizes.map(function (n) {
        return [neuesElement(n, 0, 0, null)];
      });
      this.inputLayout = this.inputShape.map(function (s, i) {
        return neuesElement(shapeSizeEntry(s), 0, i, null);
      });
      this.outputLayout = this.outputShape.map(function (s, i) {
        return neuesElement(shapeSizeEntry(s), 0, i, null);
      });
    }
    // Eingänge normalisieren: alte Dateien haben noch keine.
    function eingaengeNormalisieren(liste) {
      liste.forEach(function (el) { if (el && !Array.isArray(el.eingaenge)) el.eingaenge = []; });
    }
    this.hiddenElements.forEach(eingaengeNormalisieren);
    eingaengeNormalisieren(this.inputLayout);
    eingaengeNormalisieren(this.outputLayout);
    // Eine Verbindungs-Regel je Übergang (Anzahl = Layer - 1).
    this.connections = connectionsFor(spec.connections, spec.connectionRule, this.layerSizes.length - 1);
    this.lastForward = null; // { flatInput, activations, zs, flatOutput, outputLayer }

    this.weights = [];
    this.biases = [];
    this._buildFreshWeights();
    // Einmal aufräumen: verengende Ziele auf die abgeleitete Größe
    // bringen, Paar-Blöcke aufbauen, Masken einhalten.
    this._nachStrukturAenderung();
  }

  NN.prototype._neuesElement = function (size, row, col, name) {
    return { id: this.nextElementId++, size: size, row: row, col: col, name: name || null, eingaenge: [] };
  };

  NN.prototype._buildFreshWeights = function () {
    this.weights = [];
    this.biases = [];
    for (var l = 1; l < this.layerSizes.length; l++) {
      this.weights.push(frischeListen(this.layerSizes[l], this.layerSizes[l - 1], this.connections[l - 1], l - 1));
      this.biases.push(randomVector(this.layerSizes[l]));
    }
  };

  // --- Elemente eines Layers -------------------------------------------------
  // elementListe(li): die Elemente des Layers li als Liste von
  // { id, size, row, col, name }. Input/Output: je Eintrag der
  // Layer-Liste (Name aus inputNames/outputNames, nicht aus dem
  // Element selbst). Hidden: hiddenElements[li-1].
  NN.prototype.elementListe = function (li) {
    li = Math.floor(li);
    if (li < 0 || li >= this.layerSizes.length) throw new Error('Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    if (li === 0) return this.inputLayout;
    if (li === this.layerSizes.length - 1) return this.outputLayout;
    return this.hiddenElements[li - 1];
  };

  // Namen: Jeder Layer und jedes Element kann einen Namen haben
  // (seit 2026-12-11, im Editor änderbar). Layer-Name: layerNames[li]
  // (Standard Input / Hidden 1, 2, … / Output). Element-Name: Input
  // und Output aus inputNames/outputNames, Hidden aus dem Element
  // selbst (name) oder – wenn keiner gesetzt ist – „Element N".
  NN.prototype.layerName = function (li) {
    li = Math.floor(li);
    if (li < 0 || li >= this.layerSizes.length) throw new Error('Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    return this.layerNames[li];
  };

  NN.prototype.renameLayer = function (li, name) {
    li = Math.floor(li);
    if (li < 0 || li >= this.layerSizes.length) throw new Error('Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    if (typeof name !== 'string' || !name.trim()) throw new Error('Layer braucht einen Namen.');
    this.layerNames[li] = name;
    return this.layerNames[li];
  };

  NN.prototype.elementName = function (li, ei) {
    var liste = this.elementListe(li);
    ei = Math.floor(ei);
    if (ei < 0 || ei >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    if (li === 0) return this.inputNames[ei];
    if (li === this.layerSizes.length - 1) return this.outputNames[ei];
    return liste[ei].name || ('Element ' + (ei + 1));
  };

  NN.prototype.renameElement = function (li, ei, name) {
    var liste = this.elementListe(li);
    ei = Math.floor(ei);
    if (ei < 0 || ei >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    if (typeof name !== 'string' || !name.trim()) throw new Error('Element braucht einen Namen.');
    if (li === 0) this.inputNames[ei] = name;
    else if (li === this.layerSizes.length - 1) this.outputNames[ei] = name;
    else liste[ei].name = name;
    return this.elementName(li, ei);
  };

  NN.prototype.elementStart = function (li, ei) {
    var liste = this.elementListe(li);
    ei = Math.floor(ei);
    if (ei < 0 || ei >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    var start = 0;
    for (var i = 0; i < ei; i++) start += liste[i].size;
    return start;
  };

  // _elementNachId(id): { li, ei } des Elements mit dieser id – oder
  // null, wenn es das Element nicht (mehr) gibt (z.B. nach dem
  // Entfernen). Die Paar-Regeln sind an IDs gebunden, nicht an
  // Listen-Positionen – so findet man ein Element auch nach
  // Einfügen/Entfernen wieder.
  NN.prototype._elementNachId = function (id) {
    for (var li = 0; li < this.layerSizes.length; li++) {
      var liste = this.elementListe(li);
      for (var ei = 0; ei < liste.length; ei++) {
        if (liste[ei].id === id) return { li: li, ei: ei };
      }
    }
    return null;
  };

  // _eingaengeAufraeumen(id): Alle Eingänge, die von dem Element mit
  // dieser id kommen, aus allen Elementen entfernen. Das Element
  // selbst ist weg – seine Verbindungen kann es nicht mehr geben.
  // (Die eigenen Eingänge des entfernten Elements fallen mit ihm weg.)
  NN.prototype._eingaengeAufraeumen = function (id) {
    for (var li = 0; li < this.layerSizes.length; li++) {
      this.elementListe(li).forEach(function (el) {
        if (!Array.isArray(el.eingaenge)) return;
        el.eingaenge = el.eingaenge.filter(function (e) { return e.quelle !== id; });
      });
    }
  };

  // Neuronen an flacher Position pos in Layer li einfügen (count Stück).
  // Bestehende Gewichte/Biases bleiben erhalten (sie rutschen nur nach
  // hinten); neue Neuronen bekommen frische Zufallsgewichte nach der
  // Regel der jeweiligen Verknüpfung, neue Biases frische Zufallswerte.
  NN.prototype._neuronenEinfuegen = function (li, pos, count) {
    var neuGroesse = this.layerSizes[li] + count;
    if (li > 0) {
      var regelRein = this.connections[li - 1];
      var maskRein = maskFor(this.layerSizes[li - 1], neuGroesse, regelRein);
      var neuRein = [];
      for (var j = 0; j < neuGroesse; j++) {
        // Alte Ziel-Neuronen: ihre Liste wandert mit (gleiche Quellen);
        // neue Ziel-Neuronen: frische Liste nach der Regel.
        var altJ = j < pos ? j : (j >= pos + count ? j - count : -1);
        if (altJ >= 0) neuRein.push(this.weights[li - 1][altJ]);
        else neuRein.push(listeAusMaskenZeile(maskRein[j], li - 1));
      }
      this.weights[li - 1] = neuRein;
      var neuBias = this.biases[li - 1].slice();
      for (var b = 0; b < count; b++) neuBias.splice(pos + b, 0, 0); // neue Biases starten bei 0
      this.biases[li - 1] = neuBias;
    }
    if (li < this.layerSizes.length - 1) {
      var regelRaus = this.connections[li];
      var maskRaus = maskFor(neuGroesse, this.layerSizes[li + 1], regelRaus);
      var neuRaus = [];
      for (var k = 0; k < this.layerSizes[li + 1]; k++) {
        var altListe = this.weights[li][k];
        var neuListe = [];
        // Alte Einträge aus diesem Layer übernehmen, Quelle rutscht
        // um count nach hinten; Sprünge aus früheren Layern bleiben.
        altListe.forEach(function (e) {
          if (e.layer === li) neuListe.push({ layer: li, k: e.k < pos ? e.k : e.k + count, w: e.w });
          else neuListe.push(e);
        });
        // Neue Quellen (pos..pos+count-1) nach der Regel verbinden.
        for (var s = pos; s < pos + count; s++) {
          if (maskRaus[k][s]) neuListe.push({ layer: li, k: s, w: randWeight() });
        }
        neuListe.sort(function (a, b) { return (a.layer - b.layer) || (a.k - b.k); });
        neuRaus.push(neuListe);
      }
      this.weights[li] = neuRaus;
      // Sprünge in alle weiteren Layer: Einträge, die von diesem Layer
      // kommen, rutschen um count nach hinten. Neue Quellen bekommen
      // ihre Sprung-Einträge erst über _paarBloeckeNeuAufbauen
      // (nach der gemerkten Paar-Regel).
      for (var L2 = li + 2; L2 < this.layerSizes.length; L2++) {
        for (var k2 = 0; k2 < this.weights[L2 - 1].length; k2++) {
          this.weights[L2 - 1][k2].forEach(function (e) {
            if (e.layer === li && e.k >= pos) e.k += count;
          });
        }
      }
    }
    this.layerSizes[li] = neuGroesse;
    if (li === 0) this.inputSize = neuGroesse;
    if (li === this.layerSizes.length - 1) this.outputSize = neuGroesse;
    if (li > 0 && li < this.layerSizes.length - 1) this.hiddenSizes[li - 1] = neuGroesse;
    this.lastForward = null;
  };

  // Neuronen an flacher Position pos in Layer li entfernen (count Stück).
  // Die Listen der entfernten Neuronen fallen weg; in allen späteren
  // Layern fallen die Einträge der entfernten Quellen weg, die übrigen
  // rutschen um count nach vorne – ihre Gewichte bleiben.
  NN.prototype._neuronenEntfernen = function (li, pos, count) {
    var neuGroesse = this.layerSizes[li] - count;
    if (neuGroesse < 1) throw new Error('Ein Layer braucht mindestens 1 Neuron.');
    if (li > 0) {
      this.weights[li - 1].splice(pos, count);
      this.biases[li - 1].splice(pos, count);
    }
    for (var L2 = li + 1; L2 < this.layerSizes.length; L2++) {
      for (var k = 0; k < this.weights[L2 - 1].length; k++) {
        var liste = this.weights[L2 - 1][k];
        var neu = [];
        for (var i = 0; i < liste.length; i++) {
          var e = liste[i];
          if (e.layer !== li) { neu.push(e); continue; }
          if (e.k >= pos && e.k < pos + count) continue; // Eintrag der entfernten Neuronen weg
          neu.push({ layer: li, k: e.k >= pos + count ? e.k - count : e.k, w: e.w });
        }
        this.weights[L2 - 1][k] = neu;
      }
    }
    this.layerSizes[li] = neuGroesse;
    if (li === 0) this.inputSize = neuGroesse;
    if (li === this.layerSizes.length - 1) this.outputSize = neuGroesse;
    if (li > 0 && li < this.layerSizes.length - 1) this.hiddenSizes[li - 1] = neuGroesse;
    this.lastForward = null;
  };

  // Neues Element in denselben Layer einfügen, relativ zum Element ei:
  // 'vor' = direkt davor in der Liste, gleiche Zeile, Spalte davor;
  // 'nach' = direkt danach, gleiche Zeile, Spalte danach;
  // 'ueber' = direkt davor in der Liste, neue Zeile darüber;
  // 'unter' = direkt danach in der Liste, neue Zeile darunter.
  // Größe: Hidden 16 Neuronen, Input/Output 1 Neuron (einzelner Wert,
  // Name "Neu"), wenn keine andere Größe angegeben ist.
  NN.prototype.insertElement = function (li, ei, richtung, groesse) {
    li = Math.floor(li); ei = Math.floor(ei);
    var liste = this.elementListe(li);
    if (ei < 0 || ei >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    if (richtung !== 'vor' && richtung !== 'nach' && richtung !== 'ueber' && richtung !== 'unter') {
      throw new Error('Richtung muss vor, nach, ueber oder unter sein.');
    }
    var istHidden = li > 0 && li < this.layerSizes.length - 1;
    if (groesse === undefined || groesse === null) groesse = istHidden ? 16 : 1;
    groesse = Math.floor(groesse);
    if (groesse < 1) throw new Error('Ein Element braucht Größe > 0.');
    var gewaehlt = liste[ei];
    var listenPos = (richtung === 'vor' || richtung === 'ueber') ? ei : ei + 1;
    var neuRow = gewaehlt.row, neuCol = gewaehlt.col;
    if (richtung === 'vor') {
      liste.forEach(function (el) { if (el.row === neuRow && el.col >= neuCol) el.col += 1; });
    } else if (richtung === 'nach') {
      neuCol = gewaehlt.col + 1;
      liste.forEach(function (el) { if (el.row === neuRow && el.col > gewaehlt.col) el.col += 1; });
    } else if (richtung === 'ueber') {
      neuRow = gewaehlt.row - 1;
      // Zelle in der neuen Zeile freihalten: Elemente dort ab dieser
      // Spalte nach rechts schieben.
      liste.forEach(function (el) { if (el.row === neuRow && el.col >= neuCol) el.col += 1; });
    } else {
      neuRow = gewaehlt.row + 1;
      liste.forEach(function (el) { if (el.row === neuRow && el.col >= neuCol) el.col += 1; });
    }
    // Flache Position des neuen Elements: Summe der Größen davor.
    var pos = 0;
    for (var i = 0; i < listenPos; i++) pos += liste[i].size;
    this._neuronenEinfuegen(li, pos, groesse);
    var neu = this._neuesElement(groesse, neuRow, neuCol, null);
    if (li === 0) {
      var name = 'Neu';
      var nr = 2;
      while (this.inputNames.indexOf(name) >= 0) { name = 'Neu ' + nr; nr += 1; }
      this.inputShape.splice(listenPos, 0, { t: 'scalar' });
      this.inputNames.splice(listenPos, 0, name);
      this.inputLayout.splice(listenPos, 0, neu);
    } else if (li === this.layerSizes.length - 1) {
      var name2 = 'Neu';
      var nr2 = 2;
      while (this.outputNames.indexOf(name2) >= 0) { name2 = 'Neu ' + nr2; nr2 += 1; }
      this.outputShape.splice(listenPos, 0, { t: 'scalar' });
      this.outputNames.splice(listenPos, 0, name2);
      this.outputLayout.splice(listenPos, 0, neu);
    } else {
      this.hiddenElements[li - 1].splice(listenPos, 0, neu);
    }
    // Die Regeln gehören zu den Elementen (IDs) – Einfügen verschiebt
    // keine Regeln, das neue Element hat noch keine Eingänge.
    this._nachStrukturAenderung();
    return this.layerSizes.slice();
  };

  // Ein einzelnes Element entfernen (seit 2026-12-11, aus dem
  // Editor-Menü „Entfernen"). Die Neuronen des Elements fallen weg,
  // der Rest rutscht nach (Gewichte/Biases bleiben, soweit sie
  // passen); der Eintrag verschwindet aus Form, Namen und Layout.
  // Das letzte Element eines Layers lässt sich so nicht entfernen –
  // dafür gibt es „Layer" im selben Menü (ganzen Layer entfernen).
  // Input-Element entfernen: Die Simulation muss den Eintrag danach
  // mitliefern (sonst passt die Input-Form nicht mehr); Output-
  // Element entfernen: Der Output hat einen Eintrag weniger.
  NN.prototype.removeElement = function (li, ei) {
    li = Math.floor(li); ei = Math.floor(ei);
    var liste = this.elementListe(li);
    if (ei < 0 || ei >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    if (liste.length <= 1) throw new Error('Das letzte Element eines Layers lässt sich nicht entfernen – nimm „Layer", um den ganzen Layer zu entfernen.');
    var el = liste[ei];
    var start = this.elementStart(li, ei);
    this._neuronenEntfernen(li, start, el.size);
    if (li === 0) {
      this.inputShape.splice(ei, 1);
      this.inputNames.splice(ei, 1);
      this.inputLayout.splice(ei, 1);
    } else if (li === this.layerSizes.length - 1) {
      this.outputShape.splice(ei, 1);
      this.outputNames.splice(ei, 1);
      this.outputLayout.splice(ei, 1);
    } else {
      this.hiddenElements[li - 1].splice(ei, 1);
    }
    // Die Eingänge des entfernten Elements fallen mit ihm weg; Eingänge
    // anderer Elemente, die von ihm kamen, werden aufgeräumt.
    this._eingaengeAufraeumen(el.id);
    this._nachStrukturAenderung();
    this.lastForward = null;
    return this.layerSizes.slice();
  };

  // Größe eines einzelnen Elements ändern (nur Hidden-Elemente;
  // Input/Output kommen aus der Simulation). Bestehende Gewichte
  // bleiben, soweit sie passen; neue Neuronen bekommen frische
  // Gewichte nach der Regel, neue Biases frische Zufallswerte.
  NN.prototype.resizeElement = function (li, ei, neueGroesse) {
    li = Math.floor(li); ei = Math.floor(ei);
    neueGroesse = Math.floor(neueGroesse);
    if (li < 1 || li >= this.layerSizes.length - 1) {
      throw new Error('Nur Hidden-Elemente lassen sich in der Größe ändern.');
    }
    if (!(neueGroesse >= 1)) throw new Error('Größe muss > 0 sein.');
    var liste = this.elementListe(li);
    if (ei < 0 || ei >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    var el = liste[ei];
    var start = this.elementStart(li, ei);
    if (neueGroesse === el.size) return this.layerSizes.slice();
    if (neueGroesse > el.size) {
      this._neuronenEinfuegen(li, start + el.size, neueGroesse - el.size);
    } else {
      this._neuronenEntfernen(li, start + neueGroesse, el.size - neueGroesse);
    }
    el.size = neueGroesse;
    el.form = null; // Größe von Hand geändert: die 2D-Anordnung gilt nicht mehr
    this._nachStrukturAenderung();
    return this.layerSizes.slice();
  };

  // Alle Einträge, die nach der Regel nicht verbunden sind, aus den
  // Listen entfernen. Wird nach train() und mutate() aufgerufen, damit
  // die Regel hält – train/mutate können keine Einträge hinzufügen,
  // also ist das dort ein No-op, schadet aber nicht.
  // _elementFuerNeuron(li, k): { ei, start } des Elements, in dem das
  // flache Neuron k des Layers li liegt – oder null.
  NN.prototype._elementFuerNeuron = function (li, k) {
    var liste = this.elementListe(li);
    if (!liste) return null; // kein solcher Layer
    var start = 0;
    for (var ei = 0; ei < liste.length; ei++) {
      if (k >= start && k < start + liste[ei].size) return { ei: ei, start: start };
      start += liste[ei].size;
    }
    return null;
  };

  // _paarRegelFuer(srcLi, srcEi, dstLi, dstEi): die Regel des Paars
  // (aus den Eingängen des Ziel-Elements) – oder null, wenn keine
  // gesetzt ist. Gilt auch für übersprungene Layer (dstLi > srcLi+1).
  NN.prototype._paarRegelFuer = function (srcLi, srcEi, dstLi, dstEi) {
    var srcEl = this.elementListe(srcLi)[srcEi];
    var dstEl = this.elementListe(dstLi)[dstEi];
    var gefunden = (dstEl.eingaenge || []).filter(function (e) { return e.quelle === srcEl.id; })[0];
    return gefunden ? gefunden.regel : null;
  };

  // _kernelLaenge(regel, srcLi, srcEi): Länge des Kernels (K*K bei 2D,
  // K bei flacher Quelle). _kernelNeu: frischer Zufalls-Kernel.
  NN.prototype._kernelLaenge = function (regel, srcLi, srcEi) {
    var form = this.elementForm(srcLi, srcEi);
    return form ? regel.kernel * regel.kernel : regel.kernel;
  };
  NN.prototype._kernelNeu = function (regel, srcLi, srcEi) {
    var n = this._kernelLaenge(regel, srcLi, srcEi);
    var k = [];
    for (var i = 0; i < n; i++) k.push(randWeight());
    return k;
  };
  // _kernelFuerEingang(dstLi, dstEi, eingang): Kernel des Eingangs –
  // anlegen, wenn er fehlt oder die Länge nicht mehr stimmt (Kernel-
  // Größe oder 2D/flach hat sich geändert). Gibt die Liste zurück.
  NN.prototype._kernelFuerEingang = function (dstLi, dstEi, eingang) {
    var src = this._elementNachId(eingang.quelle);
    if (!src || src.li >= dstLi) return null;
    var erwartet = this._kernelLaenge(eingang.regel, src.li, src.ei);
    if (!Array.isArray(eingang.kernel) || eingang.kernel.length !== erwartet) {
      eingang.kernel = this._kernelNeu(eingang.regel, src.li, src.ei);
    }
    return eingang.kernel;
  };
  // _biasFuerEingang(eingang): der geteilte Bias einer Convolution-Karte –
  // EINE Zahl je Karte (nicht je Ziel-Neuron), wie der Kernel auf dem
  // Eingang. Anlegen, wenn er fehlt (frisch gewürfelt).
  NN.prototype._biasFuerEingang = function (eingang) {
    if (typeof eingang.bias !== 'number' || !isFinite(eingang.bias)) {
      eingang.bias = randWeight();
    }
    return eingang.bias;
  };
  // convKarten(li, ei): Die Convolution-Eingänge des Elements – je Karte
  // { srcLi, srcEi, srcStart, srcForm, dstStart, regel, kernel, bias, eingang }.
  // bias ist der geteilte Bias der Karte, eingang der Eingang selbst
  // (train schreibt den Bias darüber zurück).
  // Öffentlich: der Editor liest damit die Kernel für Linien und Boxen.
  NN.prototype.convKarten = function (li, ei) {
    li = Math.floor(li); ei = Math.floor(ei);
    var dstEl = this.elementListe(li)[ei];
    var self = this;
    var karten = [];
    (dstEl.eingaenge || []).forEach(function (e) {
      if (!e.regel || e.regel.rule !== 'conv') return;
      var src = self._elementNachId(e.quelle);
      if (!src || src.li >= li) return;
      var kernel = self._kernelFuerEingang(li, ei, e);
      if (!kernel) return;
      karten.push({
        srcLi: src.li, srcEi: src.ei, srcStart: self.elementStart(src.li, src.ei),
        srcForm: self.elementForm(src.li, src.ei),
        srcN: self.elementListe(src.li)[src.ei].size,
        dstStart: self.elementStart(li, ei),
        regel: e.regel, kernel: kernel,
        bias: self._biasFuerEingang(e), eingang: e
      });
    });
    return karten;
  };
  // convVerbindungen(li, ei): Alle Convolution-Verbindungen des Elements
  // als Liste { srcLi, sj, tj, w } – Ziel-Neuron tj, Quell-Neuron sj,
  // Gewicht w aus dem geteilten Kernel. Öffentlich: der Editor zeichnet
  // damit die Linien (die Listen enthalten für Convolution keine Einträge).
  NN.prototype.convVerbindungen = function (li, ei) {
    var karten = this.convKarten(li, ei);
    var out = [];
    var dstEl = this.elementListe(li)[ei];
    karten.forEach(function (karte) {
      for (var tj = karte.dstStart; tj < karte.dstStart + dstEl.size; tj++) {
        for (var o = 0; o < karte.kernel.length; o++) {
          var w = karte.kernel[o];
          if (!w) continue;
          var sj = kernelQuellNeuron(karte, tj, o);
          if (sj < 0) continue; // Padding: keine Verbindung
          out.push({ srcLi: karte.srcLi, sj: sj, tj: tj, w: w });
        }
      }
    });
    return out;
  };
  // poolEingaenge(li, ei): Die Max-Pooling-Eingänge des Elements – je
  // { srcLi, srcStart, srcForm, srcN, dstStart, zielSpalten, stride,
  // fenster }. Ein Element kann mehrere Pool-Eingänge haben (aus
  // verschiedenen Quellen, gleiche Ziel-Größe) – forward nimmt das
  // Maximum über alle Fenster.
  NN.prototype.poolEingaenge = function (li, ei) {
    li = Math.floor(li); ei = Math.floor(ei);
    var dstEl = this.elementListe(li)[ei];
    var self = this;
    var pools = [];
    (dstEl.eingaenge || []).forEach(function (e) {
      if (!e.regel || e.regel.rule !== 'pool') return;
      var src = self._elementNachId(e.quelle);
      if (!src || src.li >= li) return;
      var srcForm = self.elementForm(src.li, src.ei);
      pools.push({
        srcLi: src.li, srcStart: self.elementStart(src.li, src.ei),
        srcForm: srcForm,
        srcN: self.elementListe(src.li)[src.ei].size,
        dstStart: self.elementStart(li, ei),
        zielSpalten: srcForm ? Math.floor((srcForm.c - e.regel.fenster) / e.regel.stride) + 1 : 0,
        stride: e.regel.stride, fenster: e.regel.fenster
      });
    });
    return pools;
  };
  // poolVerbindungen(li, ei): Alle Max-Pooling-Verbindungen des Elements
  // als Liste { srcLi, sj, tj, w } – Ziel-Neuron tj, Quell-Neuron sj
  // im Fenster. w ist 1 (Pooling hat kein Gewicht). Öffentlich: der
  // Editor zeichnet damit die Linien (die Listen enthalten für Pooling
  // keine Einträge).
  NN.prototype.poolVerbindungen = function (li, ei) {
    var pools = this.poolEingaenge(li, ei);
    var out = [];
    var dstEl = this.elementListe(li)[ei];
    var quellen = [];
    pools.forEach(function (pool) {
      for (var tj = pool.dstStart; tj < pool.dstStart + dstEl.size; tj++) {
        var n = poolQuellen(pool, tj, quellen);
        for (var o = 0; o < n; o++) {
          out.push({ srcLi: pool.srcLi, sj: quellen[o], tj: tj, w: 1 });
        }
      }
    });
    return out;
  };
  // _istConvZelle(dstLi, j, k): true, wenn die Zelle (Ziel j, Quelle k)
  // zu einer Convolution gehört – ihr Gewicht lebt im Kernel, nicht in
  // der Liste (sonst würde forward es doppelt zählen).
  NN.prototype._istConvZelle = function (dstLi, j, k) {
    var dst = this._elementFuerNeuron(dstLi, j);
    if (!dst) return false;
    var karten = this.convKarten(dstLi, dst.ei);
    for (var c = 0; c < karten.length; c++) {
      if (kernelOffsetFuer(karten[c], j, k) >= 0) return true;
    }
    return false;
  };

  NN.prototype.applyMasks = function () {
    var self = this;
    for (var l = 0; l < this.weights.length; l++) {
      var mask = this.maskeFuerUebergang(l); // Übergangs-Regel + Paar-Regeln (benachbart)
      var bloecke = {}; // "srcLi:srcEi:dstEi" -> Block-Maske (für Sprünge)
      for (var j = 0; j < this.weights[l].length; j++) {
        var liste = this.weights[l][j];
        var dst = self._elementFuerNeuron(l + 1, j);
        var neu = [];
        for (var i = 0; i < liste.length; i++) {
          var e = liste[i];
          // Eintrag ohne Quell-Layer (von Hand gebaut, alt) gilt als
          // Nachbar-Verbindung aus dem direkten Vorgänger.
          var schicht = (e.layer === undefined ? l : e.layer);
          if (schicht === l) {
            // Convolution-Zellen fallen aus der Liste – ihr Gewicht
            // lebt im Kernel (sonst würde forward es doppelt zählen).
            if (mask[j][e.k] && !self._istConvZelle(l + 1, j, e.k)) neu.push(e);
            continue;
          }
          // Sprung aus einem früheren Layer: nur die Paar-Regel des
          // Paars (Quell-Element -> Ziel-Element) erlaubt ihn.
          var src = self._elementFuerNeuron(schicht, e.k);
          if (!src || !dst) continue;
          var schluessel = schicht + ':' + src.ei + ':' + dst.ei;
          if (!Object.prototype.hasOwnProperty.call(bloecke, schluessel)) {
            var regel = self._paarRegelFuer(schicht, src.ei, l + 1, dst.ei);
            bloecke[schluessel] = regel
              ? paarMaske(self.elementForm(schicht, src.ei), self.elementListe(schicht)[src.ei].size, self.elementListe(l + 1)[dst.ei].size, regel)
              : null;
          }
          var block = bloecke[schluessel];
          if (block && block[j - dst.start][e.k - src.start] && !self._istConvZelle(l + 1, j, e.k)) neu.push(e);
        }
        this.weights[l][j] = neu;
      }
    }
    return this;
  };

  // gewicht(l, j, k): Das Gewicht der Verbindung von Quelle k zu Ziel j
  // im Übergang l (Quelle in Layer l) – oder 0, wenn es die Verbindung
  // nicht gibt. Die 0 ist hier nur der Lesewert für „keine Verbindung";
  // gespeichert wird nur, was verbunden ist.
  NN.prototype.gewicht = function (l, j, k) {
    l = Math.floor(l); j = Math.floor(j); k = Math.floor(k);
    if (l < 0 || l >= this.weights.length) throw new Error('Übergang muss 0..' + (this.weights.length - 1) + ' sein.');
    if (j < 0 || j >= this.weights[l].length) throw new Error('Ziel-Neuron muss 0..' + (this.weights[l].length - 1) + ' sein.');
    var liste = this.weights[l][j];
    for (var i = 0; i < liste.length; i++) {
      if (liste[i].layer === l && liste[i].k === k) return liste[i].w;
    }
    // Convolution: kein Listen-Eintrag – das Gewicht steht im geteilten
    // Kernel der Karte (gleiche Position = gleiches Gewicht).
    var dst = this._elementFuerNeuron(l + 1, j);
    if (dst) {
      var karten = this.convKarten(l + 1, dst.ei);
      for (var c = 0; c < karten.length; c++) {
        if (karten[c].srcLi !== l) continue;
        var off = kernelOffsetFuer(karten[c], j, k);
        if (off >= 0) return karten[c].kernel[off];
      }
    }
    return 0;
  };

  // istVerbunden(l, j, k): true, wenn es die Verbindung von Quelle k
  // zu Ziel j im Übergang l gibt (Eintrag in der Liste) – auch dann,
  // wenn ihr Gewicht (durch Training) 0 ist.
  NN.prototype.istVerbunden = function (l, j, k) {
    l = Math.floor(l); j = Math.floor(j); k = Math.floor(k);
    if (l < 0 || l >= this.weights.length) throw new Error('Übergang muss 0..' + (this.weights.length - 1) + ' sein.');
    if (j < 0 || j >= this.weights[l].length) throw new Error('Ziel-Neuron muss 0..' + (this.weights[l].length - 1) + ' sein.');
    var liste = this.weights[l][j];
    for (var i = 0; i < liste.length; i++) {
      if (liste[i].layer === l && liste[i].k === k) return true;
    }
    // Convolution: kein Listen-Eintrag – die Verbindung steht im Kernel.
    var dst = this._elementFuerNeuron(l + 1, j);
    if (dst) {
      var karten = this.convKarten(l + 1, dst.ei);
      for (var c = 0; c < karten.length; c++) {
        if (karten[c].srcLi !== l) continue;
        if (kernelOffsetFuer(karten[c], j, k) >= 0) return true;
      }
    }
    return false;
  };

  // gewichtVon(srcLi, k, dstLi, j) / istVerbundenVon(srcLi, k, dstLi, j):
  // Eine Verbindung zwischen beliebigen Layern – auch eine, die Layer
  // überspringt (srcLi < dstLi - 1). Lesewert 0 / false, wenn es sie
  // nicht gibt.
  NN.prototype.gewichtVon = function (srcLi, k, dstLi, j) {
    srcLi = Math.floor(srcLi); k = Math.floor(k); dstLi = Math.floor(dstLi); j = Math.floor(j);
    if (srcLi < 0 || srcLi >= this.layerSizes.length) throw new Error('Quell-Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    if (dstLi <= srcLi || dstLi >= this.layerSizes.length) throw new Error('Ziel-Layer muss nach dem Quell-Layer liegen.');
    if (j < 0 || j >= this.weights[dstLi - 1].length) throw new Error('Ziel-Neuron muss 0..' + (this.weights[dstLi - 1].length - 1) + ' sein.');
    var liste = this.weights[dstLi - 1][j];
    for (var i = 0; i < liste.length; i++) {
      if (liste[i].layer === srcLi && liste[i].k === k) return liste[i].w;
    }
    // Convolution (auch über Layer hinweg): Gewicht aus dem Kernel.
    var dst = this._elementFuerNeuron(dstLi, j);
    if (dst) {
      var karten = this.convKarten(dstLi, dst.ei);
      for (var c = 0; c < karten.length; c++) {
        if (karten[c].srcLi !== srcLi) continue;
        var off = kernelOffsetFuer(karten[c], j, k);
        if (off >= 0) return karten[c].kernel[off];
      }
    }
    return 0;
  };

  NN.prototype.istVerbundenVon = function (srcLi, k, dstLi, j) {
    srcLi = Math.floor(srcLi); k = Math.floor(k); dstLi = Math.floor(dstLi); j = Math.floor(j);
    if (srcLi < 0 || srcLi >= this.layerSizes.length) throw new Error('Quell-Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    if (dstLi <= srcLi || dstLi >= this.layerSizes.length) throw new Error('Ziel-Layer muss nach dem Quell-Layer liegen.');
    if (j < 0 || j >= this.weights[dstLi - 1].length) throw new Error('Ziel-Neuron muss 0..' + (this.weights[dstLi - 1].length - 1) + ' sein.');
    var liste = this.weights[dstLi - 1][j];
    for (var i = 0; i < liste.length; i++) {
      if (liste[i].layer === srcLi && liste[i].k === k) return true;
    }
    // Convolution (auch über Layer hinweg): Verbindung steht im Kernel.
    var dst = this._elementFuerNeuron(dstLi, j);
    if (dst) {
      var karten = this.convKarten(dstLi, dst.ei);
      for (var c = 0; c < karten.length; c++) {
        if (karten[c].srcLi !== srcLi) continue;
        if (kernelOffsetFuer(karten[c], j, k) >= 0) return true;
      }
    }
    return false;
  };

  // weightCount: Anzahl der echten Verbindungen (Listen-Einträge) plus Biases
  // plus Convolution-Kernel (ein Gewicht je Kernel-Position und Karte).
  // Bei Convolution zählt die Karte EINEN geteilten Bias statt je
  // Ziel-Neuron einen – die übrigen (Größe - 1) Biases zählen nicht.
  // Bei Max-Pooling zählt KEIN Bias – das Element hat keinen
  // (parameterfrei), alle seine (Größe) Biases zählen nicht. Hat ein
  // Element beides, gilt die Convolution-Regel (geteilten Bias).
  NN.prototype.weightCount = function () {
    var n = 0;
    this.weights.forEach(function (w) { w.forEach(function (liste) { n += liste.length; }); });
    this.biases.forEach(function (b) { n += b.length; });
    var self = this;
    for (var li = 1; li < this.layerSizes.length; li++) {
      this.elementListe(li).forEach(function (el, ei) {
        var karten = self.convKarten(li, ei);
        karten.forEach(function (karte) { n += karte.kernel.length; });
        if (karten.length) n -= (el.size - 1);
        else if (self.poolEingaenge(li, ei).length) n -= el.size;
      });
    }
    return n;
  };

  // Simulation -> NN: Input-Layer rein, Output-Layer raus. Jedes
  // Ziel-Neuron summiert seine Eingänge aus allen früheren Layern
  // (direkter Vorgänger und übersprungene Layer – der Eintrag trägt
  // seinen Quell-Layer bei sich).
  // _convPlan(): Die Convolution-Karten aller Elemente EINMAL je Durchgang
  // sammeln (statt je Neuron neu zu suchen – das war der größte
  // Zeitfresser bei Netzen mit Convolution). plan[li] ist die Liste der
  // Elemente des Layers li als { start, size, karten }; karten ist leer,
  // wenn das Element keine Convolution-Eingänge hat. Die Karten tragen
  // zusätzlich vorberechnete Werte (K, s, srcC, zielSpalten) für die
  // schnelle Quell-Neuron-Rechnung (gleiche Formeln wie kernelQuellNeuron).
  NN.prototype._convPlan = function () {
    // Schnelltest: Hat überhaupt ein Hidden-Element einen Convolution-
    // Eingang? Wenn nicht (die meisten Netze), gibt es keinen Plan (null)
    // und forward/train sparen sich die ganze Convolution-Arbeit.
    var hatConv = false;
    for (var hl = 0; hl < this.hiddenElements.length && !hatConv; hl++) {
      var hListe = this.hiddenElements[hl];
      for (var he = 0; he < hListe.length && !hatConv; he++) {
        var eg = hListe[he].eingaenge;
        if (!eg) continue;
        for (var hi = 0; hi < eg.length; hi++) {
          if (eg[hi].regel && eg[hi].regel.rule === 'conv') { hatConv = true; break; }
        }
      }
    }
    if (!hatConv) return null;
    var plan = [null];
    for (var li = 1; li < this.layerSizes.length; li++) {
      var liste = this.elementListe(li);
      var start = 0;
      var proLayer = [];
      for (var ei = 0; ei < liste.length; ei++) {
        var el = liste[ei];
        var karten = (el.eingaenge && el.eingaenge.length) ? this.convKarten(li, ei) : [];
        for (var c = 0; c < karten.length; c++) {
          var ka = karten[c];
          ka.K = ka.regel.kernel;
          ka.s = ka.regel.stride;
          ka.p = ka.regel.padding || 0;
          ka.srcC = ka.srcForm ? ka.srcForm.c : 0;
          ka.zielSpalten = ka.srcForm ? Math.floor((ka.srcForm.c - ka.K + 2 * ka.p) / ka.s) + 1 : 0;
        }
        proLayer.push({ start: start, size: el.size, karten: karten });
        start += el.size;
      }
      plan.push(proLayer);
    }
    return plan;
  };

  // _poolPlan(): Die Max-Pooling-Elemente je Layer – plan[li] ist die
  // Liste der Elemente als { start, size, pools }, pools ist die Liste
  // der Pool-Eingänge (poolEingaenge) oder []. null, wenn das Netz
  // kein Pooling hat. Der Plan wird einmal je forward/train-Pass
  // gesammelt (wie _convPlan), damit forward/train nicht je Neuron
  // die Eingänge suchen.
  NN.prototype._poolPlan = function () {
    var hatPool = false;
    for (var li0 = 1; li0 < this.layerSizes.length; li0++) {
      var liste0 = this.elementListe(li0);
      for (var ei0 = 0; ei0 < liste0.length; ei0++) {
        var eg0 = liste0[ei0].eingaenge || [];
        for (var i0 = 0; i0 < eg0.length; i0++) {
          if (eg0[i0].regel && eg0[i0].regel.rule === 'pool') { hatPool = true; break; }
        }
        if (hatPool) break;
      }
      if (hatPool) break;
    }
    if (!hatPool) return null;
    var plan = [null];
    for (var li = 1; li < this.layerSizes.length; li++) {
      var liste = this.elementListe(li);
      var start = 0;
      var proLayer = [];
      for (var ei = 0; ei < liste.length; ei++) {
        var el = liste[ei];
        var pools = (el.eingaenge && el.eingaenge.length) ? this.poolEingaenge(li, ei) : [];
        proLayer.push({ start: start, size: el.size, pools: pools });
        start += el.size;
      }
      plan.push(proLayer);
    }
    return plan;
  };

  // _kartenQuellen(karte, j, out): schreibt die Quell-Neuronen (flach)
  // aller Kernel-Positionen für Ziel-Neuron j nach out[0..K*K-1]
  // (bzw. out[0..K-1] bei flacher Quelle). Gleiche Reihenfolge wie
  // kernelQuellNeuron(karte, j, o) für o = 0, 1, 2, … – Positionen im
  // Padding bekommen -1 (kein Quell-Neuron, trägt 0 bei).
  function kartenQuellen(karte, j, out) {
    var jInEl = j - karte.dstStart, K = karte.K, s = karte.s, p = karte.p || 0;
    if (karte.srcForm) {
      var ankerR = Math.floor(jInEl / karte.zielSpalten) * s - p;
      var ankerC = (jInEl % karte.zielSpalten) * s - p;
      var o = 0;
      for (var dr = 0; dr < K; dr++) {
        var qr = ankerR + dr;
        for (var dc = 0; dc < K; dc++) {
          var qc = ankerC + dc;
          out[o++] = (qr < 0 || qr >= karte.srcForm.r || qc < 0 || qc >= karte.srcForm.c) ? -1 : karte.srcStart + qr * karte.srcC + qc;
        }
      }
    } else {
      var basis = karte.srcStart + jInEl * s - p;
      for (var o2 = 0; o2 < K; o2++) {
        var q = basis + o2;
        out[o2] = (karte.srcN !== undefined && (q < karte.srcStart || q >= karte.srcStart + karte.srcN)) ? -1 : q;
      }
    }
  }

  // poolQuellen(pool, j, out): schreibt die Quell-Neuronen (flach) des
  // Max-Pooling-Fensters für Ziel-Neuron j nach out – fenster x
  // fenster bei 2D-Quellen, fenster lang bei flachen. Gibt die Anzahl
  // der geschriebenen Quellen zurück. Das Fenster passt immer ganz in
  // die Quelle (die Ziel-Größe ergibt sich so, poolZielGroesse).
  function poolQuellen(pool, j, out) {
    var jInEl = j - pool.dstStart, s = pool.stride, f = pool.fenster;
    if (pool.srcForm) {
      var ankerR = Math.floor(jInEl / pool.zielSpalten) * s;
      var ankerC = (jInEl % pool.zielSpalten) * s;
      var o = 0;
      for (var dr = 0; dr < f; dr++) {
        var zeile = pool.srcStart + (ankerR + dr) * pool.srcForm.c + ankerC;
        for (var dc = 0; dc < f; dc++) out[o++] = zeile + dc;
      }
      return o;
    }
    var basis = pool.srcStart + jInEl * s;
    for (var o2 = 0; o2 < f; o2++) out[o2] = basis + o2;
    return f;
  }

  NN.prototype.forward = function (inputLayer) {
    return this._forward(inputLayer, this._convPlan(), this._poolPlan());
  };

  NN.prototype._forward = function (inputLayer, plan, poolPlan) {
    var flatInput = flattenWithShape(inputLayer, this.inputShape);
    var act = ACTIVATIONS[this.activation];
    var actFn = act.fn;
    var activations = [flatInput.slice()];
    var zs = [];
    var poolArgmax = [null]; // je Layer (Index = Layer): Argmax je Neuron (nur Pooling) – für train
    var quellen = [];
    for (var l = 0; l < this.weights.length; l++) {
      var next = [];
      var z = [];
      var wl = this.weights[l];
      var bl = this.biases[l];
      var aPrev = activations[l];
      var planL = plan ? plan[l + 1] : null;
      var poolPlanL = poolPlan ? poolPlan[l + 1] : null;
      var pe = 0; // Index des Elements, in dem Neuron j liegt
      var peP = 0;
      var poolArgmaxL = [];
      for (var j = 0; j < wl.length; j++) {
        // Convolution-Karten und Pool-Eingänge des Elements, in dem j
        // liegt – sie bestimmen den Bias: Conv-Karte -> geteilter
        // Karten-Bias, Pooling -> kein Bias (parameterfrei), sonst
        // je-Neuron-Bias.
        var karten = null, pools = null;
        if (planL) {
          while (pe < planL.length - 1 && j >= planL[pe].start + planL[pe].size) pe++;
          if (planL[pe] && j >= planL[pe].start && j < planL[pe].start + planL[pe].size) karten = planL[pe].karten;
        }
        if (poolPlanL) {
          while (peP < poolPlanL.length - 1 && j >= poolPlanL[peP].start + poolPlanL[peP].size) peP++;
          if (poolPlanL[peP] && j >= poolPlanL[peP].start && j < poolPlanL[peP].start + poolPlanL[peP].size) pools = poolPlanL[peP].pools;
        }
        var sum = (karten && karten.length) ? karten[0].bias : (pools && pools.length) ? 0 : bl[j];
        var liste = wl[j];
        for (var i = 0, n = liste.length; i < n; i++) {
          var e = liste[i];
          sum += e.w * (e.layer === l ? aPrev[e.k] : activations[e.layer][e.k]);
        }
        // Convolution: jede Karte trägt Kernel[o] * Aktivierung der
        // Quelle an der Anker-Position des Ziel-Neurons bei – der
        // Kernel ist geteilt, alle Positionen nutzen denselben.
        // Am schwarzen Rand trägt der Kernel nichts bei – die
        // Aktivierung dort ist tanh(Karten-Bias), für alle gleich.
        if (karten && karten.length) {
          for (var c = 0; c < karten.length; c++) {
            var karte = karten[c];
            var kern = karte.kernel, kn = kern.length;
            var aq = activations[karte.srcLi];
            kartenQuellen(karte, j, quellen);
            for (var o = 0; o < kn; o++) {
              if (quellen[o] < 0) continue; // Padding: kein Quell-Neuron, trägt 0 bei
              sum += kern[o] * aq[quellen[o]];
            }
          }
        }
        // Max-Pooling: der größte Wert im Fenster (über alle
        // Pool-Eingänge) – Argmax merken, damit train das Delta nur
        // dorthin schickt (alle anderen Quellen bekommen nichts).
        var argmax = null;
        if (pools && pools.length) {
          var best = -Infinity, bestA = -1, bestSrc = -1;
          for (var pc = 0; pc < pools.length; pc++) {
            var pd = pools[pc];
            var aqP = activations[pd.srcLi];
            var anzP = poolQuellen(pd, j, quellen);
            for (var po = 0; po < anzP; po++) {
              var vP = aqP[quellen[po]];
              if (vP > best) { best = vP; bestA = quellen[po]; bestSrc = pd.srcLi; }
            }
          }
          if (bestA >= 0) { sum += best; argmax = { srcLi: bestSrc, a: bestA }; }
        }
        poolArgmaxL.push(argmax);
        z.push(sum);
        next.push(actFn(sum));
      }
      zs.push(z);
      activations.push(next);
      poolArgmax.push(poolArgmaxL);
    }
    var current = activations[activations.length - 1];
    var outputLayer = unflatten(current, this.outputShape);
    this.lastForward = {
      flatInput: flatInput, activations: activations, zs: zs,
      poolArgmax: poolArgmax,
      flatOutput: current.slice(), outputLayer: outputLayer
    };
    return { outputLayer: outputLayer, flatOutput: current.slice(), activations: activations };
  };

  // Überwachtes Lernen: ein Schritt Backpropagation. Gibt den mittleren
  // quadratischen Fehler (MSE) vor dem Update zurück. Der Fehler
  // fließt über alle Verbindungen rückwärts – auch über übersprungene
  // Layer (jede Verbindung trägt w * delta zum Delta ihrer Quelle bei).
  NN.prototype.train = function (inputLayer, targetLayer, lr) {
    lr = (lr === undefined) ? 0.1 : lr;
    var target = flattenWithShape(targetLayer, this.outputShape);
    var plan = this._convPlan();
    var poolPlan = this._poolPlan();
    var res = this._forward(inputLayer, plan, poolPlan);
    var act = ACTIVATIONS[this.activation];
    var quellen = [];
    var L = this.weights.length; // Anzahl Übergänge; Layer = L+1
    var loss = 0;
    for (var i = 0; i < target.length; i++) {
      var d = res.flatOutput[i] - target[i];
      loss += d * d;
    }
    loss /= target.length;

    // Deltas: deltas[li] gehört zu Layer li.
    var deltas = new Array(L + 1);
    var outDelta = [];
    for (var j = 0; j < target.length; j++) {
      outDelta.push((res.flatOutput[j] - target[j]) * act.dfn(res.flatOutput[j], this.lastForward.zs[L - 1][j]));
    }
    deltas[L] = outDelta;
    for (var li = L - 1; li >= 1; li--) {
      var dPrev = [];
      for (var j2 = 0; j2 < this.layerSizes[li]; j2++) dPrev.push(0);
      // Jede Verbindung, die von Layer li kommt (in allen späteren
      // Layern), trägt w * delta zum Delta ihrer Quelle bei.
      for (var l2 = li; l2 < L; l2++) {
        var listen = this.weights[l2];
        for (var k = 0; k < listen.length; k++) {
          var listeK = listen[k];
          for (var i = 0; i < listeK.length; i++) {
            if (listeK[i].layer === li) dPrev[listeK[i].k] += listeK[i].w * deltas[l2 + 1][k];
          }
        }
        // Convolution: das Delta fließt über den geteilten Kernel
        // zurück – jede Karte trägt Kernel[o] * Delta ihres
        // Ziel-Neurons zum Delta der Quelle an der Anker-Position bei.
        var planL2 = plan ? plan[l2 + 1] : [];
        for (var dstEi = 0; dstEi < planL2.length; dstEi++) {
          var karten = planL2[dstEi].karten;
          for (var c = 0; c < karten.length; c++) {
            var karte = karten[c];
            if (karte.srcLi !== li) continue;
            var kern = karte.kernel, kn = kern.length;
            var dl = deltas[l2 + 1];
            for (var tj = 0; tj < planL2[dstEi].size; tj++) {
              var d = dl[karte.dstStart + tj];
              if (!d) continue;
              kartenQuellen(karte, karte.dstStart + tj, quellen);
              for (var o = 0; o < kn; o++) {
                if (quellen[o] < 0) continue; // Padding: kein Quell-Neuron
                dPrev[quellen[o]] += kern[o] * d;
              }
            }
          }
        }
        // Max-Pooling: Das Delta fließt nur zum Argmax-Neuron (dem
        // größten Wert im Fenster, gemerkt in forward) – alle anderen
        // Quellen des Fensters bekommen nichts.
        var pa = this.lastForward.poolArgmax ? this.lastForward.poolArgmax[l2 + 1] : null;
        if (pa) {
          for (var pk = 0; pk < pa.length; pk++) {
            var p = pa[pk];
            if (!p || p.srcLi !== li) continue;
            dPrev[p.a] += deltas[l2 + 1][pk];
          }
        }
      }
      for (var j3 = 0; j3 < dPrev.length; j3++) {
        dPrev[j3] *= act.dfn(this.lastForward.activations[li][j3], this.lastForward.zs[li - 1][j3]);
      }
      deltas[li] = dPrev;
    }

    // Update: Gewichte und Biases – nur die Einträge, die es gibt.
    for (var l3 = 0; l3 < L; l3++) {
      var planL3 = plan ? plan[l3 + 1] : [];
      var poolPlanL3 = poolPlan ? poolPlan[l3 + 1] : [];
      // Neuronen ohne eigenen Bias: Convolution-Elemente (ihr Bias
      // ist der geteilte Karten-Bias) und Pooling-Elemente (Pooling
      // hat keinen Bias) – der je-Neuron-Bias (biases) wird für sie
      // nicht benutzt und hier nicht aktualisiert.
      var keinBiasNeuron = [];
      for (var p3 = 0; p3 < planL3.length; p3++) {
        if (planL3[p3].karten && planL3[p3].karten.length) {
          for (var q3 = planL3[p3].start; q3 < planL3[p3].start + planL3[p3].size; q3++) keinBiasNeuron[q3] = true;
        }
      }
      for (var pp3 = 0; pp3 < poolPlanL3.length; pp3++) {
        if (poolPlanL3[pp3].pools && poolPlanL3[pp3].pools.length) {
          for (var qq3 = poolPlanL3[pp3].start; qq3 < poolPlanL3[pp3].start + poolPlanL3[pp3].size; qq3++) keinBiasNeuron[qq3] = true;
        }
      }
      for (var k2 = 0; k2 < this.weights[l3].length; k2++) {
        var liste2 = this.weights[l3][k2];
        for (var i2 = 0; i2 < liste2.length; i2++) {
          var e = liste2[i2];
          e.w -= lr * deltas[l3 + 1][k2] * this.lastForward.activations[e.layer][e.k];
        }
        if (!keinBiasNeuron[k2]) this.biases[l3][k2] -= lr * deltas[l3 + 1][k2];
      }
      // Convolution-Kernel: Gradienten aller Positionen einer Karte
      // sammeln und den Kernel einmal aktualisieren – so lernt die
      // Karte ein Muster, nicht je Position ein eigenes.
      for (var dstEi3 = 0; dstEi3 < planL3.length; dstEi3++) {
        var karten3 = planL3[dstEi3].karten;
        for (var c3 = 0; c3 < karten3.length; c3++) {
          var karte3 = karten3[c3];
          var grad = [];
          for (var o3 = 0; o3 < karte3.kernel.length; o3++) grad.push(0);
          var aq3 = this.lastForward.activations[karte3.srcLi];
          for (var tj3 = 0; tj3 < planL3[dstEi3].size; tj3++) {
            var j3 = karte3.dstStart + tj3;
            var d3 = deltas[l3 + 1][j3];
            if (!d3) continue;
            kartenQuellen(karte3, j3, quellen);
            for (var o3b = 0; o3b < grad.length; o3b++) {
              if (quellen[o3b] < 0) continue; // Padding: kein Quell-Neuron
              grad[o3b] += d3 * aq3[quellen[o3b]];
            }
          }
          for (var o3c = 0; o3c < karte3.kernel.length; o3c++) {
            karte3.kernel[o3c] -= lr * grad[o3c];
          }
        }
      }
      // Geteilter Bias der Karte: Gradienten aller Positionen
      // summieren und den Bias einmal aktualisieren (wie der Kernel) –
      // aber als MITTELWERT, nicht als Summe: Die Summe über alle
      // Positionen ist ~100x größer als ein je-Neuron-Update und
      // treibt den Bias in einem Schritt in die Sättigung (tanh -> +-1,
      // Gradient -> 0 -> das Netz lernt kaum noch). Der Mittelwert hat
      // dieselbe Größenordnung wie der alte je-Neuron-Update.
      for (var dstEiB = 0; dstEiB < planL3.length; dstEiB++) {
        var kartenB = planL3[dstEiB].karten;
        if (!kartenB || !kartenB.length) continue;
        var gradB = 0;
        for (var tjB = 0; tjB < planL3[dstEiB].size; tjB++) {
          gradB += deltas[l3 + 1][planL3[dstEiB].start + tjB];
        }
        kartenB[0].eingang.bias -= lr * gradB / planL3[dstEiB].size;
      }
    }
    // Kein applyMasks() mehr: train fügt keine Einträge hinzu und
    // entfernt keine – die Regeln halten seit der letzten
    // Strukturänderung (die ruft applyMasks selbst). Der Aufruf war ein
    // No-op, kostete aber bei Convolution-Netzen den größten Teil der Zeit.
    return loss;
  };

  // _schichtVerschieben(ab, delta, weg): Alle Gewichts-Einträge, deren
  // Quell-Layer >= ab ist, um delta verschieben (Layer eingefügt oder
  // entfernt). Einträge, deren Quell-Layer weg ist (weg >= 0), fallen
  // weg – ihre Quelle gibt es nicht mehr.
  NN.prototype._schichtVerschieben = function (ab, delta, weg) {
    for (var l = 0; l < this.weights.length; l++) {
      for (var j = 0; j < this.weights[l].length; j++) {
        var liste = this.weights[l][j];
        var neu = [];
        for (var i = 0; i < liste.length; i++) {
          var e = liste[i];
          if (weg >= 0 && e.layer === weg) continue; // Quelle weg
          if (e.layer >= ab) neu.push({ layer: e.layer + delta, k: e.k, w: e.w });
          else neu.push(e);
        }
        this.weights[l][j] = neu;
      }
    }
  };

  // Hidden-Layer an Position index einfügen (0 = erster Hidden-Layer,
  // index = Anzahl = am Ende). Die beiden betroffenen Verknüpfungen
  // (davor und dahinter) werden neu zufällig initialisiert – Gelerntes an
  // diesen Stellen geht verloren, alle anderen Gewichte bleiben erhalten.
  // rule: Verbindungs-Regel für die beiden neuen Verknüpfungen
  // (Standard 'dense' = vollständig wie bisher).
  NN.prototype.insertHiddenLayer = function (index, size, rule) {
    index = Math.floor(index === undefined ? this.hiddenSizes.length : index);
    size = Math.floor(size || 16);
    if (index < 0 || index > this.hiddenSizes.length) throw new Error('Einfüge-Position muss 0..' + this.hiddenSizes.length + ' sein.');
    if (size < 1) throw new Error('Hidden-Layer braucht Größe > 0.');
    var r = normalizeRule(rule);
    var p = index + 1; // Layer-Position des neuen Layers
    var prevSize = this.layerSizes[p - 1];
    var nextSize = this.layerSizes[p];
    // Quell-Layer ab p rutschen um 1 nach hinten (Sprung-Einträge
    // zeigen sonst auf den falschen Layer).
    this._schichtVerschieben(p, 1, -1);
    // Gewichte: alte Listen (p-1 -> p) ersetzen, neue Listen (neu -> p) einfügen.
    this.weights.splice(p - 1, 1, frischeListen(size, prevSize, r, p - 1));
    this.weights.splice(p, 0, frischeListen(nextSize, size, r, p));
    // Regeln: beide neuen Verknüpfungen bekommen die gewählte Regel.
    this.connections.splice(p - 1, 1, JSON.parse(JSON.stringify(r)));
    this.connections.splice(p, 0, JSON.parse(JSON.stringify(r)));
    // Die Paar-Regeln bleiben, wo sie sind – auf den Elementen. Ein
    // Layer dazwischen macht sie nicht mehr inaktiv (seit v1.22):
    // Die Verbindung überspringt den neuen Layer einfach und bleibt
    // aktiv, Größe und Sperre des Ziels bleiben wie sie waren.
    // Biases: neuer Bias gehört zum neuen Layer (Index p-1), alter rutscht nach.
    this.biases.splice(p - 1, 0, randomVector(size));
    this.hiddenSizes.splice(index, 0, size);
    this.hiddenElements.splice(index, 0, [this._neuesElement(size, 0, 0, null)]);
    // Neuer Layer bekommt den Standard-Namen seiner Position
    // („Hidden 2" für den zweiten Hidden-Layer); andere Namen bleiben.
    this.layerNames.splice(p, 0, 'Hidden ' + p);
    this.layerSizes = [this.inputSize].concat(this.hiddenSizes, [this.outputSize]);
    this.lastForward = null;
    this._nachStrukturAenderung();
    return this.layerSizes.slice();
  };

  // Hidden-Layer an Position index entfernen. Die beiden Nachbarn werden
  // direkt neu vernetzt (frische Zufallsgewichte) – Gelerntes an dieser
  // Stelle geht verloren, alle anderen Gewichte bleiben erhalten.
  // rule: Verbindungs-Regel für die neue direkte Verknüpfung
  // (Standard 'dense' = vollständig wie bisher).
  NN.prototype.removeHiddenLayer = function (index, rule) {
    index = Math.floor(index);
    if (this.hiddenSizes.length === 0) throw new Error('Kein Hidden-Layer zum Entfernen vorhanden.');
    if (index < 0 || index >= this.hiddenSizes.length) throw new Error('Entfern-Position muss 0..' + (this.hiddenSizes.length - 1) + ' sein.');
    var r = normalizeRule(rule);
    var p = index + 1; // Layer-Position des entfernten Layers
    var prevSize = this.layerSizes[p - 1];
    var nextSize = this.layerSizes[p + 1];
    // Gewichte: beide Listen um den Layer herum ersetzen durch neue.
    this.weights.splice(p - 1, 2, frischeListen(nextSize, prevSize, r, p - 1));
    // Quell-Layer oberhalb von p rutschen um 1 nach vorne; Einträge,
    // die vom entfernten Layer kamen, fallen weg.
    this._schichtVerschieben(p + 1, -1, p);
    // Regeln: beide alten Verknüpfungen ersetzen durch die neue Regel.
    this.connections.splice(p - 1, 2, JSON.parse(JSON.stringify(r)));
    // Die Elemente des entfernten Layers sind weg – Eingänge anderer
    // Elemente, die von ihnen kamen, werden aufgeräumt. Die Regeln
    // der übrigen Elemente bleiben: Eine Regel, deren Quelle jetzt
    // wieder direkt unter dem Ziel liegt, ist eine normale
    // Nachbar-Verbindung; eine, die weiter überspringt, bleibt ein
    // Sprung – beides wirkt weiter (seit v1.22).
    var self = this;
    this.hiddenElements[index].forEach(function (el) { self._eingaengeAufraeumen(el.id); });
    // Biases: Bias des entfernten Layers weg, Rest rutscht nach.
    this.biases.splice(p - 1, 1);
    this.hiddenSizes.splice(index, 1);
    this.hiddenElements.splice(index, 1);
    this.layerNames.splice(p, 1); // Name des entfernten Layers weg
    this.layerSizes = [this.inputSize].concat(this.hiddenSizes, [this.outputSize]);
    this.lastForward = null;
    this._nachStrukturAenderung();
    return this.layerSizes.slice();
  };

  // clone: schnelle Kopie ohne JSON-Umweg und ohne den Konstruktor
  // (der würfelt frische Gewichte und baut alle Masken auf – beides
  // wird hier gleich wieder verworfen). Ergebnis: dasselbe wie
  // NN.fromJSON(this.toJSON()). gewichteKopieren = false: Gewichte,
  // Biases und Kernel weglassen (mutate setzt sie selbst).
  NN.prototype._kopie = function (mitGewichten) {
    var c = Object.create(NN.prototype);
    c.inputShape = deepCopy(this.inputShape);
    c.outputShape = deepCopy(this.outputShape);
    c.inputSize = this.inputSize;
    c.outputSize = this.outputSize;
    c.inputNames = this.inputNames.slice();
    c.outputNames = this.outputNames.slice();
    c.hiddenSizes = this.hiddenSizes.slice();
    c.activation = this.activation;
    c.layerSizes = this.layerSizes.slice();
    c.name = this.name;
    c.layerNames = this.layerNames.slice();
    c.hiddenElements = deepCopy(this.hiddenElements);
    c.inputLayout = deepCopy(this.inputLayout);
    c.outputLayout = deepCopy(this.outputLayout);
    c.nextElementId = this.nextElementId;
    c.connections = deepCopy(this.connections);
    c.lastForward = null;
    c._strukturLaeuft = false;
    if (mitGewichten) {
      c.weights = this.weights.map(function (listen) {
        return listen.map(function (liste) {
          var n = new Array(liste.length);
          for (var i = 0; i < liste.length; i++) n[i] = { layer: liste[i].layer, k: liste[i].k, w: liste[i].w };
          return n;
        });
      });
      c.biases = this.biases.map(function (v) { return v.slice(); });
    }
    return c;
  };
  NN.prototype.clone = function () { return this._kopie(true); };

  // Größe eines Hidden-Layers ändern. Bestehende Gewichte und Biases
  // bleiben erhalten, soweit sie passen; neue Neuronen bekommen frische
  // Zufallsgewichte (nach der Regel der jeweiligen Verknüpfung), neue
  // Biases starten bei 0. Input-/Output-Layer haben eine feste Größe
  // aus der Simulation und lassen sich nicht ändern.
  NN.prototype.resizeLayer = function (li, newSize) {
    li = Math.floor(li);
    newSize = Math.floor(newSize);
    if (li < 1 || li > this.hiddenSizes.length) throw new Error('Nur Hidden-Layer lassen sich in der Größe ändern (Layer 1..' + this.hiddenSizes.length + ').');
    if (!(newSize >= 1)) throw new Error('Größe muss > 0 sein.');
    // Hat der Layer mehrere Elemente, gehört die Größe zum einzelnen
    // Element (resizeElement), nicht zum ganzen Layer.
    if (this.hiddenElements[li - 1].length !== 1) {
      throw new Error('Dieser Layer hat mehrere Elemente – bitte die Größe am Element ändern.');
    }
    return this.resizeElement(li, 0, newSize);
  };

  // Regel einer Verknüpfung neu setzen (Übergang l). Einträge, die nach
  // der neuen Regel verbunden bleiben, behalten ihren Wert; neu hinzu-
  // kommende Verbindungen bekommen frische Zufallswerte; wegfallende
  // fallen aus der Liste. So bleibt Gelerntes so weit wie möglich erhalten.
  NN.prototype.setConnectionRule = function (l, rule) {
    l = Math.floor(l);
    if (l < 0 || l >= this.connections.length) throw new Error('Übergang muss 0..' + (this.connections.length - 1) + ' sein.');
    var r = normalizeRule(rule);
    this.connections[l] = JSON.parse(JSON.stringify(r));
    // Zusammengesetzte Maske (mit Paar-Regeln): Zellen, die ein Paar
    // anders regelt, bleiben von der Übergangs-Regel unberührt.
    var neu = this.maskeFuerUebergang(l);
    for (var j = 0; j < this.weights[l].length; j++) {
      this.weights[l][j] = zeileNeuAufbauen(this.weights[l][j], l, neu[j]);
    }
    this.lastForward = null;
    return this.connections[l];
  };

  // Alle Verknüpfungen eines Layers (hinein und heraus) mit einer Regel
  // neu verbinden. Für den Input-Layer nur die hinaus, für den Output
  // nur die hinein.
  NN.prototype.reconnectLayer = function (li, rule) {
    li = Math.floor(li);
    if (li < 0 || li >= this.layerSizes.length) throw new Error('Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    var r = normalizeRule(rule);
    if (li > 0) this.setConnectionRule(li - 1, r);
    if (li < this.layerSizes.length - 1) this.setConnectionRule(li, r);
    return this.connections.slice();
  };

  // --- Verbindungen zwischen zwei Elementen (seit 2026-12-11, v1.18) --------
  // elementForm(li, ei): Die 2D-Form eines Elements als Quelle für
  // „verengend" ({r, c}), oder null für flache Elemente.
  // Input/Output: aus der gespeicherten Form (inputShape/outputShape);
  // Hidden: aus el.form (gesetzt, wenn das Element selbst Ziel einer
  // verengenden Verbindung ist), sonst flach.
  NN.prototype.elementForm = function (li, ei) {
    var liste = this.elementListe(li);
    ei = Math.floor(ei);
    if (ei < 0 || ei >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    if (li === 0) return form2D(this.inputShape[ei]);
    if (li === this.layerSizes.length - 1) return form2D(this.outputShape[ei]);
    return liste[ei].form || null;
  };

  // verengendZielGroesse(li, srcEi, schritt): Wie viele Neuronen das
  // Ziel-Element bekommt, wenn die Verbindung vom Element srcEi
  // (Layer li) „verengend" ist (Schrittweite schritt) – das Ziel kann
  // auch in einem späteren Layer liegen (Sprung). Die Anker laufen ab
  // der Ecke (0,0) in Schritten von schritt über die Quelle; jeder
  // Anker erzeugt ein Ziel-Neuron.
  // 2D-Quelle (r x c): ceil(r/schritt) x ceil(c/schritt) Neuronen;
  // flache Quelle (n): ceil(n/schritt). Gibt { groesse, form } zurück
  // (form = {r, c} bei 2D, sonst null).
  NN.prototype.verengendZielGroesse = function (li, srcEi, schritt) {
    li = Math.floor(li); srcEi = Math.floor(srcEi);
    schritt = Math.floor(schritt);
    if (li < 0 || li >= this.layerSizes.length - 1) throw new Error('Quell-Layer muss 0..' + (this.layerSizes.length - 2) + ' sein.');
    if (!(schritt >= 1)) throw new Error('Schrittweite muss >= 1 sein.');
    var liste = this.elementListe(li);
    if (srcEi < 0 || srcEi >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    var form = this.elementForm(li, srcEi);
    if (form) {
      var zr = Math.ceil(form.r / schritt), zc = Math.ceil(form.c / schritt);
      return { groesse: zr * zc, form: { r: zr, c: zc } };
    }
    var n = liste[srcEi].size;
    return { groesse: Math.ceil(n / schritt), form: null };
  };

  // convZielGroesse(li, srcEi, stride, kernel, padding): Wie viele
  // Neuronen das Ziel-Element bekommt, wenn die Verbindung vom
  // Element srcEi (Layer li) eine Convolution ist – das Ziel kann auch
  // in einem späteren Layer liegen (Sprung). Ohne Padding nur Anker,
  // deren Kernel-Feld ganz in die Quelle passt (kein Beschneiden am
  // Rand). Mit Padding (seit v1.38) startet der Anker bei -Padding –
  // Feld-Positionen außerhalb der Quelle sind Nullen, die Größe
  // bleibt erhalten: (W - F + 2P) / S + 1 (Anleitung).
  // 2D-Quelle (r x c): floor((r-kernel+2*padding)/stride)+1 x
  // floor((c-kernel+2*padding)/stride)+1 Neuronen; flache Quelle (n):
  // floor((n-kernel+2*padding)/stride)+1. Gibt { groesse, form }
  // zurück (form = {r, c} bei 2D, sonst null). Kernel größer als die
  // Quelle (mit Padding) geht nicht.
  NN.prototype.convZielGroesse = function (li, srcEi, stride, kernel, padding) {
    li = Math.floor(li); srcEi = Math.floor(srcEi);
    stride = Math.floor(stride); kernel = Math.floor(kernel);
    padding = Math.floor(padding === undefined ? 0 : padding);
    if (li < 0 || li >= this.layerSizes.length - 1) throw new Error('Quell-Layer muss 0..' + (this.layerSizes.length - 2) + ' sein.');
    if (!(stride >= 1)) throw new Error('Schrittweite muss >= 1 sein.');
    if (!(kernel >= 1)) throw new Error('Kernel muss >= 1 sein.');
    if (!(padding >= 0)) throw new Error('Padding muss >= 0 sein.');
    var liste = this.elementListe(li);
    if (srcEi < 0 || srcEi >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    var form = this.elementForm(li, srcEi);
    if (form) {
      var zr = Math.floor((form.r - kernel + 2 * padding) / stride) + 1, zc = Math.floor((form.c - kernel + 2 * padding) / stride) + 1;
      if (zr < 1 || zc < 1) throw new Error('Kernel ' + kernel + ' ist größer als die Quelle (' + form.r + '×' + form.c + ').');
      return { groesse: zr * zc, form: { r: zr, c: zc } };
    }
    var n = liste[srcEi].size;
    var g = Math.floor((n - kernel + 2 * padding) / stride) + 1;
    if (g < 1) throw new Error('Kernel ' + kernel + ' ist größer als die Quelle (' + n + ' Neuronen).');
    return { groesse: g, form: null };
  };

  // poolZielGroesse(li, srcEi, stride, fenster): Wie viele Neuronen
  // das Ziel-Element bekommt, wenn die Verbindung vom Element srcEi
  // (Layer li) ein Max-Pooling ist – (W - F) / S + 1 (Anleitung, kein
  // Padding). 2D-Quelle (r x c): floor((r-fenster)/stride)+1 x
  // floor((c-fenster)/stride)+1 Neuronen; flache Quelle (n):
  // floor((n-fenster)/stride)+1. Gibt { groesse, form } zurück
  // (form = {r, c} bei 2D, sonst null). Fenster größer als die
  // Quelle geht nicht.
  NN.prototype.poolZielGroesse = function (li, srcEi, stride, fenster) {
    li = Math.floor(li); srcEi = Math.floor(srcEi);
    stride = Math.floor(stride); fenster = Math.floor(fenster);
    if (li < 0 || li >= this.layerSizes.length - 1) throw new Error('Quell-Layer muss 0..' + (this.layerSizes.length - 2) + ' sein.');
    if (!(stride >= 1)) throw new Error('Schrittweite muss >= 1 sein.');
    if (!(fenster >= 1)) throw new Error('Fenster muss >= 1 sein.');
    var liste = this.elementListe(li);
    if (srcEi < 0 || srcEi >= liste.length) throw new Error('Element muss 0..' + (liste.length - 1) + ' sein.');
    var form = this.elementForm(li, srcEi);
    if (form) {
      var zr = Math.floor((form.r - fenster) / stride) + 1, zc = Math.floor((form.c - fenster) / stride) + 1;
      if (zr < 1 || zc < 1) throw new Error('Fenster ' + fenster + ' ist größer als die Quelle (' + form.r + '×' + form.c + ').');
      return { groesse: zr * zc, form: { r: zr, c: zc } };
    }
    var n = liste[srcEi].size;
    var g = Math.floor((n - fenster) / stride) + 1;
    if (g < 1) throw new Error('Fenster ' + fenster + ' ist größer als die Quelle (' + n + ' Neuronen).');
    return { groesse: g, form: null };
  };

  // _abgeleiteteGroesse(srcLi, srcEi, regel): Die Größe, die sich
  // für das Ziel einer abgeleiteten Regel ergibt – 'narrow'
  // (verengendZielGroesse), 'conv' (convZielGroesse) oder 'pool'
  // (poolZielGroesse).
  NN.prototype._abgeleiteteGroesse = function (srcLi, srcEi, regel) {
    if (regel.rule === 'narrow') return this.verengendZielGroesse(srcLi, srcEi, regel.stride);
    if (regel.rule === 'conv') return this.convZielGroesse(srcLi, srcEi, regel.stride, regel.kernel, regel.padding || 0);
    if (regel.rule === 'pool') return this.poolZielGroesse(srcLi, srcEi, regel.stride, regel.fenster);
    throw new Error('Keine abgeleitete Größe für Regel ' + regel.rule);
  };

  // maskeFuerUebergang(l): Die Maske für den ganzen Übergang l –
  // erst die Regel des Übergangs, dann überschreibt jede Paar-Regel
  // ihren Block zwischen den beiden Elementen. Die Regeln stehen auf
  // den Ziel-Elementen (eingaenge); eine Regel wirkt hier nur, wenn
  // ihre Quelle im unteren Layer l liegt. Regeln aus früheren Layern
  // (Sprünge) gehören nicht zu diesem Übergang – sie wirken in
  // _paarBloeckeNeuAufbauen und applyMasks.
  NN.prototype.maskeFuerUebergang = function (l) {
    l = Math.floor(l);
    if (l < 0 || l >= this.connections.length) throw new Error('Übergang muss 0..' + (this.connections.length - 1) + ' sein.');
    var mask = maskFor(this.layerSizes[l], this.layerSizes[l + 1], this.connections[l]);
    var self = this;
    var dstListe = this.elementListe(l + 1);
    dstListe.forEach(function (dstEl, dstEi) {
      (dstEl.eingaenge || []).forEach(function (e) {
        var src = self._elementNachId(e.quelle);
        if (!src || src.li !== l) return; // Quelle nicht im unteren Layer: gemerkt, inaktiv
        var srcListe = self.elementListe(l);
        var srcEl = srcListe[src.ei];
        var block = paarMaske(self.elementForm(l, src.ei), srcEl.size, dstEl.size, e.regel);
        var srcStart = self.elementStart(l, src.ei), dstStart = self.elementStart(l + 1, dstEi);
        for (var j = 0; j < dstEl.size; j++) {
          for (var k = 0; k < srcEl.size; k++) {
            mask[dstStart + j][srcStart + k] = block[j][k];
          }
        }
      });
    });
    return mask;
  };

  // paarRegel(srcLi, srcEi, dstLi, dstEi): Die Regel für das
  // Element-Paar (Quelle in Layer srcLi, Ziel in Layer dstLi) – oder
  // null, wenn keine gesetzt ist. Die Regel steht auf dem
  // Ziel-Element (eingaenge). Das Ziel kann auch Layer überspringen
  // (dstLi > srcLi + 1); ohne Regel gilt für benachbarte Layer die
  // Regel des Übergangs (Standard 'dense'), für Sprünge gilt ohne
  // Regel: keine Verbindung.
  NN.prototype.paarRegel = function (srcLi, srcEi, dstLi, dstEi) {
    srcLi = Math.floor(srcLi); srcEi = Math.floor(srcEi); dstLi = Math.floor(dstLi); dstEi = Math.floor(dstEi);
    if (srcLi < 0 || srcLi >= this.layerSizes.length) throw new Error('Quell-Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    if (dstLi <= srcLi || dstLi >= this.layerSizes.length) throw new Error('Ziel-Layer muss nach dem Quell-Layer liegen.');
    var liste = this.elementListe(srcLi), zielListe = this.elementListe(dstLi);
    if (srcEi < 0 || srcEi >= liste.length) throw new Error('Quell-Element muss 0..' + (liste.length - 1) + ' sein.');
    if (dstEi < 0 || dstEi >= zielListe.length) throw new Error('Ziel-Element muss 0..' + (zielListe.length - 1) + ' sein.');
    var r = this._paarRegelFuer(srcLi, srcEi, dstLi, dstEi);
    return r ? JSON.parse(JSON.stringify(r)) : null;
  };

  // setzePaarRegel(srcLi, srcEi, dstLi, dstEi, regel): Die Verbindungen
  // zwischen zwei Elementen bearbeiten (Verbindungen-Fenster im
  // Editor). Das Ziel kann auch Layer überspringen (dstLi > srcLi+1).
  // regel: 'none' (Löschen – alle Verbindungen weg), 'dense' (voll
  // vernetzt), { rule: 'narrow', stride, range } (verengend),
  // { rule: 'conv', stride, kernel, count, padding } (Convolution –
  // padding 0 = kein Padding, 1 bei Kernel 3 hält die Größe) oder
  // { rule: 'pool', stride, fenster } (Max-Pooling – kein Gewicht).
  // Bei 'narrow'/'conv'/'pool' bekommt das Ziel-Element die Größe,
  // die sich aus Quelle und Schrittweite (und Kernel/Fenster) ergibt
  // (verengendZielGroesse/convZielGroesse/poolZielGroesse); danach
  // lässt sich seine Größe von Hand nicht mehr ändern
  // (istGroesseGesperrt), solange die abgeleitete Verbindung steht.
  // 'narrow'/'conv'/'pool' gehen nur in ein Hidden-Element – der
  // Output kommt aus der Simulation. Hat das Ziel schon eine andere
  // abgeleitete Verbindung mit einer anderen Größe, geht es nicht
  // (erst die andere ändern oder löschen). Bei 'conv' bekommt der
  // Ziel-Layer so viele Feature-Maps (Elemente) mit dieser Regel, wie
  // count sagt (_featureMapsAnpassen). Einträge im Block: verbunden
  // bleibende behalten ihren Wert, neu verbundene bekommen frische
  // Zufallswerte, wegfallende fallen aus der Liste.
  NN.prototype.setzePaarRegel = function (srcLi, srcEi, dstLi, dstEi, regel) {
    srcLi = Math.floor(srcLi); srcEi = Math.floor(srcEi); dstLi = Math.floor(dstLi); dstEi = Math.floor(dstEi);
    if (srcLi < 0 || srcLi >= this.layerSizes.length) throw new Error('Quell-Layer muss 0..' + (this.layerSizes.length - 1) + ' sein.');
    if (dstLi <= srcLi || dstLi >= this.layerSizes.length) throw new Error('Ziel-Layer muss nach dem Quell-Layer liegen.');
    var liste = this.elementListe(srcLi), zielListe = this.elementListe(dstLi);
    if (srcEi < 0 || srcEi >= liste.length) throw new Error('Quell-Element muss 0..' + (liste.length - 1) + ' sein.');
    if (dstEi < 0 || dstEi >= zielListe.length) throw new Error('Ziel-Element muss 0..' + (zielListe.length - 1) + ' sein.');
    var r = normalizePairRule(regel);
    var abgeleitet = null;
    if (r.rule === 'narrow' || r.rule === 'conv' || r.rule === 'pool') {
      var typName = r.rule === 'narrow' ? 'Verengend' : (r.rule === 'conv' ? 'Convolution' : 'Max-Pooling');
      if (dstLi <= 0 || dstLi >= this.layerSizes.length - 1) {
        throw new Error(typName + ' geht nur in ein Hidden-Element – die Größe des Outputs kommt aus der Simulation.');
      }
      abgeleitet = this._abgeleiteteGroesse(srcLi, srcEi, r);
      // Zweite abgeleitete Verbindung ins selbe Ziel mit anderer
      // Größe geht nicht – das Ziel kann nur eine Größe haben.
      // Nur Regeln aus früheren Layern zählen (aktive Eingänge).
      var self = this;
      (zielListe[dstEi].eingaenge || []).forEach(function (e) {
        if (e.quelle === liste[srcEi].id) return; // dieselbe Verbindung
        if (!e.regel || (e.regel.rule !== 'narrow' && e.regel.rule !== 'conv' && e.regel.rule !== 'pool')) return;
        var src = self._elementNachId(e.quelle);
        if (!src || src.li >= dstLi) return; // Quelle nicht in einem früheren Layer
        var andereGroesse = self._abgeleiteteGroesse(src.li, src.ei, e.regel).groesse;
        if (andereGroesse !== abgeleitet.groesse) {
          throw new Error('„' + self.elementName(dstLi, dstEi) + '" bekommt schon eine abgeleitete Verbindung (verengend, Convolution oder Max-Pooling) von „' + self.elementName(src.li, src.ei) + '" (' + andereGroesse + ' Neuronen) – die neue ergäbe ' + abgeleitet.groesse + '. Erst die andere Verbindung ändern oder löschen.');
        }
      });
    }
    // Die Regel steht auf dem Ziel-Element (eingaenge): es merkt
    // sich, von welchem Element es mit welchem Typ verbunden ist.
    var eingaenge = zielListe[dstEi].eingaenge || (zielListe[dstEi].eingaenge = []);
    var quelleId = liste[srcEi].id;
    var idx = -1;
    eingaenge.forEach(function (e, i) { if (e.quelle === quelleId) idx = i; });
    var altRegel = idx >= 0 ? eingaenge[idx].regel : null;
    var altKernel = idx >= 0 ? eingaenge[idx].kernel : null;
    var altBias = (idx >= 0 && typeof eingaenge[idx].bias === 'number' && isFinite(eingaenge[idx].bias)) ? eingaenge[idx].bias : null;
    // Der Lauf-Anker: War der alte Eingang schon eine Convolution,
    // bleibt sein Anker (das Element gehört zu dem Lauf); sonst ist
    // das Ziel-Element selbst der Anker eines neuen Laufs.
    var altAnker = (idx >= 0 && eingaenge[idx].regel && eingaenge[idx].regel.rule === 'conv') ? eingaenge[idx].anker : null;
    if (idx >= 0) eingaenge[idx] = { quelle: quelleId, regel: JSON.parse(JSON.stringify(r)) };
    else eingaenge.push({ quelle: quelleId, regel: JSON.parse(JSON.stringify(r)) });
    if (r.rule === 'conv') {
      // Kernel behalten, wenn Größe und 2D/flach passen (Schrittweite
      // oder Anzahl ändern das Muster nicht) – sonst frisch würfeln.
      var neu = eingaenge[idx >= 0 ? idx : eingaenge.length - 1];
      neu.anker = altAnker || zielListe[dstEi].id;
      var erwartet = this._kernelLaenge(r, srcLi, srcEi);
      neu.kernel = (Array.isArray(altKernel) && altKernel.length === erwartet) ? altKernel : this._kernelNeu(r, srcLi, srcEi);
      // Bias behalten (er hängt von keiner Größe ab) – sonst frisch würfeln.
      neu.bias = (altBias !== null) ? altBias : randWeight();
    }
    if (r.rule === 'narrow' || r.rule === 'conv' || r.rule === 'pool') {
      if (abgeleitet.groesse !== zielListe[dstEi].size) {
        this.resizeElement(dstLi, dstEi, abgeleitet.groesse);
      }
      // Form merken (2D-Anordnung der Ziel-Neuronen), damit eine
      // weitere abgeleitete Verbindung von hier aus in 2D weitergeht.
      zielListe[dstEi].form = abgeleitet.form;
    }
    if (r.rule === 'conv') {
      // Feature-Maps: der Ziel-Layer bekommt so viele Elemente mit
      // dieser Regel, wie count sagt (das angeklickte ist das erste).
      this._featureMapsAnpassen(dstLi, dstEi, quelleId, r, altRegel);
    }
    this._nachStrukturAenderung();
    return JSON.parse(JSON.stringify(r));
  };

  // _featureMapsAnpassen(dstLi, ersterEi, quelleId, regel, altRegel):
  // Die Feature-Maps einer Convolution – der Ziel-Layer hat so viele
  // Elemente mit dieser Regel (vom selben Quell-Element), wie
  // regel.count sagt. Der Lauf beginnt beim ersten solchen Element
  // (rückwärts ab ersterEi gesucht); alle Karten des Laufs bekommen
  // die neue Regel, fehlende werden direkt hinter den Lauf eingefügt
  // (gleiche Größe/Form, gleiche Regel), überzählige am Ende des
  // Laufs entfernt. Jede Karte hat ihren EIGENEN Kernel (geteilt über
  // alle ihre Positionen, aber nicht mit den anderen Karten). Die
  // Größen/Formen gleicht danach die Kaskade an
  // (_abgeleiteteZieleAktualisieren). Der Lauf hat einen Anker: die
  // ID des Elements, an dem die Convolution angelegt wurde. Zwei
  // unabhängige Conv-Elemente im selben Layer (gleiche Quelle, gleiche
  // Schrittweite/Kernel) sind zwei Läufe – ohne Anker würden sie als
  // einer erkannt und das zweite Element beim Anzahl-Abgleich
  // überschrieben/entfernt.
  NN.prototype._featureMapsAnpassen = function (dstLi, ersterEi, quelleId, regel, altRegel) {
    var liste = this.elementListe(dstLi);
    var alt = (altRegel && altRegel.rule === 'conv') ? altRegel : regel;
    // Anker des Laufs: vom angeklickten Element (seine Regel wurde
    // gerade in setzePaarRegel gesetzt).
    var ankerId = null;
    (liste[ersterEi].eingaenge || []).forEach(function (e) {
      if (e.quelle === quelleId && e.regel && e.regel.rule === 'conv') ankerId = e.anker || null;
    });
    function eingangVon(el) {
      var eg = el.eingaenge || [];
      for (var i = 0; i < eg.length; i++) {
        if (eg[i].quelle === quelleId && eg[i].regel && eg[i].regel.rule === 'conv') return eg[i];
      }
      return null;
    }
    function istKarte(el) {
      var e = eingangVon(el);
      if (!e) return false;
      // Alte Dateien ohne Anker: nach Quelle, Schrittweite, Kernel, Padding.
      if (!ankerId) return e.regel.stride === alt.stride && e.regel.kernel === alt.kernel && (e.regel.padding || 0) === (alt.padding || 0);
      return e.anker === ankerId;
    }
    var start = ersterEi;
    while (start > 0 && istKarte(liste[start - 1])) start--;
    // Das angeklickte Element gehört immer zum Lauf – sein Anker ist
    // der des Laufs (siehe oben). Sonst wäre lauf 0, sobald sich
    // Schrittweite oder Kernel geändert haben, und Einfügen liefe mit
    // pos -1 („Element muss 0..2 sein.").
    var lauf = ersterEi - start + 1;
    while (start + lauf < liste.length && istKarte(liste[start + lauf])) lauf++;
    var src = this._elementNachId(quelleId);
    // Neue Karten bekommen den Anker des Laufs (erste Karte).
    var ankerNeu = ankerId || liste[start].id;
    for (var i = 0; i < lauf; i++) {
      var eg = eingangVon(liste[start + i]);
      eg.regel = JSON.parse(JSON.stringify(regel));
      // Kernel-Größe geändert: frisch würfeln, sonst behält jede Karte
      // ihren eigenen Kernel (Schrittweite/Anzahl ändern ihn nicht).
      var erwartet = this._kernelLaenge(regel, src.li, src.ei);
      if (!Array.isArray(eg.kernel) || eg.kernel.length !== erwartet) {
        eg.kernel = this._kernelNeu(regel, src.li, src.ei);
      }
      // Jede Karte behält ihren eigenen geteilten Bias (fehlt er noch,
      // frisch würfeln – Schrittweite/Anzahl/Kernel ändern ihn nicht).
      this._biasFuerEingang(eg);
    }
    var abgeleitet = this._abgeleiteteGroesse(src.li, src.ei, regel);
    while (lauf < regel.count) {
      var pos = start + lauf - 1; // letztes Lauf-Element; neues dahinter
      this.insertElement(dstLi, pos, 'nach', abgeleitet.groesse);
      liste = this.elementListe(dstLi);
      var neuEl = liste[pos + 1];
      // Neue Karte: eigener, frisch gewürfelter Kernel und Bias, Anker des Laufs.
      neuEl.eingaenge = [{ quelle: quelleId, regel: JSON.parse(JSON.stringify(regel)), kernel: this._kernelNeu(regel, src.li, src.ei), bias: randWeight(), anker: ankerNeu }];
      neuEl.form = abgeleitet.form;
      lauf++;
    }
    while (lauf > regel.count) {
      this.removeElement(dstLi, start + regel.count);
      liste = this.elementListe(dstLi);
      lauf--;
    }
  };

  // istGroesseGesperrt(li, ei): true, wenn das Element eine
  // abgeleitete Verbindung als Eingang hat (verengend oder
  // Convolution) – seine Größe ergibt sich dann aus Quelle,
  // Schrittweite (und Kernel) und lässt sich im Editor nicht
  // mehr von Hand ändern.
  NN.prototype.istGroesseGesperrt = function (li, ei) {
    li = Math.floor(li); ei = Math.floor(ei);
    if (li <= 0 || li >= this.layerSizes.length) return false;
    return this._hatAbgeleitetenEingang(li, ei, -1);
  };

  NN.prototype._hatAbgeleitetenEingang = function (li, ei, ausserSrcEi) {
    var dstEl = this.elementListe(li)[ei];
    var self = this;
    return (dstEl.eingaenge || []).some(function (e) {
      if (!e.regel || (e.regel.rule !== 'narrow' && e.regel.rule !== 'conv' && e.regel.rule !== 'pool')) return false;
      var src = self._elementNachId(e.quelle);
      if (!src || src.li >= li) return false; // Quelle muss in einem früheren Layer liegen
      if (ausserSrcEi >= 0 && src.ei === ausserSrcEi) return false;
      return true;
    });
  };

  // _abgeleiteteZieleAktualisieren: Alle Ziele abgeleiteter
  // Verbindungen (verengend, Convolution, Max-Pooling) auf die Größe
  // bringen, die sich aus Quelle, Schrittweite (und Kernel/Fenster)
  // ergibt (nacheinander, Ziel-Layer aufsteigend – so ist eine Quelle
  // schon fertig, bevor sie als Ziel geprüft wird). Die 2D-Form des
  // Ziels kommt vom ersten abgeleiteten Paar mit 2D-Quelle. Die Regeln
  // stehen auf den Ziel-Elementen (eingaenge); eine Regel wirkt, wenn
  // ihre Quelle in einem früheren Layer liegt – auch bei Sprüngen.
  NN.prototype._abgeleiteteZieleAktualisieren = function () {
    var self = this;
    for (var dstLi = 1; dstLi < this.layerSizes.length - 1; dstLi++) {
      var zielListe = self.elementListe(dstLi);
      zielListe.forEach(function (dstEl, dstEi) {
        var paare = [];
        (dstEl.eingaenge || []).forEach(function (e) {
          if (!e.regel || (e.regel.rule !== 'narrow' && e.regel.rule !== 'conv' && e.regel.rule !== 'pool')) return;
          var src = self._elementNachId(e.quelle);
          if (!src || src.li >= dstLi) return; // Quelle nicht in einem früheren Layer
          paare.push({ srcLi: src.li, srcEi: src.ei, regel: e.regel });
        });
        if (paare.length === 0) return;
        var abgeleitet = self._abgeleiteteGroesse(paare[0].srcLi, paare[0].srcEi, paare[0].regel);
        var form = abgeleitet.form;
        if (!form) {
          for (var i = 1; i < paare.length; i++) {
            var a2 = self._abgeleiteteGroesse(paare[i].srcLi, paare[i].srcEi, paare[i].regel);
            if (a2.form) { form = a2.form; break; }
          }
        }
        if (abgeleitet.groesse !== dstEl.size) {
          self.resizeElement(dstLi, dstEi, abgeleitet.groesse);
        }
        // Das Element-Objekt bleibt dasselbe (resize ändert nur die
        // Größe), also hier die Form setzen.
        self.elementListe(dstLi)[dstEi].form = form;
      });
    }
  };

  // _paarBloeckeNeuAufbauen(l): Die Listen aller Paar-Blöcke neu
  // aufbauen, deren Ziel Layer l+1 ist – verbundene Einträge behalten
  // ihren Wert (oder bekommen frische Zufallswerte, wenn sie neu
  // sind), nicht verbundene fallen aus der Liste. Nach jeder
  // Strukturänderung (Größe, Einfügen, Entfernen), damit die
  // Paar-Regeln auch für neue Einträge gelten. Einträge außerhalb
  // der Blöcke bleiben unangetastet. Die Regeln stehen auf den
  // Ziel-Elementen (eingaenge); eine Regel wirkt, wenn ihre Quelle in
  // einem früheren Layer liegt – auch bei Sprüngen (dann ist der
  // Block kein Teil der Übergangs-Regel, sondern die einzige
  // Verbindung zwischen den beiden Elementen).
  NN.prototype._paarBloeckeNeuAufbauen = function (l) {
    l = Math.floor(l);
    if (l < 0 || l >= this.weights.length) return;
    var self = this;
    var dstListe = this.elementListe(l + 1);
    dstListe.forEach(function (dstEl, dstEi) {
      (dstEl.eingaenge || []).forEach(function (e) {
        var src = self._elementNachId(e.quelle);
        if (!src || src.li >= l + 1) return; // Quelle muss in einem früheren Layer liegen
        var srcListe = self.elementListe(src.li);
        var srcStart = self.elementStart(src.li, src.ei), dstStart = self.elementStart(l + 1, dstEi);
        if (e.regel.rule === 'conv' || e.regel.rule === 'pool') {
          // Convolution/Max-Pooling: keine Listen-Einträge – die
          // Gewichte leben im geteilten Kernel (conv) bzw. es gibt
          // keine (pool). Den Block leeren (etwaige Einträge aus der
          // Übergangs-Regel fallen weg).
          var leer = [];
          for (var q = 0; q < srcListe[src.ei].size; q++) leer.push(false);
          for (var j = 0; j < dstEl.size; j++) {
            self.weights[l][dstStart + j] = blockNeuAufbauen(self.weights[l][dstStart + j], src.li, srcStart, leer);
          }
          return;
        }
        var block = paarMaske(self.elementForm(src.li, src.ei), srcListe[src.ei].size, dstEl.size, e.regel);
        for (var j = 0; j < dstEl.size; j++) {
          self.weights[l][dstStart + j] = blockNeuAufbauen(self.weights[l][dstStart + j], src.li, srcStart, block[j]);
        }
      });
    });
  };

  // _nachStrukturAenderung: Nach jeder Strukturänderung (Größe,
  // Einfügen, Entfernen) einmal am Ende: verengende Ziele neu
  // ableiten, Paar-Blöcke neu aufbauen, Masken einhalten. Mit Schutz
  // gegen Wiedereintritt (eine Größenänderung löst selbst wieder
  // Strukturänderungen aus).
  NN.prototype._nachStrukturAenderung = function () {
    if (this._strukturLaeuft) return;
    this._strukturLaeuft = true;
    try {
      this._abgeleiteteZieleAktualisieren();
      for (var l = 0; l < this.weights.length; l++) this._paarBloeckeNeuAufbauen(l);
      this.applyMasks();
    } finally {
      this._strukturLaeuft = false;
    }
  };

  NN.prototype.toJSON = function () {
    return {
      version: VERSION, gewichtFormat: 'liste', name: this.name, activation: this.activation,
      inputShape: this.inputShape, outputShape: this.outputShape,
      inputNames: this.inputNames, outputNames: this.outputNames,
      layerNames: this.layerNames,
      connections: this.connections,
      hiddenSizes: this.hiddenSizes, layerSizes: this.layerSizes,
      elemente: {
        hiddenElements: this.hiddenElements,
        inputLayout: this.inputLayout, outputLayout: this.outputLayout,
        nextElementId: this.nextElementId
      },
      weights: this.weights, biases: this.biases
    };
  };

  NN.fromJSON = function (data) {
    if (typeof data === 'string') data = JSON.parse(data);
    if (!data || data.version !== VERSION) throw new Error('Unbekanntes Netz-Format (Version ' + (data && data.version) + ').');
    // Beispiel-Layer aus der Form zurückbauen (null -> null, Zahl -> 0,
    // Array -> Array aus Nullen), damit der Konstruktor die Form erkennt.
    function exampleEntry(s) {
      if (s.t === 'null') return null;
      if (s.t === 'scalar') return 0;
      var arr = [];
      for (var i = 0; i < s.len; i++) arr.push(exampleEntry(s.child));
      return arr;
    }
    function exampleFromShape(shape) {
      return shape.map(exampleEntry);
    }
    var net = new NN({
      name: data.name, activation: data.activation,
      inputExample: exampleFromShape(data.inputShape),
      outputExample: exampleFromShape(data.outputShape),
      hiddenSizes: data.hiddenSizes,
      inputNames: data.inputNames, // fehlt bei alten Dateien -> Standardnamen
      outputNames: data.outputNames,
      layerNames: data.layerNames, // fehlt bei alten Dateien -> Standardnamen
      connections: data.connections, // fehlt bei alten Dateien -> 'dense'
      elemente: data.elemente // fehlt bei alten Dateien -> neu aufgebaut
    });
    // Alte Dateien (v1.19 und älter): Die Paar-Regeln standen je
    // Übergang als {"srcEi:dstEi": Regel} in data.verbindungen – in
    // die Eingänge der Ziel-Elemente umziehen (seit v1.20 merken
    // sich die Elemente ihre Verbindungen selbst). Muss vor dem
    // Gewichte-Laden passieren: gewichteLaden liest die Maske, und
    // die Maske liest die Eingänge.
    if (Array.isArray(data.verbindungen)) {
      data.verbindungen.forEach(function (eintrag, l) {
        if (!eintrag) return;
        Object.keys(eintrag).forEach(function (schluessel) {
          var teile = schluessel.split(':');
          var srcEi = parseInt(teile[0], 10), dstEi = parseInt(teile[1], 10);
          var srcListe = net.elementListe(l), dstListe = net.elementListe(l + 1);
          if (!srcListe || !dstListe) return;
          if (srcEi < 0 || srcEi >= srcListe.length || dstEi < 0 || dstEi >= dstListe.length) return;
          var dstEl = dstListe[dstEi];
          dstEl.eingaenge = dstEl.eingaenge || [];
          dstEl.eingaenge.push({ quelle: srcListe[srcEi].id, regel: normalizePairRule(eintrag[schluessel]) });
        });
      });
    }
    net.weights = (data.gewichtFormat === 'liste')
      ? listenMitSchicht(data.weights) // schon Listen (alte ohne Quell-Layer: Übergang selbst)
      : gewichteLaden(data.weights, net); // dichte Matrizen (alt) -> Listen
    net.biases = deepCopy(data.biases);     // Arrays mit dem Original
    // Convolution (seit v1.29): ein Kernel je Karte, geteilt über alle
    // Positionen. Alte Dateien (v1.28 und älter) haben je Ziel-Neuron
    // eigene Gewichte in den Listen und keinen Kernel – den Kernel aus
    // dem ersten Ziel-Neuron übernehmen und die Listen-Einträge entfernen.
    net._kernelMigrieren();
    // Convolution (seit v1.36): Jede Karte hat EINEN geteilten Bias.
    // Alte Dateien (v1.35 und älter) haben keinen Bias am Eingang –
    // den Bias des ersten Ziel-Neurons der Karte übernehmen.
    net._biasMigrieren();
    // Convolution (seit v1.31): Jeder Lauf hat einen Anker (die ID
    // des Elements, an dem die Convolution angelegt wurde). Alte
    // Dateien (v1.30 und älter) haben keinen Anker – aufeinander-
    // folgende Karten mit derselben Quelle, Schrittweite und Kernel
    // bekommen denselben Anker (die erste Karte ist der Anker).
    net._ankerMigrieren();
    // Verengende Ziele auf die abgeleitete Größe bringen (alte oder
    // von Hand geänderte Dateien); bei stimmigen Dateien ein No-op.
    net._abgeleiteteZieleAktualisieren();
    return net;
  };

  // _kernelMigrieren(): Convolution-Kernel aus alten Dateien übernehmen.
  // Jede Karte bekommt ihren Kernel aus dem Feld ihres ersten
  // Ziel-Neurons (die alten je-Neuron-Gewichte); danach fallen alle
  // Convolution-Einträge aus den Listen (die Gewichte leben jetzt im
  // Kernel). Bei neuen Dateien (Kernel schon da) ein No-op.
  NN.prototype._kernelMigrieren = function () {
    var self = this;
    for (var dstLi = 1; dstLi < this.layerSizes.length; dstLi++) {
      this.elementListe(dstLi).forEach(function (dstEl, dstEi) {
        (dstEl.eingaenge || []).forEach(function (e) {
          if (!e.regel || e.regel.rule !== 'conv') return;
          var src = self._elementNachId(e.quelle);
          if (!src || src.li >= dstLi) return;
          var erwartet = self._kernelLaenge(e.regel, src.li, src.ei);
          var karte = {
            srcLi: src.li, srcEi: src.ei, srcStart: self.elementStart(src.li, src.ei),
            srcForm: self.elementForm(src.li, src.ei),
            srcN: self.elementListe(src.li)[src.ei].size,
            dstStart: self.elementStart(dstLi, dstEi),
            regel: e.regel, kernel: null
          };
          // Alte Datei (v1.28 und älter): Das erste Ziel-Neuron hat noch
          // je-Neuron-Einträge aus dem Quell-Element – den Kernel aus
          // deren Feld übernehmen (überschreibt einen inzwischen
          // zufällig angelegten Kernel).
          var liste0 = self.weights[dstLi - 1][karte.dstStart] || [];
          var srcGroesse = self.elementListe(src.li)[src.ei].size;
          var hatAlteEintraege = liste0.some(function (en) {
            return en.layer === src.li && en.k >= karte.srcStart && en.k < karte.srcStart + srcGroesse;
          });
          if (hatAlteEintraege) {
            var neu = [];
            for (var o = 0; o < erwartet; o++) {
              var qk = kernelQuellNeuron(karte, karte.dstStart, o);
              var w = null;
              for (var i = 0; i < liste0.length; i++) {
                if (liste0[i].layer === src.li && liste0[i].k === qk) { w = liste0[i].w; break; }
              }
              neu.push(w === null ? randWeight() : w);
            }
            e.kernel = neu;
          } else if (!Array.isArray(e.kernel) || e.kernel.length !== erwartet) {
            e.kernel = self._kernelNeu(e.regel, src.li, src.ei);
          }
        });
      });
    }
    // Alle Convolution-Einträge aus den Listen entfernen.
    for (var dstLi2 = 1; dstLi2 < this.layerSizes.length; dstLi2++) {
      this.elementListe(dstLi2).forEach(function (dstEl, dstEi) {
        (dstEl.eingaenge || []).forEach(function (e) {
          if (!e.regel || e.regel.rule !== 'conv') return;
          var src = self._elementNachId(e.quelle);
          if (!src || src.li >= dstLi2) return;
          var srcStart = self.elementStart(src.li, src.ei);
          var srcSize = self.elementListe(src.li)[src.ei].size;
          var dstStart = self.elementStart(dstLi2, dstEi);
          for (var j = 0; j < dstEl.size; j++) {
            var liste = self.weights[dstLi2 - 1][dstStart + j];
            self.weights[dstLi2 - 1][dstStart + j] = liste.filter(function (en) {
              return !(en.layer === src.li && en.k >= srcStart && en.k < srcStart + srcSize);
            });
          }
        });
      });
    }
    return this;
  };

  // _biasMigrieren(): Geteilter Bias je Convolution-Karte (seit v1.36).
  // Alte Dateien (v1.35 und älter) haben keinen Bias am Eingang – den
  // Bias des ersten Ziel-Neurons der Karte übernehmen. Die je-Neuron-
  // Biases bleiben in den Bias-Listen stehen, werden für Conv-Neuronen
  // aber nicht mehr gelesen. Bei neuen Dateien ein No-op.
  NN.prototype._biasMigrieren = function () {
    var self = this;
    for (var dstLi = 1; dstLi < this.layerSizes.length; dstLi++) {
      this.elementListe(dstLi).forEach(function (dstEl, dstEi) {
        (dstEl.eingaenge || []).forEach(function (e) {
          if (!e.regel || e.regel.rule !== 'conv') return;
          if (typeof e.bias === 'number' && isFinite(e.bias)) return;
          var dstStart = self.elementStart(dstLi, dstEi);
          var b = self.biases[dstLi - 1];
          e.bias = (b && typeof b[dstStart] === 'number') ? b[dstStart] : randWeight();
        });
      });
    }
    return this;
  };

  // _ankerMigrieren(): Alte Dateien (v1.30 und älter) haben keinen
  // Anker auf den Conv-Eingängen. Ein Lauf hat genau so viele Karten,
  // wie seine Regel count sagt (alle Karten eines Laufs tragen
  // dieselbe Regel inkl. count) – aufeinanderfolgende Karten mit
  // derselben Quelle, Schrittweite, Kernel und count bekommen
  // denselben Anker (die erste Karte des Laufs ist der Anker). So
  // bleiben alte Läufe ein Lauf, und zwei unabhängige Conv-Elemente
  // mit count 1 im selben Layer bleiben zwei Läufe.
  NN.prototype._ankerMigrieren = function () {
    for (var li = 1; li < this.layerSizes.length - 1; li++) {
      var liste = this.elementListe(li);
      var i = 0;
      while (i < liste.length) {
        var eg = (liste[i].eingaenge || []).filter(function (e) { return e.regel && e.regel.rule === 'conv'; });
        if (eg.length === 0 || eg[0].anker) { i++; continue; }
        var anker = liste[i].id;
        var count = eg[0].regel.count || 1;
        var j = i;
        while (j < liste.length && j - i < count) {
          var egJ = (liste[j].eingaenge || []).filter(function (e) { return e.regel && e.regel.rule === 'conv'; });
          if (egJ.length === 0 || egJ[0].anker) break;
          var e0 = eg[0], eJ = egJ[0];
          if (eJ.quelle !== e0.quelle || eJ.regel.stride !== e0.regel.stride || eJ.regel.kernel !== e0.regel.kernel || (eJ.regel.padding || 0) !== (e0.regel.padding || 0) || (eJ.regel.count || 1) !== count) break;
          egJ[0].anker = anker;
          j++;
        }
        i = j;
      }
    }
    return this;
  };

  // gewichteLaden(roh, net): Dichte Matrizen aus einer alten Datei
  // (v1.18 und älter) in Listen umwandeln. Aus der Maske
  // (Übergangs-Regel + Paar-Regeln) die echten Verbindungen ableiten
  // – eine Zelle wird nur dann ein Eintrag, wenn die Maske sie
  // verbindet; eine 0 in der Matrix allein heißt nichts (sie war nur
  // der Platzhalter für „keine Verbindung"). Ein verbundener Eintrag
  // mit Gewicht 0 bleibt ein Eintrag.
  function gewichteLaden(roh, net) {
    if (!Array.isArray(roh)) return net.weights; // keine Gewichte in der Datei: frische behalten
    return roh.map(function (mat, l) {
      var mask = net.maskeFuerUebergang(l);
      return mat.map(function (row, j) {
        var liste = [];
        for (var k = 0; k < row.length; k++) {
          if (mask[j][k]) liste.push({ layer: l, k: k, w: row[k] });
        }
        return liste;
      });
    });
  }

  // listenMitSchicht(listen): Listen-Gewichte aus einer Datei (v1.19
  // bis v1.21) übernehmen. Einträge ohne Quell-Layer (alte Dateien)
  // bekommen den Übergang selbst als Quelle – damals gab es nur
  // Nachbar-Verbindungen.
  function listenMitSchicht(listen) {
    var kopie = deepCopy(listen);
    kopie.forEach(function (listenProUebergang, l) {
      listenProUebergang.forEach(function (liste) {
        liste.forEach(function (e) { if (e.layer === undefined) e.layer = l; });
      });
    });
    return kopie;
  }

  // Evolution: Klon mit gestörten Gewichten/Biases (rate = Wahrscheinlichkeit
  // je Gewicht, amount = maximale Änderung).
  NN.mutate = function (net, rate, amount) {
    var child = net._kopie(false);
    function disturb(v) {
      return (Math.random() < rate) ? v + (Math.random() * 2 - 1) * amount : v;
    }
    var weights = new Array(net.weights.length);
    for (var l = 0; l < net.weights.length; l++) {
      var listen = net.weights[l];
      var neueListen = new Array(listen.length);
      for (var j = 0; j < listen.length; j++) {
        var liste = listen[j];
        var nl = new Array(liste.length);
        for (var i = 0; i < liste.length; i++) {
          var e = liste[i];
          nl[i] = { layer: e.layer, k: e.k, w: disturb(e.w) };
        }
        neueListen[j] = nl;
      }
      weights[l] = neueListen;
    }
    child.weights = weights;
    child.biases = net.biases.map(function (vec) { return vec.map(disturb); });
    // Convolution-Kernel mitstören (jede Karte ihren eigenen).
    for (var li = 1; li < child.layerSizes.length; li++) {
      child.elementListe(li).forEach(function (el) {
        (el.eingaenge || []).forEach(function (e) {
          if (e.regel && e.regel.rule === 'conv' && Array.isArray(e.kernel)) {
            e.kernel = e.kernel.map(disturb);
          }
          // Geteilten Bias der Karte mitstören.
          if (e.regel && e.regel.rule === 'conv') {
            e.bias = disturb(child._biasFuerEingang(e));
          }
        });
      });
    }
    // Kein applyMasks(): mutate fügt keine Einträge hinzu und entfernt
    // keine – die Regeln halten schon im Original.
    return child;
  };

  // Speichern/Laden im Browser (localStorage). Unter Node: kein Crash,
  // sondern false / null – localStorage gibt es dort nicht.
  NN.prototype.saveToLocalStorage = function (key) {
    if (typeof localStorage === 'undefined') return false;
    localStorage.setItem(key || 'nn-projekt-netz', JSON.stringify(this.toJSON()));
    return true;
  };

  NN.loadFromLocalStorage = function (key) {
    if (typeof localStorage === 'undefined') return null;
    var raw = localStorage.getItem(key || 'nn-projekt-netz');
    if (!raw) return null;
    return NN.fromJSON(raw);
  };

  // --- Export: Browser (global) und Node (module.exports) ---
  var api = {
    VERSION: VERSION, FILE_VERSION: DATEI_VERSION, NN: NN,
    flattenLayer: flattenLayer, unflattenLayer: unflatten,
    shapeOf: shapeOf, shapeSize: shapeSize,
    ACTIVATION_NAMES: Object.keys(ACTIVATIONS)
  };
  global.NNLib = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
