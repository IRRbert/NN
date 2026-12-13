// test-node.js – Node-Tests für nn.js (v1.39, 2026-12-12)
// Aufruf: node test-node.js
// Prüft: Formen (Bitmap + Einzelwert + null), forward, train (Fehler sinkt),
// insert/remove Hidden-Layer, mutate, toJSON/fromJSON-Roundtrip.
const lib = require('./nn.js');
const NN = lib.NN;

let fehler = 0;
function check(name, ok, extra) {
  console.log((ok ? 'OK   ' : 'FEHLER ') + name + (extra !== undefined ? ' – ' + extra : ''));
  if (!ok) fehler++;
}
function fastGleich(a, b, eps) {
  eps = eps || 1e-9;
  if (JSON.stringify(a) === JSON.stringify(b)) return true;
  if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b) < eps;
  if (Array.isArray(a) && Array.isArray(b) && a.length === b.length) {
    return a.every(function (v, i) { return fastGleich(v, b[i], eps); });
  }
  return false;
}

// Beispiel-Layer: Bitmap 4x4 + Einzelwert + null-Eintrag (Input),
// Output: 3 Werte.
function bitmap4x4(wert) {
  var b = [];
  for (var y = 0; y < 4; y++) { var row = []; for (var x = 0; x < 4; x++) row.push(wert); b.push(row); }
  return b;
}
const inputBsp = [bitmap4x4(0), 0, null];
const outputBsp = [0, 0, 0];

console.log('--- 1. Formen ---');
check('flatten: Bitmap 4x4 + Zahl + null = 18 Neuronen',
  lib.flattenLayer(inputBsp).length === 18,
  'Länge ' + lib.flattenLayer(inputBsp).length);
check('null-Eintrag zählt als 1 Neuron mit Wert 0',
  lib.flattenLayer([null, 5])[0] === 0 && lib.flattenLayer([null, 5])[1] === 5);
check('shapeSize stimmt', lib.shapeSize(lib.shapeOf(inputBsp)) === 18);

console.log('--- 2. Netz erzeugen + forward ---');
const net = new NN({ inputExample: inputBsp, hiddenSizes: [8], outputExample: outputBsp, activation: 'tanh' });
check('layerSizes [18, 8, 3]', JSON.stringify(net.layerSizes) === '[18,8,3]', JSON.stringify(net.layerSizes));
const eingabe = [bitmap4x4(1), 0.5, null];
const res = net.forward(eingabe);
check('forward liefert Output-Layer als Liste mit 3 Zahlen',
  Array.isArray(res.outputLayer) && res.outputLayer.length === 3 && res.outputLayer.every(function (v) { return typeof v === 'number'; }),
  JSON.stringify(res.outputLayer.map(function (v) { return +v.toFixed(3); })));
check('forward mit falscher Form wirft Fehler', (function () {
  try { net.forward([bitmap4x4(1), 0.5]); return false; } catch (e) { return true; }
})());

console.log('--- 3. train senkt den Fehler ---');
// Aufgabe: 2 Muster. Muster A (Bitmap voll 1, Wert 1) -> [1,0,0]; Muster B (Bitmap 0, Wert -1) -> [0,1,0].
const musterA = { input: [bitmap4x4(1), 1, null], target: [1, 0, 0] };
const musterB = { input: [bitmap4x4(0), -1, null], target: [0, 1, 0] };
function fehlerMessen(n) {
  var e = 0;
  [musterA, musterB].forEach(function (m) {
    var out = n.forward(m.input).flatOutput;
    out.forEach(function (v, i) { e += (v - m.target[i]) * (v - m.target[i]); });
  });
  return e / 2;
}
const fehlerVorher = fehlerMessen(net);
for (var i = 0; i < 500; i++) {
  net.train(musterA.input, musterA.target, 0.2);
  net.train(musterB.input, musterB.target, 0.2);
}
const fehlerNachher = fehlerMessen(net);
check('Fehler sinkt durch Training', fehlerNachher < fehlerVorher,
  'vorher ' + fehlerVorher.toFixed(4) + ' -> nachher ' + fehlerNachher.toFixed(4));
check('Fehler nach Training klein (< 0.05)', fehlerNachher < 0.05, fehlerNachher.toFixed(4));

console.log('--- 4. Hidden-Layer einfügen / entfernen ---');
const net2 = new NN({ inputExample: inputBsp, hiddenSizes: [8], outputExample: outputBsp });
net2.insertHiddenLayer(1, 4); // am Ende (hinter dem 8er-Layer)
check('insert am Ende: [18, 8, 4, 3]', JSON.stringify(net2.layerSizes) === '[18,8,4,3]', JSON.stringify(net2.layerSizes));
net2.insertHiddenLayer(0, 6); // ganz vorn
check('insert vorn: [18, 6, 8, 4, 3]', JSON.stringify(net2.layerSizes) === '[18,6,8,4,3]', JSON.stringify(net2.layerSizes));
var out2 = net2.forward(eingabe);
check('forward funktioniert nach Einfügen', out2.outputLayer.length === 3);
net2.removeHiddenLayer(1); // den 8er entfernen
check('remove Mitte: [18, 6, 4, 3]', JSON.stringify(net2.layerSizes) === '[18,6,4,3]', JSON.stringify(net2.layerSizes));
var out3 = net2.forward(eingabe);
check('forward funktioniert nach Entfernen', out3.outputLayer.length === 3);
net2.removeHiddenLayer(0);
net2.removeHiddenLayer(0);
check('alle Hidden entfernt: [18, 3]', JSON.stringify(net2.layerSizes) === '[18,3]', JSON.stringify(net2.layerSizes));
check('forward ohne Hidden-Layer', net2.forward(eingabe).outputLayer.length === 3);
check('remove ohne Hidden-Layer wirft Fehler', (function () {
  try { net2.removeHiddenLayer(0); return false; } catch (e) { return true; }
})());

console.log('--- 5. mutate + Speichern/Laden ---');
const original = JSON.stringify(net.weights);
const kind = NN.mutate(net, 1.0, 0.5); // rate 1 = alle Gewichte gestört
check('mutate verändert Gewichte', JSON.stringify(kind.weights) !== original);
check('mutate lässt Original unverändert', JSON.stringify(net.weights) === original);
check('mutate: layerSizes bleiben gleich', JSON.stringify(kind.layerSizes) === JSON.stringify(net.layerSizes));
const json = JSON.stringify(net.toJSON());
const geladen = NN.fromJSON(JSON.parse(json));
check('toJSON/fromJSON-Roundtrip exakt (JSON-Vergleich)',
  JSON.stringify(geladen.toJSON()) === json);
check('Roundtrip: forward identisch',
  fastGleich(geladen.forward(eingabe).flatOutput, net.forward(eingabe).flatOutput, 1e-12));
check('clone ist unabhängig (Gewichte ändern sich nicht mit)',
  (function () {
    var c = net.clone();
    var vorher = JSON.stringify(c.weights);
    net.weights[0][0][0].w += 5;
    var ok = JSON.stringify(c.weights) === vorher;
    net.weights[0][0][0].w -= 5;
    return ok;
  })());
check('saveToLocalStorage crasht unter Node nicht', net.saveToLocalStorage('test') === false);
check('loadFromLocalStorage gibt unter Node null zurück', NN.loadFromLocalStorage('test') === null);

console.log('--- Namen ---');
var netNamen = new NN({
  name: 'Namen-Netz', inputExample: inputBsp, hiddenSizes: [4],
  inputNames: ['Bild', 'Tempo', 'leer'], outputExample: outputBsp,
  outputNames: ['links', 'still', 'rechts'], activation: 'tanh'
});
check('eigene Input-/Output-Namen werden gespeichert',
  JSON.stringify(netNamen.inputNames) === JSON.stringify(['Bild', 'Tempo', 'leer']) &&
  JSON.stringify(netNamen.outputNames) === JSON.stringify(['links', 'still', 'rechts']));
check('ohne Namen: Standardnamen je Eintrag',
  JSON.stringify(net.inputNames) === JSON.stringify(['Eintrag 0', 'Eintrag 1', 'Eintrag 2']) &&
  JSON.stringify(net.outputNames) === JSON.stringify(['Ausgang 0', 'Ausgang 1', 'Ausgang 2']));
check('Namen überleben den toJSON/fromJSON-Roundtrip',
  (function () {
    var kopie = NN.fromJSON(netNamen.toJSON());
    return JSON.stringify(kopie.inputNames) === JSON.stringify(['Bild', 'Tempo', 'leer']) &&
      JSON.stringify(kopie.outputNames) === JSON.stringify(['links', 'still', 'rechts']);
  })());
check('falsche Namensanzahl wirft einen Fehler',
  (function () {
    try {
      new NN({ inputExample: inputBsp, outputExample: outputBsp, inputNames: ['nur einer'] });
      return false;
    } catch (e) { return /genau 3 Namen/.test(e.message); }
  })());

console.log('--- Verbindungs-Regeln ---');
// zaehleVerbunden: Anzahl der Einträge (Verbindungen) im Übergang –
// eine Liste hat nur Einträge, die es gibt.
function zaehleVerbunden(net, uebergang) {
  var n = 0;
  net.weights[uebergang].forEach(function (liste) { n += liste.length; });
  return n;
}
// listeAusWerten: Liste [{layer, k, w}, …] aus einer Werteliste bauen
// (zum Setzen von Gewichten in Tests; schicht = Quell-Layer).
function listeAusWerten(werte, schicht) {
  return werte.map(function (w, k) { return { layer: schicht, k: k, w: w }; });
}
var netRegel = new NN({
  name: 'Regel-Netz', inputExample: [0, 0, 0, 0], hiddenSizes: [3],
  outputExample: [0, 0, 0], connectionRule: 'oneToOne', activation: 'tanh'
});
check('1 zu 1: nur Diagonale verbunden (3 von 12 + 3 von 9)',
  zaehleVerbunden(netRegel, 0) === 3 && zaehleVerbunden(netRegel, 1) === 3);
var netStride = new NN({
  name: 'Stride-Netz', inputExample: [0, 0, 0, 0, 0, 0], hiddenSizes: [],
  outputExample: [0, 0, 0], connectionRule: { rule: 'stride', stride: 2 }, activation: 'tanh'
});
check('Stride 2: Ziele 0..2 bekommen Quellen 0, 2, 4',
  netStride.istVerbunden(0, 0, 0) && netStride.istVerbunden(0, 1, 2) &&
  netStride.istVerbunden(0, 2, 4) && zaehleVerbunden(netStride, 0) === 3);
var netStreu = new NN({
  name: 'Streu-Netz', inputExample: [0, 0, 0, 0, 0], hiddenSizes: [],
  outputExample: [0, 0, 0], connectionRule: { rule: 'strideScatter', stride: 2, range: 1 }, activation: 'tanh'
});
check('Stride 2 + Bereich 1: Ziel 1 bekommt Quellen 1, 2, 3',
  netStreu.istVerbunden(0, 1, 1) && netStreu.istVerbunden(0, 1, 2) &&
  netStreu.istVerbunden(0, 1, 3) && !netStreu.istVerbunden(0, 1, 0) &&
  !netStreu.istVerbunden(0, 1, 4));
check('train hält die Regel ein (1 zu 1 bleibt 1 zu 1)',
  (function () {
    netRegel.train([0.5, -0.5, 0.2, 0.1], [1, 0, 0], 0.5);
    return zaehleVerbunden(netRegel, 0) === 3 && zaehleVerbunden(netRegel, 1) === 3;
  })());
check('mutate hält die Regel ein',
  (function () {
    var kind = NN.mutate(netRegel, 1, 0.5);
    return zaehleVerbunden(kind, 0) === 3 && zaehleVerbunden(kind, 1) === 3;
  })());
check('insertHiddenLayer mit Regel: neue Verknüpfungen sind 1 zu 1',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0], hiddenSizes: [4], outputExample: [0, 0, 0] });
    n.insertHiddenLayer(1, 3, 'oneToOne');
    return n.layerSizes.join(',') === '4,4,3,3' &&
      zaehleVerbunden(n, 1) === 3 && zaehleVerbunden(n, 2) === 3 &&
      n.connections[1].rule === 'oneToOne';
  })());
check('removeHiddenLayer mit Regel: neue direkte Verknüpfung ist Stride',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0, 0, 0], hiddenSizes: [4], outputExample: [0, 0, 0] });
    n.removeHiddenLayer(0, { rule: 'stride', stride: 2 });
    return n.layerSizes.join(',') === '6,3' && zaehleVerbunden(n, 0) === 3 &&
      n.connections[0].rule === 'stride';
  })());
check('Regeln überleben den toJSON/fromJSON-Roundtrip',
  (function () {
    var kopie = NN.fromJSON(netStride.toJSON());
    return kopie.connections[0].rule === 'stride' && kopie.connections[0].stride === 2 &&
      zaehleVerbunden(kopie, 0) === 3;
  })());
check('setConnectionRule behält verbundene Gewichte, streicht den Rest',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0], hiddenSizes: [3], outputExample: [0, 0, 0] });
    n.weights[0] = [listeAusWerten([0.5, 0.5, 0.5, 0.5], 0), listeAusWerten([0.5, 0.5, 0.5, 0.5], 0), listeAusWerten([0.5, 0.5, 0.5, 0.5], 0)];
    n.setConnectionRule(0, 'oneToOne');
    return n.gewicht(0, 0, 0) === 0.5 && n.gewicht(0, 1, 1) === 0.5 &&
      !n.istVerbunden(0, 0, 1) && !n.istVerbunden(0, 2, 0) &&
      n.connections[0].rule === 'oneToOne';
  })());
check('reconnectLayer: Hidden-Layer bekommt die Regel auf beiden Seiten',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0], hiddenSizes: [4], outputExample: [0, 0, 0] });
    n.reconnectLayer(1, { rule: 'stride', stride: 2 });
    return n.connections[0].rule === 'stride' && n.connections[1].rule === 'stride' &&
      zaehleVerbunden(n, 0) === 2 && zaehleVerbunden(n, 1) === 2;
  })());
check('reconnectLayer: Input nur hinaus, Output nur hinein',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0], hiddenSizes: [4], outputExample: [0, 0, 0] });
    n.reconnectLayer(0, 'oneToOne');
    var nachInput = n.connections[0].rule === 'oneToOne' && n.connections[1].rule === 'dense';
    n.reconnectLayer(2, 'oneToOne');
    return nachInput && n.connections[1].rule === 'oneToOne' && n.connections[0].rule === 'oneToOne';
  })());
check('reconnectLayer von 1 zu 1 auf dense verbindet neu hinzu (frische Werte)',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0], hiddenSizes: [3], outputExample: [0, 0, 0], connectionRule: 'oneToOne' });
    var vorher = zaehleVerbunden(n, 0);
    n.reconnectLayer(0, 'dense');
    return vorher === 3 && zaehleVerbunden(n, 0) === 9;
  })());
check('resizeLayer vergrößert: alte Gewichte/Biases bleiben, neue kommen dazu',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0], hiddenSizes: [3], outputExample: [0, 0] });
    n.weights[0] = [listeAusWerten([0.5, 0.5, 0.5, 0.5], 0), listeAusWerten([0.5, 0.5, 0.5, 0.5], 0), listeAusWerten([0.5, 0.5, 0.5, 0.5], 0)];
    n.weights[1] = [listeAusWerten([0.5, 0.5, 0.5], 1), listeAusWerten([0.5, 0.5, 0.5], 1)];
    n.biases[0] = [0.1, 0.2, 0.3];
    n.resizeLayer(1, 5);
    return JSON.stringify(n.layerSizes) === JSON.stringify([4, 5, 2]) &&
      n.weights[0].length === 5 && n.weights[0][0].every(function (e) { return e.w === 0.5; }) &&
      n.weights[1].length === 2 && n.weights[1][0].length === 5 &&
      n.gewicht(1, 0, 0) === 0.5 && n.gewicht(1, 0, 2) === 0.5 &&
      zaehleVerbunden(n, 0) === 20 && zaehleVerbunden(n, 1) === 10 &&
      JSON.stringify(n.biases[0]) === JSON.stringify([0.1, 0.2, 0.3, 0, 0]);
  })());
check('resizeLayer verkleinert: erste Neuronen bleiben, forward läuft weiter',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    var vor = n.weights[0][0].slice();
    n.resizeLayer(1, 2);
    return JSON.stringify(n.layerSizes) === JSON.stringify([4, 2, 2]) &&
      JSON.stringify(n.weights[0][0]) === JSON.stringify(vor) &&
      n.weights[1][0].length === 2 &&
      n.forward([0.5, -0.5, 0.25, 0]).flatOutput.length === 2;
  })());
check('resizeLayer hält die Regel der Verknüpfung (neue Zeilen maskiert)',
  (function () {
    var n = new NN({ inputExample: [0, 0, 0, 0], hiddenSizes: [3], outputExample: [0, 0], connectionRule: { rule: 'strideScatter', stride: 1, range: 2 } });
    n.resizeLayer(1, 5);
    // Neue Zeile j=3: Quellen 1..5 -> 1,2,3 da; Zeile j=4: Quellen 2..6 -> 2,3 da
    var z3 = n.weights[0][3].length;
    var z4 = n.weights[0][4].length;
    return z3 === 3 && z4 === 2 && n.connections[0].rule === 'strideScatter';
  })());
check('resizeLayer wirft bei Input/Output und Größe 0',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [3], outputExample: [0] });
    var fehler = 0;
    try { n.resizeLayer(0, 5); } catch (e) { if (/Nur Hidden-Layer/.test(e.message)) fehler++; }
    try { n.resizeLayer(2, 5); } catch (e) { if (/Nur Hidden-Layer/.test(e.message)) fehler++; }
    try { n.resizeLayer(1, 0); } catch (e) { if (/Größe/.test(e.message)) fehler++; }
    return fehler === 3;
  })());
check('falsche Regel wirft einen Fehler',
  (function () {
    try {
      new NN({ inputExample: [0, 0], outputExample: [0], connectionRule: 'falsch' });
      return false;
    } catch (e) { return /Unbekannte Verbindungs-Regel/.test(e.message); }
  })());

console.log('--- Elemente einfügen ---');
check('insertElement Hidden nach: Layer wächst um 16, alte Gewichte bleiben, forward läuft',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    var vor = n.weights[0][0].slice();
    n.insertElement(1, 0, 'nach');
    return JSON.stringify(n.layerSizes) === JSON.stringify([2, 20, 2]) &&
      n.elementListe(1).length === 2 &&
      JSON.stringify(n.weights[0][0]) === JSON.stringify(vor) &&
      n.weights[1][0].length === 20 &&
      n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('insertElement Hidden vor/ueber/unter: Listen-Position und Zeile stimmen',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    n.insertElement(1, 0, 'nach', 2);
    n.insertElement(1, 0, 'vor', 3);
    var liste = n.elementListe(1);
    var ok = liste.length === 3 && liste[0].size === 3 && liste[1].size === 4 && liste[2].size === 2;
    n.insertElement(1, 1, 'ueber', 1);
    var liste2 = n.elementListe(1);
    ok = ok && liste2.length === 4 && liste2[1].size === 1 && liste2[1].row === -1;
    n.insertElement(1, 1, 'unter', 1);
    var liste3 = n.elementListe(1);
    return ok && liste3.length === 5 && liste3[2].size === 1 && liste3[2].row === 0 &&
      JSON.stringify(n.layerSizes) === JSON.stringify([2, 11, 2]);
  })());
check('insertElement Input nach: neuer Eintrag Neu (1 Neuron), forward braucht ihn',
  (function () {
    var n = new NN({ inputExample: [0, 0], inputNames: ['A', 'B'], hiddenSizes: [4], outputExample: [0, 0] });
    n.insertElement(0, 0, 'nach');
    var ok = JSON.stringify(n.layerSizes) === JSON.stringify([3, 4, 2]) &&
      JSON.stringify(n.inputNames) === JSON.stringify(['A', 'Neu', 'B']) &&
      n.forward([0.5, 0, -0.5]).flatOutput.length === 2;
    var fehler = false;
    try { n.forward([0.5, -0.5]); } catch (e) { fehler = true; }
    return ok && fehler;
  })());
check('insertElement Output vor: neuer Ausgang Neu, forward gibt ihn zurück',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0], outputNames: ['links', 'rechts'] });
    n.insertElement(2, 1, 'vor');
    return JSON.stringify(n.layerSizes) === JSON.stringify([2, 4, 3]) &&
      JSON.stringify(n.outputNames) === JSON.stringify(['links', 'Neu', 'rechts']) &&
      n.forward([0.5, -0.5]).outputLayer.length === 3;
  })());
check('resizeElement: nur das Element ändert sich, alte Gewichte bleiben',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    n.insertElement(1, 0, 'nach', 2);
    var vor = n.weights[0][0].slice();
    n.resizeElement(1, 1, 5);
    return JSON.stringify(n.layerSizes) === JSON.stringify([2, 9, 2]) &&
      JSON.stringify(n.weights[0][0]) === JSON.stringify(vor) &&
      n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('Elemente überleben den toJSON/fromJSON-Roundtrip',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    n.insertElement(1, 0, 'nach', 2);
    n.insertElement(0, 0, 'unter');
    var kopie = NN.fromJSON(n.toJSON());
    return JSON.stringify(kopie.layerSizes) === JSON.stringify(n.layerSizes) &&
      kopie.elementListe(1).length === 2 && kopie.elementListe(0).length === 3 &&
      JSON.stringify(kopie.inputNames) === JSON.stringify(n.inputNames) &&
      kopie.forward([0.5, 0, -0.5]).flatOutput.length === 2;
  })());

console.log('--- Element entfernen ---');
check('removeElement Hidden: Element weg, Rest bleibt, forward läuft',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    n.insertElement(1, 0, 'nach', 2);
    var vor = n.weights[0].map(function (r) { return r.slice(); });
    n.removeElement(1, 1);
    return JSON.stringify(n.layerSizes) === JSON.stringify([2, 4, 2]) &&
      n.elementListe(1).length === 1 &&
      JSON.stringify(n.weights[0][0]) === JSON.stringify(vor[0]) &&
      n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('removeElement Input/Output: Eintrag aus Form und Namen weg',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0], inputNames: ['Ball X', 'Tempo'], outputNames: ['links', 'rechts'] });
    n.removeElement(0, 0);
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([1, 4, 2])) return false;
    if (JSON.stringify(n.inputNames) !== JSON.stringify(['Tempo'])) return false;
    n.removeElement(2, 1);
    return JSON.stringify(n.layerSizes) === JSON.stringify([1, 4, 1]) &&
      JSON.stringify(n.outputNames) === JSON.stringify(['links']) &&
      n.forward([0.5]).flatOutput.length === 1;
  })());
check('removeElement letztes Element: Fehler, Netz unverändert',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    var vorher = JSON.stringify(n.layerSizes);
    try { n.removeElement(1, 0); return false; } catch (e) { /* muss fehlschlagen */ }
    return JSON.stringify(n.layerSizes) === vorher;
  })());

console.log('--- Namen (Layer und Element) ---');
check('Layer-Namen Standard: Input, Hidden 1, Output; renameLayer ändert, Fehler bei leerem Namen',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    if (JSON.stringify(n.layerNames) !== JSON.stringify(['Input', 'Hidden 1', 'Output'])) return false;
    if (n.layerName(1) !== 'Hidden 1') return false;
    n.renameLayer(1, 'Mitte');
    if (n.layerName(1) !== 'Mitte') return false;
    n.renameLayer(0, 'Eingang');
    n.renameLayer(2, 'Ausgang');
    try { n.renameLayer(1, '   '); return false; } catch (e) { /* leerer Name muss fehlschlagen */ }
    return JSON.stringify(n.layerNames) === JSON.stringify(['Eingang', 'Mitte', 'Ausgang']);
  })());
check('Element-Namen: Input/Output aus den Eintrags-Namen, Hidden „Element N"; renameElement ändert',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0], inputNames: ['Ball X', 'Tempo'], outputNames: ['links', 'rechts'] });
    if (n.elementName(0, 0) !== 'Ball X' || n.elementName(2, 1) !== 'rechts') return false;
    if (n.elementName(1, 0) !== 'Element 1') return false;
    n.renameElement(0, 1, 'Tempo Neu');
    n.renameElement(2, 0, 'links Neu');
    n.renameElement(1, 0, 'Motor');
    try { n.renameElement(1, 0, ''); return false; } catch (e) { /* leerer Name muss fehlschlagen */ }
    return n.inputNames[1] === 'Tempo Neu' && n.outputNames[0] === 'links Neu' &&
      n.elementListe(1)[0].name === 'Motor' && n.elementName(1, 0) === 'Motor';
  })());
check('Layer einfügen/entfernen nimmt den Namen mit (neuer Layer: Standard-Name seiner Position)',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    n.renameLayer(1, 'Mitte');
    n.insertHiddenLayer(1, 16);
    if (JSON.stringify(n.layerNames) !== JSON.stringify(['Input', 'Mitte', 'Hidden 2', 'Output'])) return false;
    n.removeHiddenLayer(0);
    return JSON.stringify(n.layerNames) === JSON.stringify(['Input', 'Hidden 2', 'Output']);
  })());
check('Namen überleben toJSON/fromJSON und Klon (auch nach Umbenennen)',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    n.renameLayer(1, 'Mitte');
    n.renameElement(1, 0, 'Motor');
    n.renameElement(0, 0, 'Ball X');
    var kopie = NN.fromJSON(n.toJSON());
    var klon = n.clone();
    return kopie.layerName(1) === 'Mitte' && kopie.elementName(1, 0) === 'Motor' &&
      kopie.inputNames[0] === 'Ball X' &&
      klon.layerName(1) === 'Mitte' && klon.elementName(1, 0) === 'Motor';
  })());

console.log('--- Verbindungen zwischen Elementen (Paar-Regeln) ---');
function bitmap8x8(wert) {
  var b = [];
  for (var y = 0; y < 8; y++) { var row = []; for (var x = 0; x < 8; x++) row.push(wert); b.push(row); }
  return b;
}
// blockIstLeer: true, wenn es im Block keine Einträge gibt (keine
// Verbindung zwischen den Quellen und Zielen des Blocks).
function blockIstLeer(n, uebergang, srcStart, srcGroesse, dstStart, dstGroesse) {
  for (var j = 0; j < dstGroesse; j++) {
    for (var k = 0; k < srcGroesse; k++) {
      if (n.istVerbunden(uebergang, dstStart + j, srcStart + k)) return false;
    }
  }
  return true;
}
check('verengendZielGroesse 2D: 8x8 Schritt 2 -> 16 (4x4), Schritt 4 -> 4 (2x2); flach: 1 -> 1',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    var a = n.verengendZielGroesse(0, 0, 2);
    var b = n.verengendZielGroesse(0, 0, 4);
    var c = n.verengendZielGroesse(0, 1, 2);
    return JSON.stringify(a) === JSON.stringify({ groesse: 16, form: { r: 4, c: 4 } }) &&
      JSON.stringify(b) === JSON.stringify({ groesse: 4, form: { r: 2, c: 2 } }) &&
      JSON.stringify(c) === JSON.stringify({ groesse: 1, form: null });
  })());
check('verengend 2D Schritt 2 Bereich 2: Ziel 16 (4x4), Feld 2x2 ab dem Anker, Rest 0, Größe gesperrt',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 2, range: 2 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 16, 2])) return false;
    if (JSON.stringify(n.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'narrow', stride: 2, range: 2 })) return false;
    if (!n.istGroesseGesperrt(1, 0)) return false;
    if (JSON.stringify(n.elementForm(1, 0)) !== JSON.stringify({ r: 4, c: 4 })) return false;
    // Ziel 0 (Anker 0,0): Quellen 0,1,8,9 verbunden, 2 nicht
    if (!n.istVerbunden(0, 0, 0) || !n.istVerbunden(0, 0, 1)) return false;
    if (n.istVerbunden(0, 0, 2) || n.istVerbunden(0, 0, 16)) return false;
    if (!n.istVerbunden(0, 0, 8) || !n.istVerbunden(0, 0, 9)) return false;
    // Ziel 1 (Anker 0,2): Quellen 2,3,10,11 verbunden, 6 nicht
    if (!n.istVerbunden(0, 1, 2) || !n.istVerbunden(0, 1, 11)) return false;
    if (n.istVerbunden(0, 1, 6)) return false;
    // Ziel 2 (Anker 0,4): Quellen 4,5,12,13 verbunden
    if (!n.istVerbunden(0, 2, 4) || !n.istVerbunden(0, 2, 13)) return false;
    // Ziel 15 (Anker 6,6): Quellen 54,55,62,63 verbunden, 0 nicht
    if (!n.istVerbunden(0, 15, 63) || !n.istVerbunden(0, 15, 54)) return false;
    if (n.istVerbunden(0, 15, 0)) return false;
    // Geschwindigkeit (Spalte 64) unberührt: nicht alles leer
    return !blockIstLeer(n, 0, 64, 1, 0, 16);
  })());
check('verengend 2D Schritt 4 Bereich 2: Ziel 4 (2x2), Feld am Rand beschnitten',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 4, range: 2 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 4, 2])) return false;
    if (!n.istVerbunden(0, 0, 0) || n.istVerbunden(0, 0, 2)) return false;
    if (!n.istVerbunden(0, 1, 4) || n.istVerbunden(0, 1, 6)) return false;
    if (!n.istVerbunden(0, 2, 32) || n.istVerbunden(0, 2, 34)) return false;
    if (!n.istVerbunden(0, 3, 45) || n.istVerbunden(0, 3, 46)) return false;
    return n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('verengend flach: 16 Quellen Schritt 2 -> 8, Schritt 4 -> 4; Kette in 2D weiter (4x4 -> 2x2)',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [16, 4], outputExample: [0, 0] });
    n.setzePaarRegel(1, 0, 2, 0, { rule: 'narrow', stride: 2, range: 1 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 16, 8, 2])) return false;
    if (!n.istVerbunden(1, 0, 0) || n.istVerbunden(1, 0, 1)) return false;
    if (!n.istVerbunden(1, 1, 2) || n.istVerbunden(1, 1, 3)) return false;
    var n2 = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16, 16], outputExample: [0, 0] });
    n2.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 2, range: 2 });
    n2.setzePaarRegel(1, 0, 2, 0, { rule: 'narrow', stride: 2, range: 2 });
    if (JSON.stringify(n2.layerSizes) !== JSON.stringify([65, 16, 4, 2])) return false;
    if (JSON.stringify(n2.elementForm(2, 0)) !== JSON.stringify({ r: 2, c: 2 })) return false;
    // Ziel 0 der zweiten Stufe: Quellen 0,1,4,5 des 4x4-Gitters
    if (!n2.istVerbunden(1, 0, 0) || !n2.istVerbunden(1, 0, 5)) return false;
    return !n2.istVerbunden(1, 0, 2);
  })());
check('Löschen (none): Block ohne Einträge, Rest bleibt; voll vernetzt (dense) stellt alles wieder her',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, 'none');
    if (!blockIstLeer(n, 0, 0, 64, 0, 16)) return false;
    if (blockIstLeer(n, 0, 64, 1, 0, 16)) return false;
    if (JSON.stringify(n.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'none' })) return false;
    n.setzePaarRegel(0, 0, 1, 0, 'dense');
    if (blockIstLeer(n, 0, 0, 64, 0, 16)) return false;
    return n.istVerbunden(0, 0, 2) && n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('verengend in den Output geht nicht; zweite verengende Verbindung mit anderer Größe geht nicht',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    var fehlerOutput = false, fehlerZweite = false;
    try { n.setzePaarRegel(1, 0, 2, 0, { rule: 'narrow', stride: 2, range: 1 }); } catch (e) { fehlerOutput = /Hidden-Element/.test(e.message); }
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 2, range: 2 });
    try { n.setzePaarRegel(0, 1, 1, 0, { rule: 'narrow', stride: 2, range: 1 }); } catch (e) { fehlerZweite = /abgeleitete Verbindung/.test(e.message); }
    return fehlerOutput && fehlerZweite &&
      JSON.stringify(n.layerSizes) === JSON.stringify([65, 16, 2]) &&
      n.istGroesseGesperrt(1, 0);
  })());
check('Quelle größer -> verengendes Ziel wächst mit (Kaskade); von Hand ändern hebt die Sperre',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [16, 4], outputExample: [0, 0] });
    n.setzePaarRegel(1, 0, 2, 0, { rule: 'narrow', stride: 2, range: 1 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 16, 8, 2])) return false;
    n.resizeElement(1, 0, 20);
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 20, 10, 2])) return false;
    if (!n.istGroesseGesperrt(2, 0)) return false;
    n.setzePaarRegel(1, 0, 2, 0, 'dense');
    if (n.istGroesseGesperrt(2, 0)) return false;
    n.resizeElement(2, 0, 3);
    return JSON.stringify(n.layerSizes) === JSON.stringify([2, 20, 3, 2]) &&
      n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('Regel folgt dem Element (ID): Einfügen davor, Entfernen nimmt sie mit',
  (function () {
    var n = new NN({ inputExample: [0, 0], inputNames: ['A', 'B'], hiddenSizes: [4], outputExample: [0, 0] });
    n.setzePaarRegel(0, 1, 1, 0, 'none');
    n.insertElement(0, 0, 'nach');
    if (JSON.stringify(n.paarRegel(0, 2, 1, 0)) !== JSON.stringify({ rule: 'none' })) return false;
    if (n.paarRegel(0, 1, 1, 0) !== null) return false;
    if (!n.weights[0].every(function (liste) { return !liste.some(function (e) { return e.k === 2; }); })) return false;
    n.removeElement(0, 2);
    return n.paarRegel(0, 1, 1, 0) === null && JSON.stringify(n.layerSizes) === JSON.stringify([2, 4, 2]);
  })());
check('Paar-Regeln überleben toJSON/fromJSON; train hält die Maske ein',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 2, range: 2 });
    var kopie = NN.fromJSON(n.toJSON());
    if (JSON.stringify(kopie.layerSizes) !== JSON.stringify([65, 16, 2])) return false;
    if (JSON.stringify(kopie.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'narrow', stride: 2, range: 2 })) return false;
    if (!kopie.istGroesseGesperrt(1, 0)) return false;
    if (kopie.istVerbunden(0, 0, 2)) return false;
    kopie.train([bitmap8x8(1), 0.5], [1, 0], 0.1);
    kopie.train([bitmap8x8(0), -0.5], [0, 1], 0.1);
    return !kopie.istVerbunden(0, 0, 2) && kopie.istVerbunden(0, 15, 63) &&
      kopie.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());

console.log('--- Regeln gehören zum Element (seit v1.20) ---');
check('Regel überlebt Layer-Einfügen dazwischen (wird ein Sprung, bleibt aktiv) und Layer-Entfernen',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [16, 4], outputExample: [0, 0] });
    n.setzePaarRegel(1, 0, 2, 0, { rule: 'narrow', stride: 2, range: 1 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 16, 8, 2])) return false;
    var zielId = n.elementListe(2)[0].id;
    n.insertHiddenLayer(1, 16);
    // Größen: [2,16,16,8,2]; die Regel bleibt aktiv – die Verbindung
    // überspringt den neuen Layer (Sprung), Ziel bleibt 8 und gesperrt.
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 16, 16, 8, 2])) return false;
    var ziel = n.elementListe(3)[0];
    if (ziel.id !== zielId) return false;
    if (ziel.eingaenge.length !== 1 || ziel.eingaenge[0].regel.rule !== 'narrow') return false;
    if (!n.istGroesseGesperrt(3, 0)) return false; // Sprung: Quelle in einem früheren Layer, Regel aktiv
    if (JSON.stringify(n.paarRegel(1, 0, 3, 0)) !== JSON.stringify({ rule: 'narrow', stride: 2, range: 1 })) return false;
    // Sprung-Einträge da (flach, Schritt 2: Ziel j <- Quelle 2*j),
    // neue Übergänge voll vernetzt (Ziel 0 <- neuer Layer 0).
    if (!n.istVerbundenVon(1, 0, 3, 0) || n.istVerbundenVon(1, 1, 3, 0)) return false;
    if (!n.istVerbundenVon(1, 2, 3, 1) || !n.istVerbunden(2, 0, 0)) return false;
    // Layer wieder raus: die Regel ist wieder eine Nachbar-Verbindung.
    n.removeHiddenLayer(1);
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 16, 8, 2])) return false;
    if (JSON.stringify(n.paarRegel(1, 0, 2, 0)) !== JSON.stringify({ rule: 'narrow', stride: 2, range: 1 })) return false;
    if (!n.istGroesseGesperrt(2, 0)) return false;
    if (!n.istVerbunden(1, 0, 0) || n.istVerbunden(1, 0, 1)) return false;
    return n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('Alte Datei v1.19 (verbindungen als Array) migriert in die Eingänge der Elemente',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 2, range: 2 });
    // v1.19-Datei von Hand bauen: verbindungen je Übergang, keine eingaenge.
    var alt = n.toJSON();
    alt.verbindungen = [{ '0:0': { rule: 'narrow', stride: 2, range: 2 } }];
    alt.elemente.hiddenElements.forEach(function (liste) { liste.forEach(function (el) { delete el.eingaenge; }); });
    alt.elemente.inputLayout.forEach(function (el) { delete el.eingaenge; });
    alt.elemente.outputLayout.forEach(function (el) { delete el.eingaenge; });
    var geladen = NN.fromJSON(JSON.parse(JSON.stringify(alt)));
    if (JSON.stringify(geladen.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'narrow', stride: 2, range: 2 })) return false;
    if (!geladen.istGroesseGesperrt(1, 0)) return false;
    if (geladen.istVerbunden(0, 0, 2)) return false;
    if (JSON.stringify(geladen.layerSizes) !== JSON.stringify([65, 16, 2])) return false;
    // Neu gespeichert: verbindungen-Schlüssel weg, Regeln bei den Elementen.
    var neu = geladen.toJSON();
    if ('verbindungen' in neu) return false;
    if (neu.elemente.hiddenElements[0][0].eingaenge.length !== 1) return false;
    var kopie = NN.fromJSON(JSON.parse(JSON.stringify(neu)));
    return JSON.stringify(kopie.paarRegel(0, 0, 1, 0)) === JSON.stringify({ rule: 'narrow', stride: 2, range: 2 }) &&
      kopie.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Quelle entfernen räumt die Eingänge des Ziels auf; neues Element im unteren Layer ändert das Ziel nicht',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [16, 4], outputExample: [0, 0] });
    n.insertElement(1, 0, 'nach', 16); // Hidden 1: [16, 16]
    n.setzePaarRegel(1, 0, 2, 0, { rule: 'narrow', stride: 2, range: 1 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 32, 8, 2])) return false;
    // Neues Element im unteren Layer: die Regel gehört zum alten Element (16) – Ziel bleibt 8.
    n.insertElement(1, 1, 'nach', 16); // Hidden 1: [16, 16, 16]
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 48, 8, 2])) return false;
    if (JSON.stringify(n.paarRegel(1, 0, 2, 0)) !== JSON.stringify({ rule: 'narrow', stride: 2, range: 1 })) return false;
    // Quell-Element entfernen: sein Eintrag fällt aus den Eingängen des Ziels.
    n.removeElement(1, 0);
    if (n.paarRegel(1, 0, 2, 0) !== null) return false;
    if (n.elementListe(2)[0].eingaenge.length !== 0) return false;
    if (n.istGroesseGesperrt(2, 0)) return false;
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 32, 8, 2])) return false;
    return n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());

console.log('--- Sprung-Verbindungen (seit v1.22) ---');
check('Sprung (dense): Input -> Hidden 2 überspringt Hidden 1; beide Eingänge wirken',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4, 4], outputExample: [0, 0] });
    // Der Input hat zwei Elemente (je 1 Neuron) – der Sprung gehört
    // zum Element: erst nur Element 0 (k=0), dann auch Element 1 (k=1).
    n.setzePaarRegel(0, 0, 2, 0, 'dense');
    if (JSON.stringify(n.paarRegel(0, 0, 2, 0)) !== JSON.stringify({ rule: 'dense' })) return false;
    if (n.weights[1][0].filter(function (e) { return e.layer === 0; }).length !== 1) return false;
    if (!n.istVerbundenVon(0, 0, 2, 0) || n.istVerbundenVon(0, 1, 2, 0)) return false;
    n.setzePaarRegel(0, 1, 2, 0, 'dense');
    // Ziel 0 in Hidden 2: 2 Einträge vom Input (Sprung) + 4 vom Vorgänger (dense).
    var liste = n.weights[1][0];
    if (liste.filter(function (e) { return e.layer === 0; }).length !== 2) return false;
    if (liste.filter(function (e) { return e.layer === 1; }).length !== 4) return false;
    if (!n.istVerbundenVon(0, 1, 2, 0) || !n.istVerbunden(1, 0, 3)) return false;
    // Löschen (nur Element 0): sein Sprung weg, Element 1 und der Vorgänger bleiben.
    n.setzePaarRegel(0, 0, 2, 0, 'none');
    if (n.weights[1][0].filter(function (e) { return e.layer === 0; }).length !== 1) return false;
    if (!n.istVerbundenVon(0, 1, 2, 0) || n.istVerbundenVon(0, 0, 2, 0)) return false;
    if (n.weights[1][0].filter(function (e) { return e.layer === 1; }).length !== 4) return false;
    return n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('Sprung (verengend): 8x8 -> Hidden 2, Schritt 2 -> 16, gesperrt; train senkt den Fehler, Maske hält',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16, 4], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 2, 0, { rule: 'narrow', stride: 2, range: 2 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 16, 16, 2])) return false;
    if (!n.istGroesseGesperrt(2, 0)) return false;
    // Verengend-Muster: Ziel 0 <- Quelle 0, 1, 8, 9 (Feld 2x2 ab der Ecke).
    if (!n.istVerbundenVon(0, 0, 2, 0) || !n.istVerbundenVon(0, 9, 2, 0)) return false;
    if (n.istVerbundenVon(0, 2, 2, 0) || n.istVerbundenVon(0, 16, 2, 0)) return false;
    // Training mit Sprung: Fehler sinkt, kein Eintrag dazu, keiner weg.
    var vor = n.weightCount();
    var e0 = n.train([bitmap8x8(1), 0.5], [1, 0], 0.1);
    for (var i = 0; i < 100; i++) n.train([bitmap8x8(i % 2), 0.5], [1, 0], 0.1);
    var e1 = n.train([bitmap8x8(1), 0.5], [1, 0], 0.1);
    if (n.weightCount() !== vor) return false;
    if (!(e1 < e0)) return false;
    return n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Sprung überlebt Größenänderung im Quell-Layer (Einträge rutschen, Gewichte bleiben)',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [8, 4], outputExample: [0, 0] });
    n.setzePaarRegel(1, 0, 3, 0, 'dense');
    if (!n.istVerbundenVon(1, 0, 3, 0)) return false;
    var w0 = n.gewichtVon(1, 0, 3, 0);
    n.resizeElement(1, 0, 12); // Hidden 1: 8 -> 12
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 12, 4, 2])) return false;
    if (!n.istVerbundenVon(1, 0, 3, 0) || n.gewichtVon(1, 0, 3, 0) !== w0) return false;
    // Neue Quellen (8..11) bekommen Sprung-Einträge (dense), alter Vorgänger bleibt.
    if (n.weights[2][0].filter(function (e) { return e.layer === 1; }).length !== 12) return false;
    if (n.weights[2][0].filter(function (e) { return e.layer === 2; }).length !== 4) return false;
    n.resizeElement(1, 0, 6); // Hidden 1: 12 -> 6
    if (n.weights[2][0].filter(function (e) { return e.layer === 1; }).length !== 6) return false;
    if (!n.istVerbundenVon(1, 0, 3, 0) || n.gewichtVon(1, 0, 3, 0) !== w0) return false;
    return n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('Alte Listen-Datei (v1.21, ohne Quell-Layer) lädt: Übergang wird Quelle',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4], outputExample: [0, 0] });
    var alt = n.toJSON();
    alt.weights.forEach(function (listen) { listen.forEach(function (liste) { liste.forEach(function (e) { delete e.layer; }); }); });
    var geladen = NN.fromJSON(JSON.parse(JSON.stringify(alt)));
    if (geladen.weights[0][0].some(function (e) { return e.layer !== 0; })) return false;
    if (geladen.weights[1][0].some(function (e) { return e.layer !== 1; })) return false;
    if (!geladen.istVerbunden(0, 0, 0) || !geladen.istVerbunden(1, 0, 0)) return false;
    return geladen.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('Sprung in den Output (dense) geht; verengend in den Output geht nicht',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [4, 4], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 3, 0, 'dense');
    if (!n.istVerbundenVon(0, 0, 3, 0)) return false;
    var fehler = false;
    try { n.setzePaarRegel(0, 0, 3, 0, { rule: 'narrow', stride: 2, range: 1 }); } catch (e) { fehler = /Hidden-Element/.test(e.message); }
    return fehler && n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());

console.log('--- Gewichte als Listen (seit v1.19) ---');
check('Gewichte sind Listen {k, w}: sortiert, Länge = Anzahl Verbindungen; Löschen entfernt Einträge',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    // Dichtes Netz: Ziel 0 hat 65 Einträge, sortiert nach Quelle.
    if (n.weights[0][0].length !== 65) return false;
    for (var i = 0; i < 65; i++) {
      if (n.weights[0][0][i].k !== i || typeof n.weights[0][0][i].w !== 'number') return false;
    }
    // JSON: Markierung 'liste', Einträge als {k, w} – keine dichten Matrizen.
    var json = n.toJSON();
    if (json.gewichtFormat !== 'liste') return false;
    if (typeof json.weights[0][0][0] !== 'object' || json.weights[0][0][0].k !== 0) return false;
    // Löschen: Ziel 0 hat danach nur noch den Geschwindigkeit-Eintrag (k=64).
    n.setzePaarRegel(0, 0, 1, 0, 'none');
    if (JSON.stringify(n.weights[0][0].map(function (e) { return e.k; })) !== JSON.stringify([64])) return false;
    if (!n.istVerbunden(0, 0, 64) || n.istVerbunden(0, 0, 0)) return false;
    if (n.gewicht(0, 0, 0) !== 0) return false; // Lesewert für „keine Verbindung"
    // weightCount zählt nur echte Verbindungen + Biases.
    if (n.weightCount() !== (16 * 1 + 2 * 16 + 16 + 2)) return false;
    return n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Alte Datei mit dichten Matrizen lädt (Migration): Maske entscheidet, 0 allein heißt nichts',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 2, range: 2 });
    // Alte Datei von Hand bauen: dichte Matrizen aus gewicht(), ohne Markierung.
    var alt = n.toJSON();
    delete alt.gewichtFormat;
    alt.weights = n.weights.map(function (listen, l) {
      var mat = [];
      for (var j = 0; j < n.layerSizes[l + 1]; j++) {
        var row = [];
        for (var k = 0; k < n.layerSizes[l]; k++) row.push(n.gewicht(l, j, k));
        mat.push(row);
      }
      return mat;
    });
    // Fallen stellen: maskierte Zelle mit 0.5 darf kein Eintrag werden;
    // verbundene Zelle mit Gewicht 0.0 bleibt ein Eintrag.
    alt.weights[0][0][2] = 0.5; // Ziel 0, Quelle 2: Maske verbietet
    alt.weights[0][0][0] = 0; // Ziel 0, Quelle 0: Maske erlaubt, Gewicht 0
    var geladen = NN.fromJSON(JSON.parse(JSON.stringify(alt)));
    if (geladen.istVerbunden(0, 0, 2)) return false;
    if (!geladen.istVerbunden(0, 0, 0)) return false;
    if (geladen.gewicht(0, 0, 0) !== 0) return false;
    if (!geladen.istVerbunden(0, 15, 63)) return false;
    if (JSON.stringify(geladen.layerSizes) !== JSON.stringify([65, 16, 2])) return false;
    // Nochmal gespeichert: jetzt im neuen Format, Roundtrip exakt.
    var neu = geladen.toJSON();
    if (neu.gewichtFormat !== 'liste') return false;
    var kopie = NN.fromJSON(JSON.parse(JSON.stringify(neu)));
    return JSON.stringify(kopie.toJSON()) === JSON.stringify(neu) &&
      kopie.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());

console.log('--- Convolution (seit v1.26) ---');
check('convZielGroesse: 8x8 Schritt 1 Kernel 3 -> 36 (6x6), Schritt 2 Kernel 3 -> 9 (3x3); flach 16 -> 7; Kernel > Quelle geht nicht',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    var a = n.convZielGroesse(0, 0, 1, 3);
    var b = n.convZielGroesse(0, 0, 2, 3);
    if (a.groesse !== 36 || a.form.r !== 6 || a.form.c !== 6) return false;
    if (b.groesse !== 9 || b.form.r !== 3 || b.form.c !== 3) return false;
    var n2 = new NN({ inputExample: [new Array(16).fill(0)], hiddenSizes: [16], outputExample: [0, 0] });
    if (n2.convZielGroesse(0, 0, 2, 3).groesse !== 7) return false;
    var fehler = false;
    try { n.convZielGroesse(0, 0, 1, 9); } catch (e) { fehler = /Kernel/.test(e.message); }
    return fehler && n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Convolution 2D: 8x8 Schritt 2 Kernel 3 Anzahl 2 -> 2 Feature-Maps je 9 (3x3), Feld 3x3 ab dem Anker, Größe gesperrt; train senkt den Fehler, Maske hält',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 18, 2])) return false;
    if (n.elementListe(1).length !== 2) return false;
    if (JSON.stringify(n.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'conv', stride: 2, kernel: 3, count: 2 })) return false;
    if (JSON.stringify(n.paarRegel(0, 0, 1, 1)) !== JSON.stringify({ rule: 'conv', stride: 2, kernel: 3, count: 2 })) return false;
    if (!n.istGroesseGesperrt(1, 0) || !n.istGroesseGesperrt(1, 1)) return false;
    if (JSON.stringify(n.elementForm(1, 0)) !== JSON.stringify({ r: 3, c: 3 })) return false;
    // Ziel 0 <- Feld 3x3 ab der Ecke (0, 1, 2, 8, 9, 10, 16, 17, 18); Ziel 1 <- ab (0,2).
    if (!n.istVerbundenVon(0, 0, 1, 0) || !n.istVerbundenVon(0, 18, 1, 0)) return false;
    if (n.istVerbundenVon(0, 3, 1, 0) || n.istVerbundenVon(0, 19, 1, 0)) return false;
    if (!n.istVerbundenVon(0, 2, 1, 1) || !n.istVerbundenVon(0, 20, 1, 1)) return false;
    if (n.istVerbundenVon(0, 5, 1, 1)) return false;
    // Je Ziel-Neuron 1 Listen-Eintrag (Geschwindigkeit, Übergang dense) –
    // die 9 Blick-Verbindungen stehen im geteilten Kernel, nicht in der Liste.
    if (n.weights[0][0].length !== 1 || n.weights[0][9].length !== 1) return false;
    if (n.convKarten(1, 0)[0].kernel.length !== 9) return false;
    // Training: Fehler sinkt, kein Eintrag dazu, keiner weg.
    var vor = n.weightCount();
    var e0 = n.train([bitmap8x8(1), 0.5], [1, 0], 0.1);
    for (var i = 0; i < 100; i++) n.train([bitmap8x8(i % 2), 0.5], [1, 0], 0.1);
    var e1 = n.train([bitmap8x8(1), 0.5], [1, 0], 0.1);
    if (n.weightCount() !== vor) return false;
    if (!(e1 < e0)) return false;
    return n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Anzahl ändern: 2 -> 3 legt eine Feature-Map an, 3 -> 1 entfernt die hinteren (erste bleibt)',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    var ersteId = n.elementListe(1)[0].id;
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 3 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 27, 2])) return false;
    if (n.elementListe(1).length !== 3) return false;
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 9, 2])) return false;
    if (n.elementListe(1).length !== 1) return false;
    if (n.elementListe(1)[0].id !== ersteId) return false;
    if (JSON.stringify(n.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'conv', stride: 2, kernel: 3, count: 1 })) return false;
    return n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Convolution in den Output geht nicht; zweite abgeleitete Verbindung mit anderer Größe geht nicht (auch gemischt verengend/Convolution)',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), bitmap8x8(0)], inputNames: ['Blick A', 'Blick B'], hiddenSizes: [16], outputExample: [0, 0] });
    var fehlerOutput = false;
    try { n.setzePaarRegel(0, 0, 2, 0, { rule: 'conv', stride: 1, kernel: 3, count: 1 }); } catch (e) { fehlerOutput = /Hidden-Element/.test(e.message); }
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'narrow', stride: 2, range: 2 }); // Ziel 16
    var fehlerZweite = false;
    try { n.setzePaarRegel(0, 1, 1, 0, { rule: 'conv', stride: 1, kernel: 3, count: 1 }); } catch (e) { fehlerZweite = /abgeleitete Verbindung/.test(e.message); }
    return fehlerOutput && fehlerZweite &&
      JSON.stringify(n.layerSizes) === JSON.stringify([128, 16, 2]) &&
      n.istGroesseGesperrt(1, 0);
  })());
check('Convolution überlebt Größenänderung der Quelle (Kaskade leitet beide Feature-Maps neu ab)',
  (function () {
    var n = new NN({ inputExample: [0, 0], hiddenSizes: [16, 16], outputExample: [0, 0] });
    n.setzePaarRegel(1, 0, 2, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 16, 14, 2])) return false;
    n.resizeElement(1, 0, 20); // Quelle 16 -> 20: Ziel 7 -> 9 je Karte
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([2, 20, 18, 2])) return false;
    if (!n.istGroesseGesperrt(2, 0) || !n.istGroesseGesperrt(2, 1)) return false;
    if (JSON.stringify(n.paarRegel(1, 0, 2, 0)) !== JSON.stringify({ rule: 'conv', stride: 2, kernel: 3, count: 2 })) return false;
    return n.forward([0.5, -0.5]).flatOutput.length === 2;
  })());
check('Convolution: Schrittweite/Kernel ändern passt alle Feature-Maps an (kein Fehler, keine doppelten Karten)',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 3 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 27, 2])) return false;
    // Schrittweite 2 -> 1 (am ersten Element): alle 3 Karten 9 -> 36, keine neue Karte
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 1, kernel: 3, count: 3 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 108, 2])) return false;
    if (n.elementListe(1).length !== 3) return false;
    if (JSON.stringify(n.paarRegel(0, 0, 1, 2)) !== JSON.stringify({ rule: 'conv', stride: 1, kernel: 3, count: 3 })) return false;
    // Kernel 3 -> 2 (an der letzten Karte): alle Karten 36 -> 49 (7x7), keine neue Karte
    n.setzePaarRegel(0, 0, 1, 2, { rule: 'conv', stride: 1, kernel: 2, count: 3 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([65, 147, 2])) return false;
    if (n.elementListe(1).length !== 3) return false;
    if (JSON.stringify(n.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'conv', stride: 1, kernel: 2, count: 3 })) return false;
    return n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Convolution überlebt toJSON/fromJSON (Regel, Anzahl, Feature-Maps)',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    var kopie = NN.fromJSON(JSON.parse(JSON.stringify(n.toJSON())));
    if (JSON.stringify(kopie.layerSizes) !== JSON.stringify([65, 18, 2])) return false;
    if (kopie.elementListe(1).length !== 2) return false;
    if (JSON.stringify(kopie.paarRegel(0, 0, 1, 1)) !== JSON.stringify({ rule: 'conv', stride: 2, kernel: 3, count: 2 })) return false;
    if (!kopie.istVerbundenVon(0, 0, 1, 0) || kopie.istVerbundenVon(0, 3, 1, 0)) return false;
    return kopie.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Convolution: geteilter Bias je Karte (seit v1.36) – Rand der Feature-Map ist einheitlich, je-Neuron-Bias wird ignoriert, train/mutate/JSON/Migration',
  (function () {
    // Netz: Blick 8x8 -> 1 Conv-Karte 3x3 (Schritt 2, Kernel 3), Output 2.
    var n = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([64, 9, 2])) return false;
    var eingang = n.elementListe(1)[0].eingaenge[0];
    if (typeof eingang.bias !== 'number' || !isFinite(eingang.bias)) return false;
    // Input: nur EIN weißer Pixel in der Mitte (3,3) – er liegt nur im
    // Feld des mittleren Ziel-Neurons (j=4); alle 8 Rand-Neuronen
    // sehen nur Schwarz (Schrittweite 2, Kernel 3: Felder überlappen).
    var mitte = [];
    for (var y = 0; y < 8; y++) { var row = []; for (var x = 0; x < 8; x++) row.push((y === 3 && x === 3) ? 1 : 0); mitte.push(row); }
    var karte = n.forward([mitte]).activations[1]; // 9 Werte, 3x3
    // Die 8 Rand-Neuronen (alle außer Mitte j=4) sehen nur Schwarz:
    // ihre Aktivierung ist tanh(geteilter Bias) – alle gleich.
    var soll = Math.tanh(eingang.bias);
    for (var j = 0; j < 9; j++) {
      if (j === 4) continue;
      if (Math.abs(karte[j] - soll) > 1e-12) return false;
    }
    // Je-Neuron-Biases ändern nichts mehr (werden ignoriert).
    var biasVor = n.biases[0].slice();
    for (var j2 = 0; j2 < 9; j2++) n.biases[0][j2] = (j2 - 4) * 0.5;
    var karte2 = n.forward([mitte]).activations[1];
    for (var j3 = 0; j3 < 9; j3++) {
      if (j3 === 4) continue;
      if (Math.abs(karte2[j3] - soll) > 1e-12) return false;
    }
    n.biases[0] = biasVor;
    // weightCount: Listen 0 + 18, Biases 9 + 2 (Karte zählt 1 statt 9),
    // Kernel 9 -> 0 + 18 + 11 + 9 - 8 = 30.
    if (n.weightCount() !== 30) return false;
    // Train aktualisiert den geteilten Bias, nicht die je-Neuron-Biases.
    var biasGeteiltVor = eingang.bias;
    var biasNeuronVor = n.biases[0].slice();
    n.train([mitte], [1, 0], 0.1);
    if (eingang.bias === biasGeteiltVor) return false;
    for (var j4 = 0; j4 < 9; j4++) if (n.biases[0][j4] !== biasNeuronVor[j4]) return false;
    // Mutate stört den geteilten Bias (Rate 1 -> sicher).
    var bAlt = eingang.bias;
    var kind = NN.mutate(n, 1, 0.5);
    if (kind.elementListe(1)[0].eingaenge[0].bias === bAlt) return false;
    // JSON-Roundtrip erhält den geteilten Bias exakt.
    var kopie = NN.fromJSON(JSON.parse(JSON.stringify(n.toJSON())));
    if (kopie.elementListe(1)[0].eingaenge[0].bias !== eingang.bias) return false;
    // Migration: alte Datei ohne Bias am Eingang -> Bias des ersten
    // Ziel-Neurons übernehmen, Rand danach einheitlich.
    var n2 = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    n2.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    n2.biases[0][0] = 0.25;
    var alt = JSON.parse(JSON.stringify(n2.toJSON()));
    delete alt.elemente.hiddenElements[0][0].eingaenge[0].bias;
    var geladen = NN.fromJSON(alt);
    if (geladen.elementListe(1)[0].eingaenge[0].bias !== 0.25) return false;
    var karteAlt = geladen.forward([mitte]).activations[1];
    for (var j5 = 0; j5 < 9; j5++) {
      if (j5 === 4) continue;
      if (Math.abs(karteAlt[j5] - Math.tanh(0.25)) > 1e-12) return false;
    }
    return true;
  })());
check('Convolution: geteilter Bias lernt – Mittelwert-Update statt Summe (seit v1.37, Fehler von v1.36)',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    // Input: ein weißer Pixel in der Mitte; Ziel: Output [1, 0].
    var mitte = [];
    for (var y = 0; y < 8; y++) { var row = []; for (var x = 0; x < 8; x++) row.push((y === 3 && x === 3) ? 1 : 0); mitte.push(row); }
    var e0 = n.train([mitte], [1, 0], 0.1);
    for (var i = 0; i < 200; i++) n.train([mitte], [1, 0], 0.1);
    var e1 = n.train([mitte], [1, 0], 0.1);
    // Der Verlust muss deutlich fallen. Mit der Summe aus v1.36 stieg er
    // auf ~0,96 und blieb dort – der Bias lief auf >1,6 und sättigte die Karte.
    if (!(e1 < 0.05) || !(e1 < e0)) return false;
    var bias = n.elementListe(1)[0].eingaenge[0].bias;
    if (Math.abs(bias) > 1) return false;
    return true;
  })());
check('Convolution: Padding (seit v1.38) – Größe bleibt erhalten, Ecke erreicht den Kernel, train lernt, alte Regeln ohne Padding unverändert',
  (function () {
    var n0 = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    // Größen: (W - F + 2P) / S + 1 – P = 1 bei K = 3 hält die Größe.
    if (JSON.stringify(n0.convZielGroesse(0, 0, 1, 3, 1)) !== JSON.stringify({ groesse: 64, form: { r: 8, c: 8 } })) return false;
    if (JSON.stringify(n0.convZielGroesse(0, 0, 2, 3, 1)) !== JSON.stringify({ groesse: 16, form: { r: 4, c: 4 } })) return false;
    if (JSON.stringify(n0.convZielGroesse(0, 0, 2, 3, 0)) !== JSON.stringify({ groesse: 9, form: { r: 3, c: 3 } })) return false;
    // Flach: 16 Neuronen, K 3, S 1, P 1 -> 16; S 2, P 1 -> 8.
    var nf = new NN({ inputExample: [0, 0], hiddenSizes: [16, 16], outputExample: [0, 0] });
    if (JSON.stringify(nf.convZielGroesse(1, 0, 1, 3, 1)) !== JSON.stringify({ groesse: 16, form: null })) return false;
    if (JSON.stringify(nf.convZielGroesse(1, 0, 2, 3, 1)) !== JSON.stringify({ groesse: 8, form: null })) return false;
    // Kernel größer als Quelle + Padding geht nicht.
    try { n0.convZielGroesse(0, 0, 1, 11, 1); return false; } catch (e) { if (e.message.indexOf('größer') < 0) return false; }
    // Forward: weißer Pixel an der Ecke (0,0), Kernel nur Mitte = 1,
    // Bias 0 – mit Padding antwortet Ziel (0,0) mit tanh(1), sonst
    // antwortet kein Ziel (die Ecke trifft den Kernel nie).
    var n = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 1, kernel: 3, count: 1, padding: 1 });
    var el = n.elementListe(1)[0];
    el.eingaenge[0].kernel = [0, 0, 0, 0, 1, 0, 0, 0, 0];
    el.eingaenge[0].bias = 0;
    var ecke = [];
    for (var y = 0; y < 8; y++) { var row = []; for (var x = 0; x < 8; x++) row.push((y === 0 && x === 0) ? 1 : 0); ecke.push(row); }
    var a = n.forward([ecke]).activations[1];
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([64, 64, 2])) return false;
    if (Math.abs(a[0] - Math.tanh(1)) > 1e-12) return false;
    for (var j = 1; j < 64; j++) if (Math.abs(a[j]) > 1e-12) return false;
    var n2 = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    n2.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 1, kernel: 3, count: 1 });
    var el2 = n2.elementListe(1)[0];
    el2.eingaenge[0].kernel = [0, 0, 0, 0, 1, 0, 0, 0, 0];
    el2.eingaenge[0].bias = 0;
    var a2 = n2.forward([ecke]).activations[1];
    for (var j2 = 0; j2 < 36; j2++) if (Math.abs(a2[j2]) > 1e-12) return false;
    // Train mit Padding: Verlust fällt, kein NaN (Padding trägt 0 bei).
    var n3 = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    n3.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 1, kernel: 3, count: 1, padding: 1 });
    var mitte = [];
    for (var y2 = 0; y2 < 8; y2++) { var row2 = []; for (var x2 = 0; x2 < 8; x2++) row2.push((y2 === 3 && x2 === 3) ? 1 : 0); mitte.push(row2); }
    var e0 = n3.train([mitte], [1, 0], 0.1);
    for (var i = 0; i < 200; i++) n3.train([mitte], [1, 0], 0.1);
    var e1 = n3.train([mitte], [1, 0], 0.1);
    if (!(e1 < 0.05) || !(e1 < e0) || !isFinite(e1)) return false;
    // Regel: Padding steht in der Regel, bei 0 fehlt das Feld (alte
    // Dateien/Tests unverändert).
    if (JSON.stringify(n3.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'conv', stride: 1, kernel: 3, count: 1, padding: 1 })) return false;
    if (JSON.stringify(n2.paarRegel(0, 0, 1, 0)) !== JSON.stringify({ rule: 'conv', stride: 1, kernel: 3, count: 1 })) return false;
    return true;
  })());
check('Max-Pooling (seit v1.38) – 2x2 halbiert, Ziel nimmt das Fenster-Max, Gradient nur zum Argmax (Conv dahinter lernt), kein Bias/Gewicht, nur in Hidden',
  (function () {
    var n0 = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    // Größen: (W - F) / S + 1, kein Padding.
    if (JSON.stringify(n0.poolZielGroesse(0, 0, 2, 2)) !== JSON.stringify({ groesse: 16, form: { r: 4, c: 4 } })) return false;
    if (JSON.stringify(n0.poolZielGroesse(0, 0, 1, 2)) !== JSON.stringify({ groesse: 49, form: { r: 7, c: 7 } })) return false;
    try { n0.poolZielGroesse(0, 0, 2, 9); return false; } catch (e) { if (e.message.indexOf('größer') < 0) return false; }
    // Forward: Input mit steigenden Werten – Pool (0,0) = tanh(9/64),
    // Pool (3,3) = tanh(63/64) (Max je 2x2-Fenster).
    var n = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'pool', stride: 2, fenster: 2 });
    if (JSON.stringify(n.layerSizes) !== JSON.stringify([64, 16, 2])) return false;
    if (!n.istGroesseGesperrt(1, 0)) return false;
    var inp = [];
    for (var y = 0; y < 8; y++) { var row = []; for (var x = 0; x < 8; x++) row.push((y * 8 + x) / 64); inp.push(row); }
    var a = n.forward([inp]).activations[1];
    if (Math.abs(a[0] - Math.tanh(9 / 64)) > 1e-12) return false;
    if (Math.abs(a[15] - Math.tanh(63 / 64)) > 1e-12) return false;
    // weightCount: 0 Pool-Einträge + 16x2 Listen + 2 Biases (Pool-Biases zählen nicht).
    if (n.weightCount() !== 34) return false;
    // poolVerbindungen: 16 Ziele x 4 Fenster-Quellen.
    if (n.poolVerbindungen(1, 0).length !== 64) return false;
    // Pool in den Output geht nicht.
    try { n.setzePaarRegel(1, 0, 2, 0, { rule: 'pool', stride: 2, fenster: 2 }); return false; } catch (e) { if (e.message.indexOf('Hidden') < 0) return false; }
    // Train durch Pool: Conv -> Pool -> Output – der Kernel muss sich
    // ändern (Gradient fließt nur zum Argmax weiter) und der Verlust
    // muss fallen. Wäre das Pool-Routing kaputt, bliebe der Kernel
    // unverändert.
    var n3 = new NN({ inputExample: [bitmap8x8(0)], inputNames: ['Blick 8x8'], hiddenSizes: [16, 16], outputExample: [0, 0] });
    n3.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 1, kernel: 3, count: 1, padding: 1 });
    n3.setzePaarRegel(1, 0, 2, 0, { rule: 'pool', stride: 2, fenster: 2 });
    if (JSON.stringify(n3.layerSizes) !== JSON.stringify([64, 64, 16, 2])) return false;
    var kVor = JSON.stringify(n3.elementListe(1)[0].eingaenge[0].kernel);
    var mitte = [];
    for (var y2 = 0; y2 < 8; y2++) { var row2 = []; for (var x2 = 0; x2 < 8; x2++) row2.push((y2 === 3 && x2 === 3) ? 1 : 0); mitte.push(row2); }
    var e0 = n3.train([mitte], [1, 0], 0.1);
    for (var i = 0; i < 200; i++) n3.train([mitte], [1, 0], 0.1);
    var e1 = n3.train([mitte], [1, 0], 0.1);
    if (!(e1 < 0.05) || !(e1 < e0) || !isFinite(e1)) return false;
    if (JSON.stringify(n3.elementListe(1)[0].eingaenge[0].kernel) === kVor) return false;
    // Regel-Roundtrip + JSON-Roundtrip.
    if (JSON.stringify(n3.paarRegel(1, 0, 2, 0)) !== JSON.stringify({ rule: 'pool', stride: 2, fenster: 2 })) return false;
    var geladen = NN.fromJSON(JSON.parse(JSON.stringify(n3.toJSON())));
    if (JSON.stringify(geladen.layerSizes) !== JSON.stringify([64, 64, 16, 2])) return false;
    if (JSON.stringify(geladen.paarRegel(1, 0, 2, 0)) !== JSON.stringify({ rule: 'pool', stride: 2, fenster: 2 })) return false;
    return true;
  })());
check('Geteilter Kernel: gleiche Kernel-Position = gleiches Gewicht an allen Ziel-Neuronen; jede Karte ihren eigenen Kernel (2D 3x3, flach 3 lang)',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    // Offset (0,0): Ziel 0 <- Quelle 0, Ziel 1 <- Quelle 2 (Anker 0,2); Offset (0,1): Ziel 0 <- 1, Ziel 1 <- 3.
    if (n.gewicht(0, 0, 0) !== n.gewicht(0, 1, 2)) return false;
    if (n.gewicht(0, 0, 1) !== n.gewicht(0, 1, 3)) return false;
    if (n.gewicht(0, 0, 8) !== n.gewicht(0, 1, 10)) return false;
    if (JSON.stringify(n.convKarten(1, 0)[0].kernel) === JSON.stringify(n.convKarten(1, 1)[0].kernel)) return false;
    // Flach: Kernel 3 lang, Offset 0: Ziel 0 <- Quelle 0, Ziel 1 <- Quelle 2 (Schrittweite 2).
    var n2 = new NN({ inputExample: [0, 0], hiddenSizes: [16, 16], outputExample: [0, 0] });
    n2.setzePaarRegel(1, 0, 2, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    if (n2.convKarten(2, 0)[0].kernel.length !== 3) return false;
    if (n2.gewichtVon(1, 0, 2, 0) !== n2.gewichtVon(1, 2, 2, 1)) return false;
    return n2.gewichtVon(1, 1, 2, 0) === n2.gewichtVon(1, 3, 2, 1);
  })());
check('Geteilter Kernel: Training ändert den Kernel (alle Positionen gemeinsam), Teilen bleibt; Schrittweite behält den Kernel, Kernel-Größe würfelt neu',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    var vor = JSON.stringify(n.convKarten(1, 0)[0].kernel);
    for (var i = 0; i < 20; i++) n.train([bitmap8x8(i % 2), 0.5], [1, 0], 0.1);
    if (JSON.stringify(n.convKarten(1, 0)[0].kernel) === vor) return false;
    if (n.gewicht(0, 0, 0) !== n.gewicht(0, 1, 2)) return false;
    // Schrittweite 2 -> 1: Kernel (3x3) bleibt derselbe.
    var nachTraining = JSON.stringify(n.convKarten(1, 0)[0].kernel);
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 1, kernel: 3, count: 2 });
    if (JSON.stringify(n.convKarten(1, 0)[0].kernel) !== nachTraining) return false;
    // Kernel 3 -> 2: neuer Kernel (2x2 = 4), Positionen weiter geteilt.
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 1, kernel: 2, count: 2 });
    if (n.convKarten(1, 0)[0].kernel.length !== 4) return false;
    if (n.gewicht(0, 0, 0) !== n.gewicht(0, 1, 1)) return false;
    return n.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Geteilter Kernel: JSON-Roundtrip erhält den Kernel exakt; Klon/Mutate ändern das Original nicht',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    var kernel = JSON.stringify(n.convKarten(1, 0)[0].kernel);
    var vor = JSON.stringify(n.forward([bitmap8x8(1), 0.5]).flatOutput);
    var kopie = NN.fromJSON(JSON.parse(JSON.stringify(n.toJSON())));
    if (JSON.stringify(kopie.convKarten(1, 0)[0].kernel) !== kernel) return false;
    if (JSON.stringify(kopie.forward([bitmap8x8(1), 0.5]).flatOutput) !== vor) return false;
    var kind = NN.mutate(n, 1, 0.1);
    if (JSON.stringify(n.convKarten(1, 0)[0].kernel) !== kernel) return false; // Original unverändert
    if (JSON.stringify(kind.convKarten(1, 0)[0].kernel) === kernel) return false; // Kind gestört
    if (kind.gewicht(0, 0, 0) !== kind.gewicht(0, 1, 2)) return false; // geteilt nach Mutate
    return kind.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());
check('Geteilter Kernel: alte Datei (je-Neuron-Gewichte, kein Kernel) migriert – Kernel aus dem ersten Ziel-Neuron, Einträge weg',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    var data = JSON.parse(JSON.stringify(n.toJSON()));
    delete data.elemente.hiddenElements[0][0].eingaenge[0].kernel; // altes Format: kein Kernel
    // Je-Neuron-Einträge wie in v1.28: Ziel j bekommt Feld ab (ankerR, ankerC), Gewicht (j+1)*100+o.
    data.weights[0] = data.weights[0].map(function (liste, j) {
      var neu = liste.slice(); // Geschwindigkeit (k=64) bleibt
      var ankerR = Math.floor(j / 3) * 2, ankerC = (j % 3) * 2;
      for (var dr = 0; dr < 3; dr++) for (var dc = 0; dc < 3; dc++) {
        neu.push({ layer: 0, k: (ankerR + dr) * 8 + (ankerC + dc), w: (j + 1) * 100 + dr * 3 + dc });
      }
      neu.sort(function (a, b) { return (a.layer - b.layer) || (a.k - b.k); });
      return neu;
    });
    var alt = NN.fromJSON(data);
    if (JSON.stringify(alt.convKarten(1, 0)[0].kernel) !== JSON.stringify([100, 101, 102, 103, 104, 105, 106, 107, 108])) return false;
    if (alt.weights[0][0].length !== 1) return false; // nur Geschwindigkeit übrig
    if (!alt.istVerbundenVon(0, 0, 1, 0) || alt.istVerbundenVon(0, 3, 1, 0)) return false;
    if (alt.gewicht(0, 0, 0) !== 100 || alt.gewicht(0, 1, 2) !== 100) return false; // geteilt
    return alt.forward([bitmap8x8(1), 0.5]).flatOutput.length === 2;
  })());

check('Zwei unabhängige Conv-Elemente im selben Layer (gleiche Quelle): zweites überschreibt das erste nicht',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.insertElement(1, 0, 'nach', 16); // zweites, unabhängiges Element
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    var k0 = JSON.stringify(n.elementListe(1)[0].eingaenge[0].kernel);
    n.setzePaarRegel(0, 0, 1, 1, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    var el = n.elementListe(1);
    if (el.length !== 2) return false; // zweites Element darf nicht verschwinden
    if (JSON.stringify(n.layerSizes) !== '[65,18,2]') return false; // 9 + 9
    if (el[0].size !== 9 || el[1].size !== 9) return false;
    if (JSON.stringify(el[0].eingaenge[0].kernel) !== k0) return false; // Kernel des ersten unverändert
    if (JSON.stringify(el[0].eingaenge[0].kernel) === JSON.stringify(el[1].eingaenge[0].kernel)) return false; // eigene Kernel
    if (el[0].eingaenge[0].anker === el[1].eingaenge[0].anker) return false; // zwei Anker
    if (el[0].eingaenge[0].regel.count !== 1 || el[1].eingaenge[0].regel.count !== 1) return false;
    // Anzahl am ersten ändern: nur sein Lauf wächst, das zweite bleibt.
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    el = n.elementListe(1);
    if (el.length !== 3 || JSON.stringify(n.layerSizes) !== '[65,27,2]') return false; // 9 + 9 + 9
    if (el[2].eingaenge[0].regel.count !== 1) return false; // zweite Element-Regel unberührt
    if (el[2].eingaenge[0].anker === el[0].eingaenge[0].anker) return false; // Anker der Läufe verschieden
    // JSON-Roundtrip: beide Läufe bleiben getrennt.
    var n2 = NN.fromJSON(JSON.parse(JSON.stringify(n.toJSON())));
    if (n2.elementListe(1).length !== 3) return false;
    n2.setzePaarRegel(0, 0, 1, 2, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    if (n2.elementListe(1).length !== 4) return false;
    return true;
  })());

check('Zwei Conv-Elemente: alte Datei ohne Anker migriert – Läufe bleiben getrennt',
  (function () {
    var n = new NN({ inputExample: [bitmap8x8(0), 0], inputNames: ['Blick 8x8', 'Geschwindigkeit'], hiddenSizes: [16], outputExample: [0, 0] });
    n.insertElement(1, 0, 'nach', 16);
    n.setzePaarRegel(0, 0, 1, 0, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    n.setzePaarRegel(0, 0, 1, 1, { rule: 'conv', stride: 2, kernel: 3, count: 1 });
    var data = JSON.parse(JSON.stringify(n.toJSON()));
    delete data.elemente.hiddenElements[0][0].eingaenge[0].anker;
    delete data.elemente.hiddenElements[0][1].eingaenge[0].anker;
    var alt = NN.fromJSON(data);
    var el = alt.elementListe(1);
    if (el.length !== 2) return false;
    if (!el[0].eingaenge[0].anker || !el[1].eingaenge[0].anker) return false;
    if (el[0].eingaenge[0].anker === el[1].eingaenge[0].anker) return false;
    alt.setzePaarRegel(0, 0, 1, 1, { rule: 'conv', stride: 2, kernel: 3, count: 2 });
    if (alt.elementListe(1).length !== 3) return false; // nur der zweite Lauf wächst
    return true;
  })());

console.log('--- Ergebnis ---');
if (fehler === 0) { console.log('ALLE TESTS BESTANDEN'); process.exit(0); }
console.log(fehler + ' TEST(S) FEHLGESCHLAGEN');
process.exit(1);
