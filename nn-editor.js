// ============================================================================
// nn-editor.js – WinBox-Editor für das allgemeine nn.js (v1.39, 2026-12-12)
// Öffnet den Editor für ein NN-Objekt in einem WinBox-Fenster.
//
//   window.openNNEditor(nn, { title, onChange })
//   window.NNEditor = { open, refresh, istOffen, aktuellesNetz }
//   Beim Öffnen wird immer das übergebene Netz genommen – beim
//   Klick auf „NN-Editor öffnen" also das aktuell beste Netz. Ist
//   der Editor schon offen und das Netz ein anderes, wechselt er
//   darauf (istOffen/aktuellesNetz nutzt die Simulation dafür).
//   onChange(nn): Wird aufgerufen, sobald das Netz im Editor geändert
//   wird (Layer einfügen/entfernen, Größe ändern, Verbindungen ändern).
//   Die Simulation stattet dann alle Agenten neu mit dem geänderten
//   Netz aus und startet eine neue Simulation.
//
// NUR 3D-ANSICHT (seit 2026-12-09, keine 2D-Tabellen mehr):
//   3D-Ansicht (THREE.js) – Layer entlang z, Neuronen als Punkte,
//   Farbe nach Aktivierung (grün = positiv, rot = negativ).
//   Input-Bitmap-Einträge sind nebeneinander gruppiert.
//   BOXEN UM ELEMENTE (seit 2026-12-10, nicht mehr um Layer):
//   Jedes Element eines Layers steht in einer eigenen Helperbox
//   (Drahtrahmen um seine Neuronen). Ein Element ist ein Eintrag der
//   Layer-Liste: im Input-Layer z.B. „Blick 8×8" oder „Geschwindigkeit",
//   im Output-Layer z.B. „links" oder „A". Ein Hidden-Layer hat eine
//   Liste von Elementen (anfangs ein Element je Layer, „Hidden 1").
//   Die Namen der Einträge (nn.inputNames / nn.outputNames) stehen als
//   Text oben auf der jeweiligen Box, der Layername oben auf dem Layer.
//   Die Rahmen sind fast durchsichtig (Deckkraft 0,15); nur der Rahmen
//   des ausgewählten Elements ist vollfarbig (Deckkraft 1,0), damit man
//   auf einen Blick sieht, welches Element aktiv ist. Klick ins Leere
//   hebt die Auswahl auf, dann sind alle Rahmen wieder blass.
//   Ein simpler XYZ-Helper (AxesHelper, X rot, Y grün, Z blau) zeigt
//   die Achsen am Ursprung. Oben gibt es nichts mehr (Info-Zeile und
//   „Aktualisieren" sind raus) – die 3D-Ansicht füllt das ganze Fenster,
//   Aktualisieren ist immer an. Kein Hinweis-Text unten, keine
//   Einfügen/Entfernen-Bedienelemente mehr in der Leiste – neue Layer
//   werden anders erzeugt:
//   ELEMENT ANKLICKEN: Ein Klick auf ein Element in der 3D-Ansicht öffnet
//   ein eigenes WinBox-Fenster (Menü) für dieses Element, am Klick
//   positioniert, verschiebbar, mit dem Element-Namen im Titel. Es hat:
//   „Entfernen" (klappt auf:
//   Element entfernen oder Layer entfernen), „Einfügen"
//   (klappt auf: Vor / Nach – ein neuer Hidden-Layer vor bzw. nach dem
//   Layer des Elements, immer Größe 16; Über / Unter – ein neues Element
//   in denselben Layer, relativ zum angeklickten Element; Hidden: 16
//   Neuronen, Input/Output: 1 Neuron, Name „Neu"). Vor dem Input und
//   nach dem Output kann kein Layer eingefügt werden. Jeder Layer und
//   jedes Element hat einen Namen (Layer: Input, Hidden 1, …, Output;
//   Element: Eintrags-Name bzw. „Element N") – beide sind im Menü
//   änderbar („Name Element", „Name Layer"); ein neuer Name ändert nur
//   den Namen, die Simulation startet nicht neu. Oben im Menü steht
//   die Größe des Elements als Zahl – beim Hidden-Element editierbar:
//   Neue Zahl eingeben und die Größe wird übernommen (bestehende
//   Gewichte und Biases bleiben, soweit sie passen; neue Neuronen
//   bekommen frische Gewichte). Input-/Output-Größe kommt aus der
//   Simulation und ist dort nicht änderbar.
//   Einfügen/Entfernen vernetzt vollständig (dense). Außerdem die
//   Option „Inputs an/aus (Linien)": Sie hält die Verknüpfungen
//   des Elements auch nach dem Schließen des Menüs als Linien an
//   (grün = positives Gewicht, rot = negatives; Gewicht 0 = keine
//   Linie). Ein aktives Element – Menü offen oder Teil des
//   Verbindungen-Paars – zeigt seine Linien immer, auch ohne Häkchen.
//   Hinter „Inputs an/aus" ist seit v1.17 nichts mehr (der Button
//   „Neuronen automatisch neuverbinden" mit Regel-Auswahl ist raus).
//   VERBINDUNGEN (seit v1.18): Ist ein Element aktiv (Menü offen),
//   kann ein zweites Element mit Strg angeklickt werden. Das erste
//   Menü geht zu, stattdessen öffnet sich ein eigenes WinBox-Fenster
//   „Verbindungen" für das Paar (Quelle im früheren Layer, Ziel im
//   späteren – auch über Layer hinweg, seit v1.22; nur im selben Layer
//   geht es nicht). Dort: „Löschen" löscht alle Verbindungen zwischen
//   den beiden Elementen, „Verbinden" mit Typ „voll vernetzt" (alle
//   Verbindungen), „verengend" (Schrittweite + Bereich; Anker ab der
//   Ecke in Schritten, jeder Anker verbindet sein Feld ab dem Anker –
//   Verbindungen ins Leere entfallen; die Anzahl der Ziel-Neuronen
//   ergibt sich aus den Ankern und steht in der Info-Zeile) oder
//   „Convolution" (Schrittweite + Kernel + Anzahl + Padding – seit
//   v1.38; nur Anker, deren Kernel-Feld ganz in die Quelle passt,
//   erzeugen ein Ziel-Neuron. Padding ist standardmäßig 0 – kein
//   Padding, der Kernel geht einfach über die Neuronen (seit v1.39);
//   mit Padding startet der Anker bei -Padding und die Größe bleibt
//   erhalten (Schritt 1, Kernel 3, Padding 1). Die Ziel-Größe ergibt
//   sich aus Quelle, Kernel, Schrittweite und Padding, und der
//   Ziel-Layer bekommt so viele Feature-Maps – Elemente – wie Anzahl
//   sagt) oder „Max-Pooling"
//   (seit v1.38; Schrittweite + Fenster, Standard 2x2, Schritt 2:
//   halbiert Breite und Höhe, das Ziel-Neuron nimmt den größten Wert
//   im Fenster – keine Gewichte, kein Bias). Schrittweite/Bereich
//   sieht man nur bei Typ „verengend", Schrittweite/Kernel/Anzahl/
//   Padding nur bei „Convolution", Schrittweite/Fenster nur bei
//   „Max-Pooling". Bei „verengend", „Convolution" und „Max-Pooling"
//   lässt sich die Größe des Ziel-Elements im Menü nicht mehr von
//   Hand ändern.
//   Input-/Output-Layer können nicht entfernt werden. Jede Netzänderung
//   wird an die Simulation gemeldet (onChange), damit sie alle Agenten
//   neu ausstattet und neu startet.
//
//   AKTUALISIEREN ist eine Option (Häkchen, standardmäßig an): Wenn an,
//   hängt sich der Editor in nn.forward ein und aktualisiert die Ansicht
//   bei jedem Durchgang (gedrosselt auf 100 ms, damit Training nicht
//   ausgebremst wird). Wenn aus, bleibt die Ansicht stehen.
//
// Der Editor bearbeitet das live übergebene NN-Objekt direkt.
// Voraussetzungen (global): WinBox 0.2.82, THREE (r128), NNLib (nn.js).
// ============================================================================
(function (global) {
  'use strict';

  var state = {
    nn: null, winbox: null, renderer: null, scene: null, camera: null,
    pointsGroup: null, staticGroup: null, staticSig: null, pointMat: null, lineMat: null,
    lastRenderMs: 0, lastRenderEnd: 0, mount: null, body3d: null,
    menue: null, menueWinbox: null, menueLayer: -1, menueElement: -1, pickMeshes: [],
    // Verbindungen-Fenster (Strg+Klick auf ein zweites Element):
    // verbindungen = Inhalt (Felder), verbindungenPaar = { li, srcEi, dstLi, dstEi }
    // (li = Quell-Layer, dstLi = Ziel-Layer – auch überspringend)
    // (Quelle in Layer li, Ziel in Layer li+1), verbindungenWinbox = Fenster.
    verbindungen: null, verbindungenPaar: null, verbindungenWinbox: null,
    linienElement: {}, // "Layer:Element" -> true, wenn die Linien des Elements an sind
    onChange: null, // Meldung an die Simulation (opts.onChange), wenn das Netz geändert wurde
    alive: false, autoUpdate: true, // immer an (der Schalter ist raus, erstmal)
    dirty: false, timer: null,
    // Kamera (manuelle Steuerung, kein automatisches Drehen):
    // theta = waagerecht um das Netz, phi = senkrecht, dist = Abstand,
    // target = Punkt, auf den die Kamera schaut (Verschieben ändert ihn).
    cam: { theta: 0, phi: 1.15, dist: 180, target: { x: 0, y: 0, z: 0 } }
  };

  function esc(s) {
    return String(s === undefined || s === null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function injectStyle() {
    if (typeof document === 'undefined' || document.getElementById('nne-style')) return;
    var st = document.createElement('style');
    st.id = 'nne-style';
    st.textContent =
      '.nne-wrap{background:#111827;color:#e5e7eb;font-family:monospace;font-size:13px;height:100%;display:flex;flex-direction:column;box-sizing:border-box;position:relative}' +
      '.nne-3d{flex:1;min-height:200px;background:#000;position:relative;cursor:grab}' +
      '.nne-3d:active{cursor:grabbing}' +
      // Das Menü hat kein eigenes Design: WinBox-Standard mit Rahmen
      // (border 0.3em, siehe Beispiel im WinBox-README) und blauem
      // Rahmen wie vorher – nur der Inhalt ist schwarz (Text hell,
      // damit er lesbar ist), sonst Browser-Standard.
      '.nne-menue{width:100%;height:100%;overflow-y:auto;box-sizing:border-box;padding:10px;background:#000;color:#e5e7eb}' +
      '.nne-menue-titel{display:flex;justify-content:space-between;align-items:center;font-weight:bold;margin-bottom:6px}' +
      '.nne-menue button{display:block;width:100%;text-align:left;padding:5px 8px;margin:4px 0;cursor:pointer}' +
      '.nne-menue button:disabled{opacity:0.4;cursor:default}' +
      '.nne-menue-titel input[type=number]{width:52px}' +
      '.nne-menue label{display:block;margin:6px 0}' +
      '.nne-menue input[type=number]{padding:3px 6px;width:60px}' +
      '.nne-menue input[type=checkbox]{margin-right:4px}' +
      '.nne-menue select{padding:3px 6px}';
    document.head.appendChild(st);
  }

  // Aktivierungen je Layer: aus nn.lastForward, oder Nullen wenn es keine
  // (mehr) passenden gibt (z.B. direkt nach Einfügen/Entfernen).
  function activationsFor(nn) {
    var lf = nn.lastForward;
    if (lf && lf.activations && lf.activations.length === nn.layerSizes.length) {
      var ok = lf.activations.every(function (a, i) { return a.length === nn.layerSizes[i]; });
      if (ok) return lf.activations;
    }
    return nn.layerSizes.map(function (n) { return new Array(n).fill(0); });
  }

  // --- 3D-Ansicht ---------------------------------------------------------------
  // Kamera aus Winkeln + Abstand + Zielpunkt neu setzen und rendern.
  function updateCamera() {
    var c = state.cam;
    var t = c.target;
    state.camera.position.set(
      t.x + c.dist * Math.sin(c.phi) * Math.sin(c.theta),
      t.y + c.dist * Math.cos(c.phi),
      t.z + c.dist * Math.sin(c.phi) * Math.cos(c.theta)
    );
    state.camera.lookAt(t.x, t.y, t.z);
    if (state.renderer && state.scene) state.renderer.render(state.scene, state.camera);
  }

  // Verschieben: Zielpunkt in der Bildebene bewegen (dx/dy in Pixeln).
  // Das Netz folgt der Maus: nach rechts ziehen = Netz nach rechts.
  function verschieben(dx, dy) {
    var c = state.cam;
    var k = c.dist * 0.001;
    var s = Math.sin(c.theta), co = Math.cos(c.theta);
    var sP = Math.sin(c.phi), cP = Math.cos(c.phi);
    // Rechts- und Hoch-Vektor der Kamera in Weltkoordinaten.
    var rx = co, rz = -s;
    var ux = -s * cP, uy = sP, uz = -co * cP;
    c.target.x += -rx * dx * k + ux * dy * k;
    c.target.y += uy * dy * k;
    c.target.z += -rz * dx * k + uz * dy * k;
    // Netz nicht aus den Augen verlieren: Ziel in der Nähe halten.
    var len = Math.sqrt(c.target.x * c.target.x + c.target.y * c.target.y + c.target.z * c.target.z);
    if (len > 300) {
      c.target.x *= 300 / len; c.target.y *= 300 / len; c.target.z *= 300 / len;
    }
    updateCamera();
  }

  function init3D() {
    var w = state.body3d.clientWidth || 800;
    var h = state.body3d.clientHeight || 300;
    state.renderer = new THREE.WebGLRenderer({ antialias: true });
    state.renderer.setSize(w, h);
    state.body3d.appendChild(state.renderer.domElement);
    state.scene = new THREE.Scene();
    state.camera = new THREE.PerspectiveCamera(50, w / h, 1, 2000);
    // Zwei Gruppen: staticGroup (Rahmen, Klick-Flächen, Namens-Schilder – nur
    // neu gebaut, wenn sich Aufbau oder Auswahl ändern) und pointsGroup
    // (Neuronen-Punkte und Linien – ändern sich bei jedem Durchgang).
    state.staticGroup = new THREE.Group();
    state.scene.add(state.staticGroup);
    state.pointsGroup = new THREE.Group();
    state.scene.add(state.pointsGroup);
    state.staticSig = null;
    state.pointMat = new THREE.PointsMaterial({ size: 3.5, vertexColors: true });
    state.lineMat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.6 });
    // Simpler XYZ-Helper am Ursprung: X rot, Y grün, Z blau, mit Beschriftung.
    state.scene.add(new THREE.AxesHelper(80));
    state.scene.add(makeTextSprite('X', { x: 83, y: 0, z: 0, color: '#ef4444' }));
    state.scene.add(makeTextSprite('Y', { x: 0, y: 83, z: 0, color: '#22c55e' }));
    state.scene.add(makeTextSprite('Z', { x: 0, y: 0, z: 83, color: '#3b82f6' }));
    updateCamera();
    // Manuelle Kamerasteuerung (kein automatisches Drehen):
    // Linke Maustaste ziehen = um das Netz herumdrehen,
    // rechte oder mittlere Maustaste (oder Shift) ziehen = verschieben,
    // Mausrad = zoomen, Touch: ein Finger = drehen, zwei Finger = verschieben.
    var drag = null, klickStart = null;
    var el = state.renderer.domElement;
    el.addEventListener('mousedown', function (e) {
      var modus = (e.button === 2 || e.button === 1 || e.shiftKey) ? 'pan' : 'drehen';
      drag = { x: e.clientX, y: e.clientY, modus: modus };
      klickStart = { x: e.clientX, y: e.clientY, button: e.button };
      if (e.button === 1) e.preventDefault(); // Mittlere Taste: kein Auto-Scroll
    });
    el.addEventListener('mouseup', function (e) {
      if (!klickStart || klickStart.button !== 0) { klickStart = null; return; }
      var dx = e.clientX - klickStart.x, dy = e.clientY - klickStart.y;
      klickStart = null;
      if (dx * dx + dy * dy > 25) return; // Ziehen, kein Klick
      elementKlick(e);
    });
    el.addEventListener('contextmenu', function (e) { e.preventDefault(); });
    window.addEventListener('mouseup', function () { drag = null; });
    el.addEventListener('mousemove', function (e) {
      if (!drag) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      var modus = drag.modus;
      drag = { x: e.clientX, y: e.clientY, modus: modus };
      if (modus === 'pan') { verschieben(dx, dy); return; }
      state.cam.theta -= dx * 0.005;
      state.cam.phi = Math.max(0.1, Math.min(Math.PI - 0.1, state.cam.phi - dy * 0.005));
      updateCamera();
    });
    el.addEventListener('wheel', function (e) {
      e.preventDefault();
      state.cam.dist = Math.max(40, Math.min(600, state.cam.dist * (1 + e.deltaY * 0.001)));
      updateCamera();
    }, { passive: false });
    el.addEventListener('touchstart', function (e) {
      if (e.touches.length === 1) drag = { x: e.touches[0].clientX, y: e.touches[0].clientY, modus: 'drehen' };
      if (e.touches.length === 2) drag = { x: (e.touches[0].clientX + e.touches[1].clientX) / 2, y: (e.touches[0].clientY + e.touches[1].clientY) / 2, modus: 'pan' };
    }, { passive: true });
    el.addEventListener('touchmove', function (e) {
      if (!drag) return;
      e.preventDefault();
      if (e.touches.length === 2 && drag.modus === 'pan') {
        var mx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
        var my = (e.touches[0].clientY + e.touches[1].clientY) / 2;
        verschieben(mx - drag.x, my - drag.y);
        drag = { x: mx, y: my, modus: 'pan' };
        return;
      }
      if (e.touches.length !== 1 || drag.modus !== 'drehen') return;
      state.cam.theta -= (e.touches[0].clientX - drag.x) * 0.005;
      state.cam.phi = Math.max(0.1, Math.min(Math.PI - 0.1, state.cam.phi - (e.touches[0].clientY - drag.y) * 0.005));
      drag = { x: e.touches[0].clientX, y: e.touches[0].clientY, modus: 'drehen' };
      updateCamera();
    }, { passive: false });
    // Die Ansicht wird bei jedem Durchgang neu gerendert (Timer,
    // 100 ms) bzw. nach Einfügen/Entfernen (refresh -> render3D).
  }

  function layerName(nn, li) {
    // Layer-Namen kommen aus dem Netz (renameLayer im Editor);
    // alte Netze ohne layerNames bekommen die Standard-Namen.
    if (typeof nn.layerName === 'function') return nn.layerName(li);
    if (li === 0) return 'Input';
    if (li === nn.layerSizes.length - 1) return 'Output';
    return 'Hidden ' + li;
  }

  // Anzeige-Name eines Elements für den Menü-Titel: Input/Output aus
  // den Eintrags-Namen, Hidden aus dem Element-Namen – ein einzelnes
  // Hidden-Element ohne eigenen Namen zeigt den Layer-Namen.
  function elementLabel(nn, li, ei) {
    if (li === 0) return nn.inputNames[ei];
    if (li === nn.layerSizes.length - 1) return nn.outputNames[ei];
    var liste = nn.elementListe(li);
    var el = liste[ei];
    if (el.name) return el.name;
    return liste.length > 1 ? ('Element ' + (ei + 1)) : null;
  }

  // Text als Sprite (Canvas-Textur): zeigt einen Namen in der 3D-Ansicht.
  // pos = { x, y, z, color }.
  // Texte kommen immer wieder vor (Layer-/Element-Namen) – Canvas-Textur und
  // Material werden je (Text, Farbe) EINMAL erzeugt und von allen Schildern
  // geteilt (vorher: bei jedem Neuzeichnen alles neu = Hauptursache fürs Ruckeln).
  var spriteCache = {};
  var spriteCacheAnzahl = 0;
  function spriteCacheLeeren() {
    Object.keys(spriteCache).forEach(function (k) {
      var e = spriteCache[k];
      if (e.mat.map) e.mat.map.dispose();
      e.mat.dispose();
    });
    spriteCache = {};
    spriteCacheAnzahl = 0;
  }
  function makeTextSprite(text, pos) {
    var schluessel = (pos.color || '#ffffff') + '|' + text;
    var treffer = spriteCache[schluessel];
    if (!treffer) {
      treffer = spriteCache[schluessel] = textSpriteErzeugen(text, pos);
      spriteCacheAnzahl++;
    }
    var sp = new THREE.Sprite(treffer.mat);
    var h = 7 / 4; // Schrifthöhe in 3D-Einheiten
    sp.scale.set(h * treffer.w / 48, h, 1);
    sp.position.set(pos.x, pos.y, pos.z);
    sp.renderOrder = 10;
    return sp;
  }
  function textSpriteErzeugen(text, pos) {
    var fs = 30;
    var cv = document.createElement('canvas');
    var c2 = cv.getContext('2d');
    c2.font = 'bold ' + fs + 'px monospace';
    var w = Math.ceil(c2.measureText(text).width) + 24;
    cv.width = w; cv.height = 48;
    c2.font = 'bold ' + fs + 'px monospace';
    c2.fillStyle = 'rgba(0,0,0,0.55)';
    c2.fillRect(0, 0, w, 48);
    c2.fillStyle = pos.color || '#ffffff';
    c2.textAlign = 'center'; c2.textBaseline = 'middle';
    c2.fillText(text, w / 2, 25);
    var tex = new THREE.CanvasTexture(cv);
    var mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true });
    return { mat: mat, w: w };
  }

  // Positionen der Neuronen eines Layers, nach den Elementen des
  // Layers (nn.elementListe). Jedes Element hat Zeile (row) und
  // Spalte (col): gleiche Zeile = nebeneinander, kleinere Zeile =
  // darüber, größere Zeile = darunter. Je Element: Neuron-Bereich
  // (start/count), Begrenzung (minX/maxX/minY/maxY) für seine Box
  // und sein Namens-Schild. Wichtig: Die Neuronen werden in
  // Listen-Reihenfolge in pos/col geschoben (nicht in Zeilen-
  // Reihenfolge), damit pos[k] zum flachen Neuron k passt
  // (Aktivierungs-Farben und Linien).
  // Kernel-Info eines Convolution-Ziels: die erste Convolution-
  // Verbindung des Elements (Regel + Quelle + 2D-Form der Quelle).
  // Nur öffentliche nn.js-API (elementListe, elementForm).
  function kernelInfoFuerElement(nn, li, ei) {
    var el = nn.elementListe(li)[ei];
    var eg = el.eingaenge || [];
    for (var i = 0; i < eg.length; i++) {
      var e = eg[i];
      if (!e.regel || e.regel.rule !== 'conv') continue;
      for (var srcLi = 0; srcLi < li; srcLi++) {
        var srcListe = nn.elementListe(srcLi);
        for (var srcEi = 0; srcEi < srcListe.length; srcEi++) {
          if (srcListe[srcEi].id === e.quelle) {
            return { stride: e.regel.stride, kernel: e.regel.kernel, srcLi: srcLi, srcEi: srcEi, form: nn.elementForm(srcLi, srcEi), anker: e.anker };
          }
        }
      }
    }
    return null;
  }

  function layerPositions(nn, li, acts) {
    var z = (li - (nn.layerSizes.length - 1) / 2) * 34;
    var pos = [], col = [], kernelPos = [], kernelCol = [], elements = [];
    var abstand = li === 0 ? 5 : 6; // Neuron-Abstand (Input enger)
    var luecke = 14; // Abstand zwischen Element-Boxen
    var kernelLuecke = 6; // Abstand zwischen Kernel-Box und ihrer Feature-Map
    var liste = nn.elementListe(li);
    var istInput = li === 0;
    var istOutput = li === nn.layerSizes.length - 1;
    function push(x, y, v) {
      pos.push(x, y, z);
      var a = Math.max(-1, Math.min(1, v || 0));
      col.push(a > 0 ? a : 0, 0.25, a < 0 ? -a : 0);
    }
    // Kernel-Punkte (Gewichte, nicht Aktivierungen): grün = positiv,
    // rot = negativ, wie die Linien. Liegen in einem eigenen Array,
    // damit die flachen Neuron-Indizes für die Linien stimmen.
    function kernelPush(x, y, w) {
      kernelPos.push(x, y, z);
      var a = Math.max(-1, Math.min(1, w || 0));
      kernelCol.push(a > 0 ? a : 0, 0.25, a < 0 ? -a : 0);
    }
    // Je Element: Kantenlänge des Neuron-Quadrats (side x side).
    // Convolution-Ziel: zusätzlich die Kernel-Box (Kernel x Kernel
    // Gewichte, links neben der Feature-Map).
    var infos = liste.map(function (el, ei) {
      var side = Math.ceil(Math.sqrt(el.size));
      var kernel = (li > 0 && li < nn.layerSizes.length - 1) ? kernelInfoFuerElement(nn, li, ei) : null;
      var kernelBreite = kernel ? (kernel.kernel - 1) * abstand : 0;
      var kernelHoehe = kernel ? (kernel.form ? (kernel.kernel - 1) * abstand : 0) : 0;
      return { el: el, ei: ei, side: side, breite: (side - 1) * abstand, hoehe: (side - 1) * abstand, kernel: kernel, kernelBreite: kernelBreite, kernelHoehe: kernelHoehe };
    });
    // Zeilen: nach row sortiert, darin nach col.
    var zeilen = {};
    infos.forEach(function (info) {
      var r = info.el.row;
      if (!zeilen[r]) zeilen[r] = [];
      zeilen[r].push(info);
    });
    var zeilenNummern = Object.keys(zeilen).map(Number).sort(function (a, b) { return a - b; });
    zeilenNummern.forEach(function (r) {
      zeilen[r].sort(function (a, b) { return a.el.col - b.el.col; });
    });
    // Gesamt-Höhe aller Zeilen (für die Zentrierung).
    var gesamtHoehe = 0;
    zeilenNummern.forEach(function (r) {
      var h = 0;
      zeilen[r].forEach(function (info) { h = Math.max(h, info.hoehe, info.kernelHoehe); });
      gesamtHoehe += h;
    });
    gesamtHoehe += luecke * (zeilenNummern.length - 1);
    // Mittelpunkte je Element berechnen (Zeile für Zeile, von oben).
    var yOben = gesamtHoehe / 2;
    zeilenNummern.forEach(function (r) {
      var reihe = zeilen[r];
      var reihenBreite = 0, reihenHoehe = 0;
      reihe.forEach(function (info) {
        reihenBreite += info.breite + (info.kernel ? info.kernelBreite + kernelLuecke : 0);
        reihenHoehe = Math.max(reihenHoehe, info.hoehe, info.kernelHoehe);
      });
      reihenBreite += luecke * (reihe.length - 1);
      var xLinks = -reihenBreite / 2;
      var yMitte = yOben - reihenHoehe / 2;
      reihe.forEach(function (info) {
        if (info.kernel) {
          info.kernelCx = xLinks + info.kernelBreite / 2;
          xLinks += info.kernelBreite + kernelLuecke;
        }
        info.cx = xLinks + info.breite / 2;
        info.cy = yMitte;
        xLinks += info.breite + luecke;
      });
      yOben -= reihenHoehe + luecke;
    });
    // Neuronen in Listen-Reihenfolge schieben, Boxen je Element.
    var cursor = 0;
    infos.forEach(function (info) {
      var el = info.el, side = info.side;
      var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (var k = 0; k < el.size; k++) {
        var gx = info.cx + (k % side - (side - 1) / 2) * abstand;
        var gy = info.cy - (Math.floor(k / side) - (side - 1) / 2) * abstand;
        push(gx, gy, acts[cursor + k]);
        minX = Math.min(minX, gx); maxX = Math.max(maxX, gx);
        minY = Math.min(minY, gy); maxY = Math.max(maxY, gy);
      }
      var label;
      if (istInput) label = nn.inputNames[info.ei];
      else if (istOutput) label = nn.outputNames[info.ei];
      else label = nn.elementName(li, info.ei);
      // Kernel-Box (Convolution): die Gewichte des ersten Ziel-Neurons
      // (Anker oben links) als Kernel x Kernel (2D) bzw. Kernel lang
      // (flach) – grün = positiv, rot = negativ, wie die Linien.
      // Die Box steht links neben ihrer Feature-Map; ein Klick auf sie
      // öffnet das Menü der Map (klickLabel), sie hat keine eigenen Linien.
      if (info.kernel) {
        var k = info.kernel;
        var srcStart = nn.elementStart(k.srcLi, k.srcEi);
        var kMinX = Infinity, kMaxX = -Infinity, kMinY = Infinity, kMaxY = -Infinity;
        for (var dr = 0; dr < k.kernel; dr++) {
          var spalten = k.form ? k.kernel : 1;
          for (var dc = 0; dc < spalten; dc++) {
            var qk = k.form ? srcStart + dr * k.form.c + dc : srcStart + dr;
            var w = nn.gewichtVon(k.srcLi, qk, li, cursor);
            var gx = k.form
              ? info.kernelCx + (dc - (k.kernel - 1) / 2) * abstand
              : info.kernelCx + (dr - (k.kernel - 1) / 2) * abstand;
            var gy = k.form ? info.cy - (dr - (k.kernel - 1) / 2) * abstand : info.cy;
            kernelPush(gx, gy, w);
            kMinX = Math.min(kMinX, gx); kMaxX = Math.max(kMaxX, gx);
            kMinY = Math.min(kMinY, gy); kMaxY = Math.max(kMaxY, gy);
          }
        }
        elements.push({
          index: info.ei, label: 'Kernel', klickLabel: label, start: cursor, count: el.size,
          minX: kMinX, maxX: kMaxX, minY: kMinY, maxY: kMaxY,
          x: (kMinX + kMaxX) / 2, y: kMaxY, z: z,
          row: el.row, col: el.col, id: el.id, istKernel: true
        });
      }
      elements.push({
        index: info.ei, label: label, start: cursor, count: el.size,
        minX: minX, maxX: maxX, minY: minY, maxY: maxY,
        x: (minX + maxX) / 2, y: maxY, z: z,
        row: el.row, col: el.col, id: el.id
      });
      cursor += el.size;
    });
    // Convolution-Gruppe (seit v1.30): Alle Feature-Maps eines Laufs
    // (gleicher Anker) sind EIN Element – ein Rahmen um alle Kernel
    // und Maps, ein Klickziel, ein Menü (das der ersten Karte). Die
    // Darstellung bleibt wie bisher (Kernel, Map, Kernel, Map, ...),
    // nur der Rahmen ist einer – auch bei Anzahl 1 (Rahmen um
    // Kernel-Box und Map). Zwei unabhängige Conv-Elemente im selben
    // Layer (gleiche Quelle, aber anderer Anker) sind zwei Gruppen.
    // Nicht-Convolution-Elemente bleiben wie bisher je eine eigene Box.
    // Der Anker ist die ID des Elements, an dem die Convolution
    // angelegt wurde (seit v1.31); ohne Anker (alte Datei) fällt der
    // Schlüssel auf die Quelle zurück.
    function laufSchluessel(k) { return k ? (k.anker || k.srcLi + ':' + k.srcEi) : null; }
    var kernelTexte = [];
    var rahmen = [];
    var idx = 0;
    while (idx < elements.length) {
      var box = elements[idx];
      if (box.istKernel) {
        kernelTexte.push({ x: box.x, y: box.maxY, text: 'Kernel' });
        idx++;
        continue;
      }
      var kInfo = infos[box.index].kernel;
      var schluessel = laufSchluessel(kInfo);
      var mitglieder = [{ ei: box.index, start: box.start, count: box.count }];
      var minX = box.minX, maxX = box.maxX, minY = box.minY, maxY = box.maxY;
      // Die Kernel-Box dieser Map gehört mit in den Rahmen.
      if (idx > 0 && elements[idx - 1].istKernel && elements[idx - 1].index === box.index) {
        var kb = elements[idx - 1];
        minX = Math.min(minX, kb.minX); maxX = Math.max(maxX, kb.maxX);
        minY = Math.min(minY, kb.minY); maxY = Math.max(maxY, kb.maxY);
      }
      idx++;
      // Weitere Karten desselben Laufs (jeweils Kernel-Box + Map).
      while (schluessel && idx < elements.length) {
        var naechst = elements[idx];
        if (naechst.istKernel) {
          var danach = elements[idx + 1];
          if (danach && !danach.istKernel) {
            var k2 = infos[danach.index].kernel;
            if (laufSchluessel(k2) === schluessel) {
              kernelTexte.push({ x: naechst.x, y: naechst.maxY, text: 'Kernel' });
              minX = Math.min(minX, naechst.minX); maxX = Math.max(maxX, naechst.maxX);
              minY = Math.min(minY, naechst.minY); maxY = Math.max(maxY, naechst.maxY);
              idx++;
              continue;
            }
          }
          break;
        }
        var k3 = infos[naechst.index].kernel;
        if (laufSchluessel(k3) === schluessel) {
          mitglieder.push({ ei: naechst.index, start: naechst.start, count: naechst.count });
          minX = Math.min(minX, naechst.minX); maxX = Math.max(maxX, naechst.maxX);
          minY = Math.min(minY, naechst.minY); maxY = Math.max(maxY, naechst.maxY);
          idx++;
        } else break;
      }
      rahmen.push({
        index: box.index, label: box.label, start: box.start, count: box.count,
        minX: minX, maxX: maxX, minY: minY, maxY: maxY,
        x: (minX + maxX) / 2, y: maxY, z: z,
        row: box.row, col: box.col, id: box.id, mitglieder: mitglieder
      });
    }
    return { pos: pos, col: col, kernelPos: kernelPos, kernelCol: kernelCol, elements: rahmen, kernelTexte: kernelTexte, z: z };
  }



  // Linien eines Elements zeigen: wenn im Menü eingeschaltet
  // (dauerhaft, auch nach dem Schließen) oder wenn das Element gerade
  // aktiv ist – Menü offen oder Teil des Verbindungen-Paars (dessen
  // Rahmen sind dann auch vollfarbig). So sieht man die Verbindungen
  // des Elements, das man gerade anschaut, ohne erst das Häkchen
  // „Inputs an/aus (Linien)" zu setzen.
  function linienFuerElement(li, ei) {
    if (state.linienElement[li + ':' + ei]) return true;
    if (state.menueLayer === li && state.menueElement === ei) return true;
    var p = state.verbindungenPaar;
    return !!(p && ((p.li === li && p.srcEi === ei) || (p.dstLi === li && p.dstEi === ei)));
  }

  // Gruppe leeren: Geometrien entsorgen; geteilte Materialien (Punkte, Linien,
  // Text-Schilder) bleiben bestehen.
  function leereGruppe(gruppe) {
    while (gruppe.children.length > 0) {
      var child = gruppe.children[0];
      gruppe.remove(child);
      if (child.geometry) child.geometry.dispose();
      if (child.material && !child.isSprite && child.material !== state.pointMat && child.material !== state.lineMat) {
        child.material.dispose();
      }
    }
  }

  // Signatur des unveränderlichen Teils der Ansicht (Rahmen, Klick-Flächen,
  // Schilder, Auswahl-Deckkraft). Nur wenn sie sich ändert, werden diese
  // Objekte neu gebaut – bei reinem Training bleibt sie gleich.
  function staticSignatur(nn, ps) {
    var teile = [];
    ps.forEach(function (p, li) {
      teile.push('L' + li, layerName(nn, li), p.z);
      p.elements.forEach(function (el) {
        var aktiv = (state.menueLayer === li && state.menueElement === el.index) ||
          (state.verbindungenPaar &&
            ((state.verbindungenPaar.li === li && state.verbindungenPaar.srcEi === el.index) ||
             (state.verbindungenPaar.dstLi === li && state.verbindungenPaar.dstEi === el.index)));
        teile.push(el.index, el.label, el.klickLabel, el.start, el.count,
          el.minX, el.maxX, el.minY, el.maxY, aktiv ? 1 : 0);
      });
      p.kernelTexte.forEach(function (t) { teile.push('K', t.x, t.y, t.text); });
    });
    return teile.join('|');
  }

  function render3D() {
    if (!state.renderer || !state.nn) return;
    var t0 = (typeof performance !== 'undefined') ? performance.now() : Date.now();
    var nn = state.nn;
    var acts = activationsFor(nn);
    leereGruppe(state.pointsGroup);
    var ps = nn.layerSizes.map(function (size, li) { return layerPositions(nn, li, acts[li]); });
    var sig = staticSignatur(nn, ps);
    var staticNeu = sig !== state.staticSig;
    if (staticNeu) {
      leereGruppe(state.staticGroup);
      state.pickMeshes = [];
      if (spriteCacheAnzahl > 150) spriteCacheLeeren();
      state.staticSig = sig;
    }
    var positionen = []; // pro Layer: { pos, z } – für die Eingangs-Linien
    nn.layerSizes.forEach(function (size, li) {
      var p = ps[li];
      positionen.push(p);
      var g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(p.pos, 3));
      g.setAttribute('color', new THREE.Float32BufferAttribute(p.col, 3));
      state.pointsGroup.add(new THREE.Points(g, state.pointMat));
      // Kernel-Punkte der Convolution-Maps (eigene Punkte, eigene
      // Farben – Gewichte statt Aktivierungen).
      if (p.kernelPos.length > 0) {
        var kg = new THREE.BufferGeometry();
        kg.setAttribute('position', new THREE.Float32BufferAttribute(p.kernelPos, 3));
        kg.setAttribute('color', new THREE.Float32BufferAttribute(p.kernelCol, 3));
        state.pointsGroup.add(new THREE.Points(kg, state.pointMat));
      }
      // Helperbox je Element (nicht mehr je Layer): Begrenzungsrahmen
      // der Neuronen des Elements + Abstand. Dazu eine unsichtbare
      // Klick-Fläche je Element (Raycast-Ziel fürs Anklicken).
      var pad = 7;
      var farbe = li === 0 ? 0x22d3ee : (li === nn.layerSizes.length - 1 ? 0x4ade80 : 0x64748b);
      var maxY = -Infinity;
      p.elements.forEach(function (el) { maxY = Math.max(maxY, el.maxY); });
      if (staticNeu) p.elements.forEach(function (el) {
        var box = new THREE.Box3(
          new THREE.Vector3(el.minX - pad, el.minY - pad, p.z - 5),
          new THREE.Vector3(el.maxX + pad, el.maxY + pad, p.z + 5)
        );
        // Rahmen-Deckkraft: normale Rahmen fast durchsichtig (0,15),
        // nur der Rahmen des ausgewählten Elements vollfarbig (1,0) –
        // so sieht man auf einen Blick, welches Element aktiv ist.
        // Ist das Verbindungen-Fenster offen, sind beide Elemente
        // des Paars vollfarbig. Die Boxen werden bei jedem Render neu
        // aufgebaut, die Deckkraft wird deshalb beim Erzeugen aus dem
        // Auswahlzustand abgeleitet.
        var rahmen = new THREE.Box3Helper(box, farbe);
        rahmen.material.transparent = true;
        var istPaar = state.verbindungenPaar &&
          ((state.verbindungenPaar.li === li && state.verbindungenPaar.srcEi === el.index) ||
           (state.verbindungenPaar.dstLi === li && state.verbindungenPaar.dstEi === el.index));
        rahmen.material.opacity = ((state.menueLayer === li && state.menueElement === el.index) || istPaar) ? 1.0 : 0.15;
        state.staticGroup.add(rahmen);
        var pick = new THREE.Mesh(
          new THREE.BoxGeometry((el.maxX - el.minX) + pad * 2, (el.maxY - el.minY) + pad * 2, 10),
          new THREE.MeshBasicMaterial({ visible: false })
        );
        pick.position.set((el.minX + el.maxX) / 2, (el.minY + el.maxY) / 2, p.z);
        pick.userData.layerIndex = li;
        pick.userData.elementIndex = el.index;
        pick.userData.elementName = el.klickLabel || el.label || layerName(nn, li);
        pick.userData.elementStart = el.start;
        pick.userData.elementCount = el.count;
        state.pickMeshes.push(pick);
        state.staticGroup.add(pick);
        // Name des Elements oben auf seiner Box (auch beim
        // Hidden-Element: sein Name oder "Element N"). Bei einer
        // Convolution-Gruppe der Name der ersten Karte, oben auf dem
        // Gruppen-Rahmen.
        if (el.label) {
          state.staticGroup.add(makeTextSprite(el.label, { x: el.x, y: el.maxY + pad + 2.5, z: p.z, color: '#fde68a' }));
        }
      });
      // „Kernel"-Schilder über den Kernel-Boxen der Convolution-Maps.
      if (staticNeu) p.kernelTexte.forEach(function (t) {
        state.staticGroup.add(makeTextSprite(t.text, { x: t.x, y: t.y + pad + 2.5, z: p.z, color: '#fde68a' }));
      });
      // Linien eines Elements (eingeschaltet oder aktiv): eine Linie
      // je bestehender Verknüpfung, die zu diesem Element gehört.
      // Ein Eintrag mit Gewicht 0 (durch Training) zeichnet keine Linie.
      // Grün = positives Gewicht, rot = negatives.
      // Beim Input-Element sind es die ausgehenden Linien in alle
      // späteren Layer, sonst die eingehenden aus allen früheren
      // Layern (auch Sprünge über Layer hinweg).
      p.elements.forEach(function (el) {
        if (!linienFuerElement(li, el.index)) return;
        var linienPos = [], linienFarbe = [];
        function linie(sj, tj, vonPos, vonZ, nachPos, nachZ, gewicht) {
          if (!gewicht) return;
          linienPos.push(vonPos[sj * 3], vonPos[sj * 3 + 1], vonZ,
            nachPos[tj * 3], nachPos[tj * 3 + 1], nachZ);
          var hell = 0.35 + 0.65 * Math.min(1, Math.abs(gewicht));
          var r = gewicht > 0 ? 0.15 * hell : 0.95 * hell;
          var gr = gewicht > 0 ? 0.9 * hell : 0.15 * hell;
          var b = 0.2 * hell;
          linienFarbe.push(r, gr, b, r, gr, b);
        }
        if (li === 0) {
          // Ausgehende Linien des Input-Elements: erst nach der
          // Schleife, wenn die Positionen aller Layer vorliegen.
          return;
        } else {
          // Alle Mitglieder des Elements (bei einer Convolution-Gruppe
          // alle Karten des Laufs) zeichnen ihre Linien.
          var mitglieder = el.mitglieder || [{ ei: el.index, start: el.start, count: el.count }];
          mitglieder.forEach(function (m) {
            var w = nn.weights[li - 1];
            for (var tj = m.start; tj < m.start + m.count; tj++) {
              var liste = w[tj] || [];
              for (var i = 0; i < liste.length; i++) {
                // Der Eintrag trägt seinen Quell-Layer bei sich (Sprung
                // aus einem früheren Layer); ohne Angabe der Vorgänger.
                var von = positionen[(liste[i].layer === undefined ? li - 1 : liste[i].layer)];
                if (!von) continue;
                linie(liste[i].k, tj, von.pos, von.z, p.pos, p.z, liste[i].w);
              }
            }
            // Convolution: die Verbindungen stehen nicht in den Listen,
            // sondern im geteilten Kernel – Linien aus convVerbindungen.
            if (nn.convVerbindungen) {
              var verb = nn.convVerbindungen(li, m.ei);
              for (var vi = 0; vi < verb.length; vi++) {
                var von = positionen[verb[vi].srcLi];
                if (!von) continue;
                linie(verb[vi].sj, verb[vi].tj, von.pos, von.z, p.pos, p.z, verb[vi].w);
              }
            }
            // Max-Pooling: die Verbindungen stehen nicht in den Listen –
            // Linien aus poolVerbindungen (Fenster des Ziel-Neurons).
            if (nn.poolVerbindungen) {
              var verbP = nn.poolVerbindungen(li, m.ei);
              for (var vpi = 0; vpi < verbP.length; vpi++) {
                var vonP = positionen[verbP[vpi].srcLi];
                if (!vonP) continue;
                linie(verbP[vpi].sj, verbP[vpi].tj, vonP.pos, vonP.z, p.pos, p.z, verbP[vpi].w);
              }
            }
          });
        }
        if (linienPos.length > 0) {
          var lg = new THREE.BufferGeometry();
          lg.setAttribute('position', new THREE.Float32BufferAttribute(linienPos, 3));
          lg.setAttribute('color', new THREE.Float32BufferAttribute(linienFarbe, 3));
          state.pointsGroup.add(new THREE.LineSegments(lg, state.lineMat));
        }
      });
      // Layername oben auf dem Layer (über der höchsten Element-Box).
      if (staticNeu) state.staticGroup.add(makeTextSprite(layerName(nn, li), { x: 0, y: maxY + pad + 2.5 + 4, z: p.z, color: '#e5e7eb' }));
    });
    // Ausgehende Linien eingeschalteter oder aktiver Input-Elemente –
    // in alle späteren Layer (auch Sprünge über Layer hinweg).
    if (positionen.length > 1) {
      var p0 = positionen[0];
      p0.elements.forEach(function (el) {
        if (!linienFuerElement(0, el.index)) return;
        var linienPos = [], linienFarbe = [];
        for (var zielLi = 1; zielLi < nn.layerSizes.length; zielLi++) {
          var pZiel = positionen[zielLi];
          var wAus = nn.weights[zielLi - 1];
          for (var tj = 0; tj < nn.layerSizes[zielLi]; tj++) {
            var listeAus = wAus[tj] || [];
            for (var i = 0; i < listeAus.length; i++) {
              // Nur Einträge aus dem Input-Layer (layer 0 oder ohne
              // Angabe) und nur Quellen aus diesem Element.
              if (listeAus[i].layer !== undefined && listeAus[i].layer !== 0) continue;
              var sj = listeAus[i].k;
              if (sj < el.start || sj >= el.start + el.count) continue;
              var gewicht = listeAus[i].w;
              if (!gewicht) continue;
              linienPos.push(p0.pos[sj * 3], p0.pos[sj * 3 + 1], p0.z,
                pZiel.pos[tj * 3], pZiel.pos[tj * 3 + 1], pZiel.z);
              var hell = 0.35 + 0.65 * Math.min(1, Math.abs(gewicht));
              linienFarbe.push(gewicht > 0 ? 0.15 * hell : 0.95 * hell, gewicht > 0 ? 0.9 * hell : 0.15 * hell, 0.2 * hell,
                gewicht > 0 ? 0.15 * hell : 0.95 * hell, gewicht > 0 ? 0.9 * hell : 0.15 * hell, 0.2 * hell);
            }
          }
          // Convolution ab dem Input-Layer: Verbindungen aus dem Kernel.
          if (nn.convVerbindungen) {
            var zielElemente = nn.elementListe(zielLi);
            for (var zei = 0; zei < zielElemente.length; zei++) {
              var verb = nn.convVerbindungen(zielLi, zei);
              for (var vi = 0; vi < verb.length; vi++) {
                if (verb[vi].srcLi !== 0) continue;
                var sj = verb[vi].sj;
                if (sj < el.start || sj >= el.start + el.count) continue;
                var gewicht = verb[vi].w;
                if (!gewicht) continue;
                linienPos.push(p0.pos[sj * 3], p0.pos[sj * 3 + 1], p0.z,
                  pZiel.pos[verb[vi].tj * 3], pZiel.pos[verb[vi].tj * 3 + 1], pZiel.z);
                var hell = 0.35 + 0.65 * Math.min(1, Math.abs(gewicht));
                linienFarbe.push(gewicht > 0 ? 0.15 * hell : 0.95 * hell, gewicht > 0 ? 0.9 * hell : 0.15 * hell, 0.2 * hell,
                  gewicht > 0 ? 0.15 * hell : 0.95 * hell, gewicht > 0 ? 0.9 * hell : 0.15 * hell, 0.2 * hell);
              }
            }
          }
          // Max-Pooling ab dem Input-Layer: Verbindungen aus dem Fenster.
          if (nn.poolVerbindungen) {
            var zielElementeP = nn.elementListe(zielLi);
            for (var zeiP = 0; zeiP < zielElementeP.length; zeiP++) {
              var verbP2 = nn.poolVerbindungen(zielLi, zeiP);
              for (var vpi2 = 0; vpi2 < verbP2.length; vpi2++) {
                if (verbP2[vpi2].srcLi !== 0) continue;
                var sjP = verbP2[vpi2].sj;
                if (sjP < el.start || sjP >= el.start + el.count) continue;
                var gewichtP = verbP2[vpi2].w;
                if (!gewichtP) continue;
                linienPos.push(p0.pos[sjP * 3], p0.pos[sjP * 3 + 1], p0.z,
                  pZiel.pos[verbP2[vpi2].tj * 3], pZiel.pos[verbP2[vpi2].tj * 3 + 1], pZiel.z);
                var hellP = 0.35 + 0.65 * Math.min(1, Math.abs(gewichtP));
                linienFarbe.push(gewichtP > 0 ? 0.15 * hellP : 0.95 * hellP, gewichtP > 0 ? 0.9 * hellP : 0.15 * hellP, 0.2 * hellP,
                  gewichtP > 0 ? 0.15 * hellP : 0.95 * hellP, gewichtP > 0 ? 0.9 * hellP : 0.15 * hellP, 0.2 * hellP);
              }
            }
          }
        }
        if (linienPos.length > 0) {
          var lg = new THREE.BufferGeometry();
          lg.setAttribute('position', new THREE.Float32BufferAttribute(linienPos, 3));
          lg.setAttribute('color', new THREE.Float32BufferAttribute(linienFarbe, 3));
          state.pointsGroup.add(new THREE.LineSegments(lg, state.lineMat));
        }
      });
    }
    state.renderer.render(state.scene, state.camera);
    state.lastRenderEnd = (typeof performance !== 'undefined') ? performance.now() : Date.now();
    state.lastRenderMs = state.lastRenderEnd - t0;
  }

  // --- Element anklicken: Menü / Verbindungen --------------------------------------
  // Klick (nicht Ziehen) auf ein Element öffnet ein Menü für dieses
  // Element mit: „Entfernen" (nur das Element oder der ganze Layer)
  // und „Einfügen" (Vor/Nach = neuer Layer, Über/Unter = neues
  // Element in denselben Layer). Die Linien gehören nur zum
  // angeklickten Element.
  // Strg+Klick auf ein zweites Element, während das Menü des ersten
  // offen ist: Das erste Menü geht zu, stattdessen öffnet sich das
  // Fenster „Verbindungen" für das Paar (Quelle im früheren Layer,
  // Ziel im späteren) – dort werden die Verbindungen zwischen den
  // beiden Elementen bearbeitet.
  function elementKlick(e) {
    if (!state.renderer || !state.camera || state.pickMeshes.length === 0) return;
    var rect = state.renderer.domElement.getBoundingClientRect();
    var maus = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    var strahl = new THREE.Raycaster();
    strahl.setFromCamera(maus, state.camera);
    var treffer = strahl.intersectObjects(state.pickMeshes, false);
    if (treffer.length === 0) { schliesseLayerMenue(); schliesseVerbindungen(); return; }
    var ud = treffer[0].object.userData;
    if (e.ctrlKey && state.menueWinbox && state.menueLayer >= 0 && state.menueElement >= 0) {
      oeffneVerbindungen(state.menueLayer, state.menueElement,
        ud.layerIndex, ud.elementIndex, e.clientX, e.clientY);
      return;
    }
    // Position am Klick (Bildschirm-Koordinaten – das Menü ist ein
    // eigenes WinBox-Fenster und wird dort geöffnet).
    oeffneElementMenue(ud.layerIndex, ud.elementIndex, ud.elementName,
      ud.elementCount, e.clientX, e.clientY);
  }
  // Alter Name, falls etwas von außen noch layerKlick aufruft.
  var layerKlick = elementKlick;

  // Das Element-Menü ist ein eigenes WinBox-Fenster (seit 2026-12-11,
  // vorher eine feste Box in der 3D-Ansicht): verschiebbar, mit
  // Titelzeile und Schließen-Knopf. Es öffnet sich am Klick, zeigt
  // den Namen des Elements im Titel und geht mit dem Editor zu.
  // x/y sind Bildschirm-Koordinaten (aus dem Klick).
  function oeffneElementMenue(li, ei, elementName, elementCount, x, y) {
    var nn = state.nn, m = state.menue;
    if (!nn || !m) return;
    // Ein schon offenes Menü erst zu, ebenso ein offenes
    // Verbindungen-Fenster (ein normaler Klick wählt ein Element).
    if (state.menueWinbox) schliesseLayerMenue();
    if (state.verbindungenWinbox) schliesseVerbindungen();
    state.menueLayer = li;
    state.menueElement = ei;
    refresh(); // Rahmen neu: ausgewähltes Element vollfarbig, Rest blass
    var istInput = li === 0;
    var istOutput = li === nn.layerSizes.length - 1;
    var istHidden = !istInput && !istOutput;
    // Namen: Element- und Layer-Name sind hier änderbar.
    m.nameElement.value = nn.elementName(li, ei);
    m.nameLayer.value = layerName(nn, li);
    // Größe oben = Größe des Elements (Neuronen). Nur beim Hidden-
    // Element (= der Layer) änderbar; Input-/Output-Größe kommt aus
    // der Simulation. Hat das Element eine abgeleitete Verbindung als
    // Eingang (verengend oder Convolution), ergibt sich seine Größe
    // aus Quelle, Schrittweite (und Kernel) und lässt sich hier nicht
    // mehr von Hand ändern.
    m.groesseOben.value = elementCount;
    var groesseGesperrt = istHidden && typeof nn.istGroesseGesperrt === 'function' && nn.istGroesseGesperrt(li, ei);
    m.groesseOben.disabled = !istHidden || groesseGesperrt;
    m.groesseOben.title = groesseGesperrt
      ? 'Die Größe ergibt sich aus einer verengenden oder Convolution-Verbindung und lässt sich nicht von Hand ändern.'
      : (istHidden ? '' : 'Die Größe von Input und Output kommt aus der Simulation und lässt sich hier nicht ändern.');
    // Vor/Nach fügt einen neuen Layer ein: vor dem Input und nach
    // dem Output geht nichts – dort ist der Button gesperrt.
    // Über/Unter fügt ein Element in denselben Layer ein, das geht
    // in jedem Layer. Das Untermenü ist beim Öffnen zu.
    m.vor.disabled = istInput;
    m.nach.disabled = istOutput;
    if (m.neuUnter) m.neuUnter.style.display = 'none';
    // Entfernen: Element geht immer, der ganze Layer nur beim Hidden-
    // Layer (Input/Output bleiben immer). Das Untermenü ist zu.
    if (m.wegUnter) m.wegUnter.style.display = 'none';
    m.wegLayer.disabled = istInput || istOutput;
    m.wegLayer.title = (istInput || istOutput) ? 'Input- und Output-Layer können nicht entfernt werden.' : '';
    // Linien gibt es für jedes Element: beim Input die ausgehenden,
    // sonst die eingehenden Linien dieses Elements.
    m.linienZeile.style.display = 'block';
    m.linien.checked = !!state.linienElement[li + ':' + ei];
    menueTitelAktualisieren(); // Name im Inhalt (und später im Fenstertitel)
    // Fenster in der Nähe des Klicks öffnen, aber im Bildschirm halten.
    // Kein eigenes Design: WinBox-Standard wie im Beispiel
    // new WinBox("Custom Border", { border: "0.3em" }) – Rahmen blau
    // wie vorher, Inhalt schwarz. Der Inhalt wird sichtbar gemacht
    // und in das Fenster gemountet; WinBox stellt ihn beim Schließen
    // wieder in die 3D-Ansicht zurück.
    m.el.style.display = 'block';
    var bw = window.innerWidth || 1200, bh = window.innerHeight || 800;
    // Rahmen blau (wie vorher), nur der Inhalt ist schwarz: Die
    // WinBox-Option background färbt das ganze Fenster inklusive
    // Titelzeile – schwarz gehört deshalb nur in den Inhalt.
    state.menueWinbox = new WinBox(menueTitel(), {
      border: '0.3em',
      background: '#155e75',
      width: 300, height: 560,
      x: Math.max(0, Math.min(x + 8, bw - 310)),
      y: Math.max(0, Math.min(y + 8, bh - 570)),
      mount: m.el,
      onclose: function () {
        // X geklickt: Zustand aufräumen, Inhalt wieder verstecken
        // (er kommt danach per unmount zurück in die 3D-Ansicht).
        // Bei schliesseLayerMenue() ist menueWinbox schon null –
        // dann nichts tun (kein doppelter Aufruf, kein zweites close()).
        if (!state.menueWinbox) return;
        state.menueWinbox = null;
        state.menueLayer = -1;
        state.menueElement = -1;
        if (state.menue) state.menue.el.style.display = 'none';
        refresh(); // Auswahl aufgehoben: alle Rahmen wieder blass
      }
    });
  }
  // Alter Name, falls etwas von außen noch oeffneLayerMenue aufruft.
  var oeffneLayerMenue = function (li, x, y) {
    oeffneElementMenue(li, 0, layerName(state.nn, li), state.nn.layerSizes[li], x, y);
  };

  function schliesseLayerMenue() {
    state.menueLayer = -1;
    state.menueElement = -1;
    var wb = state.menueWinbox;
    state.menueWinbox = null;
    // Inhalt verstecken, bevor das Fenster zugeht (WinBox stellt ihn
    // danach per unmount zurück in die 3D-Ansicht).
    if (state.menue) state.menue.el.style.display = 'none';
    if (wb) wb.close(); // löst onclose aus, das wegen menueWinbox=null nichts tut
    refresh(); // Auswahl aufgehoben: alle Rahmen wieder blass
  }

  // --- Verbindungen zwischen zwei Elementen (seit 2026-12-11, v1.18) -----------
  // Strg+Klick auf ein zweites Element, während das Menü des ersten
  // offen ist: Das erste Menü geht zu, stattdessen öffnet sich ein
  // eigenes WinBox-Fenster „Verbindungen" für das Paar. Quelle ist das
  // Element im früheren Layer, Ziel das im späteren – auch über Layer
  // hinweg (Sprung, seit v1.22): Die Verbindung überspringt die
  // Layer dazwischen. Nur im selben Layer geht es nicht.
  function oeffneVerbindungen(erstLi, erstEi, zweitLi, zweitEi, x, y) {
    var nn = state.nn, v = state.verbindungen;
    if (!nn || !v) return;
    if (erstLi === zweitLi && erstEi === zweitEi) {
      alert('Dasselbe Element – keine Verbindung zu sich selbst.');
      return;
    }
    var quelleLi = Math.min(erstLi, zweitLi), zielLi = Math.max(erstLi, zweitLi);
    if (quelleLi === zielLi) {
      alert('Verbindungen gibt es nur zwischen Elementen in verschiedenen Layern.');
      return;
    }
    var srcEi = (erstLi < zweitLi) ? erstEi : zweitEi;
    var dstEi = (erstLi < zweitLi) ? zweitEi : erstEi;
    // Element-Menü zu, Verbindungen-Fenster auf.
    schliesseLayerMenue();
    if (state.verbindungenWinbox) schliesseVerbindungen();
    state.verbindungenPaar = { li: quelleLi, srcEi: srcEi, dstLi: zielLi, dstEi: dstEi };
    aktualisiereVerbindungenAnsicht();
    refresh(); // Rahmen: beide Elemente des Paars vollfarbig
    v.el.style.display = 'block';
    var bw = window.innerWidth || 1200, bh = window.innerHeight || 800;
    // Gleiche Darstellung wie das Menü-Fenster: WinBox-Standard mit
    // Rahmen (border 0.3em) und blauem Rahmen, Inhalt schwarz.
    state.verbindungenWinbox = new WinBox('Verbindungen', {
      border: '0.3em',
      background: '#155e75',
      width: 320, height: 380,
      x: Math.max(0, Math.min(x + 8, bw - 330)),
      y: Math.max(0, Math.min(y + 8, bh - 390)),
      mount: v.el,
      onclose: function () {
        // X geklickt: Zustand aufräumen, Inhalt wieder verstecken.
        // Bei schliesseVerbindungen() ist verbindungenWinbox schon
        // null – dann nichts tun (kein doppelter Aufruf).
        if (!state.verbindungenWinbox) return;
        state.verbindungenWinbox = null;
        state.verbindungenPaar = null;
        if (state.verbindungen) state.verbindungen.el.style.display = 'none';
        refresh(); // Auswahl aufgehoben: alle Rahmen wieder blass
      }
    });
  }

  function schliesseVerbindungen() {
    state.verbindungenPaar = null;
    var wb = state.verbindungenWinbox;
    state.verbindungenWinbox = null;
    // Inhalt verstecken, bevor das Fenster zugeht (WinBox stellt ihn
    // danach per unmount zurück in die 3D-Ansicht).
    if (state.verbindungen) state.verbindungen.el.style.display = 'none';
    if (wb) wb.close(); // löst onclose aus, das wegen verbindungenWinbox=null nichts tut
    refresh(); // Auswahl aufgehoben: alle Rahmen wieder blass
  }

  // Ansicht des Verbindungen-Fensters neu: Paar, jetziger Stand
  // (Typ + Ziel-Neuronen), Schrittweite/Bereich nur bei „verengend",
  // Schrittweite/Kernel/Anzahl/Padding nur bei „Convolution",
  // Schrittweite/Fenster nur bei „Max-Pooling".
  function aktualisiereVerbindungenAnsicht() {
    var nn = state.nn, paar = state.verbindungenPaar, v = state.verbindungen;
    if (!nn || !paar || !v) return;
    var srcName = nn.elementName(paar.li, paar.srcEi);
    var dstName = nn.elementName(paar.dstLi, paar.dstEi);
    v.paar.textContent = srcName + ' → ' + dstName;
    var regel = (typeof nn.paarRegel === 'function') ? nn.paarRegel(paar.li, paar.srcEi, paar.dstLi, paar.dstEi) : null;
    var zielGroesse = nn.elementListe(paar.dstLi)[paar.dstEi].size;
    var stand, typ = 'dense';
    // Ohne Regel: benachbart gilt die Übergangs-Regel (voll vernetzt),
    // ein Sprung dagegen gibt es ohne Regel gar nicht.
    var istSprung = paar.dstLi > paar.li + 1;
    if (!regel) { stand = istSprung ? 'keine Verbindungen' : 'voll vernetzt'; }
    else if (regel.rule === 'none') { stand = 'keine Verbindungen'; }
    else if (regel.rule === 'dense') { stand = 'voll vernetzt'; }
    else if (regel.rule === 'conv') {
      stand = 'Convolution (Schritt ' + regel.stride + ', Kernel ' + regel.kernel + ', Anzahl ' + regel.count + ', Padding ' + (regel.padding || 0) + ')';
      typ = 'conv';
      v.schritt.value = regel.stride;
      v.kernel.value = regel.kernel;
      v.anzahl.value = regel.count;
      v.padding.value = regel.padding || 0;
    }
    else if (regel.rule === 'pool') {
      stand = 'Max-Pooling (Schritt ' + regel.stride + ', Fenster ' + regel.fenster + ')';
      typ = 'pool';
      v.schritt.value = regel.stride;
      v.fenster.value = regel.fenster;
    }
    else {
      stand = 'verengend (Schritt ' + regel.stride + ', Bereich ' + regel.range + ')';
      typ = 'narrow';
      v.schritt.value = regel.stride;
      v.bereich.value = regel.range;
    }
    v.info.textContent = 'Jetzt: ' + stand + ' · Ziel: ' + zielGroesse + ' Neuronen';
    v.typ.value = typ;
    var istVerengend = typ === 'narrow', istConv = typ === 'conv', istPool = typ === 'pool';
    v.schrittZeile.style.display = (istVerengend || istConv || istPool) ? 'block' : 'none';
    v.bereichZeile.style.display = istVerengend ? 'block' : 'none';
    v.kernelZeile.style.display = istConv ? 'block' : 'none';
    v.anzahlZeile.style.display = istConv ? 'block' : 'none';
    v.paddingZeile.style.display = istConv ? 'block' : 'none';
    v.fensterZeile.style.display = istPool ? 'block' : 'none';
  }

  // „Verbinden" anwenden: Typ + Schrittweite/Bereich/Kernel/Anzahl/
  // Padding/Fenster aus dem Fenster lesen und als Paar-Regel setzen.
  // Bei „verengend", „Convolution" und „Max-Pooling" bekommt das Ziel
  // die Größe, die sich aus Quelle, Schrittweite (und Kernel,
  // Padding bzw. Fenster) ergibt (nn.js) – die Info-Zeile zeigt dann,
  // wie viele Neuronen es geworden sind. Bei „Convolution" bekommt
  // der Ziel-Layer außerdem so viele Feature-Maps, wie Anzahl sagt.
  function verbindeAnwenden() {
    var nn = state.nn, paar = state.verbindungenPaar, v = state.verbindungen;
    if (!nn || !paar || !v) return;
    var regel;
    if (v.typ.value === 'narrow') {
      regel = { rule: 'narrow', stride: parseInt(v.schritt.value, 10) || 2, range: parseInt(v.bereich.value, 10) || 1 };
    } else if (v.typ.value === 'conv') {
      // Padding: Standard 0 – kein Padding, der Kernel geht einfach
      // über die Neuronen. Leere/ungültige Eingabe -> 0.
      var padWert = parseInt(v.padding.value, 10);
      if (isNaN(padWert) || padWert < 0) padWert = 0;
      regel = { rule: 'conv', stride: parseInt(v.schritt.value, 10) || 1, kernel: parseInt(v.kernel.value, 10) || 3, count: parseInt(v.anzahl.value, 10) || 1, padding: padWert };
    } else if (v.typ.value === 'pool') {
      regel = { rule: 'pool', stride: parseInt(v.schritt.value, 10) || 2, fenster: parseInt(v.fenster.value, 10) || 2 };
    } else {
      regel = { rule: 'dense' };
    }
    // Ziel-Element nach ID merken: Eine Convolution mit kleinerer
    // Anzahl kann Elemente entfernen (auch das bearbeitete) und die
    // Positionen verschieben – danach wiederfinden oder Fenster zu.
    var zielId = nn.elementListe(paar.dstLi)[paar.dstEi].id;
    try {
      nn.setzePaarRegel(paar.li, paar.srcEi, paar.dstLi, paar.dstEi, regel);
    } catch (e) {
      alert('Verbinden klappt nicht: ' + e.message);
      aktualisiereVerbindungenAnsicht(); // Auswahl zurück auf den echten Stand
      return;
    }
    var neuListe = nn.elementListe(paar.dstLi);
    var neuEi = -1;
    neuListe.forEach(function (el, i) { if (el.id === zielId) neuEi = i; });
    if (neuEi < 0) { schliesseVerbindungen(); return; } // bearbeitetes Element ist weg (Anzahl kleiner)
    paar.dstEi = neuEi;
    aktualisiereVerbindungenAnsicht();
    refresh();
    netzGeaendertMelden();
  }

  // „Löschen": alle Verbindungen zwischen den beiden Elementen weg
  // (die Einträge fallen aus den Listen); die Neuronen bleiben.
  function verbindeLoeschen() {
    var nn = state.nn, paar = state.verbindungenPaar;
    if (!nn || !paar) return;
    try {
      nn.setzePaarRegel(paar.li, paar.srcEi, paar.dstLi, paar.dstEi, { rule: 'none' });
    } catch (e) {
      alert('Löschen klappt nicht: ' + e.message);
      return;
    }
    aktualisiereVerbindungenAnsicht();
    refresh();
    netzGeaendertMelden();
  }

  // Verbindungen-Inhalt einmal bauen (beim Editor-Start), wie das
  // Element-Menü: Das WinBox-Fenster nimmt den Inhalt beim Öffnen mit
  // (mount) und stellt ihn beim Schließen wieder zurück in die
  // 3D-Ansicht (WinBox-unmount).
  function erstelleVerbindungen() {
    var div = document.createElement('div');
    div.className = 'nne-menue';
    div.id = 'nne-verbindungen';
    div.style.display = 'none';
    div.innerHTML =
      '<div class="nne-menue-titel"><span id="nne-verb-paar"></span></div>' +
      '<div id="nne-verb-info" style="margin:6px 0"></div>' +
      '<button id="nne-verb-loeschen">Löschen (alle Verbindungen)</button>' +
      '<div style="margin-top:8px;font-weight:bold">Verbinden</div>' +
      '<label>Typ: <select id="nne-verb-typ">' +
      '<option value="dense">voll vernetzt</option>' +
      '<option value="narrow">verengend</option>' +
      '<option value="conv">Convolution</option>' +
      '<option value="pool">Max-Pooling</option>' +
      '</select></label>' +
      '<label id="nne-verb-schritt-zeile" style="display:none">Schrittweite: <input id="nne-verb-schritt" type="number" value="2" min="1"></label>' +
      '<label id="nne-verb-bereich-zeile" style="display:none">Bereich: <input id="nne-verb-bereich" type="number" value="1" min="1"></label>' +
      '<label id="nne-verb-kernel-zeile" style="display:none">Kernel: <input id="nne-verb-kernel" type="number" value="3" min="1"></label>' +
      '<label id="nne-verb-anzahl-zeile" style="display:none">Anzahl: <input id="nne-verb-anzahl" type="number" value="1" min="1"></label>' +
      '<label id="nne-verb-padding-zeile" style="display:none">Padding: <input id="nne-verb-padding" type="number" value="0" min="0"></label>' +
      '<label id="nne-verb-fenster-zeile" style="display:none">Fenster: <input id="nne-verb-fenster" type="number" value="2" min="1"></label>' +
      '<button id="nne-verb-verbinden">Verbinden</button>';
    state.body3d.appendChild(div);
    var q = function (sel) { return div.querySelector(sel); };
    state.verbindungen = {
      el: div, paar: q('#nne-verb-paar'), info: q('#nne-verb-info'),
      loeschen: q('#nne-verb-loeschen'), typ: q('#nne-verb-typ'),
      schritt: q('#nne-verb-schritt'), schrittZeile: q('#nne-verb-schritt-zeile'),
      bereich: q('#nne-verb-bereich'), bereichZeile: q('#nne-verb-bereich-zeile'),
      kernel: q('#nne-verb-kernel'), kernelZeile: q('#nne-verb-kernel-zeile'),
      anzahl: q('#nne-verb-anzahl'), anzahlZeile: q('#nne-verb-anzahl-zeile'),
      padding: q('#nne-verb-padding'), paddingZeile: q('#nne-verb-padding-zeile'),
      fenster: q('#nne-verb-fenster'), fensterZeile: q('#nne-verb-fenster-zeile'),
      verbinden: q('#nne-verb-verbinden')
    };
    // Löschen löscht sofort; Typ-Wechsel wendet sofort an (Schritt-
    // weite/Bereich/Kernel/Anzahl/Padding/Fenster werden dann
    // sichtbar); Schrittweite/Bereich wenden bei Änderung an (nur
    // wenn Typ „verengend" ist), Schrittweite/Kernel/Anzahl/Padding
    // bei Änderung (nur wenn Typ „Convolution" ist), Schrittweite/
    // Fenster bei Änderung (nur wenn Typ „Max-Pooling" ist); der
    // Verbinden-Button wendet den gezeigten Stand an (auch wenn sich
    // nichts geändert hat – z.B. nach dem Löschen wieder verbinden).
    state.verbindungen.loeschen.addEventListener('click', verbindeLoeschen);
    // Typ-Wechsel wendet sofort an (verbindeAnwenden aktualisiert
    // danach die Ansicht – die Felder werden dann sichtbar). Frischer
    // Wechsel zu „Convolution": Stehen die Felder noch auf den
    // Standardwerten (unberührt), Schrittweite 1 einsetzen (Kernel 3,
    // Anzahl 1, Padding 0 – kein Padding, der Kernel geht einfach
    // über die Neuronen) – sonst bliebe die Schrittweite 2 aus dem
    // verengenden Standard stehen. Ausdrücklich gesetzte Werte (z.B.
    // im Test) bleiben stehen.
    state.verbindungen.typ.addEventListener('change', function () {
      var v = state.verbindungen;
      if (v.typ.value === 'conv' && v.schritt.value === '2' && v.kernel.value === '3' && v.anzahl.value === '1' && v.padding.value === '0') {
        v.schritt.value = '1';
      }
      verbindeAnwenden();
    });
    state.verbindungen.schritt.addEventListener('change', function () {
      if (state.verbindungen.typ.value === 'narrow' || state.verbindungen.typ.value === 'conv' || state.verbindungen.typ.value === 'pool') verbindeAnwenden();
    });
    state.verbindungen.bereich.addEventListener('change', function () {
      if (state.verbindungen.typ.value === 'narrow') verbindeAnwenden();
    });
    state.verbindungen.kernel.addEventListener('change', function () {
      if (state.verbindungen.typ.value === 'conv') verbindeAnwenden();
    });
    state.verbindungen.anzahl.addEventListener('change', function () {
      if (state.verbindungen.typ.value === 'conv') verbindeAnwenden();
    });
    state.verbindungen.padding.addEventListener('change', function () {
      if (state.verbindungen.typ.value === 'conv') verbindeAnwenden();
    });
    state.verbindungen.fenster.addEventListener('change', function () {
      if (state.verbindungen.typ.value === 'pool') verbindeAnwenden();
    });
    state.verbindungen.verbinden.addEventListener('click', verbindeAnwenden);
  }

  // Menü-Titel: Element-Name · Layer-Name (ein einzelnes
  // Hidden-Element ohne eigenen Namen zeigt nur den Layer-Namen).
  function menueTitel() {
    var nn = state.nn;
    if (!nn || state.menueLayer < 0 || state.menueElement < 0) return 'Element';
    var label = elementLabel(nn, state.menueLayer, state.menueElement);
    var lName = layerName(nn, state.menueLayer);
    return (!label || label === lName) ? lName : label + ' · ' + lName;
  }

  function menueTitelAktualisieren() {
    var m = state.menue;
    if (!m) return;
    var titel = menueTitel();
    m.name.textContent = titel;
    if (state.menueWinbox && typeof state.menueWinbox.setTitle === 'function') {
      state.menueWinbox.setTitle(titel);
    }
  }

  // Der Simulation melden, dass das Netz geändert wurde: Sie stattet
  // dann alle Agenten neu mit dem geänderten Netz aus und startet eine
  // neue Simulation (siehe onChange in den Simulations-Seiten). Wird
  // nach jeder Netzänderung aufgerufen (Einfügen, Entfernen, Größe,
  // Verbindungen ändern) – nicht bei reiner Anzeige (Linien an/aus).
  // Hinweis: „Neuronen automatisch neuverbinden" mit Regel-Auswahl
  // war bis v1.16 im Menü (hinter „Inputs an/aus") und ist seit v1.17
  // raus – die Regel selbst gibt es weiter in nn.js (reconnectLayer),
  // nur das Menü zeigt sie nicht mehr. Für Elemente kommen später
  // andere Einstellungen.
  function netzGeaendertMelden() {
    if (typeof state.onChange !== 'function' || !state.nn) return;
    try { state.onChange(state.nn); }
    catch (e) { alert('Simulation konnte die Netzänderung nicht übernehmen: ' + e.message); }
  }

  function menueAktion(art) {
    var nn = state.nn, li = state.menueLayer, ei = state.menueElement, m = state.menue;
    if (!nn || li < 0 || !m) return;
    try {
      if (art === 'vor' || art === 'nach') {
        // Vor/Nach fügt einen neuen Hidden-Layer ein – vor bzw. nach
        // dem Layer des angeklickten Elements, immer Größe 16; bei
        // Bedarf danach oben im Menü am Element ändern.
        nn.insertHiddenLayer(art === 'vor' ? li - 1 : li, 16);
      } else if (art === 'ueber' || art === 'unter') {
        // Über/Unter fügt ein neues Element in denselben Layer ein,
        // relativ zum angeklickten Element: in der Liste davor/danach,
        // neue Zeile darüber/darunter. Hidden: 16 Neuronen,
        // Input/Output: 1 Neuron (Name "Neu"). Hinweis: Ein neues
        // Input-Element muss die Simulation danach mitliefern, sonst
        // passt die Input-Form nicht mehr.
        if (ei < 0) throw new Error('Kein Element ausgewählt.');
        nn.insertElement(li, ei, art);
      } else if (art === 'wegElement') {
        // Nur dieses Element entfernen (nicht den ganzen Layer).
        // Das letzte Element eines Layers geht so nicht – dafür
        // gibt es „Layer" im selben Menü.
        if (ei < 0) throw new Error('Kein Element ausgewählt.');
        nn.removeElement(li, ei);
      } else if (art === 'wegLayer') {
        // Den ganzen Layer des Elements entfernen.
        nn.removeHiddenLayer(li - 1);
      }
    } catch (e) { alert('Klappt nicht: ' + e.message); return; }
    schliesseLayerMenue();
    refresh();
    netzGeaendertMelden();
  }

  // Menü-Inhalt einmal bauen (beim Editor-Start). Das WinBox-Fenster
  // nimmt den Inhalt beim Öffnen mit (mount) und stellt ihn beim
  // Schließen wieder zurück in die 3D-Ansicht (WinBox-unmount) – der
  // Inhalt selbst bleibt bestehen und muss nicht neu gebaut werden.
  function erstelleMenue() {
    var div = document.createElement('div');
    div.className = 'nne-menue';
    div.id = 'nne-menue';
    div.style.display = 'none';
    div.innerHTML =
      '<div class="nne-menue-titel"><span><span id="nne-menue-name"></span> · Größe <input id="nne-menue-groesse-oben" type="number" min="1" max="256"></span></div>' +
      '<label>Name Element: <input id="nne-menue-name-element" type="text" style="width:150px"></label>' +
      '<label>Name Layer: <input id="nne-menue-name-layer" type="text" style="width:150px"></label>' +
      '<button id="nne-menue-neu">Einfügen</button>' +
      '<div id="nne-menue-neu-unter" style="display:none">' +
      '<button id="nne-menue-vor">Vor (neuer Layer)</button>' +
      '<button id="nne-menue-nach">Nach (neuer Layer)</button>' +
      '<button id="nne-menue-ueber">Über (neues Element)</button>' +
      '<button id="nne-menue-unter">Unter (neues Element)</button>' +
      '</div>' +
      '<button id="nne-menue-weg">Entfernen</button>' +
      '<div id="nne-menue-weg-unter" style="display:none">' +
      '<button id="nne-menue-weg-element">Element entfernen</button>' +
      '<button id="nne-menue-weg-layer">Layer entfernen</button>' +
      '</div>' +
      '<label id="nne-menue-linien-zeile"><input id="nne-menue-linien" type="checkbox"> Inputs an/aus (Linien)</label>';
    state.body3d.appendChild(div);
    var q = function (sel) { return div.querySelector(sel); };
    state.menue = {
      el: div, name: q('#nne-menue-name'), groesseOben: q('#nne-menue-groesse-oben'),
      nameElement: q('#nne-menue-name-element'), nameLayer: q('#nne-menue-name-layer'),
      neu: q('#nne-menue-neu'), neuUnter: q('#nne-menue-neu-unter'),
      vor: q('#nne-menue-vor'), nach: q('#nne-menue-nach'),
      ueber: q('#nne-menue-ueber'), unter: q('#nne-menue-unter'), weg: q('#nne-menue-weg'),
      wegUnter: q('#nne-menue-weg-unter'), wegElement: q('#nne-menue-weg-element'), wegLayer: q('#nne-menue-weg-layer'),
      linien: q('#nne-menue-linien'), linienZeile: q('#nne-menue-linien-zeile')
    };
    // Namen ändern (Element und Layer): übernehmen, Titel und 3D-Ansicht
    // neu. Nur ein Name – das Netz selbst ändert sich nicht, die
    // Simulation muss nichts neu starten (kein onChange).
    state.menue.nameElement.addEventListener('change', function () {
      var nn = state.nn, li = state.menueLayer, ei = state.menueElement;
      if (!nn || li < 0 || ei < 0) return;
      var neu = state.menue.nameElement.value.trim();
      if (!neu) { state.menue.nameElement.value = nn.elementName(li, ei); return; }
      try { nn.renameElement(li, ei, neu); }
      catch (e) {
        alert('Name ändern klappt nicht: ' + e.message);
        state.menue.nameElement.value = nn.elementName(li, ei);
        return;
      }
      menueTitelAktualisieren();
      refresh(); // Namen in der 3D-Ansicht neu; Menü bleibt offen
    });
    state.menue.nameLayer.addEventListener('change', function () {
      var nn = state.nn, li = state.menueLayer;
      if (!nn || li < 0) return;
      var neu = state.menue.nameLayer.value.trim();
      if (!neu) { state.menue.nameLayer.value = layerName(nn, li); return; }
      try { nn.renameLayer(li, neu); }
      catch (e) {
        alert('Name ändern klappt nicht: ' + e.message);
        state.menue.nameLayer.value = layerName(nn, li);
        return;
      }
      menueTitelAktualisieren();
      refresh(); // Namen in der 3D-Ansicht neu; Menü bleibt offen
    });
    // Größe oben im Menü ändern (nur Hidden-Element): neue Größe übernehmen.
    state.menue.groesseOben.addEventListener('change', function () {
      var nn = state.nn, li = state.menueLayer, ei = state.menueElement;
      if (!nn || li < 0 || ei < 0) return;
      var neu = parseInt(state.menue.groesseOben.value, 10);
      try {
        nn.resizeElement(li, ei, neu);
      } catch (e) {
        alert('Größe ändern klappt nicht: ' + e.message);
        state.menue.groesseOben.value = nn.elementListe(li)[ei].size;
        return;
      }
      refresh(); // Info-Zeile und 3D-Ansicht neu; Menü bleibt offen
      netzGeaendertMelden();
    });
    // "Einfügen" klappt die vier Einfüge-Richtungen auf / zu.
    state.menue.neu.addEventListener('click', function () {
      var u = state.menue.neuUnter;
      u.style.display = (u.style.display === 'none' || !u.style.display) ? 'block' : 'none';
    });
    state.menue.vor.addEventListener('click', function () { menueAktion('vor'); });
    state.menue.nach.addEventListener('click', function () { menueAktion('nach'); });
    state.menue.ueber.addEventListener('click', function () { menueAktion('ueber'); });
    state.menue.unter.addEventListener('click', function () { menueAktion('unter'); });
    // "Entfernen" klappt die Wahl auf: nur das Element oder der
    // ganze Layer. (Wie bei "Einfügen" oben.)
    state.menue.weg.addEventListener('click', function () {
      var u = state.menue.wegUnter;
      u.style.display = (u.style.display === 'none' || !u.style.display) ? 'block' : 'none';
    });
    state.menue.wegElement.addEventListener('click', function () { menueAktion('wegElement'); });
    state.menue.wegLayer.addEventListener('click', function () { menueAktion('wegLayer'); });
    state.menue.linien.addEventListener('change', function () {
      var li = state.menueLayer, ei = state.menueElement;
      if (li < 0 || ei < 0) return;
      if (state.menue.linien.checked) state.linienElement[li + ':' + ei] = true;
      else delete state.linienElement[li + ':' + ei];
      // Das Häkchen hält die Linien nach dem Schließen des Menüs an;
      // solange das Menü offen ist, zeigt das aktive Element seine
      // Linien ohnehin (linienFuerElement).
      refresh();
    });
  }

  // --- Live-Aktualisierung ------------------------------------------------------
  // Der Editor hängt sich in nn.forward ein: Jeder Durchgang (forward-Aufruf)
  // markiert die Ansicht als veraltet. Ein Timer (100 ms) rendert neu –
  // Aktualisieren ist immer an (der Schalter ist raus, erstmal). So bleibt
  // das NN bei jedem Durchgang aktuell, ohne bei jedem einzelnen Aufruf neu
  // zu zeichnen (beim Training wären das tausende Aufrufe pro Sekunde).
  function hookNet(nn) {
    if (!nn || typeof nn.forward !== 'function' || nn.__nneHooked) return;
    var orig = nn.forward;
    nn.__nneOrigForward = orig;
    nn.__nneHooked = true;
    nn.forward = function () {
      var res = orig.apply(this, arguments);
      state.dirty = true;
      return res;
    };
  }
  function unhookNet(nn) {
    if (nn && nn.__nneHooked) {
      nn.forward = nn.__nneOrigForward;
      delete nn.__nneOrigForward;
      delete nn.__nneHooked;
    }
  }
  function startAutoTimer() {
    stopAutoTimer();
    state.timer = setInterval(function () {
      if (!state.alive) return;
      // Nichts zeichnen, wenn die Seite im Hintergrund ist oder das
      // Fenster minimiert ist – niemand sieht es.
      if (typeof document !== 'undefined' && document.hidden) return;
      if (state.winbox && state.winbox.min) return;
      // Adaptive Drosselung: Ein teures Neuzeichnen (große Netze, viele
      // Linien) bekommt mindestens das Dreifache seiner Dauer als Pause,
      // damit Simulation/Training nicht vom Editor ausgebremst werden.
      var jetzt = (typeof performance !== 'undefined') ? performance.now() : Date.now();
      if (jetzt - state.lastRenderEnd < state.lastRenderMs * 3) return;
      if (state.autoUpdate && state.dirty) refresh();
    }, 100);
  }
  function stopAutoTimer() {
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
  }

  // --- Steuerung ------------------------------------------------------------------
  function refresh() {
    if (!state.nn || !state.alive) return;
    var nn = state.nn;
    state.dirty = false;
    render3D();
  }

  function openNNEditor(nn, opts) {
    opts = opts || {};
    if (typeof WinBox === 'undefined') {
      alert('WinBox.js ist nicht geladen. Bitte winbox.bundle.min.js einbinden (CDN), dann klappt der Editor.');
      return null;
    }
    if (typeof THREE === 'undefined') {
      alert('THREE.js ist nicht geladen. Bitte three.min.js einbinden (CDN), dann klappt die 3D-Ansicht.');
      return null;
    }
    if (!nn || typeof nn.forward !== 'function') {
      alert('Kein gültiges Netz übergeben. Der Editor braucht ein NN-Objekt aus nn.js.');
      return null;
    }
    injectStyle();
    // onChange: Meldung an die Simulation bei jeder Netzänderung
    // (Einfügen, Entfernen, Größe, Verbindungen ändern). Nur
    // überschreiben, wenn eine neue übergeben wurde – ein erneutes
    // Öffnen ohne opts darf die Meldung nicht verlieren.
    if (typeof opts.onChange === 'function') state.onChange = opts.onChange;
    if (state.winbox) {
      if (state.nn !== nn) { unhookNet(state.nn); state.nn = nn; hookNet(nn); state.linienElement = {}; }
      schliesseLayerMenue();
      schliesseVerbindungen();
      state.winbox.focus(); refresh(); return state.winbox;
    }

    state.nn = nn;
    hookNet(nn);
    var mount = document.createElement('div');
    mount.className = 'nne-wrap';
    // Kein oberer Bereich mehr (Infozeile und „Aktualisieren" sind
    // raus) – die 3D-Ansicht füllt das ganze Fenster. Aktualisieren
    // ist immer an (erstmal).
    mount.innerHTML = '<div class="nne-3d" id="nne-3d"></div>';
    state.mount = mount;
    state.body3d = mount.querySelector('#nne-3d');
    erstelleMenue(); // Menü-Inhalt einmal bauen (versteckt in der 3D-Ansicht)
    erstelleVerbindungen(); // Verbindungen-Inhalt einmal bauen (versteckt)

    state.alive = true;
    // Gleiche Darstellung wie das Menü-Fenster: WinBox-Standard mit
    // Rahmen (border 0.3em) und blauem Rahmen wie vorher.
    state.winbox = new WinBox({
      title: opts.title || ('NN-Editor – ' + (nn.name || 'Netz')),
      width: 920, height: 720, x: 'center', y: 'center',
      border: '0.3em',
      background: '#155e75',
      mount: mount,
      onclose: function () {
        state.alive = false;
        stopAutoTimer();
        unhookNet(state.nn);
        state.nn = null;
        state.dirty = false;
        // Offenes Element-Menü mit schließen (ohne Refresh – der
        // Editor geht gerade zu; onclose des Menüs tut dann nichts,
        // weil menueWinbox schon null ist).
        if (state.menueWinbox) { var mwb = state.menueWinbox; state.menueWinbox = null; mwb.close(); }
        // Offenes Verbindungen-Fenster ebenso mit schließen.
        if (state.verbindungenWinbox) { var vwb = state.verbindungenWinbox; state.verbindungenWinbox = null; vwb.close(); }
        state.verbindungenPaar = null;
        state.menue = null;
        state.menueLayer = -1;
        state.menueElement = -1;
        state.pickMeshes = [];
        state.linienElement = {};
        state.winbox = null;
        // WebGL-Kontext freigeben – sonst gehen nach vielen Öffnen/Schließen
        // die Kontexte aus (CONTEXT_LOST_WEBGL).
        leereGruppe(state.pointsGroup);
        leereGruppe(state.staticGroup);
        spriteCacheLeeren();
        if (state.pointMat) state.pointMat.dispose();
        if (state.lineMat) state.lineMat.dispose();
        state.pointMat = null; state.lineMat = null; state.staticSig = null;
        if (state.renderer) {
          state.renderer.dispose();
          if (state.renderer.forceContextLoss) state.renderer.forceContextLoss();
        }
        state.renderer = null;
        state.scene = null;
        state.pointsGroup = null;
        state.staticGroup = null;
      },
      onresize: function () {
        if (!state.renderer || !state.body3d) return;
        var w = state.body3d.clientWidth || 800;
        var h = state.body3d.clientHeight || 300;
        state.renderer.setSize(w, h);
        state.camera.aspect = w / h;
        state.camera.updateProjectionMatrix();
        state.renderer.render(state.scene, state.camera);
      }
    });
    // Kurz warten, bis WinBox das Fenster aufgebaut hat, dann 3D starten.
    setTimeout(function () {
      if (!state.alive) return;
      init3D();
      refresh();
      startAutoTimer();
    }, 60);
    return state.winbox;
  }

  global.openNNEditor = openNNEditor;
  global.NNEditor = {
    open: openNNEditor, refresh: refresh,
    // Ist der Editor gerade offen? Welches Netz zeigt er gerade?
    // (Die Simulation stellt damit einen offenen Editor nach jeder
    // Generation auf das neue beste Netz um.)
    istOffen: function () { return !!state.winbox; },
    aktuellesNetz: function () { return state.nn; },
    // Ist das Element-Menü (WinBox) gerade offen?
    menueOffen: function () { return !!state.menueWinbox; },
    // Ist das Verbindungen-Fenster (WinBox) gerade offen?
    verbindungenOffen: function () { return !!state.verbindungenWinbox; }
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = global.NNEditor;
})(typeof window !== 'undefined' ? window : globalThis);
