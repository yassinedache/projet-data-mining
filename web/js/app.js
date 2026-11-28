/* DataMiner : navigation, appels à l'API Flask et affichage des 6 pages. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const BLEU = "#1a73e8", VERT = "#2e9e44", ORANGE = "#f29900", ROUGE = "#d93025", GRIS = "#9ca3af";
  const COULEURS = { knn: BLEU, nb: VERT, c45: ORANGE, cart: ROUGE };
  const PAGES = ["accueil", "donnees", "pretraitement", "classification", "evaluation", "prediction"];
  const S = { donnees: null, etapes: [], modeles: [], modele: "knn", resultats: {}, charts: {}, formulaire: null };

  /* ------------------------------------------------------------ outils */
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const nb = (v, d = 3) => (v === null || v === undefined || v === "") ? "—"
    : typeof v === "number" ? v.toLocaleString("fr-FR", { maximumFractionDigits: d }) : esc(v);
  const pct = (v) => (v === null || v === undefined) ? "—" : (v * 100).toLocaleString("fr-FR", { maximumFractionDigits: 1 }) + " %";
  const icInfo = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>';
  const icCode = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="m16 18 6-6-6-6M8 6l-6 6 6 6"/></svg>';
  const icTrophee = '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0V4ZM17 6h3v2a3 3 0 0 1-3 3M7 6H4v2a3 3 0 0 0 3 3"/></svg>';

  async function api(url, options = {}) {
    if (options.json !== undefined) {
      options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.json) };
    }
    const r = await fetch(url, options);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.erreur || `Erreur ${r.status}`);
    return j;
  }

  let toastTimer = null;
  function toast(message, erreur = false) {
    const t = $("#toast");
    t.textContent = message;
    t.className = "toast" + (erreur ? " err" : "");
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 3500);
  }

  function aFaire(message, bloc = false, suite = "Ce qui s'affiche est un exemple pour voir le design.") {
    return `<div class="todo${bloc ? " block" : ""}">${icCode}<p><b>Pas encore implémenté :</b> <code>${esc(message)}</code>. ${suite}</p></div>`;
  }
  function vide(message, lien, texteLien) {
    return `<div class="callout vide">${icInfo}<p>${message}${lien ? ` <a href="${lien}">${texteLien}</a>` : ""}</p></div>`;
  }

  function chart(id, config) {
    if (!window.Chart) return null;
    if (S.charts[id]) S.charts[id].destroy();
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.color = "#6b7280";
    config.options = Object.assign({ responsive: true, maintainAspectRatio: false, animation: false }, config.options || {});
    S.charts[id] = new Chart(document.getElementById(id), config);
    return S.charts[id];
  }

  function tableau(colonnes, lignes, numeriques = []) {
    const tete = "<thead><tr>" + colonnes.map((c, i) => `<th class="${numeriques.includes(i) ? "num" : ""}">${esc(c)}</th>`).join("") + "</tr></thead>";
    const corps = "<tbody>" + lignes.map((l) => "<tr>" + l.map((v, i) => {
      if (v === null || v === undefined) return '<td class="na">vide</td>';
      return `<td class="${numeriques.includes(i) ? "num" : ""}">${typeof v === "number" ? nb(v, 4) : esc(v)}</td>`;
    }).join("") + "</tr>").join("") + "</tbody>";
    return tete + corps;
  }

  function kpis(d) {
    return [
      ["Lignes", nb(d.lignes), ""],
      ["Colonnes", nb(d.colonnes), ""],
      ["Valeurs manquantes", nb(d.manquantes), `${nb(d.lignes_incompletes)} lignes incomplètes`, d.manquantes ? "red" : "green"],
      ["Doublons", nb(d.doublons), "lignes identiques", d.doublons ? "red" : "green"],
    ].map(([t, v, s, c]) => `<div class="kpi"><small>${t}</small><b class="${c || ""}">${v}</b><span>${s}</span></div>`).join("");
  }

  /* ------------------------------------------------------------ navigation */
  function route() {
    let page = (location.hash || "#/").replace(/^#\/?/, "").split("?")[0] || "accueil";
    if (!PAGES.includes(page)) page = "accueil";
    $$("[data-view]").forEach((v) => { v.hidden = v.dataset.view !== page; });
    $$("[data-route]").forEach((a) => a.classList.toggle("active", a.dataset.route === page));
    window.scrollTo(0, 0);
    if (page === "donnees") renderDonnees();
    if (page === "pretraitement") renderPretraitement();
    if (page === "classification") renderClassification();
    if (page === "evaluation") renderEvaluation();
    if (page === "prediction") chargerPrediction();
  }

  function nouvellesDonnees(d) {
    S.donnees = d && !d.vide ? d : null;
    S.resultats = {};
  }

  /* ------------------------------------------------------------ 1. Données */
  function renderDonnees() {
    const d = S.donnees;
    $("#drop").hidden = !!d;
    $("#fileInfo").hidden = !d;
    $("#donneesContenu").hidden = !d;
    $("#warnBox").innerHTML = d && d.avertissement ? `<div class="todo">${icInfo}<p>${esc(d.avertissement)}</p></div>` : "";
    if (!d) return;
    $("#fileName").textContent = d.nom;
    $("#fileMeta").textContent = `${nb(d.lignes)} lignes · ${nb(d.colonnes)} colonnes · cible : ${d.cible}`;
    $("#kpisDonnees").innerHTML = kpis(d);

    $("#cibleSelect").innerHTML = d.attributs.map((a) => `<option ${a.nom === d.cible ? "selected" : ""}>${esc(a.nom)}</option>`).join("");
    const cl = d.classes;
    $("#classesCible").innerHTML = !cl ? "" : cl.nombre > 20
      ? `<div class="todo">${icInfo}<p>Cette colonne a <b>${nb(cl.nombre)}</b> valeurs différentes : ce n'est pas une bonne classe cible. Choisissez une colonne catégorielle.</p></div>`
      : cl.labels.map((l, i) => `<span class="chip"><b>${esc(l)}</b> · ${nb(cl.valeurs[i])}</span>`).join("") +
        (cl.nombre > cl.labels.length ? `<span class="chip">+ ${cl.nombre - cl.labels.length} autres</span>` : "");

    const numCols = d.apercu.colonnes.map((c, i) => (d.attributs[i] && d.attributs[i].type === "numérique" ? i : -1)).filter((i) => i >= 0);
    $("#apercuTable").innerHTML = tableau(d.apercu.colonnes, d.apercu.lignes, numCols);

    $("#attributsTable").innerHTML = "<thead><tr><th>Attribut</th><th>Type</th><th>dtype</th><th class='num'>Manquantes</th><th class='num'>Valeurs distinctes</th></tr></thead><tbody>" +
      d.attributs.map((a) => `<tr class="${a.nom === d.cible ? "hl" : ""}"><td>${esc(a.nom)}${a.nom === d.cible ? ' <span class="owner">cible</span>' : ""}</td>` +
        `<td class="${a.type === "numérique" ? "type-num" : "type-cat"}">${a.type}</td><td>${esc(a.dtype)}</td>` +
        `<td class="num">${nb(a.manquantes)}</td><td class="num">${nb(a.uniques)}</td></tr>`).join("") + "</tbody>";

    $("#statsTable").innerHTML = d.stats.length
      ? tableau(["Attribut", "Min", "Q1", "Médiane", "Q3", "Max", "Moyenne", "Écart-type"],
        d.stats.map((s) => [s.nom, s.min, s.q1, s.mediane, s.q3, s.max, s.moyenne, s.ecart_type]), [1, 2, 3, 4, 5, 6, 7])
      : "<tbody><tr><td class='na'>Aucun attribut numérique.</td></tr></tbody>";

    const choix = $("#distSelect").value;
    $("#distSelect").innerHTML = d.attributs.map((a) => `<option>${esc(a.nom)}</option>`).join("");
    if (choix && d.distributions[choix]) $("#distSelect").value = choix;
    renderDistribution();
    renderCorrelation(d.correlation);
  }

  function renderDistribution() {
    const d = S.donnees, nom = $("#distSelect").value, dist = d && d.distributions[nom];
    if (!dist) return;
    chart("distChart", {
      type: "bar",
      data: { labels: dist.labels, datasets: [{ label: nom, data: dist.valeurs, backgroundColor: nom === d.cible ? VERT : BLEU, borderRadius: 6 }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, title: { display: true, text: "Effectif" } } } },
    });
  }

  function renderCorrelation(c) {
    if (!c) { $("#corrBox").innerHTML = '<p class="hint">Il faut au moins 2 attributs numériques.</p>'; return; }
    const couleur = (v) => v === null ? "#f9fafb" : v >= 0 ? `rgba(26,115,232,${Math.abs(v) * .85})` : `rgba(217,48,37,${Math.abs(v) * .85})`;
    const texte = (v) => v !== null && Math.abs(v) > .55 ? "#fff" : "var(--ink)";
    $("#corrBox").innerHTML = '<table class="corr"><thead><tr><th></th>' + c.colonnes.map((n) => `<th title="${esc(n)}">${esc(n)}</th>`).join("") + "</tr></thead><tbody>" +
      c.matrice.map((l, i) => `<tr><th title="${esc(c.colonnes[i])}">${esc(c.colonnes[i])}</th>` +
        l.map((v) => `<td style="background:${couleur(v)};color:${texte(v)}">${v === null ? "" : nb(v, 2)}</td>`).join("") + "</tr>").join("") +
      "</tbody></table>";
  }

  async function envoyerFichier(fichier) {
    $("#fileError").hidden = true;
    if (!fichier) return;
    const fd = new FormData();
    fd.append("fichier", fichier);
    try {
      const d = await api("/api/upload", { method: "POST", body: fd });
      nouvellesDonnees(d);
      renderDonnees();
      toast(`${fichier.name} importé : ${nb(d.lignes)} lignes`);
    } catch (e) {
      $("#fileError").textContent = e.message;
      $("#fileError").hidden = false;
    }
    $("#file").value = "";
  }

  async function changerCible() {
    try {
      nouvellesDonnees(await api("/api/cible", { json: { cible: $("#cibleSelect").value } }));
      renderDonnees();
      toast(`Classe cible : ${S.donnees.cible}`);
    } catch (e) { toast(e.message, true); }
  }

  /* ------------------------------------------------------------ 2. Prétraitement */
  function colonnesPour(type) {
    const d = S.donnees;
    return d.attributs.filter((a) => a.nom !== d.cible && (
      type === "toutes" || (type === "numeriques" && a.type === "numérique") || (type === "categorielles" && a.type === "catégoriel")));
  }

  function carteEtape(e) {
    const cols = e.colonnes ? colonnesPour(e.colonnes) : [];
    const methodes = e.methodes
      ? `<label class="field"><span>Méthode</span><select data-role="methode">${e.methodes.map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join("")}</select></label>` : "";
    const intervalles = e.intervalles
      ? '<label class="field"><span>Nombre d\'intervalles</span><input type="number" data-role="intervalles" value="4" min="2" max="20"></label>' : "";
    const picks = e.colonnes
      ? `<div><div class="picks-head"><span>Colonnes (${cols.length})</span><button type="button" class="linkbtn" data-role="tout">Tout cocher</button></div>` +
        (cols.length ? `<div class="picks">${cols.map((a) => `<label class="pick"><input type="checkbox" value="${esc(a.nom)}"><span>${esc(a.nom)}</span></label>`).join("")}</div>`
          : '<p class="hint">Aucune colonne de ce type.</p>') + "</div>" : "";
    return `<div class="card" data-etape="${e.id}">
      <div class="etape-head"><h2>${esc(e.titre)}</h2><div class="row"><span class="tag">${esc(e.tp)}</span><span class="owner">${esc(e.responsable)}</span></div></div>
      <p class="etape-aide">${esc(e.aide || "")}</p>
      <div class="etape-body">${methodes}${intervalles}${picks}
        <div class="etape-foot"><button type="button" class="btn primary small" data-role="appliquer">Appliquer</button></div>
        <div data-role="message"></div>
      </div></div>`;
  }

  function renderPretraitement(messages = {}) {
    const d = S.donnees;
    $("#preVide").innerHTML = d ? "" : vide("Aucun dataset pour l'instant.", "#/donnees", "Importer un fichier");
    $("#preContenu").hidden = !d;
    if (!d) return;
    $("#preSub").textContent = `Dataset : ${d.nom} · ${nb(d.lignes)} lignes × ${nb(d.colonnes)} colonnes · cible : ${d.cible}`;
    $("#kpisPre").innerHTML = kpis(d);
    $("#etapes").innerHTML = S.etapes.map(carteEtape).join("");
    Object.entries(messages).forEach(([id, html]) => { const c = $(`[data-etape="${id}"] [data-role="message"]`); if (c) c.innerHTML = html; });
    $("#historique").innerHTML = d.historique.length
      ? d.historique.map((h) => `<li>${esc(h)}</li>`).join("")
      : '<li class="vide-h">Aucune étape appliquée pour l\'instant.</li>';
    const dec = d.decoupage;
    $("#decoupageInfo").innerHTML = !dec ? '<p class="hint">Le découpage est nécessaire avant d\'entraîner un modèle.</p>'
      : dec.exemple ? aFaire("utils/pretraitement.py → decouper() — Akram", false, "Vous pouvez quand même tester la page Classification avec des résultats d'exemple.")
        : `<div class="ok">Train : <b>${nb(dec.train)}</b> lignes · Test : <b>${nb(dec.test)}</b> lignes (${dec.test_pct} %, graine ${dec.graine})</div>`;
  }

  async function appliquerEtape(carte) {
    const id = carte.dataset.etape;
    const corps = {
      etape: id,
      methode: $('[data-role="methode"]', carte)?.value || null,
      colonnes: $$(".pick input:checked", carte).map((i) => i.value),
      options: {},
    };
    const inter = $('[data-role="intervalles"]', carte);
    if (inter) corps.options.intervalles = Number(inter.value);
    const etape = S.etapes.find((e) => e.id === id);
    if (etape.colonnes && !corps.colonnes.length) { toast("Cochez au moins une colonne.", true); return; }
    try {
      const d = await api("/api/pretraitement", { json: corps });
      nouvellesDonnees(d);
      const msg = d.a_faire ? aFaire(d.a_faire, false, "Le dataset n'a pas changé.") :`<div class="ok">${esc(d.message || "Étape appliquée.")}</div>`;
      renderPretraitement({ [id]: msg });
    } catch (e) { toast(e.message, true); }
  }

  async function decouper() {
    try {
      const d = await api("/api/decoupage", { json: { test: Number($("#testPct").value), graine: Number($("#graine").value) } });
      nouvellesDonnees(d);
      renderPretraitement();
      if (!d.a_faire) toast("Découpage fait.");
    } catch (e) { toast(e.message, true); }
  }

  async function reinitialiser() {
    try {
      nouvellesDonnees(await api("/api/reinitialiser", { method: "POST" }));
      renderPretraitement();
      toast("Dataset remis à l'état d'origine.");
    } catch (e) { toast(e.message, true); }
  }

  /* ------------------------------------------------------------ 3. Classification */
  function renderClassification() {
    const d = S.donnees;
    $("#claVide").innerHTML = d ? "" : vide("Aucun dataset pour l'instant.", "#/donnees", "Importer un fichier");
    $("#claContenu").hidden = !d;
    if (!d) return;
    $("#claAvert").innerHTML = d.decoupage ? "" : vide("Le découpage train/test n'est pas encore fait.", "#/pretraitement", "Aller au prétraitement");
    $("#models").innerHTML = S.modeles.map((m) => `<button type="button" class="model" data-modele="${m.id}" aria-pressed="${m.id === S.modele}">
      <b>${esc(m.nom)}</b><small>${esc(m.description)}</small><span class="owner">${esc(m.responsable)}</span>
      ${S.resultats[m.id] ? '<span class="done">✓ entraîné</span>' : ""}</button>`).join("");
    renderParams();
    $("#trainBtn").disabled = !d.decoupage;
    $("#trainHint").textContent = d.decoupage ? "" : "Faites d'abord le découpage train/test.";
    const r = S.resultats[S.modele];
    $("#resultat").innerHTML = "";
    if (r) renderResultat(r);
  }

  function renderParams() {
    const m = S.modeles.find((x) => x.id === S.modele);
    if (!m) return;
    $("#params").innerHTML = m.parametres.map((p) => {
      if (p.type === "choix") {
        return `<label class="field"><span>${esc(p.label)}</span><select data-param="${p.nom}">${p.choix.map((c) => `<option ${String(c) === String(p.defaut) ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`;
      }
      return `<label class="slider"><span>${esc(p.label)}<output>${p.defaut}</output></span>
        <input type="range" data-param="${p.nom}" min="${p.min}" max="${p.max}" step="${p.pas || 1}" value="${p.defaut}"></label>`;
    }).join("");
  }

  async function entrainer() {
    const params = {};
    $$("[data-param]").forEach((el) => { params[el.dataset.param] = el.value; });
    const bouton = $("#trainBtn");
    bouton.disabled = true;
    bouton.textContent = "Entraînement…";
    try {
      const r = await api("/api/entrainer", { json: { modele: S.modele, params } });
      S.resultats[r.modele] = r;
      renderClassification();
      $("#resultat").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { toast(e.message, true); }
    bouton.textContent = "Entraîner le modèle";
    bouton.disabled = !(S.donnees && S.donnees.decoupage);
  }

  function matriceHTML(r) {
    return `<table class="matrice"><thead><tr><th></th><th class="axe" colspan="${r.classes.length}">Classe prédite</th></tr>
      <tr><th class="axe">Vraie classe</th>${r.classes.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
      r.matrice.map((l, i) => `<tr><th>${esc(r.classes[i])}</th>${l.map((v, j) => `<td class="${i === j ? "diag" : v ? "off" : ""}">${nb(v)}</td>`).join("")}</tr>`).join("") +
      "</tbody></table>";
  }

  function detailsHTML(det) {
    if (!det) return '<div class="placeholder">Rien à afficher pour ce modèle (fonction details() pas encore codée).</div>';
    if (det.type === "courbe") return '<div class="chart-box"><canvas id="detailChart"></canvas></div>';
    if (det.type === "image") return det.src ? `<img class="tree-img" src="${det.src}" alt="${esc(det.titre)}">`
      : '<div class="placeholder">L\'arbre de décision s\'affichera ici (image plot_tree renvoyée par details()).</div>';
    if (det.type === "table") return `<div class="table-wrap"><table class="data">${tableau(det.colonnes, det.lignes, [1])}</table></div>`;
    if (det.type === "texte") return `<pre class="regles">${esc(det.texte)}</pre>`;
    return "";
  }

  function renderResultat(r) {
    const m = r.metriques;
    const tuiles = [["Accuracy", m.accuracy, `train : ${pct(m.accuracy_train)}`], ["Précision", m.precision, "moyenne macro"],
      ["Rappel", m.rappel, "moyenne macro"], ["F1-score", m.f1, "moyenne macro"], ["AUC", m.auc, "aire sous la courbe ROC"]];
    $("#resultat").innerHTML = `
      <div class="res-head"><div><h1 class="page-title">${esc(r.nom)} · résultats</h1>
        <div class="chips">${Object.entries(r.params).map(([k, v]) => `<span class="chip">${esc(k)} = <b>${esc(v)}</b></span>`).join("")}</div></div></div>
      ${r.exemple ? aFaire(r.a_faire, true) : ""}
      <div class="kpis five">${tuiles.map(([t, v, s]) => `<div class="kpi"><small>${t}</small><b>${pct(v)}</b><span>${s}</span></div>`).join("")}</div>
      <div class="grid2">
        <div class="card"><h2>Matrice de confusion</h2><div class="table-wrap">${matriceHTML(r)}</div></div>
        <div class="card"><h2>Courbe ROC</h2><div class="chart-box"><canvas id="rocChart"></canvas></div></div>
      </div>
      <div class="card"><h2>${esc(r.details ? r.details.titre : "Détails du modèle")}</h2>${detailsHTML(r.details)}</div>`;
    chart("rocChart", configROC(r.roc.map((c, i) => ({ label: `${c.classe} (AUC ${nb(c.auc, 2)})`, c, couleur: [BLEU, VERT, ORANGE, ROUGE][i % 4] }))));
    if (r.details && r.details.type === "courbe") {
      chart("detailChart", {
        type: "line",
        data: { labels: r.details.x, datasets: [{ label: "Accuracy", data: r.details.y, borderColor: BLEU, backgroundColor: BLEU, tension: .25, pointRadius: 3 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: r.details.xlabel || "" } }, y: { title: { display: true, text: "Accuracy" } } } },
      });
    }
  }

  function configROC(courbes) {
    return {
      type: "line",
      data: {
        datasets: courbes.map(({ label, c, couleur }) => ({
          label, data: c.fpr.map((x, i) => ({ x, y: c.tpr[i] })), borderColor: couleur, backgroundColor: couleur, pointRadius: 0, tension: 0, borderWidth: 2,
        })).concat([{ label: "Hasard", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: GRIS, borderDash: [5, 5], pointRadius: 0, borderWidth: 1.25 }]),
      },
      options: {
        parsing: false,
        scales: {
          x: { type: "linear", min: 0, max: 1, title: { display: true, text: "Taux de faux positifs" } },
          y: { min: 0, max: 1, title: { display: true, text: "Taux de vrais positifs" } },
        },
        plugins: { legend: { position: "bottom" } },
      },
    };
  }

  /* ------------------------------------------------------------ 4. Évaluation */
  function renderEvaluation() {
    const liste = Object.values(S.resultats);
    $("#evalVide").innerHTML = liste.length ? "" : vide("Aucun modèle entraîné pour l'instant.", "#/classification", "Aller à la classification");
    $("#evalContenu").hidden = !liste.length;
    if (!liste.length) return;
    const exemples = liste.filter((r) => r.exemple);
    $("#evalAvert").innerHTML = exemples.length
      ? `<div class="todo block">${icCode}<p><b>Résultats d'exemple</b> pour : ${exemples.map((r) => esc(r.nom)).join(", ")}. ` +
        "Les vrais chiffres s'afficheront quand les fonctions seront codées.</p></div>" : "";
    const meilleur = liste.reduce((a, b) => (b.metriques.f1 > a.metriques.f1 ? b : a));
    $("#verdict").innerHTML = `${icTrophee}<p style="margin:0">Le meilleur modèle est <b>${esc(meilleur.nom)}</b> avec un F1-score de <b>${pct(meilleur.metriques.f1)}</b>` +
      ` et une accuracy de <b>${pct(meilleur.metriques.accuracy)}</b> sur le jeu de test.</p>`;
    $("#compTable").innerHTML = "<thead><tr><th>Modèle</th><th class='num'>Accuracy</th><th class='num'>Précision</th><th class='num'>Rappel</th><th class='num'>F1</th><th class='num'>AUC</th><th class='num'>Accuracy train</th></tr></thead><tbody>" +
      liste.map((r) => `<tr class="${r === meilleur ? "hl" : ""}"><td>${esc(r.nom)}${r.exemple ? ' <span class="tag">exemple</span>' : ""}</td>` +
        ["accuracy", "precision", "rappel", "f1", "auc", "accuracy_train"].map((k) => `<td class="num">${pct(r.metriques[k])}</td>`).join("") + "</tr>").join("") + "</tbody>";
    chart("compChart", {
      type: "bar",
      data: {
        labels: liste.map((r) => r.nom),
        datasets: [
          { label: "Accuracy", data: liste.map((r) => r.metriques.accuracy), backgroundColor: BLEU, borderRadius: 6 },
          { label: "F1-score", data: liste.map((r) => r.metriques.f1), backgroundColor: "#a5c0f7", borderRadius: 6 },
        ],
      },
      options: { scales: { y: { min: 0, max: 1, ticks: { callback: (v) => pct(v) } } }, plugins: { legend: { position: "bottom" } } },
    });
    chart("rocAllChart", configROC(liste.map((r) => ({ label: `${r.nom} (AUC ${nb(r.metriques.auc, 2)})`, c: r.roc[0], couleur: COULEURS[r.modele] || BLEU }))));
  }

  /* ------------------------------------------------------------ 5. Prédiction */
  async function chargerPrediction() {
    const d = S.donnees, liste = Object.values(S.resultats);
    const raison = !d ? vide("Aucun dataset pour l'instant.", "#/donnees", "Importer un fichier")
      : !liste.length ? vide("Entraînez d'abord au moins un modèle.", "#/classification", "Aller à la classification") : "";
    $("#predVide").innerHTML = raison;
    $("#predContenu").hidden = !!raison;
    if (raison) return;
    try { S.formulaire = await api("/api/formulaire"); } catch (e) { toast(e.message, true); return; }
    const avant = $("#predModele").value;
    $("#predModele").innerHTML = S.formulaire.modeles.map((m) => `<option value="${m.id}">${esc(m.nom)}${m.exemple ? " (exemple)" : ""}</option>`).join("");
    if (avant && S.resultats[avant]) $("#predModele").value = avant;
    $("#predForm").innerHTML = S.formulaire.champs.map((c) => c.type === "choix"
      ? `<label class="field"><span>${esc(c.nom)}</span><select name="${esc(c.nom)}">${c.choix.map((v) => `<option ${v === c.defaut ? "selected" : ""}>${esc(v)}</option>`).join("")}</select></label>`
      : `<label class="field"><span>${esc(c.nom)}</span><input type="number" step="any" name="${esc(c.nom)}" value="${c.defaut ?? ""}" placeholder="entre ${nb(c.min)} et ${nb(c.max)}"></label>`).join("");
    $("#predResultat").innerHTML = "";
  }

  async function predire() {
    const valeurs = {};
    S.formulaire.champs.forEach((c) => {
      const el = $("#predForm").elements[c.nom];
      valeurs[c.nom] = c.type === "nombre" ? (el.value === "" ? null : Number(el.value)) : el.value;
    });
    try {
      const p = await api("/api/predire", { json: { modele: $("#predModele").value, valeurs } });
      const probas = Object.entries(p.probas || {}).sort((a, b) => b[1] - a[1]);
      $("#predResultat").innerHTML = (p.exemple ? aFaire(p.a_faire, true) : "") +
        `<div class="pred-card"><h2>Classe prédite par ${esc(p.modele)}</h2><div class="pred-classe">${esc(p.classe)}</div>` +
        probas.map(([c, v]) => `<div class="proba"><span>${esc(c)}</span><span class="bar"><i style="width:${Math.round(v * 100)}%"></i></span><b>${pct(v)}</b></div>`).join("") +
        "</div>";
    } catch (e) { toast(e.message, true); }
  }

  /* ------------------------------------------------------------ événements */
  function brancher() {
    window.addEventListener("hashchange", route);

    const drop = $("#drop");
    $("#file").addEventListener("change", (e) => envoyerFichier(e.target.files[0]));
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("hl"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("hl"); }));
    drop.addEventListener("drop", (e) => envoyerFichier(e.dataTransfer.files[0]));
    $("#fileChange").addEventListener("click", () => $("#file").click());
    $("#cibleSelect").addEventListener("change", changerCible);
    $("#distSelect").addEventListener("change", renderDistribution);

    $("#etapes").addEventListener("click", (e) => {
      const carte = e.target.closest("[data-etape]");
      if (!carte) return;
      if (e.target.closest('[data-role="appliquer"]')) appliquerEtape(carte);
      if (e.target.closest('[data-role="tout"]')) {
        const cases = $$(".pick input", carte), toutes = cases.every((c) => c.checked);
        cases.forEach((c) => { c.checked = !toutes; });
      }
    });
    $("#testPct").addEventListener("input", (e) => { $("#testOut").textContent = e.target.value + " %"; });
    $("#decouperBtn").addEventListener("click", decouper);
    $("#resetBtn").addEventListener("click", reinitialiser);

    $("#models").addEventListener("click", (e) => {
      const b = e.target.closest("[data-modele]");
      if (!b) return;
      S.modele = b.dataset.modele;
      renderClassification();
    });
    $("#params").addEventListener("input", (e) => {
      if (e.target.type === "range") e.target.closest(".slider").querySelector("output").textContent = e.target.value;
    });
    $("#trainBtn").addEventListener("click", entrainer);
    $("#predBtn").addEventListener("click", predire);
  }

  async function demarrer() {
    brancher();
    try {
      const [donnees, etapes, modeles, resultats] = await Promise.all([
        api("/api/donnees"), api("/api/etapes"), api("/api/modeles"), api("/api/resultats")]);
      S.donnees = donnees.vide ? null : donnees;
      S.etapes = etapes;
      S.modeles = modeles;
      resultats.forEach((r) => { S.resultats[r.modele] = r; });
    } catch (e) {
      toast("Le serveur Flask ne répond pas. Lancez : python app.py", true);
    }
    route();
  }

  demarrer();
})();
