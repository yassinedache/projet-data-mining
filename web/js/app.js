/* ModSim : navigation, appels à l'API Flask et affichage des 6 pages. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const BLEU = "#1a73e8", VERT = "#2e9e44", ORANGE = "#f29900", ROUGE = "#d93025", VIOLET = "#8e44ad", GRIS = "#9ca3af";
  const COULEURS = { knn: BLEU, nb: VERT, c45: ORANGE, cart: ROUGE, rn: VIOLET };
  const PAGES = ["accueil", "donnees", "pretraitement", "classification", "evaluation", "prediction"];
  const S = { donnees: null, etapes: [], modeles: [], modele: "knn", resultats: {}, charts: {}, formulaire: null,
              predMode: "ligne", predFichier: null, lot: null };

  /* ------------------------------------------------------------ outils */
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const nb = (v, d = 3) => (v === null || v === undefined || v === "") ? "—"
    : typeof v === "number" ? v.toLocaleString("fr-FR", { maximumFractionDigits: d }) : esc(v);
  const pct = (v) => (v === null || v === undefined) ? "—" : (v * 100).toLocaleString("fr-FR", { maximumFractionDigits: 1 }) + " %";
  const icInfo = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>';
  const svg = (taille, chemins) => `<svg viewBox="0 0 24 24" width="${taille}" height="${taille}" fill="none" stroke="currentColor" ` +
    `stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${chemins}</svg>`;
  const icAmpoule = svg(20, '<path d="M9 18h6M10 22h4"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/>');
  const icValide = svg(20, '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>');
  const icMagie = svg(15, '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>');
  const icAnnuler = svg(15, '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>');
  const icCode = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="m16 18 6-6-6-6M8 6l-6 6 6 6"/></svg>';
  const icTrophee = '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0V4ZM17 6h3v2a3 3 0 0 1-3 3M7 6H4v2a3 3 0 0 0 3 3"/></svg>';

  async function api(url, options = {}) {
    if (options.json !== undefined) {
      options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.json) };
    }
    let r;
    try {
      r = await fetch(url, options);
    } catch (e) {
      throw new Error("Le serveur ne répond pas : lancez « python app.py » puis ouvrez http://127.0.0.1:5000");
    }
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

  /* ------------------------------------------------------------ chargements et animations */
  const calme = false;
  const attendre = (ms) => new Promise((r) => setTimeout(r, ms));

  /* Bouton qui tourne pendant l'appel ; dure au moins `min` ms pour que le chargement se voie. */
  async function avecChargement(bouton, texte, promesse, min = 600) {
    const avant = bouton ? bouton.innerHTML : "";
    if (bouton) { bouton.disabled = true; bouton.classList.add("charge"); bouton.textContent = texte; }
    try {
      const [r] = await Promise.all([promesse, attendre(min)]);
      return r;
    } finally {
      if (bouton && bouton.isConnected) { bouton.disabled = false; bouton.classList.remove("charge"); bouton.innerHTML = avant; }
    }
  }

  const IC = {
    fichier: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    analyse: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    couches: '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    barres: '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    ok: '<polyline points="20 6 9 17 4 12"/>',
  };
  const icone = (k, t = 22) => `<svg viewBox="0 0 24 24" width="${t}" height="${t}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${IC[k]}</svg>`;

  /* Carte de progression (comme le PFE) : étapes, barre, pourcentage, pendant que la promesse s'exécute. */
  async function suivreProgression(zone, titre, sousTitre, etapes, promesse, duree = 2200) {
    const n = etapes.length;
    zone.innerHTML = `<div class="card progress-card apparait">
      <div class="file-info static"><span class="file-icon">${icone("fichier", 20)}</span>
        <div class="file-details"><div class="file-name">${esc(titre)}</div><div class="file-meta">${esc(sousTitre)}</div></div></div>
      <div class="tracker"><div class="track" style="left:${50 / n}%;right:${50 / n}%"><div class="track-fill"></div></div>
        <div class="steps" style="grid-template-columns:repeat(${n},1fr)">${etapes.map((e) => `<div class="pstep"><span class="dot">${icone(e.icone)}</span><span>${esc(e.label)}</span></div>`).join("")}</div></div>
      <p class="prog-msg"></p><p class="prog-pct"></p></div>`;
    const remplir = $(".track-fill", zone), pas = $$(".pstep", zone), msg = $(".prog-msg", zone), pc = $(".prog-pct", zone);
    let fini = false, resultat, echec;
    promesse.then((r) => { fini = true; resultat = r; }, (e) => { fini = true; echec = e; });
    const t0 = performance.now(), total = calme ? 300 : duree;
    let p = 0;
    while (true) {
      const cible = Math.min(1, (performance.now() - t0) / total);
      p = fini && cible >= 1 ? 1 : Math.min(cible, fini ? 1 : 0.92);
      const actif = p >= 1 ? n - 1 : Math.min(n - 2, Math.floor(p * (n - 1)));
      pas.forEach((s, i) => { s.classList.toggle("done", i < actif || p >= 1); s.classList.toggle("active", i === actif && p < 1); });
      remplir.style.width = `${Math.round(p * 100)}%`;
      msg.textContent = etapes[p >= 1 ? n - 1 : actif].message;
      pc.textContent = `${Math.round(p * 100)} %`;
      if (echec) { zone.innerHTML = ""; throw echec; }
      if (p >= 1) break;
      await attendre(40);
    }
    await attendre(calme ? 0 : 450);
    return resultat;
  }

  /* Fait défiler un nombre de 0 à sa valeur (les tuiles de résultats). */
  function compter(el, valeur, format) {
    if (calme || valeur === null || valeur === undefined) { el.textContent = format(valeur); return; }
    const t0 = performance.now(), d = 900;
    let fini = false;
    const tic = (t) => {
      if (fini) return;
      const x = Math.min(1, Math.max(0, (t - t0) / d)), e = 1 - (1 - x) ** 3;
      el.textContent = format(valeur * e);
      if (x < 1) requestAnimationFrame(tic);
    };
    requestAnimationFrame(tic);
    // Sécurité : si l'onglet est en arrière-plan, l'animation ne tourne pas ; on affiche la vraie valeur.
    setTimeout(() => { fini = true; el.textContent = format(valeur); }, d + 150);
  }

  function chart(id, config) {
    if (!window.Chart) return null;
    if (S.charts[id]) S.charts[id].destroy();
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.color = "#6b7280";
    config.options = Object.assign({ responsive: true, maintainAspectRatio: false,
      animation: calme ? false : { duration: 900, easing: "easeOutQuart" } }, config.options || {});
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

  /* ------------------------------------------------------------ boutons Continuer / Retour */
  const TITRES = { accueil: "Accueil", donnees: "Données", pretraitement: "Prétraitement", classification: "Classification",
                   evaluation: "Évaluation", prediction: "Prédiction" };
  const nbModeles = () => Object.keys(S.resultats).length;
  const SUITE = {
    donnees: { prec: "accueil", suiv: "pretraitement",
      bloque: () => (!S.donnees ? "Importez d'abord un fichier."
        : S.donnees.classes && S.donnees.classes.nombre > 20 ? "Choisissez une classe cible catégorielle." : "") },
    pretraitement: { prec: "donnees", suiv: "classification",
      bloque: () => (!S.donnees || !S.donnees.decoupage ? "Faites d'abord le découpage train / test."
        : (S.donnees.etape ?? 0) < (S.donnees.nb_etapes ?? S.etapes.length) ? "Terminez les étapes après le découpage (ou passez-les)." : "") },
    classification: { prec: "pretraitement", suiv: "evaluation", bloque: () => (nbModeles() ? "" : "Entraînez au moins un modèle.") },
    evaluation: { prec: "classification", suiv: "prediction", bloque: () => (nbModeles() ? "" : "Entraînez au moins un modèle.") },
    prediction: { prec: "evaluation", suiv: null, bloque: () => "" },
  };

  function preparerSuites() {
    PAGES.slice(1).forEach((p) => {
      const d = document.createElement("div");
      d.dataset.suite = p;
      $(`[data-view="${p}"] .wrap`).appendChild(d);
    });
  }

  function renderSuite(page) {
    const s = SUITE[page], zone = $(`[data-suite="${page}"]`);
    if (!s || !zone) return;
    const raison = s.bloque();
    const suivant = s.suiv
      ? `<span class="hint">${esc(raison)}</span><button type="button" class="btn primary big" data-aller="${s.suiv}" ${raison ? "disabled" : ""}>Continuer : ${TITRES[s.suiv]} →</button>`
      : '<button type="button" class="btn primary big" data-aller="accueil">Terminer ✓</button>';
    zone.innerHTML = `<div class="suite"><button type="button" class="btn" data-aller="${s.prec}">← ${TITRES[s.prec]}</button><div class="suite-droite">${suivant}</div></div>`;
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

  function nouvellesDonnees(d, garderModeles = false) {
    S.donnees = d && !d.vide ? d : null;
    if (!garderModeles) S.resultats = {};   // le serveur oublie aussi les modèles quand les données changent
  }

  /* ------------------------------------------------------------ 1. Données */
  function renderDonnees() {
    renderSuite("donnees");
    const d = S.donnees;
    $("#drop").hidden = !!d;
    $("#fileInfo").hidden = !d;
    $("#donneesContenu").hidden = !d;
    $("#warnBox").innerHTML = d && d.avertissement ? `<div class="todo">${icInfo}<p>${esc(d.avertissement)}</p></div>` : "";
    if (!d) return;
    $("#fileName").textContent = d.nom;
    $("#fileMeta").textContent = `${nb(d.lignes)} lignes · ${nb(d.colonnes)} colonnes · cible : ${d.cible}` +
      (d.vue === "train" ? " · après le découpage, ces visualisations montrent le train" : "");
    $("#kpisDonnees").innerHTML = kpis(d);

    $("#cibleSelect").innerHTML = d.attributs.map((a) => `<option ${a.nom === d.cible ? "selected" : ""}>${esc(a.nom)}</option>`).join("");
    $("#cibleSelect").disabled = !!d.decoupage;
    $("#cibleSelect").title = d.decoupage ? "Réinitialisez le prétraitement pour changer de cible." : "";
    const cl = d.classes;
    $("#classesCible").innerHTML = !cl ? "" : cl.nombre > 20
      ? `<div class="todo">${icInfo}<p>Cette colonne a <b>${nb(cl.nombre)}</b> valeurs différentes : ce n'est pas une bonne classe cible. ` +
        (d.suggestion_cible ? "Choisissez une colonne catégorielle, ou discrétisez-la ci-dessous.</p></div>" : "Choisissez une colonne catégorielle.</p></div>")
      : cl.labels.map((l, i) => `<span class="chip"><b>${esc(l)}</b> · ${nb(cl.valeurs[i])}</span>`).join("") +
        (cl.nombre > cl.labels.length ? `<span class="chip">+ ${cl.nombre - cl.labels.length} autres</span>` : "") +
        ((d.attributs.find((a) => a.nom === d.cible) || {}).casse
          ? `<div class="todo">${icInfo}<p>Certaines classes sont la même valeur écrite autrement (majuscules, espaces). ` +
            `Corrigez-les dans <a href="#/pretraitement">Prétraitement › Standardiser les valeurs catégorielles</a>.</p></div>` : "");
    renderDiscretisation(d);

    // 1. Les 10 premières lignes
    const numCols = d.apercu.colonnes.map((c, i) => (d.attributs[i] && d.attributs[i].type === "numérique" ? i : -1)).filter((i) => i >= 0);
    $("#apercuTable").innerHTML = tableau(d.apercu.colonnes, d.apercu.lignes.slice(0, 10), numCols);

    // 2. Types, doublons et valeurs manquantes par colonne
    const alerte = (n) => (n ? ` class="num alerte"` : ' class="num"');
    $("#attributsTable").innerHTML = "<thead><tr><th>Attribut</th><th>Type</th><th>dtype</th><th class='num'>Doublons</th>" +
      "<th class='num'>Valeurs manquantes</th><th class='num'>Valeurs uniques</th></tr></thead><tbody>" +
      d.attributs.map((a) => `<tr class="${a.nom === d.cible ? "hl" : ""}"><td>${esc(a.nom)}${a.nom === d.cible ? ' <span class="owner">cible</span>' : ""}` +
        `${a.num_texte ? ' <span class="tag warn">nombres en texte</span>' : ""}</td>` +
        `<td class="${a.type === "numérique" ? "type-num" : "type-cat"}">${a.type}</td><td>${esc(a.dtype)}</td>` +
        `<td class="num">${nb(a.repetees ?? 0)}</td><td${alerte(a.manquantes)}>${nb(a.manquantes)}</td><td class="num">${nb(a.uniques)}</td></tr>`).join("") + "</tbody>";

    // 3 et 4. Distributions numériques et catégorielles
    remplirChoix("#distNum", d.attributs.filter((a) => a.type === "numérique").map((a) => a.nom));
    remplirChoix("#distCat", d.attributs.filter((a) => a.type !== "numérique").map((a) => a.nom));
    renderDistribution("num");
    renderDistribution("cat");

    // 5. Distribution des valeurs uniques
    chart("uniquesChart", {
      type: "bar",
      data: { labels: d.attributs.map((a) => a.nom),
              datasets: [{ label: "Valeurs uniques", data: d.attributs.map((a) => a.uniques), borderRadius: 6,
                           backgroundColor: d.attributs.map((a) => (a.type === "numérique" ? BLEU : ORANGE)) }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: (c) => d.attributs[c.dataIndex].type } } },
                 scales: { y: { beginAtZero: true, title: { display: true, text: "Valeurs uniques" } } } },
    });

    // 6. Corrélation, 7. Boxplots
    renderCorrelation(d.correlation);
    renderBoxplots(d.stats);
    $("#statsTable").innerHTML = d.stats.length
      ? tableau(["Attribut", "Min", "Q1", "Médiane", "Q3", "Max", "Moyenne", "Écart-type", "Valeurs aberrantes"],
        d.stats.map((s) => [s.nom, s.min, s.q1, s.mediane, s.q3, s.max, s.moyenne, s.ecart_type, s.aberrantes]), [1, 2, 3, 4, 5, 6, 7, 8])
      : "<tbody><tr><td class='na'>Aucun attribut numérique.</td></tr></tbody>";
  }

  function remplirChoix(sel, noms) {
    const el = $(sel), avant = el.value;
    el.innerHTML = noms.length ? noms.map((n) => `<option>${esc(n)}</option>`).join("") : "<option value=''>Aucun</option>";
    el.disabled = !noms.length;
    if (noms.includes(avant)) el.value = avant;
  }

  function renderDistribution(genre) {
    const d = S.donnees, nom = $(genre === "num" ? "#distNum" : "#distCat").value, dist = d && d.distributions[nom];
    const id = genre === "num" ? "distNumChart" : "distCatChart";
    if (!dist) { if (S.charts[id]) { S.charts[id].destroy(); delete S.charts[id]; } return; }
    chart(id, {
      type: "bar",
      data: { labels: dist.labels, datasets: [{ label: nom, data: dist.valeurs, borderRadius: 6,
                                                backgroundColor: nom === d.cible ? VERT : genre === "num" ? BLEU : ORANGE }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, title: { display: true, text: "Effectif" } } } },
    });
  }

  /* Une petite boîte à moustaches par attribut numérique, chacune à sa propre échelle. */
  function renderBoxplots(stats) {
    if (!stats.length) { $("#boxplots").innerHTML = '<p class="hint">Aucun attribut numérique.</p>'; return; }
    const L = 320, H = 46, m = 10;
    $("#boxplots").innerHTML = stats.map((s, k) => {
      const vals = [s.min, s.max, ...(s.points || [])].filter((v) => v !== null);
      const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
      const x = (v) => m + ((v - lo) / span) * (L - 2 * m);
      const y = H / 2;
      const pts = (s.points || []).map((v) => `<circle cx="${x(v).toFixed(1)}" cy="${y}" r="3" class="bp-out"/>`).join("");
      return `<figure class="boxplot apparait" style="animation-delay:${k * 50}ms">
        <figcaption><b>${esc(s.nom)}</b><span>${s.aberrantes ? `${nb(s.aberrantes)} aberrante${s.aberrantes > 1 ? "s" : ""}` : "aucune aberrante"}</span></figcaption>
        <svg viewBox="0 0 ${L} ${H + 16}" role="img" aria-label="Boxplot de ${esc(s.nom)} : médiane ${nb(s.mediane)}">
          <line x1="${x(s.moustache_bas)}" x2="${x(s.q1)}" y1="${y}" y2="${y}" class="bp-line"/>
          <line x1="${x(s.q3)}" x2="${x(s.moustache_haut)}" y1="${y}" y2="${y}" class="bp-line"/>
          <line x1="${x(s.moustache_bas)}" x2="${x(s.moustache_bas)}" y1="${y - 8}" y2="${y + 8}" class="bp-line"/>
          <line x1="${x(s.moustache_haut)}" x2="${x(s.moustache_haut)}" y1="${y - 8}" y2="${y + 8}" class="bp-line"/>
          <rect x="${x(s.q1)}" y="${y - 13}" width="${Math.max(1.5, x(s.q3) - x(s.q1))}" height="26" rx="3" class="bp-box"/>
          <line x1="${x(s.mediane)}" x2="${x(s.mediane)}" y1="${y - 13}" y2="${y + 13}" class="bp-med"/>
          ${pts}
          <text x="${m}" y="${H + 13}" class="bp-axe">${nb(lo)}</text>
          <text x="${L - m}" y="${H + 13}" class="bp-axe" text-anchor="end">${nb(hi)}</text>
        </svg></figure>`;
    }).join("");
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
    let zone = $("#importProgress");
    if (!zone) { zone = document.createElement("div"); zone.id = "importProgress"; $("#fileError").after(zone); }
    $("#drop").hidden = true;
    $("#fileInfo").hidden = true;
    $("#donneesContenu").hidden = true;
    try {
      const d = await suivreProgression(zone, fichier.name, `${Math.max(1, Math.round(fichier.size / 1024))} Ko`, [
        { label: "Lecture du fichier", icone: "fichier", message: "Lecture du fichier…" },
        { label: "Analyse des colonnes", icone: "analyse", message: "Analyse des colonnes et des types…" },
        { label: "Statistiques", icone: "barres", message: "Calcul des statistiques…" },
        { label: "Terminé", icone: "ok", message: "Dataset prêt" },
      ], api("/api/upload", { method: "POST", body: fd }), 1800);
      zone.innerHTML = "";
      nouvellesDonnees(d);
      renderDonnees();
      $("#donneesContenu").classList.add("apparait");
      toast(`${fichier.name} importé : ${nb(d.lignes)} lignes`);
    } catch (e) {
      zone.innerHTML = "";
      renderDonnees();
      $("#fileError").textContent = e.message;
      $("#fileError").hidden = false;
    }
    $("#file").value = "";
  }

  /* ---- Discrétisation d'une cible numérique (ex. price -> bas / moyen / élevé) */
  const DEFINITION_DISCRETISATION = "La discrétisation regroupe des valeurs numériques en intervalles (de même largeur ou de même effectif) : " +
    "chaque intervalle devient une classe que les modèles de classification peuvent apprendre.";

  function classesHTML(infos) {
    return `<table class="disc-table"><thead><tr><th>Classe</th><th>Intervalle de ${esc(S.donnees.cible)}</th><th class="num">Lignes</th></tr></thead><tbody>` +
      infos.classes.map((c) => `<tr><td><b>${esc(c.libelle)}</b></td><td>${esc(c.intervalle)}</td><td class="num">${nb(c.effectif)}</td></tr>`).join("") +
      "</tbody></table>";
  }

  function renderDiscretisation(d) {
    const zone = $("#discretisationCible");
    const fait = d.discretisation;
    if (fait && fait.colonne === d.cible) {
      zone.innerHTML = `<div class="suggestion fait"><div class="suggestion-tete"><span class="suggestion-icone">${icValide}</span>
        <div><small>Cible discrétisée</small><b>${esc(fait.colonne)} : ${fait.nb_classes} classes de même ${fait.methode === "effectif" ? "effectif" : "largeur"}</b></div>
        <button type="button" class="btn small suggestion-btn" id="discAnnuler" ${d.decoupage ? "disabled title=\"Réinitialisez le prétraitement d'abord.\"" : ""}>${icAnnuler}Annuler la discrétisation</button></div>
        ${classesHTML(fait)}</div>`;
      return;
    }
    const s = d.suggestion_cible;
    if (!s) { zone.innerHTML = ""; return; }
    const options = [2, 3, 4, 5].map((n) => `<option value="${n}" ${n === s.nb_classes ? "selected" : ""}>${n} classes</option>`).join("");
    zone.innerHTML = `<div class="suggestion"><div class="suggestion-tete"><span class="suggestion-icone">${icAmpoule}</span>
        <div><small>Suggestion : discrétiser la cible</small><b>${esc(s.titre)}</b></div></div>
      <p class="disc-def">${esc(DEFINITION_DISCRETISATION)}</p>
      <ul>${s.raisons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      <div class="disc-form">
        <label class="field"><span>Méthode</span><select id="discMethode">
          <option value="effectif" ${s.methode === "effectif" ? "selected" : ""}>Même effectif (quantiles)</option>
          <option value="largeur" ${s.methode === "largeur" ? "selected" : ""}>Même largeur (intervalles égaux)</option></select></label>
        <label class="field"><span>Nombre de classes</span><select id="discNb">${options}</select></label>
        <button type="button" class="btn primary" id="discBtn" ${d.decoupage ? "disabled" : ""}>Discrétiser ${esc(d.cible)}</button>
      </div>
      <div id="discApercu"></div></div>`;
    apercuDiscretisation();
  }

  async function apercuDiscretisation() {
    const zone = $("#discApercu");
    if (!zone) return;
    try {
      const infos = await api(`/api/cible/apercu?methode=${$("#discMethode").value}&nb_classes=${$("#discNb").value}`);
      zone.innerHTML = "<small class=\"disc-titre\">Aperçu des classes obtenues</small>" + classesHTML(infos);
    } catch (e) { zone.innerHTML = `<p class="hint">${esc(e.message)}</p>`; }
  }

  async function discretiserCible() {
    try {
      nouvellesDonnees(await api("/api/cible/discretiser", { json: { methode: $("#discMethode").value, nb_classes: +$("#discNb").value } }));
      renderDonnees();
      toast(`${S.donnees.cible} discrétisé : ${S.donnees.discretisation.nb_classes} classes`);
    } catch (e) { toast(e.message, true); }
  }

  async function annulerDiscretisation() {
    try {
      nouvellesDonnees(await api("/api/cible/annuler", { json: {} }));
      renderDonnees();
      toast(`${S.donnees.cible} : valeurs numériques d'origine remises`);
    } catch (e) { toast(e.message, true); }
  }

  async function changerCible() {
    try {
      nouvellesDonnees(await api("/api/cible", { json: { cible: $("#cibleSelect").value } }));
      renderDonnees();
      toast(`Classe cible : ${S.donnees.cible}`);
    } catch (e) { toast(e.message, true); }
  }

  /* ------------------------------------------------------------ 2. Prétraitement */
  function colonnesPour(type, avecCible = false) {
    const d = S.donnees;
    return d.attributs.filter((a) => (avecCible || a.nom !== d.cible) && (
      type === "toutes" || (type === "numeriques" && a.type === "numérique") || (type === "categorielles" && a.type === "catégoriel")));
  }

  /* Numéro affiché : 1 à 4 pour le traitement simple, 5 pour le découpage, puis 6, 7… */
  const nbSimple = () => (S.donnees && S.donnees.nb_simple) ?? S.etapes.filter((e) => e.phase === "simple").length;
  const numeroAffiche = (i) => (i < nbSimple() ? i + 1 : i + 2);

  function carteEtape(e, i) {
    const d = S.donnees, courant = d.etape ?? 0, apres = e.phase === "apres";
    const etat = apres && !d.decoupage ? "verrou" : i < courant ? "faite" : i === courant ? "active" : "verrou";
    const faits = d.historique.filter((h) => h.startsWith(`${e.titre} :`)).map((h) => h.slice(e.titre.length + 3));
    const tete = `<div class="etape-head"><div class="etape-titre"><span class="step-num">${etat === "faite" ? "✓" : numeroAffiche(i)}</span><h2>${esc(e.titre)}</h2></div>
      <div class="row"><span class="owner">${esc(e.responsable)}</span></div></div>`;
    if (etat === "faite") {
      return `<div class="card etape faite" data-etape="${e.id}">${tete}<p class="etape-resume">${faits.length ? faits.map(esc).join(" · ") : "Étape passée"}</p></div>`;
    }
    if (etat === "verrou") {
      const quand = apres && !d.decoupage ? "Disponible après le découpage train / test." : `Disponible après l'étape ${numeroAffiche(i - 1)}.`;
      return `<div class="card etape verrou" data-etape="${e.id}">${tete}<p class="etape-resume">${quand}</p></div>`;
    }
    const deja = ((d.traitees || {})[e.id] || []).filter((c) => d.attributs.some((a) => a.nom === c));
    // « seulement » : on ne propose que les colonnes concernées (ex. les nombres écrits comme du texte)
    const cols = e.colonnes ? colonnesPour(e.colonnes, e.avec_cible)
      .filter((a) => !deja.includes(a.nom) && (!e.seulement || a[e.seulement] > 0)) : [];
    const finie = e.colonnes && !cols.length && deja.length;
    const aucune = e.seulement && !cols.length && !deja.length;     // rien à corriger dans ce dataset
    const exemples = (d.exemples || {})[e.id] || {};                 // exemples pris dans le dataset importé
    // la suggestion calculée sur CE dataset : sa méthode est choisie d'avance et marquée « conseillé »
    const s = d.suggestion && d.suggestion.etape === e.id ? d.suggestion : null;
    const conseil = s && !s.passer ? s.methode : null;
    const rien = s && s.passer && !aucune && !finie;                  // rien à faire : le formulaire est replié
    const methodes = e.methodes && !aucune
      ? `<label class="field"><span>Méthode</span><select data-role="methode">${e.methodes.map(([v, t]) =>
        `<option value="${v}" ${v === conseil ? "selected" : ""}>${esc(t)}${exemples[v] ? ` (${esc(exemples[v])})` : ""}${v === conseil ? " · conseillé" : ""}</option>`).join("")}</select></label>` : "";
    const marque = (a) => (!e.compteur || !a[e.compteur] ? "" : ` <small>(${e.badge ? esc(e.badge) : nb(a[e.compteur])})</small>`);
    const picks = e.colonnes
      ? `<div><div class="picks-head"><span>Colonnes (${cols.length})</span><button type="button" class="linkbtn" data-role="tout">Tout cocher</button></div>` +
        (cols.length ? `<div class="picks">${cols.map((a) => `<label class="pick"><input type="checkbox" value="${esc(a.nom)}" data-type="${a.type === "numérique" ? "num" : "cat"}" data-manquantes="${a.manquantes}" data-casse="${a.casse || 0}" data-num_texte="${a.num_texte || 0}"><span>${esc(a.nom)}${a.nom === d.cible ? " (cible)" : ""}${marque(a)}</span></label>`).join("")}</div>`
          : `<p class="hint">${finie ? "Toutes les colonnes ont déjà été traitées." : aucune ? "Aucune colonne concernée dans ce dataset : passez cette étape." : "Aucune colonne de ce type."}</p>`) +
        (deja.length ? `<p class="hint deja">Déjà traité : ${deja.map(esc).join(", ")}</p>` : "") + "</div>" : "";
    const derniereSimple = i === nbSimple() - 1, derniere = i === S.etapes.length - 1;
    const suivant = derniereSimple ? "Terminer le traitement simple →" : derniere ? "Terminer le prétraitement →"
      : faits.length ? "Étape suivante →" : "Passer cette étape →";
    const sug = s ? suggestionHTML(s) : "";
    const appliquer = `<button type="button" class="btn ${rien ? "" : "primary "}small" data-role="appliquer" ${finie || aucune ? "disabled" : ""}>${rien ? "Appliquer quand même" : "Appliquer"}</button>`;
    const passer = `<button type="button" class="btn ${rien || aucune || finie ? "primary " : ""}small" data-role="suivant">${suivant}</button>`;
    // Rien à faire sur ce dataset : on montre seulement « Passer » ; le formulaire reste accessible, replié.
    const corps = rien
      ? `<details class="manuel"><summary>${e.methodes ? "Choisir quand même une méthode" : "Faire l'étape quand même"}</summary><div class="manuel-corps">${methodes}${picks}
           <div class="etape-foot">${appliquer}</div></div></details>
         <div class="etape-foot">${passer}</div>`
      : `${aucune ? picks : methodes + picks}<div class="etape-foot">${aucune ? "" : appliquer}${passer}</div>`;
    return `<div class="card etape active" data-etape="${e.id}">${tete}
      <p class="etape-aide">${esc(e.aide || "")}</p>${sug}
      <div class="etape-body">${corps}
        <div data-role="message"></div>
      </div></div>`;
  }

  /* Suggestion calculée sur les données par utils/suggestions.py : méthode + colonnes + pourquoi. */
  function suggestionHTML(s) {
    const bouton = s.passer ? ""
      : `<button type="button" class="btn small suggestion-btn" data-role="suggestion">${icMagie}${s.etape === "decoupage" ? "Utiliser ces réglages" : "Utiliser la suggestion"}</button>`;
    return `<div class="suggestion${s.passer ? " rien" : ""}">
      <div class="suggestion-tete"><span class="suggestion-icone">${s.passer ? icValide : icAmpoule}</span><div><small>${s.passer ? "Rien à faire" : "Suggestion"}</small><b>${esc(s.titre)}</b></div>${bouton}</div>
      ${s.raisons && s.raisons.length ? `<ul>${s.raisons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}</div>`;
  }

  /* Remplit la méthode et les colonnes avec la suggestion (l'utilisateur clique ensuite sur « Appliquer »). */
  function utiliserSuggestion(carte) {
    const s = S.donnees.suggestion;
    if (!s) return;
    if (s.etape === "decoupage") {
      $("#testPct").value = s.test; $("#testOut").textContent = s.test + " %"; $("#graine").value = s.graine;
      toast("Réglages proposés remplis : cliquez sur « Découper ».");
      return;
    }
    const select = $('[data-role="methode"]', carte);
    if (select && s.methode) select.value = s.methode;
    $$(".pick input", carte).forEach((i) => {
      i.disabled = false;
      i.checked = s.colonnes.includes(i.value);
      i.closest(".pick").classList.toggle("propose", i.checked);
    });
    toast("Suggestion remplie : vérifiez puis cliquez sur « Appliquer ».");
  }

  function renderPretraitement(messages = {}) {
    renderSuite("pretraitement");
    const d = S.donnees;
    $("#preVide").innerHTML = d ? "" : vide("Aucun dataset pour l'instant.", "#/donnees", "Importer un fichier");
    $("#preContenu").hidden = !d;
    if (!d) return;
    const train = d.vue === "train";
    $("#preSub").textContent = `${train ? "Train" : "Dataset"} : ${d.nom} · ${nb(d.lignes)} lignes × ${nb(d.colonnes)} colonnes · cible : ${d.cible}`;
    $("#kpisPre").innerHTML = kpis(d);
    const cartes = S.etapes.map((e, i) => [e, carteEtape(e, i)]);
    $("#etapesSimple").innerHTML = cartes.filter(([e]) => e.phase === "simple").map(([, h]) => h).join("");
    $("#etapesApres").innerHTML = cartes.filter(([e]) => e.phase === "apres").map(([, h]) => h).join("");
    $$("#preContenu .etapes-liste [data-etape]").forEach(selectionAuto);
    Object.entries(messages).forEach(([id, html]) => { const c = $(`[data-etape="${id}"] [data-role="message"]`); if (c) c.innerHTML = html; });

    const numCols = d.apercu.colonnes.map((c, i) => (d.attributs[i] && d.attributs[i].type === "numérique" ? i : -1)).filter((i) => i >= 0);
    $("#apercuPreTitre").textContent = train ? "Données d'entraînement après prétraitement (10 premières lignes)" : "Données après prétraitement (10 premières lignes)";
    // Après la normalisation : par défaut on montre les valeurs réelles (lisibles) ; un bouton montre les valeurs
    // normalisées, celles que le modèle utilise vraiment.
    const reel = d.apercu_reel && S.vueApercu !== "modele";
    const ap = reel ? d.apercu_reel : d.apercu;
    $("#apercuVue").hidden = !d.apercu_reel;
    $$("#apercuVue button").forEach((b) => b.classList.toggle("actif", (b.dataset.vue === "modele") !== reel));
    const transformees = [...d.normalisees, ...d.encodees];
    $("#apercuVueAide").textContent = !d.apercu_reel ? "Ce tableau se met à jour après chaque étape."
      : reel ? `Valeurs réelles : ${transformees.join(", ")} sont affichées comme dans le fichier. Le modèle, lui, reçoit les valeurs transformées (bouton à droite).`
      : "Valeurs vues par le modèle : " + [d.normalisees.length ? `${d.normalisees.join(", ")} normalisées (même échelle, pour que KNN compare des distances justes)` : "",
          d.encodees.length ? `${d.encodees.join(", ")} encodées en nombres` : ""].filter(Boolean).join(" ; ") + ".";
    const numAp = ap.colonnes.map((c, i) => (ap.lignes.some((l) => typeof l[i] === "number") ? i : -1)).filter((i) => i >= 0);
    $("#apercuPre").innerHTML = tableau(ap.colonnes, ap.lignes, numAp);

    const pret = (d.etape ?? 0) >= nbSimple(), dec = d.decoupage, carte = $("#decoupageCard");
    const actif = pret && (d.etape ?? 0) === nbSimple() && !dec;
    carte.classList.toggle("verrou", !pret);
    carte.classList.toggle("active", actif);
    carte.classList.toggle("faite", !!dec);
    $("#decoupageNum").textContent = dec ? "✓" : nbSimple() + 1;
    $("#decoupageCorps").hidden = !actif;
    $("#decouperBtn").disabled = !actif;
    $("#decoupageSuggestion").innerHTML = actif && d.suggestion && d.suggestion.etape === "decoupage" ? suggestionHTML(d.suggestion) : "";
    $("#decoupageInfo").innerHTML = !pret ? `<p class="etape-resume">Disponible après les ${nbSimple()} étapes du traitement simple.</p>`
      : !dec ? ""
        : dec.exemple ? aFaire("utils/pretraitement.py → decouper(), AICHOUNE Akram", false, "Vous pouvez quand même tester la suite avec des résultats d'exemple.")
          : `<div class="ok apparait">Train : <b>${nb(dec.train)}</b> lignes · Test : <b>${nb(dec.test)}</b> lignes (${dec.test_pct} %, graine ${dec.graine})</div>`;

    $("#historique").innerHTML = d.historique.length
      ? d.historique.map((h) => `<li>${esc(h)}</li>`).join("")
      : '<li class="vide-h">Aucune étape appliquée pour l\'instant.</li>';
  }

  /* Coche les colonnes selon la méthode choisie (règles "selection" de ETAPES dans utils/pretraitement.py). */
  function selectionAuto(carte) {
    const etape = S.etapes.find((e) => e.id === carte.dataset.etape);
    const regle = etape && etape.selection && etape.selection[$('[data-role="methode"]', carte)?.value];
    if (!regle) return;
    const permis = (type) => !regle.types || (regle.types === "numeriques" ? type === "num" : type === "cat");
    $$(".pick input", carte).forEach((i) => {
      i.disabled = !permis(i.dataset.type);
      i.checked = !i.disabled && !!regle.cocher && Number(i.dataset[regle.cocher]) > 0;
    });
  }

  async function appliquerEtape(carte) {
    const id = carte.dataset.etape;
    const corps = {
      etape: id,
      methode: $('[data-role="methode"]', carte)?.value || null,
      colonnes: $$(".pick input:checked", carte).map((i) => i.value),
      options: {},
    };
    const etape = S.etapes.find((e) => e.id === id);
    if (etape.colonnes && !corps.colonnes.length) { toast("Cochez au moins une colonne.", true); return; }
    try {
      const d = await avecChargement($('[data-role="appliquer"]', carte), "Application…", api("/api/pretraitement", { json: corps }), 700);
      nouvellesDonnees(d);
      const msg = d.a_faire ? aFaire(d.a_faire, false, "Le dataset n'a pas changé.") : `<div class="ok apparait">${esc(d.message || "Étape appliquée.")}</div>`;
      renderPretraitement({ [id]: msg });
    } catch (e) { toast(e.message, true); }
  }

  async function etapeSuivante(carte) {
    try {
      const d = await avecChargement($('[data-role="suivant"]', carte), "…", api("/api/pretraitement/suivant", { method: "POST" }), 300);
      nouvellesDonnees(d, true);   // passer une étape ne change pas les données : on garde les modèles
      renderPretraitement();
      const prochaine = $("#preContenu .etape.active") || $("#decoupageCard");
      prochaine.classList.add("apparait");
      prochaine.scrollIntoView({ behavior: "smooth", block: "center" });
    } catch (e) { toast(e.message, true); }
  }

  async function decouper() {
    try {
      const d = await avecChargement($("#decouperBtn"), "Découpage…",
        api("/api/decoupage", { json: { test: Number($("#testPct").value), graine: Number($("#graine").value) } }), 900);
      nouvellesDonnees(d);
      renderPretraitement();
      if (!d.a_faire) toast("Découpage fait.");
      const suite = $("#etapesApres .etape.active");
      if (suite) { suite.classList.add("apparait"); suite.scrollIntoView({ behavior: "smooth", block: "center" }); }
    } catch (e) { toast(e.message, true); }
  }

  async function reinitialiser() {
    try {
      nouvellesDonnees(await avecChargement($("#resetBtn"), "…", api("/api/reinitialiser", { method: "POST" }), 400));
      renderPretraitement();
      window.scrollTo({ top: 0, behavior: "smooth" });
      toast("Dataset remis à l'état d'origine.");
    } catch (e) { toast(e.message, true); }
  }

  /* ------------------------------------------------------------ 3. Classification */
  function renderClassification() {
    renderSuite("classification");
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
    const bouton = $("#trainBtn"), m = S.modeles.find((x) => x.id === S.modele), dec = S.donnees.decoupage || {};
    bouton.disabled = true;
    bouton.classList.add("charge");
    bouton.textContent = "Entraînement…";
    const zone = $("#resultat");
    zone.scrollIntoView({ behavior: "smooth", block: "start" });
    try {
      const r = await suivreProgression(zone, `Entraînement : ${m.nom}`,
        dec.train ? `${nb(dec.train)} lignes d'entraînement · ${nb(dec.test)} lignes de test` : "Découpage d'exemple", [
          { label: "Préparation", icone: "analyse", message: "Préparation des données…" },
          { label: "Entraînement", icone: "couches", message: `Entraînement du modèle ${m.nom}…` },
          { label: "Évaluation", icone: "barres", message: "Calcul des métriques sur le jeu de test…" },
          { label: "Terminé", icone: "ok", message: "Entraînement terminé" },
        ], api("/api/entrainer", { json: { modele: S.modele, params } }), 2600);
      S.resultats[r.modele] = r;
      renderClassification();
      $("#resultat").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { toast(e.message, true); }
    bouton.classList.remove("charge");
    bouton.textContent = "Entraîner le modèle";
    bouton.disabled = !(S.donnees && S.donnees.decoupage);
  }

  function matriceHTML(r) {
    return `<table class="matrice"><thead><tr><th></th><th class="axe" colspan="${r.classes.length}">Classe prédite</th></tr>
      <tr><th class="axe">Vraie classe</th>${r.classes.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
      r.matrice.map((l, i) => `<tr><th>${esc(r.classes[i])}</th>${l.map((v, j) => `<td class="${i === j ? "diag" : v ? "off" : ""}" style="animation-delay:${(i * l.length + j) * 60}ms">${nb(v)}</td>`).join("")}</tr>`).join("") +
      "</tbody></table>";
  }

  function detailsHTML(det) {
    if (!det) return '<div class="placeholder">Rien à afficher pour ce modèle (fonction details() pas encore codée).</div>';
    if (det.type === "courbe") return '<div class="chart-box"><canvas id="detailChart"></canvas></div>';
    if (det.type === "image") return det.src ? `<img class="tree-img" src="${det.src}" alt="${esc(det.titre)}">` +
        (det.texte ? `<details class="regles-bloc" open><summary>Règles de l'arbre (SI … ALORS …)</summary><pre class="regles">${esc(det.texte)}</pre></details>` : "")
      :'<div class="placeholder">L\'arbre de décision s\'affichera ici (image plot_tree renvoyée par details()).</div>';
    if (det.type === "table") return `<div class="table-wrap"><table class="data">${tableau(det.colonnes, det.lignes, det.colonnes.map((_, i) => i).filter((i) => det.lignes.every((l) => typeof l[i] === "number")))}</table></div>`;
    if (det.type === "texte") return `<pre class="regles">${esc(det.texte)}</pre>`;
    return "";
  }

  function renderResultat(r) {
    const m = r.metriques;
    const tuiles = [["Accuracy", m.accuracy, `train : ${pct(m.accuracy_train)}`], ["Précision", m.precision, "moyenne macro"],
      ["Rappel", m.rappel, "moyenne macro"], ["F1-score", m.f1, "moyenne macro"], ["AUC", m.auc, "aire sous la courbe ROC"]];
    $("#resultat").innerHTML = `
      <div class="res-head apparait"><div><h1 class="page-title">${esc(r.nom)} · résultats</h1>
        <div class="chips">${Object.entries(r.params).map(([k, v]) => `<span class="chip">${esc(k)} = <b>${esc(v)}</b></span>`).join("")}</div></div></div>
      ${r.exemple ? aFaire(r.a_faire, true) : ""}
      <div class="kpis five">${tuiles.map(([t, v, s], i) => `<div class="kpi apparait" style="animation-delay:${i * 80}ms"><small>${t}</small><b data-val="${v ?? ""}">—</b><span>${s}</span></div>`).join("")}</div>
      <div class="grid2">
        <div class="card apparait" style="animation-delay:200ms"><h2>Matrice de confusion</h2><div class="table-wrap">${matriceHTML(r)}</div></div>
        <div class="card apparait" style="animation-delay:280ms"><h2>Courbe ROC</h2><div class="chart-box"><canvas id="rocChart"></canvas></div></div>
      </div>
      <div class="card apparait" style="animation-delay:360ms"><h2>${esc(r.details ? r.details.titre : "Détails du modèle")}</h2>${r.erreur_details ? `<div class="todo">${icInfo}<p>${esc(r.erreur_details)}</p></div>` : detailsHTML(r.details)}</div>`;
    $$("#resultat .kpi b[data-val]").forEach((b) => compter(b, b.dataset.val === "" ? null : Number(b.dataset.val), pct));
    chart("rocChart", configROC(r.roc.map((c, i) => ({ label: `${c.classe} (AUC ${nb(c.auc, 2)})`, c, couleur: [BLEU, VERT, ORANGE, ROUGE][i % 4] }))));
    if (r.details && r.details.type === "courbe") {
      chart("detailChart", {
        type: "line",
        data: { labels: r.details.x, datasets: [{ label: r.details.ylabel || "Accuracy", data: r.details.y, borderColor: BLEU, backgroundColor: BLEU, tension: .25, pointRadius: r.details.y.length > 60 ? 0 : 3 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: r.details.xlabel || "" } }, y: { title: { display: true, text: r.details.ylabel || "Accuracy" } } } },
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
    renderSuite("evaluation");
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
    chart("rocAllChart", configROC(liste.filter((r) => r.roc_moyenne || r.roc[0]).map((r) => {
      const c = r.roc_moyenne || r.roc[0];   // plus de 2 classes : la courbe moyenne (macro), qui correspond à l'AUC affichée
      return { label: `${r.nom} (AUC ${nb(c.auc, 2)})`, c, couleur: COULEURS[r.modele] || BLEU };
    })));
  }

  /* ------------------------------------------------------------ 5. Prédiction */
  async function chargerPrediction() {
    renderSuite("prediction");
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
    // bouton « fichier d'exemple » : seulement si data/exemple/ a un fichier avec les colonnes de CE dataset
    const ex = S.formulaire.fichier_exemple;
    $("#demoPredBtn").parentElement.hidden = !ex && !window.DEMO_CSV;   // la démo statique garde son propre fichier
    if (ex && !window.DEMO_CSV) $("#demoPredBtn").textContent = `Utiliser le fichier d'exemple (${ex})`;
    $("#predColonnes").innerHTML = "Le fichier doit contenir ces colonnes : " +
      S.formulaire.champs.map((c) => `<code>${esc(c.nom)}</code>`).join(", ") +
      ". La colonne cible n'est pas obligatoire : si elle est là, l'appli compte les bonnes prédictions.";
    $("#predResultat").innerHTML = "";
  }

  const icFichier = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>';
  const icLigne = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';

  function modePrediction(mode) {
    S.predMode = mode;
    $("#predTitre").textContent = mode === "ligne" ? "Saisir une ligne" : "Importer un fichier";
    $("#predSwitch").innerHTML = mode === "ligne" ? `${icFichier} Importer un fichier à la place` : `${icLigne} Saisir une ligne à la place`;
    $("#predModeLigne").hidden = mode !== "ligne";
    $("#predModeFichier").hidden = mode !== "fichier";
    $("#predResultat").innerHTML = "";
  }

  function choisirFichierPrediction(fichier) {
    S.predFichier = fichier || null;
    $("#predDrop").hidden = !!fichier;
    $("#predFileInfo").hidden = !fichier;
    if (fichier) $("#predFileName").textContent = fichier.name;
    $("#predResultat").innerHTML = "";
  }

  async function predireFichier() {
    if (!S.predFichier) { toast("Choisissez d'abord un fichier.", true); return; }
    const fd = new FormData();
    fd.append("fichier", S.predFichier);
    fd.append("modele", $("#predModele").value);
    const nomModele = $("#predModele").selectedOptions[0]?.textContent || "";
    const bouton = $("#predBtn");
    bouton.disabled = true;
    try {
      S.lot = await suivreProgression($("#predResultat"), S.predFichier.name, `Modèle : ${nomModele}`, [
        { label: "Lecture du fichier", icone: "fichier", message: "Lecture du fichier…" },
        { label: "Prédiction", icone: "couches", message: "Prédiction de chaque ligne…" },
        { label: "Terminé", icone: "ok", message: "Prédictions prêtes" },
      ], api("/api/predire-fichier", { method: "POST", body: fd }), 1800);
      renderLot(S.lot);
      $("#predResultat").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { toast(e.message, true); }
    bouton.disabled = false;
  }

  function renderLot(r) {
    if (r.a_faire) {   // predire() pas encore codée : pas de fausses prédictions
      $("#predResultat").innerHTML = aFaire(r.a_faire, true, "Rien n'est prédit tant que cette fonction n'est pas codée.");
      return;
    }
    const comptes = {};
    r.predictions.forEach((p) => { comptes[p.classe] = (comptes[p.classe] || 0) + 1; });
    const v = r.verite;
    const montres = r.lignes.slice(0, 100);
    const nbRemplies = (r.remplies || []).reduce((n, l) => n + l.filter(Boolean).length, 0);
    $("#predResultat").innerHTML =
      `<div class="pred-card apparait"><h2>Prédictions de ${esc(r.modele)} pour ${esc(r.fichier)}</h2>
        <div class="pred-lot">${nb(r.n)} lignes prédites</div>
        <div class="chips">${Object.entries(comptes).sort((a, b) => b[1] - a[1]).map(([c, n]) => `<span class="chip"><b>${esc(c)}</b> · ${nb(n)}</span>`).join("")}</div>
        ${nbRemplies ? `<p class="hint">${nb(nbRemplies)} case${nbRemplies > 1 ? "s" : ""} vide${nbRemplies > 1 ? "s" : ""} remplie${nbRemplies > 1 ? "s" : ""} comme pendant le prétraitement (médiane ou mode du train) : elles sont surlignées dans le tableau.</p>` : ""}
        ${v ? `<div class="ok">Le fichier contient la colonne cible <b>${esc(v.colonne)}</b> : <b>${nb(v.bonnes)}</b> bonnes prédictions sur ${nb(v.total)} (${pct(v.bonnes / v.total)}).</div>` : ""}
      </div>
      <div class="card apparait" style="animation-delay:150ms"><div class="card-head"><h2>${r.n > 100 ? "Les 100 premières lignes" : "Toutes les lignes"}</h2>
        <button type="button" class="btn small" id="lotCsv">Télécharger toutes les prédictions (CSV)</button></div>
        <div class="table-wrap"><table class="data"><thead><tr>${r.colonnes.map((c) => `<th>${esc(c)}</th>`).join("")}<th class="pred-col">Classe prédite</th><th class="num">Probabilité</th></tr></thead><tbody>` +
      montres.map((l, i) => "<tr>" + l.map((x, j) => {
        const rempli = r.remplies && r.remplies[i][j];
        if (x === null) return '<td class="na">vide</td>';
        const texte = typeof x === "number" ? nb(x, 4) : esc(x);
        return rempli ? `<td class="rempli" title="Case vide dans le fichier : remplacée par le ${esc(rempli)} du train, comme pendant le prétraitement">${texte}<small>${esc(rempli)}</small></td>`
          : `<td>${texte}</td>`;
      }).join("") +
        `<td class="pred-col">${esc(r.predictions[i].classe)}</td><td class="num">${pct(r.predictions[i].proba)}</td></tr>`).join("") +
      "</tbody></table></div></div>";
  }

  function telechargerLot() {
    const r = S.lot;
    if (!r) return;
    const cellule = (x) => { const s = x === null || x === undefined ? "" : String(x); return /[",;\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    const lignes = [r.colonnes.concat(["classe_predite", "probabilite"]).map(cellule).join(",")]
      .concat(r.lignes.map((l, i) => l.concat([r.predictions[i].classe, r.predictions[i].proba]).map(cellule).join(",")));
    const lien = document.createElement("a");
    lien.href = URL.createObjectURL(new Blob(["﻿" + lignes.join("\n")], { type: "text/csv;charset=utf-8" }));
    lien.download = `predictions_${r.modele.replace(/\W+/g, "_")}.csv`;
    lien.click();
    URL.revokeObjectURL(lien.href);
  }

  async function predire() {
    if (S.predMode === "fichier") { predireFichier(); return; }
    const valeurs = {};
    S.formulaire.champs.forEach((c) => {
      const el = $("#predForm").elements[c.nom];
      valeurs[c.nom] = c.type === "nombre" ? (el.value === "" ? null : Number(el.value)) : el.value;
    });
    try {
      const p = await avecChargement($("#predBtn"), "Prédiction…", api("/api/predire", { json: { modele: $("#predModele").value, valeurs } }), 900);
      if (p.a_faire) {   // predire() pas encore codée : pas de fausse prédiction
        $("#predResultat").innerHTML = aFaire(p.a_faire, true, "Rien n'est prédit tant que cette fonction n'est pas codée.");
        return;
      }
      const probas = Object.entries(p.probas || {}).sort((a, b) => b[1] - a[1]);
      $("#predResultat").innerHTML =
        `<div class="pred-card apparait"><h2>Classe prédite par ${esc(p.modele)}</h2><div class="pred-classe">${esc(p.classe)}</div>` +
        probas.map(([c, v]) => `<div class="proba"><span>${esc(c)}</span><span class="bar"><i data-w="${Math.round(v * 100)}"></i></span><b data-val="${v}">0 %</b></div>`).join("") +
        (p.remplies && p.remplies.length ? `<p class="hint">Cases vides remplies comme pendant le prétraitement : ` +
          p.remplies.map((r) => `<b>${esc(r.colonne)}</b> = ${typeof r.valeur === "number" ? nb(r.valeur, 4) : esc(r.valeur)} (${esc(r.comment)} du train)`).join(", ") + ".</p>" : "") +
        "</div>";
      requestAnimationFrame(() => requestAnimationFrame(() => {
        $$("#predResultat .proba i").forEach((i) => { i.style.width = `${i.dataset.w}%`; });
        $$("#predResultat .proba b").forEach((b) => compter(b, Number(b.dataset.val), pct));
      }));
      $("#predResultat").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (e) { toast(e.message, true); }
  }

  /* ------------------------------------------------------------ événements */
  function brancher() {
    window.addEventListener("hashchange", route);
    preparerSuites();
    document.addEventListener("click", (e) => {
      const b = e.target.closest("[data-aller]");
      if (b && !b.disabled) location.hash = b.dataset.aller === "accueil" ? "#/" : `#/${b.dataset.aller}`;
    });

    const drop = $("#drop");
    $("#file").addEventListener("change", (e) => envoyerFichier(e.target.files[0]));
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("hl"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("hl"); }));
    drop.addEventListener("drop", (e) => envoyerFichier(e.dataTransfer.files[0]));
    $("#fileChange").addEventListener("click", () => $("#file").click());
    $("#cibleSelect").addEventListener("change", changerCible);
    $("#apercuVue").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-vue]");
      if (!b) return;
      S.vueApercu = b.dataset.vue;
      renderPretraitement();
    });
    $("#allerCible").addEventListener("click", () => $("#cibleCard").scrollIntoView({ behavior: "smooth", block: "start" }));
    $("#discretisationCible").addEventListener("change", (e) => { if (e.target.matches("#discMethode, #discNb")) apercuDiscretisation(); });
    $("#discretisationCible").addEventListener("click", (e) => {
      if (e.target.closest("#discBtn")) discretiserCible();
      if (e.target.closest("#discAnnuler")) annulerDiscretisation();
    });
    $("#distNum").addEventListener("change", () => renderDistribution("num"));
    $("#distCat").addEventListener("change", () => renderDistribution("cat"));

    $("#preContenu").addEventListener("click", (e) => {
      if (e.target.closest("#decoupageCard [data-role=\"suggestion\"]")) { utiliserSuggestion(null); return; }
      const carte = e.target.closest("[data-etape]");
      if (!carte) return;
      if (e.target.closest('[data-role="suggestion"]')) utiliserSuggestion(carte);
      if (e.target.closest('[data-role="appliquer"]')) appliquerEtape(carte);
      if (e.target.closest('[data-role="suivant"]')) etapeSuivante(carte);
      if (e.target.closest('[data-role="tout"]')) {
        const cases = $$(".pick input", carte).filter((c) => !c.disabled), toutes = cases.every((c) => c.checked);
        cases.forEach((c) => { c.checked = !toutes; });
      }
    });
    $("#preContenu").addEventListener("change", (e) => {
      if (e.target.matches('[data-role="methode"]')) selectionAuto(e.target.closest("[data-etape]"));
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
    // Boutons « fichier d'exemple » : la vraie appli les télécharge depuis data/exemple/ (la démo statique a les siens).
    const exemple = (bouton, nom, input) => {
      if (!$(bouton) || window.DEMO_CSV) return;
      $(bouton).addEventListener("click", async () => {
        try {
          const fichier = typeof nom === "function" ? nom() : nom;   // Prédiction : le fichier dépend du dataset
          if (!fichier) throw new Error("Aucun fichier d'exemple avec ces colonnes dans data/exemple/.");
          const r = await fetch(`exemple/${fichier}`);
          if (!r.ok) throw new Error("Fichier d'exemple introuvable dans data/exemple/.");
          const dt = new DataTransfer();
          dt.items.add(new File([await r.blob()], fichier, { type: "text/csv" }));
          $(input).files = dt.files;
          $(input).dispatchEvent(new Event("change"));
        } catch (e) { toast(e.message, true); }
      });
    };
    exemple("#demoBtn", "housing_data2.csv", "#file");
    exemple("#demoPredBtn", () => S.formulaire && S.formulaire.fichier_exemple, "#predFile");
    $("#predSwitch").addEventListener("click", () => modePrediction(S.predMode === "ligne" ? "fichier" : "ligne"));
    modePrediction("ligne");
    const predDrop = $("#predDrop");
    $("#predFile").addEventListener("change", (e) => { choisirFichierPrediction(e.target.files[0]); e.target.value = ""; });
    ["dragenter", "dragover"].forEach((t) => predDrop.addEventListener(t, (e) => { e.preventDefault(); predDrop.classList.add("hl"); }));
    ["dragleave", "drop"].forEach((t) => predDrop.addEventListener(t, (e) => { e.preventDefault(); predDrop.classList.remove("hl"); }));
    predDrop.addEventListener("drop", (e) => choisirFichierPrediction(e.dataTransfer.files[0]));
    $("#predFileChange").addEventListener("click", () => $("#predFile").click());
    $("#predModele").addEventListener("change", () => { $("#predResultat").innerHTML = ""; });
    $("#predResultat").addEventListener("click", (e) => { if (e.target.closest("#lotCsv")) telechargerLot(); });
  }

  /* Bandeau rouge qui reste affiché : la page est ouverte sans le serveur Flask. */
  function bandeauServeur() {
    if (window.DEMO_CSV || $("#bandeauServeur")) return;
    const fichier = location.protocol === "file:";
    const b = document.createElement("div");
    b.id = "bandeauServeur";
    b.className = "bandeau-serveur";
    b.innerHTML = `<b>${fichier ? "Cette page a été ouverte en double-cliquant sur index.html." : "Le serveur Flask ne répond pas."}</b>
      Dans le dossier du projet, lancez <code>pip install -r requirements.txt</code> puis <code>python app.py</code>,
      et ouvrez <a href="http://127.0.0.1:5000">http://127.0.0.1:5000</a>.`;
    document.body.prepend(b);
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
      bandeauServeur();
    }
    route();
  }

  demarrer();
})();
