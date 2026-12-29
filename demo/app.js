/*
 * Fur Circle v1 - demo UI wiring.
 * All scoring runs in the browser through demo/model.js against the exported
 * models in demo/model_bundle.js. No network calls, no paid APIs.
 * Every pet, donor, campaign and payment shown here is SYNTHETIC / SIMULATED.
 * The listing-priority model (adoption_priority) is trained on real official PetFinder.my data.
 */
(function () {
  "use strict";

  var FC = window.FurCircle;
  var BUNDLE = window.FUR_CIRCLE_BUNDLE;
  var $ = function (id) { return document.getElementById(id); };

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function pct(p, d) { return (p * 100).toFixed(d === undefined ? 1 : d) + "%"; }
  function myr(x) { return "MYR " + Number(x).toFixed(2); }
  function signed(x) { var v = x * 100; return (v > 0 ? "+" : "") + v.toFixed(1) + " pts"; }

  /* Read a number input, clamped to its min/max. Blank or invalid -> fallback. */
  function num(id, fallback) {
    var el = $(id);
    var raw = el.value;
    var v = raw === "" ? NaN : Number(raw);
    if (!Number.isFinite(v)) v = fallback;
    if (el.min !== "" && v < Number(el.min)) v = Number(el.min);
    if (el.max !== "" && v > Number(el.max)) v = Number(el.max);
    return v;
  }

  /* ---------------- Tabs ---------------- */
  var tabs = Array.prototype.slice.call(document.querySelectorAll('nav [role="tab"]'));
  function showTab(name) {
    tabs.forEach(function (b) {
      var on = b.getAttribute("data-tab") === name;
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll("section.panel").forEach(function (s) {
      s.classList.toggle("active", s.id === name);
    });
  }
  tabs.forEach(function (b, i) {
    b.addEventListener("click", function () { showTab(b.getAttribute("data-tab")); });
    b.addEventListener("keydown", function (e) {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      var n = (i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
      tabs[n].focus();
      showTab(tabs[n].getAttribute("data-tab"));
    });
  });

  /* ---------------- Campaign coach ---------------- */
  var COACH_IDS = ["c_species", "c_health", "c_org", "c_purpose", "c_goal", "c_duration", "c_photos",
                   "c_words", "c_video", "c_updates", "c_followers", "c_channels", "c_age", "c_prior"];

  function coachRow() {
    return {
      species: $("c_species").value,
      health: $("c_health").value,
      org_type: $("c_org").value,
      purpose: $("c_purpose").value,
      goal_myr: num("c_goal", 800),
      duration_days: num("c_duration", 30),
      photo_count: num("c_photos", 2),
      description_words: num("c_words", 60),
      has_video: Number($("c_video").value),
      updates_planned: num("c_updates", 1),
      org_followers: num("c_followers", 120),
      share_channels: num("c_channels", 1),
      age_months: num("c_age", 24),
      org_prior_campaigns: num("c_prior", 0),
      // Not on the form: held at typical synthetic values.
      launch_month: 12,
      state: "Selangor"
    };
  }

  function renderCoach() {
    var row = coachRow();
    var res = FC.campaignCoach(row, BUNDLE.campaign_success);
    $("c_prob").textContent = pct(res.base);
    $("c_prob").setAttribute("data-value", res.base.toFixed(6));
    $("c_meter").style.width = Math.max(0, Math.min(100, res.base * 100)) + "%";
    var band = res.base >= 0.7 ? "Good odds" : (res.base >= 0.45 ? "Could go either way" : "At risk");
    $("c_urgency").textContent = band + ": estimated chance this " + row.species.toLowerCase() +
      " campaign reaches " + myr(row.goal_myr).replace(".00", "") + " within 30 days.";
    $("c_tips").innerHTML = res.tips.map(function (t) {
      var cls = t.delta > 0.0005 ? "pos" : "neg";
      return "<li><span>" + esc(t.label) + "</span><span class=\"" + cls + "\">" + signed(t.delta) +
        " \u2192 " + pct(t.probability) + "</span></li>";
    }).join("");
    var applied = res.tips.filter(function (t) { return t.delta > 0 && t.changes.goal_myr === undefined; });
    $("c_combo").textContent = applied.length
      ? "Doing the " + applied.length + " helpful suggestion" + (applied.length > 1 ? "s" : "") +
        " together (goal unchanged) moves the estimate to " + pct(res.combined) + " (" + signed(res.combined - res.base) + ")."
      : "No suggestion improves this campaign's estimate right now.";
    $("c_combo").setAttribute("data-value", res.combined.toFixed(6));
  }
  COACH_IDS.forEach(function (id) {
    $(id).addEventListener("input", renderCoach);
    $(id).addEventListener("change", renderCoach);
  });

  /* ---------------- Donor match ---------------- */
  var PERSONAS = {
    new:      { prior: 0, gift: 0,   since: 999, visits: 1 },
    regular:  { prior: 5, gift: 30,  since: 14,  visits: 6 },
    lapsed:   { prior: 3, gift: 25,  since: 300, visits: 1 },
    generous: { prior: 9, gift: 100, since: 7,   visits: 8 }
  };

  /* Synthetic open campaigns used only to demonstrate matching. */
  var CAMPAIGNS = [
    { id: "kicap",  name: "Kicap's leg surgery",      species: "Cat", health: "Recovering",              urgency: 2, pct: 0.82, days_left: 3,  goal: 1200, raised: 984,  story: "recovering after surgery, 82% funded, 3 days left" },
    { id: "bruno",  name: "Bruno's food for 40 dogs", species: "Dog", health: "Healthy",                 urgency: 0, pct: 0.35, days_left: 24, goal: 900,  raised: 315,  story: "shelter food drive, 35% funded" },
    { id: "milo",   name: "Milo's chronic care",      species: "Cat", health: "Chronic / special needs", urgency: 3, pct: 0.58, days_left: 15, goal: 1500, raised: 870,  story: "long-term medication, 58% funded" },
    { id: "comel",  name: "Comel's spay day",         species: "Dog", health: "Healthy",                 urgency: 0, pct: 0.91, days_left: 6,  goal: 400,  raised: 364,  story: "community spay day, 91% funded" },
    { id: "luna",   name: "Luna's foster care",       species: "Cat", health: "Minor injury",            urgency: 1, pct: 0.20, days_left: 30, goal: 700,  raised: 140,  story: "foster supplies, 20% funded" }
  ];

  function applyPersona() {
    var p = PERSONAS[$("d_persona").value] || PERSONAS.new;
    $("d_prior").value = p.prior;
    $("d_gift").value = p.gift;
    $("d_sincelast").value = p.since;
    $("d_visits").value = p.visits;
  }

  function visitorBase() {
    var prior = num("d_prior", 0);
    var visits = num("d_visits", 1);
    return {
      prior_donations: prior,
      avg_prior_gift_myr: prior > 0 ? num("d_gift", 0) : 0,
      days_since_last_donation: prior > 0 ? num("d_sincelast", 999) : 999,
      visits_30d: visits,
      days_since_last_visit: visits > 0 ? Math.max(0, Math.round(30 / (visits + 1))) : 30,
      channel: $("d_channel").value,
      device: (window.innerWidth && window.innerWidth < 820) ? "mobile" : "desktop",
      hour_local: 20,
      returning_supporter: prior > 0 ? 1 : 0
    };
  }

  var lastDonor = null;

  function renderDonor() {
    var v = visitorBase();
    var pref = $("d_species").value;
    var scored = CAMPAIGNS.map(function (c) {
      var visitor = Object.assign({}, v, {
        species_match: (pref === "Either" || pref === c.species) ? 1 : 0,
        health_urgency: c.urgency,
        campaign_pct_funded: c.pct,
        days_left: c.days_left
      });
      var rec = FC.recommendAsk(visitor, BUNDLE.donor_conversion);
      return { c: c, visitor: visitor, rec: rec };
    }).sort(function (a, b) { return b.rec.best.expected_myr - a.rec.best.expected_myr; });

    var top = scored[0];
    lastDonor = top;
    $("d_match").innerHTML =
      "<p style=\"margin:0 0 4px\"><strong>" + esc(top.c.name) + "</strong> <span class=\"pill\">" + esc(top.c.species) + "</span></p>" +
      "<p class=\"small\" style=\"margin:0 0 8px\">" + esc(top.c.story) + ". Raised " + myr(top.c.raised).replace(".00", "") +
      " of " + myr(top.c.goal).replace(".00", "") + ".</p>" +
      "<table><thead><tr><th>Open campaign</th><th>Best ask</th><th>Expected gift</th></tr></thead><tbody>" +
      scored.map(function (s, i) {
        return "<tr" + (i === 0 ? " style=\"font-weight:600\"" : "") + "><td>" + esc(s.c.name) + "</td><td>MYR " + s.rec.best.ask +
          "</td><td>" + myr(s.rec.best.expected_myr) + "</td></tr>";
      }).join("") + "</tbody></table>";
    $("d_match").setAttribute("data-campaign", top.c.id);

    $("d_ask").textContent = "MYR " + top.rec.best.ask;
    $("d_ask").setAttribute("data-value", String(top.rec.best.ask));
    var maxE = Math.max.apply(null, top.rec.curve.map(function (x) { return x.expected_myr; })) || 1;
    $("d_bars").innerHTML = top.rec.curve.map(function (x) {
      var h = Math.max(2, Math.round(x.expected_myr / maxE * 100));
      return "<div class=\"" + (x.ask === top.rec.best.ask ? "best" : "") + "\" style=\"height:" + h + "%\" title=\"MYR " +
        x.ask + ": " + pct(x.p_donate) + " chance, expected " + myr(x.expected_myr) + "\"><span>MYR " + x.ask + "</span></div>";
    }).join("");
    $("d_curve_note").textContent = "Bars show expected gift (chance of giving \u00d7 ask) for each amount. At MYR " +
      top.rec.best.ask + " the model estimates a " + pct(top.rec.best.p_donate) + " chance of a gift, about " +
      myr(top.rec.best.expected_myr) + " expected per visit.";
    $("d_receipt").textContent = "";
  }

  $("d_persona").addEventListener("change", function () { applyPersona(); renderDonor(); });
  ["d_prior", "d_gift", "d_sincelast", "d_visits", "d_channel", "d_species"].forEach(function (id) {
    $(id).addEventListener("input", renderDonor);
    $(id).addEventListener("change", renderDonor);
  });
  $("d_give").addEventListener("click", function () {
    if (!lastDonor) return;
    $("d_receipt").textContent = "Simulated gift of MYR " + lastDonor.rec.best.ask + " to \u201c" + lastDonor.c.name +
      "\u201d recorded. No money moved; checkout is simulated for the demo.";
  });

  /* ---------------- Community circle ---------------- */
  var PROFILES = {
    human: { e_aph: 2, e_cv: 0.9, e_age: 200, e_sess: 140, e_dev: 1, e_ip: 1, e_night: 0.15, e_ent: 0.65, e_ver: "1", e_scr: 0.35 },
    bot:   { e_aph: 28, e_cv: 0.12, e_age: 3, e_sess: 6, e_dev: 6, e_ip: 9, e_night: 0.55, e_ent: 0.12, e_ver: "0", e_scr: 0.03 }
  };
  var EVENT_IDS = ["e_aph", "e_cv", "e_age", "e_sess", "e_dev", "e_ip", "e_night", "e_ent", "e_ver", "e_scr"];
  var POOL_START = 50, PAW_VALUE = 0.5, DAILY_CAP = 5;
  var circle = { streak: 0, paws: 0, creditedToday: 0, pool: POOL_START };

  function applyProfile() {
    var p = PROFILES[$("e_profile").value];
    if (!p) return;
    Object.keys(p).forEach(function (id) { $(id).value = p[id]; });
  }

  function eventRow() {
    return {
      actions_per_hour: num("e_aph", 2),
      interval_cv: num("e_cv", 0.9),
      account_age_days: num("e_age", 200),
      session_seconds: num("e_sess", 140),
      device_accounts: num("e_dev", 1),
      ip_accounts_24h: num("e_ip", 1),
      night_share: num("e_night", 0.15),
      action_entropy: num("e_ent", 0.65),
      verified_contact: Number($("e_ver").value),
      share_click_ratio: num("e_scr", 0.35)
    };
  }

  function renderCircleKpis() {
    $("k_streak").textContent = circle.streak + (circle.streak === 1 ? " day" : " days");
    $("k_paws").textContent = String(circle.paws);
    $("k_funds").textContent = myr(circle.paws * PAW_VALUE);
    $("e_pool").textContent = myr(circle.pool);
  }

  function previewScore() {
    var r = FC.verifyAction(eventRow(), BUNDLE.bot_filter);
    $("e_result").innerHTML = "Live bot score for these inputs: <strong id=\"e_score\">" + pct(r.p_bot) +
      "</strong> \u2192 would be <span class=\"pill" + (r.decision === "credited" ? "" : " warn") + "\">" + r.decision +
      "</span>. Press \u201cDo action\u201d to record it.";
    $("e_result").setAttribute("data-score", r.p_bot.toFixed(6));
    $("e_result").setAttribute("data-decision", r.decision);
  }

  function doAction() {
    var r = FC.verifyAction(eventRow(), BUNDLE.bot_filter);
    var action = $("e_action").value;
    var decision = r.decision;
    var note;
    if (decision === "credited" && circle.creditedToday >= DAILY_CAP) {
      decision = "capped";
      note = "Verified, but today's " + DAILY_CAP + "-paw cap is reached, so no extra sponsor funds unlock.";
    } else if (decision === "credited") {
      circle.creditedToday += 1;
      circle.paws += 1;
      circle.streak += 1;
      circle.pool = Math.max(0, circle.pool - PAW_VALUE);
      note = "Credited: +1 verified paw (" + myr(PAW_VALUE) + " from the sponsor pool).";
    } else if (decision === "review") {
      note = "Held for review: looks unusual, so it earns no paw until a person checks it.";
    } else {
      note = "Blocked: looks automated, so it earns nothing and unlocks no sponsor money.";
    }
    $("e_result").innerHTML = "<strong>" + esc(action) + "</strong>: bot score <strong id=\"e_score\">" + pct(r.p_bot) +
      "</strong>. " + esc(note);
    $("e_result").setAttribute("data-score", r.p_bot.toFixed(6));
    $("e_result").setAttribute("data-decision", decision);
    var tr = document.createElement("tr");
    tr.innerHTML = "<td>" + esc(action) + "</td><td>" + pct(r.p_bot) + "</td><td>" + esc(decision) + "</td>";
    $("e_log").insertBefore(tr, $("e_log").firstChild);
    renderCircleKpis();
  }

  $("e_profile").addEventListener("change", function () { applyProfile(); previewScore(); });
  EVENT_IDS.forEach(function (id) {
    ["input", "change"].forEach(function (ev) {
      $(id).addEventListener(ev, function () { $("e_profile").value = "custom"; previewScore(); });
    });
  });
  $("e_do").addEventListener("click", doAction);
  $("e_reset").addEventListener("click", function () {
    circle = { streak: 0, paws: 0, creditedToday: 0, pool: POOL_START };
    $("e_log").innerHTML = "";
    renderCircleKpis();
    previewScore();
  });

  /* ---------------- Premium story card ---------------- */
  var STYLES = {
    "Sunrise":   "linear-gradient(160deg, #fff1d6, #ffd9c2)",
    "Garden":    "linear-gradient(160deg, #e6f4e8, #f7fbef)",
    "Night sky": "linear-gradient(160deg, #1f2440, #3b3f6b)"
  };
  var MILESTONES = ["Joined the shelter", "First vet check", "Surgery funded by supporters", "Recovering in foster care", "Ready for adoption"];

  function fillAnimals() {
    $("p_animal").innerHTML = CAMPAIGNS.map(function (c) {
      return "<option value=\"" + c.id + "\">" + esc(c.name) + "</option>";
    }).join("");
  }

  function renderCard() {
    var supporter = $("p_supporter").value.trim() || "A kind supporter";
    var pet = $("p_pet").value.trim();
    var c = CAMPAIGNS.filter(function (x) { return x.id === $("p_animal").value; })[0] || CAMPAIGNS[0];
    var style = $("p_style").value;
    var night = style === "Night sky";
    var reached = Math.min(MILESTONES.length, 1 + Math.floor(c.pct * MILESTONES.length));
    var card = $("p_card");
    card.style.background = STYLES[style] || STYLES.Sunrise;
    card.style.color = night ? "#f4f1ff" : "";
    card.innerHTML =
      "<p class=\"small\" style=\"margin:0" + (night ? ";color:#cfd0ea" : "") + "\">Supporter Story Card \u00b7 " + esc(style) + "</p>" +
      "<div class=\"name\">" + esc(c.name) + "</div>" +
      "<p style=\"margin:4px 0 10px\">Followed by <strong>" + esc(supporter) + "</strong>" +
      (pet ? " and " + esc(pet) : "") + "</p>" +
      "<div class=\"meter\" aria-hidden=\"true\"><div style=\"width:" + Math.round(c.pct * 100) + "%\"></div></div>" +
      "<p class=\"small\"" + (night ? " style=\"color:#cfd0ea\"" : "") + ">" + Math.round(c.pct * 100) + "% funded \u00b7 " +
      myr(c.raised).replace(".00", "") + " of " + myr(c.goal).replace(".00", "") + " \u00b7 " + c.days_left + " days left</p>" +
      "<ol style=\"margin:8px 0 0;padding-left:20px;font-size:14px\">" +
      MILESTONES.map(function (m, i) {
        return "<li" + (i < reached ? "" : " style=\"opacity:.45\"") + ">" + esc(m) + (i < reached ? " \u2713" : "") + "</li>";
      }).join("") + "</ol>" +
      "<p class=\"small\" style=\"margin-top:10px" + (night ? ";color:#cfd0ea" : "") + "\">Synthetic animal and progress, for demonstration.</p>";
    card.setAttribute("data-animal", c.id);
    card.setAttribute("data-style", style);
  }
  $("p_preview").addEventListener("click", function () { renderCard(); $("p_receipt").textContent = ""; });
  ["p_supporter", "p_pet", "p_animal", "p_style"].forEach(function (id) {
    $(id).addEventListener("input", function () { if ($("p_card").getAttribute("data-animal")) renderCard(); });
    $(id).addEventListener("change", function () { if ($("p_card").getAttribute("data-animal")) renderCard(); });
  });
  $("p_buy").addEventListener("click", function () {
    renderCard();
    var supporter = $("p_supporter").value.trim() || "A kind supporter";
    var c = CAMPAIGNS.filter(function (x) { return x.id === $("p_animal").value; })[0] || CAMPAIGNS[0];
    $("p_receipt").textContent = "Simulated purchase: MYR 6.00 from " + supporter + " goes to \u201c" + c.name +
      "\u201d. Nothing was charged.";
  });

  /* ---------------- Cost & trust ---------------- */
  function renderCost() {
    var bytes = new Blob([JSON.stringify(BUNDLE)]).size;
    var names = {
      adoption_priority: ["Listing priority (real adoption data)", "Real official PetFinder.my adoption data"],
      photo_appeal: ["Photo appeal (real Pawpularity data)", "Real official PetFinder.my Pawpularity data"],
      campaign_success: ["Campaign success (coach)", "Synthetic benchmark"],
      donor_conversion: ["Donor conversion (donor match)", "Synthetic benchmark"],
      bot_filter: ["Bot filter (community circle)", "Synthetic benchmark"]
    };
    var keys = Object.keys(names).filter(function (k) { return !!BUNDLE[k]; });
    $("cost_size").textContent = (bytes / 1024).toFixed(1) + " KB of JSON (" + keys.length + " models), scored locally";
    var tb = $("cost_metrics").querySelector("tbody");
    tb.innerHTML = keys.map(function (k) {
      var b = BUNDLE[k];
      return "<tr><td>" + names[k][0] + "</td><td>" + names[k][1] + "</td><td>" + esc(b.model_type.replace(/_/g, " ")) + "</td><td>" +
        b.holdout.roc_auc.toFixed(3) + "</td><td>" + b.holdout.brier.toFixed(3) + "</td></tr>";
    }).join("");
    renderAdoption();
  }

  /* ---------------- Listing priority (REAL official PetFinder.my adoption data) ---------------- */
  var ADOPT_IDS = ["a_species", "a_age", "a_photos", "a_fee", "a_mixed", "a_ster"];
  function adoptionRow() {
    var m = BUNDLE.adoption_priority.prep.medians;
    var type = $("a_species").value;
    var mixed = $("a_mixed").value === "1";
    var age = num("a_age", 3), fee = num("a_fee", 0), photos = num("a_photos", 3);
    return {
      Age: age, log_age: Math.log1p(age), Quantity: m.Quantity, Fee: fee, fee_free: fee === 0 ? 1 : 0,
      VideoAmt: m.VideoAmt, PhotoAmt: photos, desc_words: m.desc_words, desc_chars: m.desc_chars,
      has_name: m.has_name, has_video: m.has_video, has_second_breed: m.has_second_breed, n_colors: m.n_colors,
      sent_score: m.sent_score, sent_magnitude: m.sent_magnitude, sent_sentences: m.sent_sentences,
      has_sentiment: m.has_sentiment, meta_photos: photos, meta_top_label_score: m.meta_top_label_score,
      meta_second_label_score: m.meta_second_label_score, meta_label_count: m.meta_label_count,
      meta_crop_conf: m.meta_crop_conf, meta_brightness: m.meta_brightness,
      Type: type, Gender: "2", MaturitySize: "2", FurLength: "1", Vaccinated: "2", Dewormed: "1",
      Sterilized: $("a_ster").value, Health: "1", State: "41326", Color1: "1",
      Breed1: mixed ? "307" : (type === "2" ? "266" : "141")
    };
  }
  function renderAdoption() {
    if (!BUNDLE.adoption_priority || !$("a_prob")) return;
    var p = FC.predict(adoptionRow(), BUNDLE.adoption_priority);
    $("a_prob").textContent = pct(p);
    $("a_prob").setAttribute("data-value", p.toFixed(6));
    $("a_note").textContent = p >= 0.6 ? "High priority: this profile looks likely to wait. Give it extra story, photo and sharing help."
      : (p >= 0.4 ? "Medium priority: worth a check on photos and description." : "Lower priority: profiles like this were usually adopted within 30 days.");
  }
  ADOPT_IDS.forEach(function (id) {
    var el = $(id);
    if (!el) return;
    el.addEventListener("input", renderAdoption);
    el.addEventListener("change", renderAdoption);
  });

  /* ---------------- Boot ---------------- */
  function boot() {
    if (!FC || !BUNDLE) {
      document.querySelector(".banner").textContent = "Model files failed to load.";
      throw new Error("Fur Circle model or bundle missing");
    }
    fillAnimals();
    renderCoach();
    renderDonor();
    renderCircleKpis();
    previewScore();
    renderCost();
    window.FurCircleDemo = { showTab: showTab, renderCoach: renderCoach, renderDonor: renderDonor };
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
