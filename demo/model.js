/*
 * Fur Circle - browser inference engine.
 * Reproduces ml/train_and_eval.py preprocessing + models exactly from model_bundle.json.
 * Runs fully client-side: no server, no paid API, no network call after the page loads.
 * Works in the browser (window.FurCircle) and in Node (module.exports) for parity tests.
 */
(function (root) {
  "use strict";

  function addDerived(row, bundle) {
    var r = Object.assign({}, row);
    if (bundle.derived_features && bundle.derived_features.log_ask !== undefined) {
      var la = Math.log(Number(r.ask_amount_myr) / 10.0);
      r.log_ask = la;
      r.log_ask_x_returning = la * Number(r.returning_supporter);
      r.log_ask_x_log_prior_gift = la * Math.log1p(Number(r.avg_prior_gift_myr));
    }
    return r;
  }

  function isMissing(v) {
    return v === null || v === undefined || v === "" || (typeof v === "number" && Number.isNaN(v));
  }

  function vectorize(row, bundle) {
    var r = addDerived(row, bundle);
    var prep = bundle.prep;
    var x = [];
    prep.numeric.forEach(function (c) {
      var v = isMissing(r[c]) ? NaN : Number(r[c]);
      if (Number.isNaN(v)) v = prep.medians[c];
      x.push(v);
    });
    prep.categorical.forEach(function (c) {
      var v = isMissing(r[c]) ? "missing" : String(r[c]);
      prep.levels[c].forEach(function (lv) { x.push(v === lv ? 1 : 0); });
    });
    return x;
  }

  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  function predictVec(x, bundle) {
    var m = bundle.model;
    if (bundle.model_type === "logistic_regression") {
      var z = m.intercept;
      for (var j = 0; j < x.length; j++) z += m.coef[j] * ((x[j] - m.mean[j]) / m.scale[j]);
      return sigmoid(z);
    }
    if (bundle.model_type === "numpy_gbdt_exportable") {
      var F = m.init;
      for (var t = 0; t < m.trees.length; t++) {
        var nodes = m.trees[t];
        var k = 0;
        while (nodes[k].v === undefined) {
          var nd = nodes[k];
          k = x[nd.f] <= nd.t ? nd.l : nd.r;
        }
        F += m.learning_rate * nodes[k].v;
      }
      return sigmoid(F);
    }
    throw new Error("unknown model type " + bundle.model_type);
  }

  function predict(row, bundle) { return predictVec(vectorize(row, bundle), bundle); }

  /* Campaign coach: try small, rescuer-controlled changes and rank them by the
   * model's change in P(reach goal). Model explanations, not causal proof. */
  function campaignCoach(row, bundle) {
    var base = predict(row, bundle);
    var goal = Number(row.goal_myr);
    var candidates = [];
    function add(label, changes) { candidates.push({ label: label, changes: changes }); }
    if (Number(row.photo_count) < 6) add("Add photos (up to 6)", { photo_count: Math.min(6, Number(row.photo_count) + 2) });
    if (!Number(row.has_video)) add("Add a short video", { has_video: 1 });
    if (Number(row.description_words) < 150) add("Tell more of the story (~180 words)", { description_words: 180 });
    if (Number(row.share_channels) < 4) add("Share on 2 more channels", { share_channels: Math.min(5, Number(row.share_channels) + 2) });
    if (Number(row.updates_planned) < 4) add("Plan 2 progress updates", { updates_planned: Number(row.updates_planned) + 2 });
    if (Number(row.duration_days) < 45) add("Run 15 days longer", { duration_days: Number(row.duration_days) + 15 });
    add("Lower the goal by 20%", { goal_myr: Math.max(50, Math.round(goal * 0.8 / 10) * 10) });
    var tips = candidates.map(function (c) {
      var p = predict(Object.assign({}, row, c.changes), bundle);
      return { label: c.label, changes: c.changes, probability: p, delta: p - base };
    }).sort(function (a, b) { return b.delta - a.delta; });
    // combined plan: apply all positive non-goal tips
    var combo = Object.assign({}, row);
    tips.forEach(function (t) { if (t.delta > 0 && t.changes.goal_myr === undefined) Object.assign(combo, t.changes); });
    return { base: base, tips: tips, combined: predict(combo, bundle), combined_row: combo };
  }

  var ASKS = [5, 10, 20, 30, 50, 100];

  /* Donor personalization: choose the suggested ask maximizing P(donate|ask) * ask. */
  function recommendAsk(visitor, bundle) {
    var curve = ASKS.map(function (a) {
      var p = predict(Object.assign({}, visitor, { ask_amount_myr: a }), bundle);
      return { ask: a, p_donate: p, expected_myr: p * a };
    });
    var best = curve.reduce(function (b, c) { return c.expected_myr > b.expected_myr ? c : b; }, curve[0]);
    return { curve: curve, best: best };
  }

  /* Community action verification: bot probability -> credit decision. */
  function verifyAction(ev, bundle, reviewThreshold, blockThreshold) {
    reviewThreshold = reviewThreshold === undefined ? 0.5 : reviewThreshold;
    blockThreshold = blockThreshold === undefined ? 0.85 : blockThreshold;
    var p = predict(ev, bundle);
    var decision = p >= blockThreshold ? "blocked" : (p >= reviewThreshold ? "review" : "credited");
    return { p_bot: p, decision: decision };
  }

  var api = { vectorize: vectorize, predict: predict, campaignCoach: campaignCoach,
              recommendAsk: recommendAsk, verifyAction: verifyAction, ASKS: ASKS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.FurCircle = api;
})(typeof window !== "undefined" ? window : globalThis);
