#!/usr/bin/env node
/*
 * Node parity test: demo/model.js must reproduce the Python probabilities in
 * ml/artifacts/parity_vectors.json within 1e-6 for all 5 models (2 trained on real official PetFinder.my data, 3 on the synthetic benchmark).
 * Public fixture: 30 rows per model. Campaign, donor and bot rows come from the synthetic benchmark;
 * listing and photo rows are generated test inputs. No competition records are included.
 * Usage: node tests/test_parity.js
 */
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const FC = require(path.join(ROOT, "demo", "model.js"));
const bundle = JSON.parse(fs.readFileSync(path.join(ROOT, "ml", "artifacts", "model_bundle.json"), "utf8"));
const bundleJs = require(path.join(ROOT, "demo", "model_bundle.js"));
const localParity = path.join(ROOT, "ml", "artifacts", "parity_vectors.json");
const parityPath = fs.existsSync(localParity) ? localParity : path.join(__dirname, "public_parity_vectors.json");
const parity = JSON.parse(fs.readFileSync(parityPath, "utf8"));

const TOL = 1e-6;
const MODELS = ["adoption_priority", "photo_appeal", "campaign_success", "donor_conversion", "bot_filter"];
let failures = 0;
const report = { tolerance: TOL, models: {} };

// The browser bundle must be identical to the Python export.
const sameBundle = JSON.stringify(bundleJs) === JSON.stringify(bundle);
console.log("model_bundle.js identical to model_bundle.json:", sameBundle);
if (!sameBundle) failures++;

let overall = 0;
for (const name of MODELS) {
  const pv = parity[name];
  const b = bundle[name];
  if (!pv || !b) { console.log("MISSING model", name); failures++; continue; }
  if (pv.rows.length !== pv.python_proba.length) { console.log("length mismatch", name); failures++; }
  let maxDiff = 0, worst = -1, bad = 0;
  pv.rows.forEach((row, i) => {
    const js = FC.predict(row, b);
    const d = Math.abs(js - pv.python_proba[i]);
    if (!Number.isFinite(js)) bad++;
    if (d > maxDiff) { maxDiff = d; worst = i; }
    if (d > TOL) bad++;
  });
  overall = Math.max(overall, maxDiff);
  const ok = bad === 0;
  if (!ok) failures++;
  report.models[name] = { model_type: b.model_type, rows: pv.rows.length, max_abs_diff: maxDiff, worst_row: worst, failures: bad, pass: ok };
  console.log(`${name} (${b.model_type}): ${pv.rows.length} rows, max |JS - Python| = ${maxDiff.toExponential(3)}, failures = ${bad} -> ${ok ? "PASS" : "FAIL"}`);
}

// Sanity: helper functions used by the demo return finite values.
const coach = FC.campaignCoach(parity.campaign_success.rows[0], bundle.campaign_success);
const ask = FC.recommendAsk(parity.donor_conversion.rows[0], bundle.donor_conversion);
const bot = FC.verifyAction(parity.bot_filter.rows[0], bundle.bot_filter);
const helpersOk = Number.isFinite(coach.base) && coach.tips.length > 0 && Number.isFinite(ask.best.expected_myr) &&
  Number.isFinite(bot.p_bot) && ["credited", "review", "blocked"].includes(bot.decision);
console.log("demo helpers (campaignCoach, recommendAsk, verifyAction) finite:", helpersOk);
if (!helpersOk) failures++;

report.overall_max_abs_diff = overall;
report.pass = failures === 0;
fs.writeFileSync(path.join(__dirname, "parity_results.json"), JSON.stringify(report, null, 2) + "\n");
console.log(`OVERALL max abs diff = ${overall.toExponential(3)} (tolerance ${TOL}) -> ${failures === 0 ? "PASS" : "FAIL"}`);
process.exit(failures === 0 ? 0 : 1);
