// Model risk assessment for ONE beat, on demand.
// Ported unchanged in behaviour from the previous App.jsx: the six /predict inputs are derived
// from that beat's observed records, anchored on the beat's most recent observed date.
import { getJson, postJson } from "./api";
import { normalizeBeat } from "./format";

const VIOLENT_TYPES = new Set([
  "HOMICIDE", "ASSAULT", "BATTERY", "ROBBERY", "CRIM SEXUAL ASSAULT", "KIDNAPPING",
  "ARSON", "INTIMIDATION", "STALKING", "OFFENSE INVOLVING CHILDREN",
]);

export async function buildPredictionInput(spot) {
  const beat = normalizeBeat(spot.beat);
  const data = await getJson("/chicago/crimes", { limit: 5000, beat });
  if (data.status !== "success" || !Array.isArray(data.records)) throw new Error("Invalid Chicago crime response.");

  const records = data.records;
  const stamps = records.map((r) => new Date(r.date)).filter((d) => !Number.isNaN(d.getTime()));
  if (!stamps.length) throw new Error("No valid crime dates were returned for this beat.");

  const latest = new Date(Math.max(...stamps.map((d) => d.getTime())));
  const sevenDaysAgo = new Date(latest);
  sevenDaysAgo.setDate(sevenDaysAgo.getDate() - 7);
  const thirtyDaysAgo = new Date(latest);
  thirtyDaysAgo.setDate(thirtyDaysAgo.getDate() - 30);

  const valid = (r) => !Number.isNaN(new Date(r.date).getTime());
  const sameDay = records.filter((r) => valid(r) && new Date(r.date).toDateString() === latest.toDateString());
  const sevenDay = records.filter((r) => valid(r) && new Date(r.date) >= sevenDaysAgo && new Date(r.date) <= latest);
  const thirtyDay = records.filter((r) => valid(r) && new Date(r.date) >= thirtyDaysAgo && new Date(r.date) <= latest);
  const violent = sameDay.filter((r) => VIOLENT_TYPES.has(String(r.primary_type || "").trim().toUpperCase())).length;

  return {
    input: {
      daily_crime_count: sameDay.length,
      violent_crime_count: violent,
      crime_count_7d: sevenDay.length,
      crime_count_30d: thirtyDay.length,
      latitude: spot.latitude,
      longitude: spot.longitude,
    },
    anchorDate: latest.toISOString(),
  };
}

export async function assessBeat(spot) {
  const { input, anchorDate } = await buildPredictionInput(spot);
  const result = await postJson("/predict", input);
  if (result.status !== "prediction_successful") throw new Error(result.message || "Prediction failed.");
  return { input, anchorDate, result, beat: normalizeBeat(spot.beat), at: new Date().toISOString() };
}
