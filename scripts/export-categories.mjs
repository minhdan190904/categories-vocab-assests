import fs from "node:fs/promises";
import path from "node:path";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const INPUT_DIR = path.resolve("data");
const OUTPUT_DIR = path.resolve("output/categories");

const MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash-lite";
const BATCH_SIZE = Number(process.env.BATCH_SIZE || 50);
const REQUEST_DELAY_MS = Number(process.env.REQUEST_DELAY_MS || 5000);
const MAX_RETRIES = Number(process.env.MAX_RETRIES || 5);

if (!process.env.GEMINI_API_KEY) {
  throw new Error("Missing GEMINI_API_KEY in .env");
}

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
});

const CATEGORIES = [
  "Daily",       // 0
  "People",      // 1
  "Family",      // 2
  "Home",        // 3
  "Food",        // 4
  "Travel",      // 5
  "Transport",   // 6
  "Education",   // 7
  "Work",        // 8
  "Business",    // 9
  "Technology",  // 10
  "Science",     // 11
  "Nature",      // 12
  "Environment", // 13
  "Health",      // 14
  "Sports",      // 15
  "Culture",     // 16
  "Society",     // 17
];

const LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"];

const SPECIAL_CATEGORY = "Uncategorized";

const INDEX_CATEGORY = Object.fromEntries(
  CATEGORIES.map((name, index) => [index, name])
);

const FUNCTION_WORD_POS = new Set([
  "indefinite article",
  "definite article",
  "article",
  "determiner",
  "preposition",
  "conjunction",
  "pronoun",
  "auxiliary verb",
  "modal verb",
]);

const FUNCTION_WORDS = new Set([
  "a",
  "an",
  "the",
  "of",
  "to",
  "in",
  "on",
  "at",
  "for",
  "from",
  "by",
  "with",
  "about",
  "into",
  "over",
  "under",
  "and",
  "or",
  "but",
  "if",
  "because",
  "although",
  "while",
  "when",
  "where",
  "who",
  "which",
  "that",
  "this",
  "these",
  "those",
  "i",
  "you",
  "he",
  "she",
  "it",
  "we",
  "they",
  "me",
  "him",
  "her",
  "us",
  "them",
  "my",
  "your",
  "his",
  "our",
  "their",
]);

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function safeFileName(name) {
  return `${name}.json`;
}

function trimText(value, maxLength = 220) {
  if (!value) return "";
  const text = String(value).replace(/\s+/g, " ").trim();
  return text.length > maxLength ? text.slice(0, maxLength) + "..." : text;
}

function getCategoryName(categoryIndex) {
  if (categoryIndex === -1) return SPECIAL_CATEGORY;
  return INDEX_CATEGORY[categoryIndex] || SPECIAL_CATEGORY;
}

function getSafeLevel(level) {
  return LEVELS.includes(level) ? level : "A1";
}

function itemKey(item) {
  return `${item.source_file}::${item.source_index}::${item.entry.word}`;
}

async function readJson(filePath, fallback = null) {
  try {
    const raw = await fs.readFile(filePath, "utf-8");
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

async function writeJson(filePath, data) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, JSON.stringify(data, null, 2), "utf-8");
}

function classifyByRule(entry) {
  const word = String(entry.word || "").toLowerCase().trim();
  const pos = String(entry.pos || "").toLowerCase().trim();

  if (FUNCTION_WORDS.has(word) || FUNCTION_WORD_POS.has(pos)) {
    return {
      category_index: -1,
      category_name: SPECIAL_CATEGORY,
      level: "A1",
      confidence: 0.99,
      source: "rule",
    };
  }

  return null;
}

function compactEntry(entry, id) {
  const senses = Array.isArray(entry.senses) ? entry.senses : [];

  const definitions = senses
    .slice(0, 4)
    .map((sense) => trimText(sense.definition, 220))
    .filter(Boolean);

  const examples = senses
    .flatMap((sense) => {
      const list = Array.isArray(sense.examples) ? sense.examples : [];
      return list.slice(0, 2).map((example) => trimText(example.x, 180));
    })
    .filter(Boolean)
    .slice(0, 6);

  return {
    id,
    word: entry.word || "",
    pos: entry.pos || "",
    current_level: entry.level || null,
    definitions,
    examples,
  };
}

function buildPrompt(compactEntries) {
  return `
You are classifying English vocabulary for an English learning app.

Return ONLY valid JSON. No markdown. No explanation.

Required JSON shape:
{
  "results": [
    {
      "id": 0,
      "word": "example",
      "category_index": 0,
      "level": "A1",
      "confidence": 0.9
    }
  ]
}

Your task:
Classify each word into exactly ONE category and estimate its CEFR level.

Categories:
-1: Uncategorized / grammar word / function word / no clear topic category
${CATEGORIES.map((name, index) => `${index}: ${name}`).join("\n")}

CEFR levels:
A1: very basic beginner words
A2: elementary everyday words
B1: intermediate common life, school, work words
B2: upper-intermediate abstract or specialized words
C1: advanced formal, academic, or specialized words
C2: very advanced, rare, highly specialized words

Rules:
1. Return exactly one result for each input item.
2. Keep the same id and word.
3. Do not skip any input item.
4. Do not duplicate ids.
5. The output results array must contain every input id exactly once.
6. Sort results by id in ascending order.
7. category_index must be exactly one integer from -1 to ${CATEGORIES.length - 1}.
8. level must be exactly one of: A1, A2, B1, B2, C1, C2.
9. confidence must be a number from 0 to 1.
10. Use -1 for articles, determiners, pronouns, prepositions, conjunctions, auxiliary verbs, modal verbs, function words, and words that do not clearly belong to any listed category.
11. Function words and very basic words are usually A1.
12. If a word could belong to multiple categories, choose the most common and useful learning context.
13. Daily is for common everyday content words, not grammar/function words.
14. Estimate level using the word, part of speech, definitions, and examples.
15. Do not create new categories.

Category guidance:
- Daily: common everyday actions, time, routines, general life words
- People: person, friend, human roles, social relationships
- Family: mother, father, child, parent, relative
- Home: house, room, furniture, objects at home
- Food: food, drink, cooking, restaurant, meal
- Travel: trip, hotel, tourist, journey
- Transport: car, bus, train, airport, road
- Education: school, student, exam, learn, study
- Work: job, office, task, career
- Business: money, company, market, customer, trade
- Technology: computer, phone, internet, software, media
- Science: experiment, research, energy, chemical, biology
- Nature: animal, plant, forest, weather, sea
- Environment: pollution, climate, recycle, waste, planet
- Health: doctor, body, illness, medicine, exercise
- Sports: football, game, match, coach, athlete
- Culture: art, music, history, language, festival
- Society: government, law, crime, policy, authority, public, community, social systems

Examples:
- "a" -> category_index=-1, level=A1
- "the" -> category_index=-1, level=A1
- "very" -> category_index=-1, level=A1
- "apple" -> category_index=4, level=A1
- "restaurant" -> category_index=4, level=A1
- "football" -> category_index=15, level=A1
- "computer" -> category_index=10, level=A1
- "doctor" -> category_index=14, level=A1
- "pollution" -> category_index=13, level=B1
- "painting" -> category_index=16, level=A2
- "student" -> category_index=7, level=A1
- "company" -> category_index=9, level=A2
- "authority" -> category_index=17, level=B2
- "government" -> category_index=17, level=B1
- "law" -> category_index=17, level=A2

Input:
${JSON.stringify(compactEntries, null, 2)}
`;
}

function normalizeGeminiText(text) {
  return String(text || "")
    .trim()
    .replace(/^```json/i, "")
    .replace(/^```/i, "")
    .replace(/```$/i, "")
    .trim();
}

function extractJsonText(text) {
  const normalized = normalizeGeminiText(text);

  if (normalized.startsWith("{") || normalized.startsWith("[")) {
    return normalized;
  }

  const firstObject = normalized.indexOf("{");
  const lastObject = normalized.lastIndexOf("}");

  if (firstObject !== -1 && lastObject !== -1 && lastObject > firstObject) {
    return normalized.slice(firstObject, lastObject + 1);
  }

  const firstArray = normalized.indexOf("[");
  const lastArray = normalized.lastIndexOf("]");

  if (firstArray !== -1 && lastArray !== -1 && lastArray > firstArray) {
    return normalized.slice(firstArray, lastArray + 1);
  }

  return normalized;
}

function parseRetryDelayMs(error) {
  const message = String(error?.message || error || "");

  const retryInfoMatch = message.match(/"retryDelay"\s*:\s*"(\d+)s"/);
  if (retryInfoMatch) {
    return Number(retryInfoMatch[1]) * 1000;
  }

  const pleaseRetryMatch = message.match(/Please retry in\s+([\d.]+)s/i);
  if (pleaseRetryMatch) {
    return Math.ceil(Number(pleaseRetryMatch[1]) * 1000);
  }

  return null;
}

function isQuotaOrRateLimitError(error) {
  const message = String(error?.message || error || "").toLowerCase();

  return (
    message.includes("429") ||
    message.includes("quota") ||
    message.includes("rate limit") ||
    message.includes("resource_exhausted")
  );
}

function isDailyFreeQuotaError(error) {
  const message = String(error?.message || error || "").toLowerCase();

  return (
    message.includes("generaterequestsperdayperprojectpermodel-freetier") ||
    message.includes("generate_content_free_tier_requests") ||
    message.includes("free_tier_requests")
  );
}

function validateResults(results, batch) {
  if (!Array.isArray(results)) {
    throw new Error("Gemini result is not an array");
  }

  if (results.length !== batch.length) {
    throw new Error(
      `Invalid result length. Expected ${batch.length}, got ${results.length}`
    );
  }

  const expectedIds = new Set(batch.map((item) => item.id));
  const seenIds = new Set();

  for (const result of results) {
    if (!Number.isInteger(result.id)) {
      throw new Error(`Invalid result id: ${JSON.stringify(result)}`);
    }

    if (!expectedIds.has(result.id)) {
      throw new Error(`Gemini returned unknown id: ${result.id}`);
    }

    if (seenIds.has(result.id)) {
      throw new Error(`Gemini returned duplicate id: ${result.id}`);
    }

    seenIds.add(result.id);

    if (
      !Number.isInteger(result.category_index) ||
      result.category_index < -1 ||
      result.category_index > CATEGORIES.length - 1
    ) {
      throw new Error(`Invalid category_index for id=${result.id}`);
    }

    if (!LEVELS.includes(result.level)) {
      throw new Error(
        `Invalid level for id=${result.id}, word=${result.word}: ${result.level}`
      );
    }

    if (typeof result.confidence !== "number") {
      result.confidence = 0.7;
    }

    if (result.confidence < 0) result.confidence = 0;
    if (result.confidence > 1) result.confidence = 1;
  }

  const missingIds = [...expectedIds].filter((id) => !seenIds.has(id));

  if (missingIds.length > 0) {
    const missingWords = batch
      .filter((item) => missingIds.includes(item.id))
      .map((item) => `${item.id}:${item.entry.word}`)
      .join(", ");

    throw new Error(`Gemini missing result(s): ${missingWords}`);
  }

  return results.sort((a, b) => a.id - b.id);
}

async function classifyBatchWithGemini(batch) {
  const compactEntries = batch.map((item) => compactEntry(item.entry, item.id));
  const prompt = buildPrompt(compactEntries);

  const response = await ai.models.generateContent({
    model: MODEL,
    contents: prompt,
    config: {
      temperature: 0,
      responseMimeType: "application/json",
    },
  });

  const text = extractJsonText(response.text);

  if (!text) {
    throw new Error("Gemini returned empty response");
  }

  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw new Error(`Invalid JSON from Gemini: ${error.message}`);
  }

  const results = Array.isArray(parsed) ? parsed : parsed.results;
  const actualCount = Array.isArray(results) ? results.length : 0;

  console.log(`[Gemini] Received ${actualCount} items (expected ${batch.length})`);

  return validateResults(results, batch);
}

async function classifyBatchWithRetry(batch, maxRetries = MAX_RETRIES) {
  let lastError;

  for (let attempt = 1; attempt <= maxRetries; attempt++) {
    try {
      return await classifyBatchWithGemini(batch);
    } catch (error) {
      lastError = error;

      const quotaOrRateLimit = isQuotaOrRateLimitError(error);
      const dailyQuota = isDailyFreeQuotaError(error);
      const retryDelayMs = parseRetryDelayMs(error);

      if (dailyQuota) {
        const err = new Error(
          "DAILY_FREE_QUOTA_EXCEEDED: Free tier daily quota is exhausted. Progress has been saved. Change GEMINI_API_KEY or wait for quota reset, then run again."
        );
        err.cause = error;
        throw err;
      }

      const waitMs = quotaOrRateLimit
        ? retryDelayMs || Math.min(60_000 * attempt, 10 * 60_000)
        : 3000 * attempt;

      console.warn(
        `Batch invalid/failed. Retrying SAME batch. Attempt ${attempt}/${maxRetries}. RateLimit=${quotaOrRateLimit}. Wait ${Math.round(
          waitMs / 1000
        )}s. Error: ${error.message}`
      );

      if (attempt < maxRetries) {
        await sleep(waitMs);
      }
    }
  }

  throw lastError;
}

async function loadAllVocabulary() {
  const allEntries = [];
  const letters = "abcdefghijklmnopqrstuvwxyz".split("");

  for (const letter of letters) {
    const filePath = path.join(INPUT_DIR, `${letter}.json`);

    try {
      await fs.access(filePath);
      const entries = await readJson(filePath, []);

      if (!Array.isArray(entries)) {
        console.warn(`Skip ${letter}.json: file is not an array`);
        continue;
      }

      for (let sourceIndex = 0; sourceIndex < entries.length; sourceIndex++) {
        allEntries.push({
          source_file: `${letter}.json`,
          source_index: sourceIndex,
          entry: entries[sourceIndex],
        });
      }

      console.log(`Loaded ${letter}.json: ${entries.length} words`);
    } catch {
      console.warn(`Skip missing file: ${letter}.json`);
    }
  }

  return allEntries;
}

function createEmptyCategoryBuckets() {
  const buckets = {
    [SPECIAL_CATEGORY]: [],
  };

  for (const category of CATEGORIES) {
    buckets[category] = [];
  }

  return buckets;
}

function createEmptyState() {
  return {
    version: 4,
    model: MODEL,
    batch_size: BATCH_SIZE,
    categories: CATEGORIES,
    special_category: SPECIAL_CATEGORY,
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    processed: {},
    failed_batches: [],
  };
}

async function loadState() {
  const statePath = path.join(OUTPUT_DIR, "classification_state.json");
  const state = await readJson(statePath, null);

  if (!state || typeof state !== "object") {
    return createEmptyState();
  }

  if (!state.processed || typeof state.processed !== "object") {
    state.processed = {};
  }

  if (!Array.isArray(state.failed_batches)) {
    state.failed_batches = [];
  }

  state.version = 4;
  state.model = MODEL;
  state.batch_size = BATCH_SIZE;
  state.categories = CATEGORIES;
  state.special_category = SPECIAL_CATEGORY;

  return state;
}

async function saveState(state) {
  state.updated_at = new Date().toISOString();
  await writeJson(path.join(OUTPUT_DIR, "classification_state.json"), state);
}

function isProcessedComplete(record) {
  return (
    record &&
    Number.isInteger(record.category_index) &&
    record.category_index >= -1 &&
    record.category_index <= CATEGORIES.length - 1 &&
    LEVELS.includes(record.level)
  );
}

function entryWithLevel(entry, level) {
  const { word, level: oldLevel, ...rest } = entry;

  return {
    word: word || "",
    level: getSafeLevel(level || oldLevel),
    ...rest,
  };
}

function rebuildBucketsFromState(allItems, state) {
  const buckets = createEmptyCategoryBuckets();

  for (const item of allItems) {
    const key = itemKey(item);
    const record = state.processed[key];

    if (!isProcessedComplete(record)) continue;

    const categoryName = getCategoryName(record.category_index);
    buckets[categoryName].push(entryWithLevel(item.entry, record.level));
  }

  return buckets;
}

async function saveBucketsSnapshot(allItems, state, batchInfo = null) {
  const buckets = rebuildBucketsFromState(allItems, state);
  const categoryMap = {};
  const summary = [];

  for (const [categoryName, entries] of Object.entries(buckets)) {
    await writeJson(path.join(OUTPUT_DIR, safeFileName(categoryName)), entries);

    categoryMap[categoryName] = entries.map((entry) => entry.word);

    summary.push({
      category: categoryName,
      count: entries.length,
      file: safeFileName(categoryName),
    });
  }

  const totalWords = allItems.length;
  const totalProcessed = Object.values(state.processed).filter(isProcessedComplete).length;

  await writeJson(path.join(OUTPUT_DIR, "category_map.json"), categoryMap);
  await writeJson(path.join(OUTPUT_DIR, "summary.json"), summary);
  await writeJson(path.join(OUTPUT_DIR, "failed_batches.json"), state.failed_batches);

  await writeJson(path.join(OUTPUT_DIR, "progress.json"), {
    model: MODEL,
    batch_size: BATCH_SIZE,
    total_words: totalWords,
    total_processed: totalProcessed,
    total_remaining: totalWords - totalProcessed,
    percent:
      totalWords === 0
        ? 100
        : Number(((totalProcessed / totalWords) * 100).toFixed(2)),
    batch: batchInfo,
    updated_at: new Date().toISOString(),
    summary,
  });
}

function markProcessed(state, item, result, source) {
  const key = itemKey(item);

  state.processed[key] = {
    source_file: item.source_file,
    source_index: item.source_index,
    word: item.entry.word || "",
    category_index: result.category_index,
    category_name: getCategoryName(result.category_index),
    level: getSafeLevel(result.level),
    confidence: typeof result.confidence === "number" ? result.confidence : 0.7,
    source,
    processed_at: new Date().toISOString(),
  };
}

async function markRuleClassifications(allItems, state) {
  let count = 0;

  for (const item of allItems) {
    const key = itemKey(item);

    if (isProcessedComplete(state.processed[key])) {
      continue;
    }

    const ruleResult = classifyByRule(item.entry);

    if (ruleResult) {
      markProcessed(state, item, ruleResult, "rule");
      count++;
    }
  }

  return count;
}

function getRemainingAiItems(allItems, state) {
  const needAi = [];

  for (const item of allItems) {
    const key = itemKey(item);

    if (isProcessedComplete(state.processed[key])) {
      continue;
    }

    const ruleResult = classifyByRule(item.entry);

    if (ruleResult) {
      continue;
    }

    needAi.push(item);
  }

  return needAi;
}

async function appendFailedBatch(state, batch, error, batchNumber, totalBatches) {
  state.failed_batches.push({
    batch_number: batchNumber,
    total_batches: totalBatches,
    failed_at: new Date().toISOString(),
    error: String(error?.message || error),
    words: batch.map((item) => ({
      key: itemKey(item),
      source_file: item.source_file,
      source_index: item.source_index,
      word: item.entry.word,
    })),
  });
}

async function main() {
  console.log("SCRIPT STARTED");
  console.log("Input:", INPUT_DIR);
  console.log("Output:", OUTPUT_DIR);
  console.log("Model:", MODEL);
  console.log("Batch size:", BATCH_SIZE);
  console.log("Max retries:", MAX_RETRIES);

  await fs.mkdir(OUTPUT_DIR, { recursive: true });

  const allItems = await loadAllVocabulary();
  const state = await loadState();

  const completeCount = Object.values(state.processed).filter(isProcessedComplete).length;

  console.log(`\nTotal loaded words: ${allItems.length}`);
  console.log(`Already complete from state: ${completeCount}`);
  console.log("Old records without level will be reprocessed automatically.");

  const ruleCount = await markRuleClassifications(allItems, state);

  if (ruleCount > 0) {
    console.log(`Rule classified now: ${ruleCount}`);
  }

  await saveState(state);
  await saveBucketsSnapshot(allItems, state, {
    status: "startup_or_after_rule_classification",
  });

  console.log("Saved JSON snapshot before Gemini batches");

  let remainingItems = getRemainingAiItems(allItems, state);
  let totalBatches = Math.ceil(remainingItems.length / BATCH_SIZE);
  let completedAiBatchesThisRun = 0;

  console.log(`Need Gemini remaining: ${remainingItems.length}`);
  console.log(`Total Gemini batches remaining: ${totalBatches}`);

  while (remainingItems.length > 0) {
    const batchNumber = completedAiBatchesThisRun + 1;
    const rawBatch = remainingItems.slice(0, BATCH_SIZE);

    const batch = rawBatch.map((item, index) => ({
      id: index,
      ...item,
    }));

    console.log(
      `Gemini batch ${batchNumber}/${totalBatches}, size=${batch.length}, complete=${Object.values(
        state.processed
      ).filter(isProcessedComplete).length}/${allItems.length}`
    );

    try {
      const results = await classifyBatchWithRetry(batch);
      const resultMap = new Map(results.map((result) => [result.id, result]));

      for (const item of batch) {
        const result = resultMap.get(item.id);

        if (!result) {
          throw new Error(`Missing result for id=${item.id}, word=${item.entry.word}`);
        }

        markProcessed(state, item, result, "gemini");
      }

      completedAiBatchesThisRun++;

      await saveState(state);
      await saveBucketsSnapshot(allItems, state, {
        status: "batch_success",
        current_batch: batchNumber,
        total_batches: totalBatches,
        saved_after_batch: true,
      });

      console.log(`Saved JSON after batch ${batchNumber}/${totalBatches}`);

      remainingItems = getRemainingAiItems(allItems, state);
      totalBatches = Math.max(
        completedAiBatchesThisRun,
        completedAiBatchesThisRun + Math.ceil(remainingItems.length / BATCH_SIZE)
      );
    } catch (error) {
      console.error(`Batch stopped/failed after retries: ${error.message}`);

      await appendFailedBatch(state, batch, error, batchNumber, totalBatches);
      await saveState(state);
      await saveBucketsSnapshot(allItems, state, {
        status: "stopped_or_failed",
        current_batch: batchNumber,
        total_batches: totalBatches,
        saved_before_exit: true,
        error: error.message,
      });

      console.log("\nProgress saved safely.");
      console.log("This failed batch was NOT marked as processed.");
      console.log("Change GEMINI_API_KEY in .env or wait for quota reset.");
      console.log("Then run again: npm run export:categories");
      console.log("The next run will retry the failed / incomplete batch.");

      process.exit(1);
    }

    await sleep(REQUEST_DELAY_MS);
  }

  await saveState(state);
  await saveBucketsSnapshot(allItems, state, {
    status: "complete",
  });

  console.log("\nDone.");
  console.log(`Output folder: ${OUTPUT_DIR}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});