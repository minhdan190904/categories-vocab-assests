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

if (!process.env.GEMINI_API_KEY) {
  throw new Error("Missing GEMINI_API_KEY in .env");
}

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
});

const CATEGORIES = [
  "Daily",
  "People",
  "Family",
  "Home",
  "Food",
  "Travel",
  "Transport",
  "Education",
  "Work",
  "Business",
  "Technology",
  "Science",
  "Nature",
  "Environment",
  "Health",
  "Sports",
  "Culture",
];

const SPECIAL_CATEGORY = "Grammar";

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

const CATEGORY_BATCH_JSON_SCHEMA = {
  type: "object",
  properties: {
    results: {
      type: "array",
      items: {
        type: "object",
        properties: {
          id: {
            type: "integer",
            description: "Same id from input.",
          },
          word: {
            type: "string",
            description: "Same word from input.",
          },
          category_index: {
            type: "integer",
            minimum: -1,
            maximum: CATEGORIES.length - 1,
            description: "Category index from -1 to 16.",
          },
          confidence: {
            type: "number",
            minimum: 0,
            maximum: 1,
            description: "Confidence score from 0 to 1.",
          },
        },
        required: ["id", "word", "category_index", "confidence"],
        additionalProperties: false,
      },
    },
  },
  required: ["results"],
  additionalProperties: false,
};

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
    level: entry.level || null,
    definitions,
    examples,
  };
}

function buildPrompt(compactEntries) {
  return `
You are classifying English vocabulary for an English learning app.

Your task:
Classify each word into exactly ONE category.

Categories:
-1: Grammar / function word / no useful topic category
${CATEGORIES.map((name, index) => `${index}: ${name}`).join("\n")}

Rules:
1. Return exactly one result for each input item.
2. Keep the same id and word.
3. category_index must be exactly one integer from -1 to ${CATEGORIES.length - 1}.
4. Use -1 for articles, determiners, pronouns, prepositions, conjunctions, auxiliary verbs, modal verbs, and other function words.
5. If a word could belong to multiple categories, choose the most common and useful learning context.
6. Daily is for common everyday content words, not grammar/function words.
7. Do not create new categories.
8. Return only valid JSON matching the provided schema.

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
- Culture: art, music, history, language, festival, society

Examples:
- "a" -> -1
- "the" -> -1
- "apple" -> 4
- "restaurant" -> 4
- "football" -> 15
- "computer" -> 10
- "doctor" -> 14
- "pollution" -> 13
- "painting" -> 16
- "student" -> 7
- "company" -> 9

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

  const validIds = new Set(batch.map((item) => item.id));

  for (const result of results) {
    if (!Number.isInteger(result.id)) {
      throw new Error(`Invalid result id: ${JSON.stringify(result)}`);
    }

    if (!validIds.has(result.id)) {
      throw new Error(`Gemini returned unknown id: ${result.id}`);
    }

    if (
      !Number.isInteger(result.category_index) ||
      result.category_index < -1 ||
      result.category_index > CATEGORIES.length - 1
    ) {
      throw new Error(`Invalid category_index for id=${result.id}`);
    }

    if (typeof result.confidence !== "number") {
      result.confidence = 0.7;
    }
  }

  return results;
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
      responseJsonSchema: CATEGORY_BATCH_JSON_SCHEMA,
    },
  });

  const text = normalizeGeminiText(response.text);

  if (!text) {
    throw new Error("Gemini returned empty response");
  }

  const parsed = JSON.parse(text);
  const results = Array.isArray(parsed) ? parsed : parsed.results;
  const actualCount = Array.isArray(results) ? results.length : 0;

  console.log(
    `[Gemini] Received ${actualCount} items (expected ${batch.length})`
  );

  if (actualCount !== batch.length) {
    console.warn(
      `[Gemini] Item count mismatch. expected=${batch.length}, actual=${actualCount}`
    );
  }

  return validateResults(results, batch);
}

async function classifyBatchWithRetry(batch, maxRetries = 5) {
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
        `Batch failed. Attempt ${attempt}/${maxRetries}. RateLimit=${quotaOrRateLimit}. Wait ${Math.round(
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

function chunkArray(array, size) {
  const chunks = [];

  for (let i = 0; i < array.length; i += size) {
    chunks.push(array.slice(i, i + size));
  }

  return chunks;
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
    version: 1,
    model: MODEL,
    batch_size: BATCH_SIZE,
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

  return state;
}

async function saveState(state) {
  state.updated_at = new Date().toISOString();
  await writeJson(path.join(OUTPUT_DIR, "classification_state.json"), state);
}

function rebuildBucketsFromState(allItems, state) {
  const buckets = createEmptyCategoryBuckets();

  for (const item of allItems) {
    const key = itemKey(item);
    const record = state.processed[key];

    if (!record) continue;

    const categoryName = getCategoryName(record.category_index);
    buckets[categoryName].push(item.entry);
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
  const totalProcessed = Object.keys(state.processed).length;

  await writeJson(path.join(OUTPUT_DIR, "category_map.json"), categoryMap);
  await writeJson(path.join(OUTPUT_DIR, "summary.json"), summary);
  await writeJson(
    path.join(OUTPUT_DIR, "failed_batches.json"),
    state.failed_batches
  );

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
    confidence:
      typeof result.confidence === "number" ? result.confidence : 0.7,
    source,
    processed_at: new Date().toISOString(),
  };
}

async function markRuleClassifications(allItems, state) {
  let count = 0;

  for (const item of allItems) {
    const key = itemKey(item);

    if (state.processed[key]) {
      continue;
    }

    const ruleResult = classifyByRule(item.entry);

    if (ruleResult) {
      markProcessed(
        state,
        item,
        {
          category_index: ruleResult.category_index,
          confidence: ruleResult.confidence,
        },
        "rule"
      );

      count++;
    }
  }

  return count;
}

function getRemainingAiItems(allItems, state) {
  const needAi = [];

  for (const item of allItems) {
    const key = itemKey(item);

    if (state.processed[key]) {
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

  await fs.mkdir(OUTPUT_DIR, { recursive: true });

  const allItems = await loadAllVocabulary();
  const state = await loadState();

  console.log(`\nTotal loaded words: ${allItems.length}`);
  console.log(`Already processed from state: ${Object.keys(state.processed).length}`);

  const ruleCount = await markRuleClassifications(allItems, state);

  if (ruleCount > 0) {
    console.log(`Rule classified now: ${ruleCount}`);

    await saveState(state);
    await saveBucketsSnapshot(allItems, state, {
      status: "after_rule_classification",
    });

    console.log("Saved JSON after rule classification");
  } else {
    await saveState(state);
    await saveBucketsSnapshot(allItems, state, {
      status: "startup_snapshot",
    });

    console.log("Startup JSON snapshot saved");
  }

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
      `Gemini batch ${batchNumber}/${totalBatches}, size=${batch.length}, processed=${Object.keys(state.processed).length}/${allItems.length}`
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
      console.error(`Batch stopped/failed: ${error.message}`);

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
      console.log("Change GEMINI_API_KEY in .env or wait for quota reset.");
      console.log("Then run again: npm run export:categories");
      console.log("The next run will skip already processed words.");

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
