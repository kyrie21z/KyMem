#!/usr/bin/env node
/**
 * Local-first BGE semantic recall daemon for KyMem.
 *
 * Loads a quantized local embedding model offline via @huggingface/transformers,
 * serves fast cosine/negative-sink retrieval over a Unix domain socket (NDJSON),
 * supports incremental cache reuse, non-blocking hot reload, atomic PID locking,
 * and automatic idle shutdown.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { performance } from "node:perf_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const HOME = os.homedir();

function envFirst(keys, fallback) {
  for (const key of keys) {
    const val = process.env[key];
    if (typeof val === "string" && val.trim().length > 0) {
      return val.trim();
    }
  }
  return fallback;
}

function expandPath(raw) {
  if (!raw) return raw;
  if (raw === "~") return HOME;
  if (raw.startsWith("~/") || raw.startsWith("~\\")) {
    return path.join(HOME, raw.slice(2));
  }
  return raw;
}

const XDG_DATA_HOME = expandPath(envFirst(["XDG_DATA_HOME"], path.join(HOME, ".local", "share")));
const XDG_CACHE_HOME = expandPath(envFirst(["XDG_CACHE_HOME"], path.join(HOME, ".cache")));

const KYMEM_HOME = expandPath(envFirst(["KYMEM_HOME"], path.join(XDG_DATA_HOME, "kymem")));
const WORKSPACE_DIR = expandPath(
  envFirst(["KYMEM_WORKSPACE", "BGE_RECALL_WORKSPACE_DIR"], path.join(KYMEM_HOME, "workspace")),
);
const CACHE_ROOT = expandPath(
  envFirst(["KYMEM_RECALL_CACHE_ROOT", "BGE_RECALL_CACHE_ROOT"], path.join(XDG_CACHE_HOME, "kymem", "recall")),
);
const HF_CACHE_DIR = expandPath(
  envFirst(["KYMEM_RECALL_HF_CACHE", "BGE_RECALL_HF_CACHE"], path.join(CACHE_ROOT, "hf-cache")),
);
const RUNTIME_DIR = expandPath(
  envFirst(["KYMEM_RECALL_RUNTIME_DIR", "BGE_RECALL_RUNTIME_DIR"], path.join(CACHE_ROOT, "runtime")),
);
const VECTORS_PATH = expandPath(
  envFirst(
    ["KYMEM_RECALL_INDEX", "KYMEM_RECALL_VECTORS_PATH", "BGE_RECALL_VECTORS_PATH"],
    path.join(KYMEM_HOME, "recall", "index.bin"),
  ),
);
const SOCKET_PATH = expandPath(
  envFirst(["KYMEM_RECALL_SOCKET", "BGE_RECALL_SOCKET"], path.join(KYMEM_HOME, "recall", "bge.sock")),
);
const LOCK_PATH = expandPath(
  envFirst(["KYMEM_RECALL_LOCK", "BGE_RECALL_LOCK"], `${SOCKET_PATH}.pid.lock`),
);
const LOG_PATH = expandPath(
  envFirst(
    ["KYMEM_RECALL_DAEMON_LOG_PATH", "BGE_RECALL_LOG_PATH", "KYMEM_RECALL_LOG_PATH"],
    path.join(path.dirname(SOCKET_PATH), "daemon.log"),
  ),
);
const LESSONS_INDEX = expandPath(
  envFirst(
    ["KYMEM_RECALL_LESSONS_INDEX", "BGE_RECALL_LESSONS_INDEX"],
    path.join(WORKSPACE_DIR, "lessons", "INDEX.md"),
  ),
);
const REFS_INDEX = expandPath(
  envFirst(
    ["KYMEM_RECALL_REFS_INDEX", "BGE_RECALL_REFS_INDEX"],
    path.join(WORKSPACE_DIR, "references", "INDEX.md"),
  ),
);
const TRIGGERS_PATH = expandPath(
  envFirst(
    ["KYMEM_RECALL_TRIGGERS_PATH", "BGE_RECALL_TRIGGERS_PATH"],
    path.join(WORKSPACE_DIR, "references", "recall-triggers.json"),
  ),
);

const IDLE_TTL_MS = Math.max(
  500,
  Number.parseInt(envFirst(["KYMEM_RECALL_IDLE_TTL_MS", "BGE_RECALL_IDLE_TTL_MS"], "300000"), 10) || 300000,
);
const STAT_CHECK_INTERVAL_MS = Math.max(
  50,
  Number.parseInt(
    envFirst(["KYMEM_RECALL_STAT_CHECK_INTERVAL_MS", "BGE_RECALL_STAT_CHECK_INTERVAL_MS"], "1500"),
    10,
  ) || 1500,
);

const MODEL_ID = envFirst(["KYMEM_RECALL_MODEL_ID"], "Xenova/bge-small-zh-v1.5");
const MODEL_DIM = Math.max(1, Number.parseInt(envFirst(["KYMEM_RECALL_MODEL_DIM"], "512"), 10) || 512);
const ENV_QUERY_PREFIX = process.env.KYMEM_RECALL_QUERY_PREFIX ?? "";
const ENV_SNIPPET_LABEL = process.env.KYMEM_RECALL_SNIPPET_LABEL ?? "";

const PROCESS_MARKERS = (() => {
  const raw = envFirst(["KYMEM_RECALL_PROCESS_MARKERS"], "");
  const defaults = [path.basename(__filename), "daemon.mjs", "bge_recall_daemon.mjs"];
  if (!raw) return defaults;
  return [...new Set([...raw.split(",").map((s) => s.trim()).filter(Boolean), ...defaults])];
})();

const VECTOR_SCHEMA_VERSION = 3;
const CLIENT_SOCKET_TIMEOUT_MS = 2000;
const MAX_LINE_BYTES = 64 * 1024;
const BUILD_CACHE_TIMEOUT_MS = 30_000;

const DEFAULT_THRESHOLDS = {
  min_score: 0.54,
  high_confidence_score: 0.60,
  sink_margin: 0.025,
  second_drop_max: 0.055,
  project_boost: 0.012,
  tag_boost: 0.045,
  top_k: 3,
};

const DEFAULT_GENERIC_TAGS = new Set([
  "general",
  "lesson",
  "lessons",
  "note",
  "notes",
  "doc",
  "docs",
  "guide",
  "rule",
  "rules",
  "ref",
  "reference",
  "workflow",
  "agent",
  "agents",
  "python",
  "linux",
  "git",
  "local",
  "project",
]);

const INDEX_LINE_RE =
  /^- \[([^\]]+)\]\(([^)]+)\) — (.+?)(?: `\[([^\]]*)\]`)?(?: \[local-only\])?$/;

function logLine(level, message, extra = null) {
  try {
    fs.mkdirSync(path.dirname(LOG_PATH), { recursive: true });
    const ts = new Date().toISOString();
    const suffix = extra ? ` ${JSON.stringify(extra)}` : "";
    fs.appendFileSync(LOG_PATH, `${ts} [${level}] pid=${process.pid} ${message}${suffix}\n`, "utf8");
  } catch {
    // Logging must never crash the daemon.
  }
}

function sha256Hex(text) {
  return crypto.createHash("sha256").update(text, "utf8").digest("hex");
}

function readTextSafe(filePath) {
  try {
    return fs.readFileSync(filePath, "utf8");
  } catch {
    return "";
  }
}

function statSignature(filePath) {
  try {
    const st = fs.statSync(filePath);
    return `${filePath}:${st.mtimeMs}:${st.size}`;
  } catch {
    return `${filePath}:missing`;
  }
}

function computeSourceStatKey() {
  return [statSignature(LESSONS_INDEX), statSignature(REFS_INDEX), statSignature(TRIGGERS_PATH)].join("|");
}

function stripFrontmatter(text) {
  const m = text.match(/^---\s*\r?\n[\s\S]*?\r?\n---\s*(?:\r?\n|$)/);
  return m ? text.slice(m[0].length) : text;
}

function extractFallbackSnippet(targetPath, kind, customHeadings = null) {
  const raw = readTextSafe(targetPath);
  if (!raw) return "";
  const body = stripFrontmatter(raw);
  const headingPatterns = Array.isArray(customHeadings) && customHeadings.length > 0
    ? customHeadings.map((h) => new RegExp(`^##\\s+${h.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}.*$`, "im"))
    : kind === "lesson"
      ? [/^##\s+Lesson.*$/im, /^##\s+Summary.*$/im]
      : [/^##\s+核心机制与结论.*$/im, /^##\s+触发场景.*$/im, /^##\s+Summary.*$/im, /^##\s+Overview.*$/im, /^##\s+1\..*$/im];

  let sectionText = "";
  for (const pat of headingPatterns) {
    const match = pat.exec(body);
    if (!match) continue;
    const after = body.slice(match.index + match[0].length);
    const nextH2 = after.search(/\r?\n##\s+/);
    const chunk = nextH2 >= 0 ? after.slice(0, nextH2) : after;
    const cleanedLines = chunk
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l && !l.startsWith(">") && !l.startsWith("#"));
    if (cleanedLines.length > 0) {
      sectionText = cleanedLines.join(" ");
      break;
    }
  }

  if (!sectionText) {
    sectionText = body
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l && !l.startsWith(">") && !l.startsWith("#"))
      .slice(0, 4)
      .join(" ");
  }
  const normalized = sectionText.replace(/\s+/g, " ").trim();
  return normalized.slice(0, 240);
}

function parseIndexFile(indexPath, kind, stopAtRetired) {
  const raw = readTextSafe(indexPath);
  if (!raw) return { raw: "", items: [] };
  const baseDir = path.dirname(indexPath);
  const keyPrefix = kind === "lesson" ? "lesson" : "card";
  const items = [];
  let section = "";

  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.startsWith("## ")) {
      const heading = line.slice(3).trim();
      if (stopAtRetired && heading.toLowerCase().startsWith("retired")) {
        break;
      }
      section = heading;
      continue;
    }
    const match = INDEX_LINE_RE.exec(line);
    if (!match) continue;
    const [, id, relTarget, title, rawTags] = match;
    const tags = (rawTags || "")
      .split(",")
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
    items.push({
      id: id.trim(),
      kind,
      key: `${keyPrefix}:${id.trim()}`,
      section,
      title: title.trim(),
      tags,
      target: path.resolve(baseDir, relTarget.trim()),
    });
  }
  return { raw, items };
}

function loadTriggersConfig() {
  const raw = readTextSafe(TRIGGERS_PATH);
  if (!raw) {
    return {
      raw: "",
      triggers: {},
      negative_sinks: [],
      thresholds: { ...DEFAULT_THRESHOLDS },
      query_prefix: ENV_QUERY_PREFIX,
      snippet_label: ENV_SNIPPET_LABEL,
      generic_tags: DEFAULT_GENERIC_TAGS,
      fallback_headings: null,
    };
  }
  try {
    const parsed = JSON.parse(raw);
    const thresholds = { ...DEFAULT_THRESHOLDS, ...(parsed.thresholds || {}) };
    const genericTags = Array.isArray(parsed.generic_tags)
      ? new Set(parsed.generic_tags.map((t) => String(t).toLowerCase()))
      : DEFAULT_GENERIC_TAGS;
    return {
      raw,
      triggers: parsed.triggers && typeof parsed.triggers === "object" ? parsed.triggers : {},
      negative_sinks: Array.isArray(parsed.negative_sinks) ? parsed.negative_sinks : [],
      thresholds,
      query_prefix: ENV_QUERY_PREFIX || (typeof parsed.query_prefix === "string" ? parsed.query_prefix : ""),
      snippet_label:
        ENV_SNIPPET_LABEL || (typeof parsed.snippet_label === "string" ? parsed.snippet_label : ""),
      generic_tags: genericTags,
      fallback_headings: parsed.fallback_headings || null,
    };
  } catch (err) {
    logLine("warn", "invalid triggers json", { error: String(err) });
    return {
      raw,
      triggers: {},
      negative_sinks: [],
      thresholds: { ...DEFAULT_THRESHOLDS },
      query_prefix: ENV_QUERY_PREFIX,
      snippet_label: ENV_SNIPPET_LABEL,
      generic_tags: DEFAULT_GENERIC_TAGS,
      fallback_headings: null,
    };
  }
}

function buildCorpus() {
  const lessons = parseIndexFile(LESSONS_INDEX, "lesson", true);
  const refs = parseIndexFile(REFS_INDEX, "ref", false);
  const triggersCfg = loadTriggersConfig();
  const snippetPrefix = triggersCfg.snippet_label ? `${triggersCfg.snippet_label}` : "";

  const allItems = [...lessons.items, ...refs.items];
  const fallbackFingerprints = [];
  const enrichedItems = allItems.map((item) => {
    const tagSuffix = item.tags.length > 0 ? ` [${item.tags.join(", ")}]` : "";
    const base = `${item.id} — ${item.title}${tagSuffix}`;
    const explicitTrigger = triggersCfg.triggers[item.id];
    let embedText = base;
    if (typeof explicitTrigger === "string" && explicitTrigger.trim()) {
      embedText = `${base}\n${explicitTrigger.trim()}`;
    } else {
      const customHeadings =
        triggersCfg.fallback_headings && triggersCfg.fallback_headings[item.kind]
          ? triggersCfg.fallback_headings[item.kind]
          : null;
      const snippet = extractFallbackSnippet(item.target, item.kind, customHeadings);
      if (snippet) {
        embedText = `${base}\n${snippetPrefix}${snippet}`;
        fallbackFingerprints.push(`fallback:${item.id}:${snippet}`);
      }
    }
    return {
      ...item,
      embedText,
      text_hash: sha256Hex(embedText),
    };
  });

  const sinks = triggersCfg.negative_sinks
    .filter((s) => s && typeof s.text === "string" && s.text.trim())
    .map((s, idx) => {
      const text = s.text.trim();
      return {
        id: String(s.id || `sink-${idx}`),
        text,
        text_hash: sha256Hex(text),
      };
    });

  const fpParts = [
    `v=${VECTOR_SCHEMA_VERSION}|model=${MODEL_ID}|pooling=mean|norm=1`,
    lessons.raw,
    refs.raw,
    triggersCfg.raw,
    ...fallbackFingerprints,
  ];
  const fingerprint = sha256Hex(fpParts.join("\n"));

  return {
    items: enrichedItems,
    sinks,
    fingerprint,
    triggersCfg,
  };
}

function encodeVecBase64(float32Arr) {
  const buf = Buffer.from(float32Arr.buffer, float32Arr.byteOffset, float32Arr.byteLength);
  return buf.toString("base64");
}

function decodeVecBase64(b64) {
  const buf = Buffer.from(b64, "base64");
  const out = new Float32Array(buf.byteLength / 4);
  new Uint8Array(out.buffer).set(buf);
  return out;
}

function loadPreviousVectorMap() {
  const map = new Map();
  try {
    const raw = JSON.parse(fs.readFileSync(VECTORS_PATH, "utf8"));
    if (
      raw.schema_version !== VECTOR_SCHEMA_VERSION ||
      raw.model_id !== MODEL_ID ||
      raw.dim !== MODEL_DIM
    ) {
      return map;
    }
    for (const entry of [...(raw.items || []), ...(raw.sinks || [])]) {
      if (entry && typeof entry.text_hash === "string" && typeof entry.vec_b64 === "string") {
        map.set(entry.text_hash, entry.vec_b64);
      }
    }
  } catch {
    // Missing or invalid cache triggers clean rebuild.
  }
  return map;
}

function loadCachedVectorsIfValid(expectedFingerprint) {
  try {
    const raw = JSON.parse(fs.readFileSync(VECTORS_PATH, "utf8"));
    if (
      raw.schema_version !== VECTOR_SCHEMA_VERSION ||
      raw.model_id !== MODEL_ID ||
      raw.dim !== MODEL_DIM
    ) {
      return null;
    }
    if (expectedFingerprint && raw.fingerprint !== expectedFingerprint) {
      return null;
    }
    return raw;
  } catch {
    return null;
  }
}

async function createExtractor() {
  const transformersEntry = path.join(
    RUNTIME_DIR,
    "node_modules",
    "@huggingface",
    "transformers",
    "dist",
    "transformers.node.mjs",
  );
  if (!fs.existsSync(transformersEntry)) {
    throw new Error(`Transformers runtime not found at ${transformersEntry}`);
  }
  const mod = await import(pathToFileURL(transformersEntry).href);
  if (mod.env) {
    mod.env.cacheDir = HF_CACHE_DIR;
    mod.env.allowLocalModels = true;
    mod.env.allowRemoteModels = false;
  }
  return mod.pipeline("feature-extraction", MODEL_ID, {
    local_files_only: true,
    dtype: "q8",
    device: "cpu",
    session_options: {
      intraOpNumThreads: 2,
      interOpNumThreads: 1,
    },
  });
}

async function embedOne(extractor, text) {
  const out = await extractor(text, { pooling: "mean", normalize: true });
  const data = out && out.data ? out.data : out;
  if (data instanceof Float32Array) {
    return data;
  }
  return Float32Array.from(data);
}

async function buildCacheOffline() {
  const corpus = buildCorpus();
  const existing = loadCachedVectorsIfValid(corpus.fingerprint);
  if (existing) {
    logLine("info", "cache already up to date", { fingerprint: corpus.fingerprint.slice(0, 12) });
    return existing;
  }

  const prevVecs = loadPreviousVectorMap();
  let extractor = null;
  async function getVecB64(textHash, text) {
    const reused = prevVecs.get(textHash);
    if (reused) return reused;
    if (!extractor) {
      extractor = await createExtractor();
    }
    const vec = await embedOne(extractor, text);
    return encodeVecBase64(vec);
  }

  const itemsOut = [];
  for (const item of corpus.items) {
    const vec_b64 = await getVecB64(item.text_hash, item.embedText);
    itemsOut.push({
      id: item.id,
      kind: item.kind,
      key: item.key,
      section: item.section,
      title: item.title,
      tags: item.tags,
      target: item.target,
      text_hash: item.text_hash,
      vec_b64,
    });
  }

  const sinksOut = [];
  for (const sink of corpus.sinks) {
    const vec_b64 = await getVecB64(sink.text_hash, sink.text);
    sinksOut.push({
      id: sink.id,
      text_hash: sink.text_hash,
      vec_b64,
    });
  }

  const payload = {
    schema_version: VECTOR_SCHEMA_VERSION,
    model_id: MODEL_ID,
    dtype: "q8",
    pooling: "mean",
    normalize: true,
    dim: MODEL_DIM,
    fingerprint: corpus.fingerprint,
    built_at: new Date().toISOString(),
    items: itemsOut,
    sinks: sinksOut,
  };

  fs.mkdirSync(path.dirname(VECTORS_PATH), { recursive: true });
  const tmpPath = `${VECTORS_PATH}.tmp.${process.pid}`;
  fs.writeFileSync(tmpPath, JSON.stringify(payload), "utf8");
  fs.renameSync(tmpPath, VECTORS_PATH);
  logLine("info", "built vector cache", {
    items: itemsOut.length,
    sinks: sinksOut.length,
    fingerprint: corpus.fingerprint.slice(0, 12),
  });
  return payload;
}

function buildSearchTable(cachePayload, triggersCfg) {
  const items = cachePayload.items || [];
  const sinks = cachePayload.sinks || [];
  const dim = cachePayload.dim || MODEL_DIM;

  const itemTable = new Float32Array(items.length * dim);
  for (let i = 0; i < items.length; i += 1) {
    const vec = decodeVecBase64(items[i].vec_b64);
    itemTable.set(vec.subarray(0, dim), i * dim);
  }

  const sinkTable = new Float32Array(sinks.length * dim);
  for (let i = 0; i < sinks.length; i += 1) {
    const vec = decodeVecBase64(sinks[i].vec_b64);
    sinkTable.set(vec.subarray(0, dim), i * dim);
  }

  return {
    fingerprint: cachePayload.fingerprint || "",
    dim,
    items,
    sinks,
    itemTable,
    sinkTable,
    triggersCfg,
  };
}

function dotRow(table, rowIdx, queryVec, dim) {
  let acc = 0;
  const offset = rowIdx * dim;
  for (let i = 0; i < dim; i += 1) {
    acc += table[offset + i] * queryVec[i];
  }
  return acc;
}

function extractAsciiTokens(text) {
  const matches = text.toLowerCase().match(/[a-z0-9][a-z0-9_-]*/g);
  return new Set(matches || []);
}

function isDaemonPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
  } catch {
    return false;
  }
  try {
    const cmdline = fs.readFileSync(`/proc/${pid}/cmdline`, "utf8").replace(/\0/g, " ");
    return PROCESS_MARKERS.some((marker) => cmdline.includes(marker));
  } catch {
    return true;
  }
}

function readLockPid() {
  try {
    const raw = fs.readFileSync(LOCK_PATH, "utf8").trim();
    const pid = Number.parseInt(raw, 10);
    return Number.isInteger(pid) ? pid : null;
  } catch {
    return null;
  }
}

function acquirePidLock() {
  fs.mkdirSync(path.dirname(LOCK_PATH), { recursive: true });
  const tmpLock = `${LOCK_PATH}.tmp.${process.pid}.${Date.now()}`;
  fs.writeFileSync(tmpLock, `${process.pid}\n`, { mode: 0o600 });

  try {
    for (let attempt = 0; attempt < 4; attempt += 1) {
      try {
        fs.linkSync(tmpLock, LOCK_PATH);
        return true;
      } catch (err) {
        if (err && err.code !== "EEXIST") {
          throw err;
        }
        const existingPid = readLockPid();
        if (existingPid && isDaemonPidAlive(existingPid)) {
          return false;
        }
        try {
          fs.unlinkSync(LOCK_PATH);
        } catch {
          // Another contender may have already removed it.
        }
      }
    }
    return false;
  } finally {
    try {
      fs.unlinkSync(tmpLock);
    } catch {
      // Ignore cleanup failure on temp lock file.
    }
  }
}

function releasePidLockAndSocket(ownsLock) {
  if (!ownsLock) return;
  const ownerPid = readLockPid();
  if (ownerPid !== process.pid) {
    return;
  }
  try {
    fs.unlinkSync(SOCKET_PATH);
  } catch {
    // Ignore missing socket.
  }
  if (readLockPid() === process.pid) {
    try {
      fs.unlinkSync(LOCK_PATH);
    } catch {
      // Ignore missing lock.
    }
  }
}

function ensureCacheViaSubprocessSync() {
  const res = spawnSync(process.execPath, [__filename, "--build-cache"], {
    env: process.env,
    stdio: "ignore",
    timeout: BUILD_CACHE_TIMEOUT_MS,
    killSignal: "SIGKILL",
  });
  if (res.status !== 0) {
    throw new Error(`Cache build subprocess failed with status ${res.status}`);
  }
}

async function runServer() {
  const ownsLock = acquirePidLock();
  if (!ownsLock) {
    logLine("info", "another daemon already holds lock; exiting");
    process.exit(0);
  }

  let shuttingDown = false;
  let server = null;
  let idleTimer = null;
  let activeConnections = 0;
  let reloadInFlight = false;
  let lastStatCheckAt = 0;
  let lastStatKey = computeSourceStatKey();

  function shutdown(reason) {
    if (shuttingDown) return;
    shuttingDown = true;
    logLine("info", "shutting down", { reason });
    if (idleTimer) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
    if (server) {
      try {
        server.close();
      } catch {
        // Ignore close errors.
      }
    }
    releasePidLockAndSocket(ownsLock);
    process.exit(0);
  }

  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT", () => shutdown("SIGINT"));

  function resetIdleTimer() {
    if (idleTimer) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
    if (activeConnections === 0 && !shuttingDown) {
      idleTimer = setTimeout(() => shutdown("idle_ttl"), IDLE_TTL_MS);
      idleTimer.unref();
    }
  }

  let corpus = buildCorpus();
  let cached = loadCachedVectorsIfValid(corpus.fingerprint);
  if (!cached) {
    ensureCacheViaSubprocessSync();
    cached = loadCachedVectorsIfValid(corpus.fingerprint) || loadCachedVectorsIfValid(null);
    if (!cached) {
      throw new Error("Vector cache missing after subprocess build");
    }
  }

  let table = buildSearchTable(cached, corpus.triggersCfg);
  const extractor = await createExtractor();

  let encodeQueue = Promise.resolve();
  function encodeQuerySerialized(text) {
    const p = encodeQueue.then(() => embedOne(extractor, text));
    encodeQueue = p.catch(() => {});
    return p;
  }

  function maybeTriggerReload() {
    const now = Date.now();
    if (reloadInFlight || now - lastStatCheckAt < STAT_CHECK_INTERVAL_MS) {
      return;
    }
    lastStatCheckAt = now;
    const currentStatKey = computeSourceStatKey();
    if (currentStatKey === lastStatKey) {
      return;
    }

    const nextCorpus = buildCorpus();
    const diskCached = loadCachedVectorsIfValid(nextCorpus.fingerprint);
    if (diskCached) {
      table = buildSearchTable(diskCached, nextCorpus.triggersCfg);
      lastStatKey = currentStatKey;
      logLine("info", "hot-reloaded table from disk cache", {
        fingerprint: nextCorpus.fingerprint.slice(0, 12),
      });
      return;
    }

    reloadInFlight = true;
    const child = spawn(process.execPath, [__filename, "--build-cache"], {
      env: process.env,
      stdio: "ignore",
    });
    const killTimer = setTimeout(() => {
      try {
        child.kill("SIGKILL");
      } catch {
        // Ignore kill failure.
      }
    }, BUILD_CACHE_TIMEOUT_MS);
    killTimer.unref();

    child.on("exit", (code) => {
      clearTimeout(killTimer);
      reloadInFlight = false;
      if (code === 0) {
        const refreshedCorpus = buildCorpus();
        const freshCached = loadCachedVectorsIfValid(refreshedCorpus.fingerprint);
        if (freshCached) {
          table = buildSearchTable(freshCached, refreshedCorpus.triggersCfg);
          lastStatKey = computeSourceStatKey();
          logLine("info", "hot-reloaded table after background rebuild", {
            fingerprint: refreshedCorpus.fingerprint.slice(0, 12),
          });
        }
      }
    });
    child.on("error", () => {
      clearTimeout(killTimer);
      reloadInFlight = false;
    });
  }

  async function handleRequest(req) {
    const op = typeof req.op === "string" && req.op.trim() ? req.op.trim() : "query";
    if (op === "health") {
      return {
        ok: true,
        degraded: false,
        pid: process.pid,
        rss_mib: Number((process.memoryUsage().rss / (1024 * 1024)).toFixed(2)),
        items: table.items.length,
        sinks: table.sinks.length,
        fingerprint: table.fingerprint.slice(0, 12),
        idle_ttl_ms: IDLE_TTL_MS,
      };
    }

    if (op === "shutdown") {
      setImmediate(() => shutdown("rpc_shutdown"));
      return { ok: true, degraded: false, shutting_down: true };
    }

    if (op !== "query") {
      return { ok: false, degraded: true, error: `unknown op: ${op}`, hits: [] };
    }

    maybeTriggerReload();
    const rawQuery = typeof req.query === "string" ? req.query.trim() : "";
    if (!rawQuery) {
      return { ok: true, degraded: false, latency_ms: 0, hits: [] };
    }

    const started = performance.now();
    const activeTable = table;
    const th = { ...DEFAULT_THRESHOLDS, ...(activeTable.triggersCfg.thresholds || {}) };
    const requestedTopK = Number.isInteger(req.top_k) ? req.top_k : th.top_k;
    const topK = Math.max(1, Math.min(8, requestedTopK || DEFAULT_THRESHOLDS.top_k));
    const projectSlug = typeof req.project_slug === "string" ? req.project_slug.trim().toLowerCase() : "";

    const prefixedQuery = activeTable.triggersCfg.query_prefix
      ? `${activeTable.triggersCfg.query_prefix}${rawQuery}`
      : rawQuery;
    const queryVec = await encodeQuerySerialized(prefixedQuery);

    let maxSinkScore = -1;
    let maxSinkId = null;
    for (let i = 0; i < activeTable.sinks.length; i += 1) {
      const sScore = dotRow(activeTable.sinkTable, i, queryVec, activeTable.dim);
      if (sScore > maxSinkScore) {
        maxSinkScore = sScore;
        maxSinkId = activeTable.sinks[i].id;
      }
    }

    const queryAscii = extractAsciiTokens(rawQuery);
    const genericTags = activeTable.triggersCfg.generic_tags || DEFAULT_GENERIC_TAGS;
    const scored = [];

    for (let i = 0; i < activeTable.items.length; i += 1) {
      const item = activeTable.items[i];
      const denseScore = dotRow(activeTable.itemTable, i, queryVec, activeTable.dim);
      let tagBonus = 0;
      if (denseScore >= 0.46 && Array.isArray(item.tags) && item.tags.length > 0) {
        let matchedTags = 0;
        for (const tag of item.tags) {
          if (
            tag.length >= 3 &&
            !genericTags.has(tag) &&
            /^[a-z0-9][a-z0-9_-]*$/.test(tag) &&
            queryAscii.has(tag)
          ) {
            matchedTags += 1;
          }
        }
        if (matchedTags > 0) {
          tagBonus = Math.min(th.tag_boost * 1.35, matchedTags * th.tag_boost);
        }
      }
      const rawScore = denseScore + tagBonus;
      const projBoost =
        projectSlug && item.section && projectSlug.includes(item.section.toLowerCase())
          ? th.project_boost
          : 0;
      const rankScore = rawScore + projBoost;
      scored.push({ item, rawScore, rankScore });
    }

    scored.sort((a, b) => b.rankScore - a.rankScore);
    const topRaw = scored.length > 0 ? scored[0].rawScore : 0;
    const topRawId = scored.length > 0 ? scored[0].item.id : null;

    const hits = [];
    for (const cand of scored) {
      if (hits.length >= topK) break;
      const marginOverSink =
        activeTable.sinks.length > 0 ? cand.rawScore - maxSinkScore : cand.rawScore;
      if (cand.rawScore < th.min_score) continue;
      if (activeTable.sinks.length > 0 && marginOverSink < th.sink_margin) continue;
      if (hits.length > 0 && hits[0].score - cand.rawScore > th.second_drop_max) continue;

      const highConfidence =
        cand.rawScore >= th.high_confidence_score ||
        (activeTable.sinks.length > 0 && marginOverSink >= th.sink_margin * 2.5);

      hits.push({
        id: cand.item.id,
        kind: cand.item.kind,
        key: cand.item.key,
        title: cand.item.title,
        target: cand.item.target,
        score: Number(cand.rawScore.toFixed(4)),
        margin_over_sink: Number(marginOverSink.toFixed(4)),
        high_confidence: highConfidence,
      });
    }

    const latencyMs = Number((performance.now() - started).toFixed(2));
    return {
      ok: true,
      degraded: false,
      latency_ms: latencyMs,
      max_sink_score: Number(maxSinkScore.toFixed(4)),
      max_sink_id: maxSinkId,
      top_raw_score: Number(topRaw.toFixed(4)),
      top_raw_id: topRawId,
      threshold: th.min_score,
      sink_margin: th.sink_margin,
      hits,
    };
  }

  fs.mkdirSync(path.dirname(SOCKET_PATH), { recursive: true });
  try {
    fs.unlinkSync(SOCKET_PATH);
  } catch {
    // Ignore missing stale socket.
  }

  server = net.createServer((conn) => {
    activeConnections += 1;
    if (idleTimer) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }

    let handled = false;
    let buf = Buffer.alloc(0);
    conn.setTimeout(CLIENT_SOCKET_TIMEOUT_MS);

    function finish(obj) {
      if (handled) return;
      handled = true;
      try {
        conn.end(`${JSON.stringify(obj)}\n`);
      } catch {
        conn.destroy();
      }
    }

    conn.on("timeout", () => {
      finish({ ok: false, degraded: true, error: "client_timeout", hits: [] });
    });

    conn.on("error", () => {
      handled = true;
    });

    conn.on("close", () => {
      activeConnections = Math.max(0, activeConnections - 1);
      resetIdleTimer();
    });

    conn.on("data", (chunk) => {
      if (handled) return;
      buf = Buffer.concat([buf, chunk]);
      const nlIdx = buf.indexOf(0x0a);
      if (nlIdx === -1) {
        if (buf.length > MAX_LINE_BYTES) {
          finish({ ok: false, degraded: true, error: "request_too_large", hits: [] });
        }
        return;
      }
      if (nlIdx > MAX_LINE_BYTES) {
        finish({ ok: false, degraded: true, error: "request_too_large", hits: [] });
        return;
      }
      const line = buf.subarray(0, nlIdx).toString("utf8").trim();
      let req;
      try {
        req = JSON.parse(line);
      } catch (err) {
        finish({ ok: false, degraded: true, error: `invalid_json: ${err.message}`, hits: [] });
        return;
      }
      handleRequest(req)
        .then((resp) => finish(resp))
        .catch((err) => finish({ ok: false, degraded: true, error: String(err), hits: [] }));
    });
  });

  server.listen(SOCKET_PATH, () => {
    try {
      fs.chmodSync(SOCKET_PATH, 0o600);
    } catch {
      // Ignore chmod error.
    }
    logLine("info", "listening", {
      socket: SOCKET_PATH,
      items: table.items.length,
      sinks: table.sinks.length,
    });
    resetIdleTimer();
  });

  server.on("error", (err) => {
    logLine("error", "server error", { error: String(err) });
    releasePidLockAndSocket(ownsLock);
    process.exit(1);
  });
}

async function main() {
  if (process.argv.includes("--build-cache")) {
    await buildCacheOffline();
    return;
  }
  await runServer();
}

main().catch((err) => {
  logLine("error", "fatal", { error: String(err && err.stack ? err.stack : err) });
  process.exit(1);
});
