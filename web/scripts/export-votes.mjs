// Pull every keep-or-cut vote out of the database into a CSV for
// api/tools/kc_analyze.py.
//
//   node scripts/export-votes.mjs votes.csv
//
// Reads DATABASE_URL from the environment, or from web/.env.local if it is not
// set. The connection string is a password: it belongs in .env.local (which is
// gitignored) or in Vercel, never in a chat message or a commit.
//
// The file this writes holds no personal data, only random session ids and
// answers, but it is the raw record of the study. Keep the original export
// untouched and analyse copies, so the numbers can always be re-derived.

import fs from "node:fs";
import path from "node:path";
import postgres from "postgres";

function fromEnvFile() {
  const file = path.join(process.cwd(), ".env.local");
  if (!fs.existsSync(file)) return undefined;
  for (const line of fs.readFileSync(file, "utf8").split("\n")) {
    const m = line.match(/^\s*DATABASE_URL\s*=\s*(.+?)\s*$/);
    if (m) return m[1].replace(/^["']|["']$/g, "");
  }
  return undefined;
}

const url = process.env.DATABASE_URL || fromEnvFile();
if (!url) {
  console.error("DATABASE_URL is not set, and web/.env.local has none. Nothing exported.");
  process.exit(1);
}
const out = process.argv[2] || "votes.csv";
const cols = ["ts", "session_id", "trial", "pair_id", "left_id", "choice", "is_repeat", "rt_ms", "role", "device", "pool_version"];
const cell = (v) => {
  if (v === null || v === undefined) return "";
  const s = v instanceof Date ? v.toISOString() : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

const sql = postgres(url, { max: 1, prepare: false, connect_timeout: 10 });
try {
  const rows = await sql`
    SELECT ts, session_id, trial, pair_id, left_id, choice, is_repeat, rt_ms, role, device, pool_version
    FROM votes ORDER BY ts, id`;
  fs.writeFileSync(out, [cols.join(","), ...rows.map((r) => cols.map((c) => cell(r[c])).join(","))].join("\n") + "\n");
  const sessions = new Set(rows.map((r) => r.session_id)).size;
  console.log(`${rows.length} votes from ${sessions} sessions -> ${out}`);
} finally {
  await sql.end();
}
