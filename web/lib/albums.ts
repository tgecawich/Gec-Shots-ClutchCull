// Player albums: read jersey numbers on small copies, then group the ORIGINAL
// files into one folder per player.
//
// The originals never leave the browser. What goes to the server is a 2000px
// copy of each photo, which is enough to read a number and is deleted when the
// request ends. The download is then built here from the untouched files, so
// "original quality" is literal: the bytes in the zip are the bytes that were
// dropped in.

import { API_URL } from "./api";
import { mapLimit } from "./resize";
import { downloadZipBatched } from "./zip";

// Bigger than the 1400px used for culling. Culling only has to judge
// sharpness; this has to read a numeral that can be 3% of the frame.
const ANALYSIS_DIM = 2000;
const THUMB_DIM = 420;
const CHUNK = 4;            // photos per request: reading is the slow part
const CHUNK_RETRIES = 4;    // the free tier restarts under load; retry through it
const CHUNK_TIMEOUT_MS = 120_000;
const PREPARE_CONCURRENCY = 2;

export type Prepared = { analysis: File; thumb: string };

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Mirror of the server's parse_roster, so the chips shown while typing are
 *  exactly the numbers the server will accept. */
export function parseRoster(text: string): string[] {
  const out: string[] = [];
  for (const tok of text.match(/\d+/g) || []) {
    if (tok.length > 2) continue;
    const n = /^0+$/.test(tok) ? tok : tok.replace(/^0+/, "");
    if (!out.includes(n)) out.push(n);
    if (out.length >= 60) break;
  }
  return out;
}

const byNumber = (a: string, b: string) => Number(a) - Number(b) || a.length - b.length;
export const sortNumbers = (ns: string[]) => [...ns].sort(byNumber);

function drawScaled(bitmap: ImageBitmap, maxDim: number, quality: number): Promise<Blob> {
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * scale));
  const h = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(bitmap, 0, 0, w, h);
  return new Promise<Blob>((res, rej) =>
    canvas.toBlob((b) => (b ? res(b) : rej(new Error("toBlob failed"))), "image/jpeg", quality)
  );
}

/** One decode per photo, two outputs: the copy that is uploaded and a small
 *  thumbnail for the results grid. Showing the 30MB originals as thumbnails
 *  would decode every one of them a second time. */
async function prepare(file: File, index: number): Promise<Prepared> {
  const bitmap = await createImageBitmap(file);
  try {
    const [a, t] = [await drawScaled(bitmap, ANALYSIS_DIM, 0.82), await drawScaled(bitmap, THUMB_DIM, 0.72)];
    // Named by position, not by filename: two photos from different folders
    // can share a name, and the answers are matched back by order.
    return { analysis: new File([a], `p${index}.jpg`, { type: "image/jpeg" }), thumb: URL.createObjectURL(t) };
  } finally {
    bitmap.close();
  }
}

/** What the reader says about one photo. `unsure` is the part of `numbers`
 *  it read only once and without high confidence. */
export type Reading = { numbers: string[]; unsure: string[] };

async function readChunk(chunk: File[], roster: string[]): Promise<Reading[]> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= CHUNK_RETRIES; attempt++) {
    if (attempt > 0) await sleep(Math.min(8000, 700 * 2 ** (attempt - 1)));
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), CHUNK_TIMEOUT_MS);
    try {
      const fd = new FormData();
      chunk.forEach((f) => fd.append("files", f, f.name));
      fd.append("roster", roster.join(","));
      const res = await fetch(`${API_URL}/numbers-upload`, { method: "POST", body: fd, signal: ctrl.signal });
      if (res.status === 404) throw Object.assign(new Error("Player albums is not switched on for this server yet."), { fatal: true });
      if (res.status === 503) throw Object.assign(new Error("Number reading is not available right now."), { fatal: true });
      if (res.status >= 500 || res.status === 429) throw new Error(`server ${res.status}`);
      if (!res.ok) throw Object.assign(new Error(`Sorting failed (${res.status})`), { fatal: true });
      const data = await res.json();
      const results: { numbers?: string[]; unsure?: string[] }[] = data.results || [];
      if (results.length !== chunk.length) throw new Error("server returned a short answer");
      return results.map((r) => {
        const numbers = sortNumbers(r.numbers || []);
        return { numbers, unsure: (r.unsure || []).filter((n) => numbers.includes(n)) };
      });
    } catch (e) {
      lastErr = e;
      if ((e as { fatal?: boolean }).fatal) break;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error("Sorting failed");
}

/**
 * Read every photo. Returns, per photo and in the same order, the roster
 * numbers found, which of them the reader was unsure of, and a thumbnail URL.
 * A photo the browser cannot decode comes back with no numbers and no
 * thumbnail rather than failing the whole batch.
 */
export async function readNumbers(
  files: File[],
  roster: string[],
  onProgress?: (done: number, total: number) => void
): Promise<(Reading & { thumb: string | null })[]> {
  const out: (Reading & { thumb: string | null })[] = files.map(() => ({ numbers: [], unsure: [], thumb: null }));
  let done = 0;
  for (let start = 0; start < files.length; start += CHUNK) {
    const idx = Array.from({ length: Math.min(CHUNK, files.length - start) }, (_, k) => start + k);
    const prepared = await mapLimit(idx, PREPARE_CONCURRENCY, async (i) => {
      try { return await prepare(files[i], i); } catch { return null; }
    });
    const ok = idx.filter((_, k) => prepared[k]);
    if (ok.length) {
      const read = await readChunk(ok.map((i) => prepared[idx.indexOf(i)]!.analysis), roster);
      ok.forEach((i, k) => { out[i] = { ...read[k], thumb: prepared[idx.indexOf(i)]!.thumb }; });
    }
    done += idx.length;
    onProgress?.(done, files.length);
  }
  return out;
}

export type AlbumPhoto = { file: File; numbers: string[] };

/** Folder layout of the download. Exported so the count shown on the button
 *  and the files in the zip can never disagree. */
export function albumEntries(photos: AlbumPhoto[], roster: string[], includeUnsorted: boolean) {
  const entries: { name: string; blob: Blob }[] = [];
  const used = new Set<string>();
  const add = (folder: string, file: File) => {
    // Same filename twice in one folder (two cards, two cameras): keep both.
    const dot = file.name.lastIndexOf(".");
    const stem = dot > 0 ? file.name.slice(0, dot) : file.name;
    const ext = dot > 0 ? file.name.slice(dot) : "";
    let name = `${folder}/${file.name}`;
    for (let n = 2; used.has(name.toLowerCase()); n++) name = `${folder}/${stem} (${n})${ext}`;
    used.add(name.toLowerCase());
    entries.push({ name, blob: file });
  };
  for (const n of sortNumbers(roster)) {
    for (const p of photos) if (p.numbers.includes(n)) add(`Player ${n}`, p.file);
  }
  if (includeUnsorted) for (const p of photos) if (!p.numbers.length) add("Unsorted", p.file);
  return entries;
}

export async function downloadAlbums(
  photos: AlbumPhoto[],
  roster: string[],
  includeUnsorted: boolean,
  onPart?: (part: number, total: number) => void
): Promise<number> {
  // Up to 1.2GB per zip, as for keeper exports: one bigger blob crashes the tab.
  return downloadZipBatched(albumEntries(photos, roster, includeUnsorted), "clutchcull_albums", 1_200_000_000, 2000, onPart);
}
