"use client";

// Player albums. Drop in finished photos, say which numbers you need, get the
// originals back grouped one folder per player.
//
// The design follows from one measured fact: a jersey number is only readable
// in roughly four photos out of ten. In the rest the player is turned away,
// or an arm, a glove or the edge of the frame covers it. So reading numbers
// can never be the whole tool. Whatever it cannot place lands in Unsorted, and
// the screen is built to make placing those by hand quick: pick several photos
// of the same player, tap the number once.
//
// The reader also says how sure it is. A number it read once, without high
// confidence, is still filed (measured, most of those are right) but the photo
// is marked "check" and shown first in its album, so the doubtful ones are the
// first thing seen rather than something to hunt for.

import { useEffect, useMemo, useRef, useState } from "react";
import { warmApi } from "@/lib/api";
import { albumEntries, downloadAlbums, parseRoster, readNumbers, sortNumbers } from "@/lib/albums";

// numbers: albums the photo is in now. auto: what the reader said. unsure: the
// albums it is in on a reading the reader was not sure of, until someone
// confirms or moves it.
type Photo = { id: number; file: File; thumb: string | null; numbers: string[]; auto: string[]; unsure: string[] };

const ACCEPT = ".jpg,.jpeg,.png,.webp";
const readable = (f: File) => /\.(jpe?g|png|webp)$/i.test(f.name);
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : "s"}`;

function size(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  return `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

export default function Albums() {
  const [files, setFiles] = useState<File[]>([]);
  const [rosterText, setRosterText] = useState("");
  const [photos, setPhotos] = useState<Photo[] | null>(null);
  const [usedRoster, setUsedRoster] = useState<string[]>([]);
  const [busy, setBusy] = useState("");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [over, setOver] = useState(false);
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [includeUnsorted, setIncludeUnsorted] = useState(true);
  const inputRef = useRef<HTMLInputElement>(null);

  const roster = useMemo(() => parseRoster(rosterText), [rosterText]);

  // Thumbnails are object URLs; release them when the batch is replaced.
  const thumbs = useRef<string[]>([]);
  const dropThumbs = () => { thumbs.current.forEach((u) => URL.revokeObjectURL(u)); thumbs.current = []; };
  useEffect(() => dropThumbs, []);

  function ingest(list: FileList | null) {
    if (!list) return;
    const all = Array.from(list);
    const ok = all.filter(readable);
    const bad = all.length - ok.length;
    if (!ok.length) {
      setError("Player albums reads finished JPEG, PNG or WebP photos. Export your edits first, then drop them here.");
      return;
    }
    setError(bad ? `Added ${plural(ok.length, "photo")}. Skipped ${plural(bad, "file")} that are not JPEG, PNG or WebP.` : "");
    warmApi();
    dropThumbs();
    // Adding appends: a game's finished photos often sit in more than one
    // folder. The same file dropped twice is kept once.
    setFiles((prev) => {
      const key = (f: File) => `${f.name}|${f.size}|${f.lastModified}`;
      const seen = new Set(prev.map(key));
      return [...prev, ...ok.filter((f) => !seen.has(key(f)) && !!seen.add(key(f)))];
    });
    setPhotos(null);
    setPicked(new Set());
  }

  function startOver() {
    dropThumbs();
    setFiles([]); setPhotos(null); setPicked(new Set()); setError("");
  }

  async function sort() {
    if (!files.length || !roster.length || busy) return;
    setError(""); setProgress(0); setPicked(new Set());
    setBusy("Reading jersey numbers");
    try {
      const res = await readNumbers(files, roster, (d, t) => setProgress(d / t));
      dropThumbs();
      thumbs.current = res.map((r) => r.thumb).filter((u): u is string => !!u);
      setPhotos(files.map((file, id) => ({
        id, file, thumb: res[id].thumb, numbers: res[id].numbers, auto: res[id].numbers, unsure: res[id].unsure,
      })));
      setUsedRoster(roster);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sorting failed. Try again.");
    } finally {
      setBusy("");
    }
  }

  function togglePick(id: number) {
    setPicked((prev) => { const s = new Set(prev); if (s.has(id)) s.delete(id); else s.add(id); return s; });
  }

  // Tap a number with photos picked: if every picked photo is already in that
  // album it takes them out, otherwise it puts them all in. One tap does the
  // obvious thing either way.
  function assign(n: string) {
    setPhotos((prev) => {
      if (!prev) return prev;
      const sel = prev.filter((p) => picked.has(p.id));
      const allIn = sel.length > 0 && sel.every((p) => p.numbers.includes(n));
      return prev.map((p) => {
        if (!picked.has(p.id)) return p;
        const numbers = allIn ? p.numbers.filter((x) => x !== n) : p.numbers.includes(n) ? p.numbers : sortNumbers([...p.numbers, n]);
        // A person has now decided about this number on this photo, either way.
        return { ...p, numbers, unsure: p.unsure.filter((x) => x !== n) };
      });
    });
  }
  function clearPicked() {
    setPhotos((prev) => prev && prev.map((p) => (picked.has(p.id) ? { ...p, numbers: [], unsure: [] } : p)));
  }
  function confirmPicked() {
    setPhotos((prev) => prev && prev.map((p) => (picked.has(p.id) ? { ...p, unsure: [] } : p)));
    setPicked(new Set());
  }

  async function download() {
    if (!photos || busy) return;
    setError("");
    setBusy("Building your download");
    try {
      const parts = await downloadAlbums(photos, usedRoster, includeUnsorted, (i, n) =>
        setBusy(n > 1 ? `Building download ${i} of ${n}` : "Building your download"));
      if (parts > 1) setError(`Your albums were split into ${parts} zip files to keep each one under 1.2 GB. Unzip them all into the same place.`);
    } catch {
      setError("The download could not be built. Try fewer photos at once.");
    } finally {
      setBusy("");
    }
  }

  const ordered = useMemo(() => sortNumbers(usedRoster), [usedRoster]);
  const groups = useMemo(() => {
    if (!photos) return null;
    // Doubtful ones first in each album.
    const albums = ordered.map((n) => {
      const items = photos.filter((p) => p.numbers.includes(n));
      const check = items.filter((p) => p.unsure.includes(n));
      return { n, check: check.length, items: [...check, ...items.filter((p) => !p.unsure.includes(n))] };
    });
    const unsorted = photos.filter((p) => !p.numbers.length);
    const entries = albumEntries(photos, usedRoster, includeUnsorted);
    return {
      albums: albums.filter((a) => a.items.length),
      empty: albums.filter((a) => !a.items.length).map((a) => a.n),
      unsorted,
      sorted: photos.length - unsorted.length,
      byReader: photos.filter((p) => p.auto.length).length,
      toCheck: photos.filter((p) => p.unsure.length).length,
      files: entries.length,
      bytes: entries.reduce((s, e) => s + e.blob.size, 0),
    };
  }, [photos, ordered, usedRoster, includeUnsorted]);

  const tile = (p: Photo) => (
    <button key={p.id} type="button" className={`alb-tile${picked.has(p.id) ? " on" : ""}`}
      onClick={() => togglePick(p.id)} aria-pressed={picked.has(p.id)} title={p.file.name}>
      {p.thumb ? <img src={p.thumb} alt={p.file.name} loading="lazy" decoding="async" /> : <span className="alb-noimg">{p.file.name}</span>}
      {p.numbers.length > 0 && (
        <span className="alb-tags">
          {p.numbers.map((n) => p.unsure.includes(n)
            ? <i key={n} className="q" title="The reader was not sure of this one">{n} · check</i>
            : <i key={n}>{n}</i>)}
        </span>
      )}
    </button>
  );

  return (
    <>
      <h1 className="app-h1">Sort photos into player albums</h1>
      <p className="app-lead">Drop in your finished photos and the numbers you need. You get the originals back, grouped by player.</p>

      <section className="step">
        <div className="step-head"><span className="step-n">1</span><h2>Add your finished photos</h2></div>
        <input ref={inputRef} type="file" accept={ACCEPT} multiple hidden onChange={(e) => { ingest(e.target.files); e.target.value = ""; }} />
        {files.length === 0 ? (
          <div className={`dropzone big${over ? " over" : ""}`} onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); ingest(e.dataTransfer.files); }}>
            <div className="dz-title">Drop your edited photos here</div>
            <div className="dz-sub">JPEG, PNG and WebP · Originals stay on your device</div>
            <span className="btn btn-primary dz-btn">Choose photos</span>
          </div>
        ) : (
          <div className="ready-card">
            <div className="ready-main">
              <div className="ready-count">{plural(files.length, "photo")} ready</div>
              <div className="ready-meta">{size(files.reduce((s, f) => s + f.size, 0))} of originals, kept on this device</div>
            </div>
            <div className="ready-actions">
              <button className="linkish" disabled={!!busy} onClick={() => inputRef.current?.click()}>Add more photos</button>
              <button className="linkish" disabled={!!busy} onClick={startOver}>Start over</button>
            </div>
          </div>
        )}
      </section>

      <section className="step">
        <div className="step-head"><span className="step-n">2</span><h2>Which player numbers?</h2></div>
        <div className="alb-roster">
          <label htmlFor="alb-roster">Type the numbers you want albums for</label>
          <input id="alb-roster" type="text" inputMode="numeric" autoComplete="off" placeholder="2, 5, 10, 13, 17"
            value={rosterText} onChange={(e) => setRosterText(e.target.value)} disabled={!!busy} />
          {roster.length > 0 && (
            <div className="alb-chips" aria-label="Albums that will be made">
              {sortNumbers(roster).map((n) => <span key={n} className="alb-chip static">{n}</span>)}
            </div>
          )}
          <p className="alb-hint">
            Only these numbers can be matched. A number that is turned away, covered or cut off cannot be read,
            so those photos go to Unsorted for you to place by hand.
          </p>
        </div>
        <button className="btn btn-primary lg" disabled={!files.length || !roster.length || !!busy} onClick={sort}>
          {busy && !photos ? "Sorting…" : `Sort ${files.length ? plural(files.length, "photo") : "photos"}`}
        </button>
        {error && <p className="app-error" style={{ marginTop: 14 }}>{error}</p>}
      </section>

      {busy && (
        <div className="cull-progress">
          <div className="cp-track"><div className={`cp-fill${photos ? " indet" : ""}`} style={photos ? undefined : { width: `${Math.max(4, progress * 100)}%` }} /></div>
          <div className="cp-label">{busy}{photos ? "…" : ` ${Math.round(progress * 100)}%`}</div>
        </div>
      )}

      {groups && photos && (
        <section className="results">
          <div className="res-bar">
            <div className="res-sum">
              <div className="res-title">{groups.sorted} of {photos.length} sorted</div>
              <div className="res-sub">
                {groups.byReader} placed by reading the number
                {groups.toCheck > 0 && <> · <b className="alb-q">{groups.toCheck} to check</b></>}
                {" "}· {plural(groups.unsorted.length, "photo")} left to place by hand
              </div>
            </div>
            <div className="res-act">
              <label className="alb-check">
                <input type="checkbox" checked={includeUnsorted} onChange={(e) => setIncludeUnsorted(e.target.checked)} />
                Include Unsorted
              </label>
              <button className="btn btn-primary" disabled={!!busy || !groups.files} onClick={download}>
                Download {plural(groups.files, "original")} · {size(groups.bytes)}
              </button>
            </div>
          </div>

          <p className="alb-note">
            Check each album before you send it. The reader cannot tell teams apart, so an opponent wearing one of
            your numbers lands in that album, and photos marked <b className="alb-q">check</b> are ones it was not sure of.
            Tap photos to pick them, then tap a number below to move them. A photo of two players can sit in both albums.
          </p>

          {groups.albums.map((a) => (
            <div className="alb-group" key={a.n}>
              <div className="alb-head">
                <span className="alb-num">{a.n}</span><h3>Player {a.n}</h3>
                <span>{plural(a.items.length, "photo")}{a.check > 0 && <> · <b className="alb-q">{a.check} to check</b></>}</span>
              </div>
              <div className="alb-grid">{a.items.map(tile)}</div>
            </div>
          ))}

          {groups.empty.length > 0 && (
            <p className="alb-empty">No photos yet for {groups.empty.length === 1 ? "number" : "numbers"} {groups.empty.join(", ")}.</p>
          )}

          {groups.unsorted.length > 0 && (
            <div className="alb-group" id="alb-unsorted">
              <div className="alb-head"><span className="alb-num muted">?</span><h3>Unsorted</h3><span>{plural(groups.unsorted.length, "photo")}</span></div>
              <div className="alb-grid">{groups.unsorted.map(tile)}</div>
            </div>
          )}

          {picked.size > 0 && (
            <div className="alb-bar" role="toolbar" aria-label="Move picked photos">
              <span className="alb-bar-count">{plural(picked.size, "photo")} picked</span>
              <div className="alb-chips">
                {ordered.map((n) => {
                  const sel = photos.filter((p) => picked.has(p.id));
                  const on = sel.length > 0 && sel.every((p) => p.numbers.includes(n));
                  return <button key={n} type="button" className={`alb-chip${on ? " on" : ""}`} onClick={() => assign(n)}>{n}</button>;
                })}
              </div>
              {photos.some((p) => picked.has(p.id) && p.unsure.length > 0) && (
                <button type="button" className="linkish" onClick={confirmPicked}>Looks right</button>
              )}
              <button type="button" className="linkish" onClick={clearPicked}>Move to Unsorted</button>
              <button type="button" className="linkish" onClick={() => setPicked(new Set())}>Done</button>
            </div>
          )}
        </section>
      )}
    </>
  );
}
