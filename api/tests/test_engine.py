"""Engine regression tests, pinned to the bugs that actually shipped.

Each test here encodes a failure that reached users once:
  - min-max normalization collapsed every score below 10 when one outlier frame
    stretched the range (the "all scores under 10" bug)
  - the blur gate deleted whole shoots when `sharpness` was redefined without
    recalibrating the threshold (the "every photo marked soft" bug)
  - duplicate removal has to group identical frames, not just similar ones
  - roster matching must refuse ambiguous partial reads (precision over recall)

Run either way:
    python -m pytest tests/ -q        (if pytest is installed)
    python tests/test_engine.py       (no dependencies beyond the engine's own)

Synthetic images only; no network, no models required for most tests. Tests
that need the person/face detectors skip themselves if models are missing.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

import engine  # noqa: E402
import jersey  # noqa: E402


# --- helpers ---------------------------------------------------------------
def _textured(seed: int = 7, size: int = 900) -> Image.Image:
    """A high-frequency textured frame: sharp by construction."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _save(im: Image.Image, directory: Path, name: str) -> Path:
    p = directory / name
    im.save(p, "JPEG", quality=90)
    return p


# --- tests -----------------------------------------------------------------
def test_normalize_survives_outliers():
    """One extreme frame must not crush everyone else to ~0 (shipped bug).

    Uses a realistic batch size: the bug appeared on a 500-photo shoot where a
    single frame of chain-link fence set the max. _normalize deliberately falls
    back to plain min-max below 8 samples (percentiles need samples), so a tiny
    batch cannot demonstrate this property - see the companion test below.
    """
    ordinary_vals = [100.0 + i for i in range(40)]      # 100..139, the real shoot
    out = engine._normalize(ordinary_vals + [10000.0])  # + one fence frame
    ordinary = out[:40]
    # The ordinary values must still spread across most of the range rather than
    # being squeezed into the bottom 2% the way plain min-max does.
    assert max(ordinary) - min(ordinary) > 0.5, f"ordinary values collapsed: {ordinary[:5]}..."
    assert out == sorted(out), "normalization must preserve order"


def test_normalize_small_batch_uses_minmax():
    """Pins the documented fallback: under 8 samples there aren't enough points
    for percentiles to mean anything, so min-max is used and an outlier WILL
    dominate. Documented here so the boundary is deliberate, not accidental."""
    out = engine._normalize([100.0, 110.0, 120.0, 130.0, 10000.0])
    assert out[0] == 0.0 and out[-1] == 1.0, "small batch should be plain min-max"
    assert out == sorted(out)


def test_normalize_handles_constant_input():
    out = engine._normalize([5.0, 5.0, 5.0])
    assert len(out) == 3
    assert all(0.0 <= v <= 1.0 for v in out)


def test_sharp_beats_blurred_end_to_end():
    """A sharp frame and its blurred copy: the sharp one must rank first and
    the blur gate must never delete the sharp one (shipped bug, both halves)."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base = _textured()
        sharp = _save(base, d, "sharp.jpg")
        blurred = _save(base.filter(ImageFilter.GaussianBlur(8)), d, "blurred.jpg")
        metrics = engine.compute_metrics_batch([sharp, blurred])
        by_name = {m["filename"]: m for m in metrics}
        assert not by_name["sharp.jpg"].get("unreadable")
        assert by_name["sharp.jpg"]["sharpness"] > by_name["blurred.jpg"]["sharpness"] * 2, (
            "sharpness separation too small: "
            f"{by_name['sharp.jpg']['sharpness']} vs {by_name['blurred.jpg']['sharpness']}"
        )
        result = engine.rank_metrics(metrics, blur_threshold=40.0, top_n=10,
                                     duplicate_threshold=0)
        keep_names = [k["filename"] for k in result["keepers"]]
        assert "sharp.jpg" in keep_names, "blur gate deleted a sharp frame"
        if len(keep_names) == 2:
            assert keep_names[0] == "sharp.jpg", "blurred frame outranked sharp one"


def test_identical_frames_dedupe():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base = _textured(seed=3)
        a = _save(base, d, "a.jpg")
        b = _save(base, d, "b.jpg")          # same pixels
        c = _save(_textured(seed=99), d, "c.jpg")  # different frame
        metrics = engine.compute_metrics_batch([a, b, c])
        result = engine.rank_metrics(metrics, blur_threshold=0.0, top_n=10,
                                     duplicate_threshold=2)
        assert result["duplicates_removed"] >= 1, "identical frames were not grouped"
        keep_names = {k["filename"] for k in result["keepers"]}
        assert "c.jpg" in keep_names


def test_blur_gate_spares_clean_batch():
    """A batch of equally sharp frames must not lose members to the gate just
    because one of them is the 'least sharp' (absolute gate, not relative)."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        paths = [_save(_textured(seed=s), d, f"f{s}.jpg") for s in range(4)]
        metrics = engine.compute_metrics_batch(paths)
        result = engine.rank_metrics(metrics, blur_threshold=40.0, top_n=10,
                                     duplicate_threshold=0)
        assert result["blurry_removed"] == 0, (
            f"gate removed {result['blurry_removed']} frames from an all-sharp batch"
        )


def test_roster_matching_precision():
    """Ambiguity must return nothing: filing a photo under the wrong player is
    worse than missing it."""
    assert jersey.match_roster("10", ["10", "23"]) == "10"       # exact
    assert jersey.match_roster("1", ["10", "23"]) == "10"        # unique prefix
    assert jersey.match_roster("1", ["10", "12"]) is None        # ambiguous prefix
    assert jersey.match_roster("7", ["10", "23"]) is None        # not on roster
    assert jersey.match_roster("", ["10"]) is None               # empty read
    assert jersey.match_roster("99", []) == "99"                 # no roster = pass-through


def test_only_the_main_player_is_read():
    """A number on a small figure in the background is a true reading and still
    the wrong album."""
    big, near, far = (0, 0, 100, 200, 0.9), (0, 0, 80, 150, 0.9), (0, 0, 40, 80, 0.9)
    assert jersey.subjects([far, big]) == [big]                  # background dropped
    assert jersey.subjects([near, far, big]) == [big, near]      # a real second subject kept
    assert jersey.subjects([]) == []
    assert len(jersey.subjects([big] * 9)) == jersey.MAX_SUBJECTS


def test_roster_parsing():
    """The roster is typed by a person, so it arrives in every shape."""
    assert jersey.parse_roster("2, 5 12 #17") == ["2", "5", "12", "17"]
    assert jersey.parse_roster("07 7") == ["7"]                  # same shirt
    assert jersey.parse_roster("0 00") == ["0", "00"]            # different shirts
    assert jersey.parse_roster("123 4") == ["4"]                 # no three-digit guesses
    assert jersey.parse_roster("5,5,5") == ["5"]                 # no duplicates
    assert jersey.parse_roster("") == [] and jersey.parse_roster("abc") == []
    assert len(jersey.parse_roster(" ".join(str(i) for i in range(100)))) == jersey.MAX_ROSTER


def test_numbers_endpoint_refuses_an_empty_roster():
    """With no roster every reading would pass through unchecked, which is the
    one mode measured to put photos under the wrong player. The endpoint must
    refuse it rather than quietly allow it."""
    import main
    from fastapi import HTTPException

    for roster in ("", "abc", "123"):
        try:
            main.numbers_upload(files=[], roster=roster)
        except HTTPException as e:
            assert e.status_code == 400, e.status_code
        else:
            raise AssertionError(f"roster {roster!r} was accepted")


def test_a_reading_counts_only_as_a_whole_number():
    """The reader answers with whatever it sees: team names, sponsor words, a
    numeral with a stripe beside it. Only a clean one- or two-digit answer is a
    number; "8O" is not an 8 (measured: guessing from pieces filed a half-hidden
    9 under 10)."""
    assert jersey._as_number("10") == "10"
    assert jersey._as_number("07") == "7"                        # same shirt
    assert jersey._as_number("0") == "0" and jersey._as_number("00") == "00"
    for junk in ("", "8O", "AVENGERS", "100", "1.", "#4"):
        assert jersey._as_number(junk) is None, junk


def test_sure_needs_confidence_or_agreement():
    """Readings are (number, confidence, size the torso was shown at)."""
    settle = jersey._settle
    assert settle([]) is None
    assert settle([("10", 0.99, 448)]) == ("10", True, 0.99)     # one very confident reading
    assert settle([("10", 0.80, 448)]) == ("10", False, 0.80)    # one middling reading: likely
    assert settle([("10", 0.80, 448), ("10", 0.70, 256)])[:2] == ("10", True)   # two sizes agree
    assert settle([("10", 0.80, 448), ("10", 0.70, 448)])[:2] == ("10", False)  # same size twice is one vote
    assert settle([("10", 0.90, 448), ("1", 0.90, 448)])[0] == "10"   # half of a 10 does not outvote it
    assert settle([("8", 0.90, 448), ("9", 0.85, 256)]) is None  # two numbers level: no guess


def test_reader_reads_a_plain_number_and_obeys_the_roster():
    """End to end through the real text finder and reader, on the easiest case
    there is. Skips where the models or onnxruntime are not installed."""
    try:
        import cv2
        det, rec = jersey._models()
    except Exception:
        det = rec = None
    if det is None or rec is None:
        print("        (skipped: number-reading models not available)")
        return
    shirt = np.zeros((600, 420, 3), np.uint8)
    shirt[:] = (40, 30, 150)                                     # a red jersey, BGR
    cv2.putText(shirt, "23", (70, 360), cv2.FONT_HERSHEY_DUPLEX, 7.0, (255, 255, 255), 18, cv2.LINE_AA)
    got = jersey._read_torso(det, rec, shirt, ["7", "23"])
    assert got is not None and got[0] == "23" and got[1] is True, got
    assert jersey._read_torso(det, rec, shirt, ["7"]) is None    # not on the roster: not filed
    assert jersey._read_torso(det, rec, np.full((600, 420, 3), 90, np.uint8), ["7", "23"]) is None


def test_reader_is_let_go_after_a_request_and_comes_back():
    """On the 512MB server the reader's models cannot stay loaded between
    requests. Letting go must be safe to call at any time and must not stop the
    next request from reading."""
    jersey.release()                                             # nothing loaded: still fine
    jersey.release()
    if not jersey.available():
        print("        (skipped the reload half: number-reading models not available)")
        return
    assert jersey._det is not None and jersey._rec is not None
    jersey.release()
    assert jersey._det is None and jersey._rec is None
    assert jersey.available()                                    # loads again on demand
    jersey.release()


def test_numbers_endpoint_reports_what_it_was_unsure_of():
    """The screen marks doubtful placements for checking, so the endpoint has to
    say which they were: "unsure" is always a subset of "numbers"."""
    import io
    import main

    class Upload:
        def __init__(self, name):
            self.filename, self.file = name, io.BytesIO(b"x")

    canned = [{"number": "10", "sure": True, "confidence": 0.99},
              {"number": "8", "sure": False, "confidence": 0.71}]
    real = main._number_reading_installed, jersey.find_torsos, jersey.read_torsos
    main._number_reading_installed = lambda: True
    jersey.find_torsos = lambda path: ["torso"]
    jersey.read_torsos = lambda torsos, roster, debug=False: canned
    try:
        out = main.numbers_upload(files=[Upload("a.jpg")], roster="8, 10")
    finally:
        main._number_reading_installed, jersey.find_torsos, jersey.read_torsos = real
    assert out["roster"] == ["8", "10"]
    assert out["results"] == [{"filename": "a.jpg", "numbers": ["10", "8"], "unsure": ["8"]}], out


def _hold(ctx, entered, leave, order=None, name=None):
    """Run one job behind the gate on its own thread: say when it got in, then
    stay in until told to leave."""
    import threading

    def run():
        with ctx():
            if order is not None:
                order.append(name)
            entered.set()
            leave.wait(5)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_culls_overlap_but_a_number_read_waits_for_them():
    """Culling and number reading do not fit in the server's memory together.
    Culls may overlap each other, as they always have; a read must wait until
    none is running."""
    import threading
    import gate

    g = gate.Gate()
    in_a, in_b, in_r = threading.Event(), threading.Event(), threading.Event()
    out_a, out_b, out_r = threading.Event(), threading.Event(), threading.Event()
    _hold(g.cull, in_a, out_a)
    _hold(g.cull, in_b, out_b)
    assert in_a.wait(2) and in_b.wait(2)                         # two culls at once
    _hold(g.read, in_r, out_r)
    assert not in_r.wait(0.15)                                   # the read is held
    out_a.set()
    assert not in_r.wait(0.15)                                   # one cull still running
    out_b.set()
    assert in_r.wait(2)                                          # now it reads
    out_r.set()


def test_a_cull_waits_while_numbers_are_being_read():
    import threading
    import gate

    g = gate.Gate()
    in_r, out_r, in_c, out_c = (threading.Event() for _ in range(4))
    _hold(g.read, in_r, out_r)
    assert in_r.wait(2)
    _hold(g.cull, in_c, out_c)
    assert not in_c.wait(0.15)
    out_r.set()
    assert in_c.wait(2)
    out_c.set()


def test_culls_and_reads_take_turns():
    """A long cull must not shut a read out, and a long album job must not shut
    a cull out: when both are queued they alternate."""
    import threading
    import time
    import gate

    g = gate.Gate()
    order = []
    ev = {k: (threading.Event(), threading.Event()) for k in ("A", "R1", "B", "R2")}

    def start(name):
        kind = g.read if name.startswith("R") else g.cull
        return _hold(kind, ev[name][0], ev[name][1], order, name)

    start("A")                                                   # a cull is running
    assert ev["A"][0].wait(2)
    start("R1"); time.sleep(0.1)                                 # a read queues behind it
    start("B"); time.sleep(0.1)                                  # a later cull must not jump the read
    assert not ev["B"][0].is_set() and not ev["R1"][0].is_set()
    ev["A"][1].set()
    assert ev["R1"][0].wait(2) and not ev["B"][0].wait(0.15)
    start("R2"); time.sleep(0.1)                                 # a second read queues too
    ev["R1"][1].set()
    assert ev["B"][0].wait(2) and not ev["R2"][0].wait(0.15)     # the waiting cull goes first
    ev["B"][1].set()
    assert ev["R2"][0].wait(2)
    ev["R2"][1].set()
    assert order == ["A", "R1", "B", "R2"], order


def test_a_cull_never_waits_forever_and_a_read_gives_up_cleanly():
    """Culling is the product: if a read hangs, a cull goes ahead anyway. A read
    that cannot get in says so, and leaves nothing behind that blocks a cull."""
    import threading
    import gate

    g = gate.Gate(cull_wait=0.2, read_wait=0.2)
    in_r, out_r, in_c, out_c = (threading.Event() for _ in range(4))
    _hold(g.read, in_r, out_r)
    assert in_r.wait(2)
    _hold(g.cull, in_c, out_c)
    assert not in_c.wait(0.05) and in_c.wait(2)                  # held briefly, then let through
    try:
        with g.read():
            raise AssertionError("a second read got in beside the first")
    except gate.Busy:
        pass
    out_r.set(); out_c.set()
    with g.cull():                                               # nothing left waiting
        pass
    assert (g._culls, g._reading, g._culls_waiting, g._reads_waiting) == (0, False, 0, 0)


def test_numbers_endpoint_asks_to_be_retried_while_a_cull_is_running():
    """The screen retries a 429 and gives up on a 503, so "busy culling" has to
    be a 429."""
    import io
    import main
    from fastapi import HTTPException

    class Upload:
        def __init__(self, name):
            self.filename, self.file = name, io.BytesIO(b"x")

    real = main._number_reading_installed, jersey.find_torsos, jersey.read_torsos, main._gate
    main._number_reading_installed = lambda: True
    jersey.find_torsos = lambda path: []
    jersey.read_torsos = lambda torsos, roster, debug=False: []
    main._gate = type(real[3])(read_wait=0.1)
    try:
        with main._gate.cull():
            try:
                main.numbers_upload(files=[Upload("a.jpg")], roster="8")
            except HTTPException as e:
                assert e.status_code == 429, e.status_code
            else:
                raise AssertionError("a read ran while a cull was running")
        out = main.numbers_upload(files=[Upload("a.jpg")], roster="8")   # free again
        assert out["results"] == [{"filename": "a.jpg", "numbers": [], "unsure": []}], out
    finally:
        main._number_reading_installed, jersey.find_torsos, jersey.read_torsos, main._gate = real


def test_every_cull_route_waits_for_a_number_read():
    """The gate only helps if every way into culling goes through it: the
    chunked route the site uses, and the single-request fallback."""
    import asyncio
    import io
    import threading
    import main

    class Upload:
        def __init__(self, name):
            self.filename, self.file = name, io.BytesIO(b"x")

        async def read(self):
            return b"x"

    real = engine.compute_metrics_batch, engine.cull, main._gate
    main._gate = type(real[2])()
    try:
        for route in ("score-upload", "cull-upload"):
            ran = threading.Event()
            engine.compute_metrics_batch = lambda paths: ran.set() or []
            engine.cull = lambda *a, **k: ran.set() or {}
            if route == "score-upload":
                call = lambda: main.score_upload(files=[Upload("a.jpg")])
            else:
                call = lambda: asyncio.run(main.cull_upload(files=[Upload("a.jpg")]))
            with main._gate.read():
                t = threading.Thread(target=call, daemon=True)
                t.start()
                assert not ran.wait(0.2), f"{route} culled during a number read"
            assert ran.wait(2), f"{route} never ran once the read was done"
            t.join(2)
    finally:
        engine.compute_metrics_batch, engine.cull, main._gate = real


def test_culling_models_can_be_let_go_and_come_back():
    """The number reader makes room by letting the culling models go. Culling
    afterwards must load them again and score exactly as before."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        paths = [_save(_textured(seed=21), d, "a.jpg"), _save(_textured(seed=22), d, "b.jpg")]
        before = engine.compute_metrics_batch(paths)
        engine.release_models()
        engine.release_models()                                  # twice is harmless
        assert engine._person_net is None or engine._person_net is False
        assert all(h.detector is None for h in list(engine._face_holders))
        after = engine.compute_metrics_batch(paths)
        assert after == before, "scores changed after the models were reloaded"


def test_numbers_are_read_only_after_the_culling_models_are_let_go():
    """The order is the whole point: people are found in every photo first, the
    culling models are let go, and only then is the reader used. Afterwards the
    reader is let go too."""
    import io
    import main

    class Upload:
        def __init__(self, name):
            self.filename, self.file = name, io.BytesIO(b"x")

    calls = []
    real = (main._number_reading_installed, jersey.find_torsos, jersey.read_torsos,
            jersey.release, engine.release_models)
    main._number_reading_installed = lambda: True
    jersey.find_torsos = lambda path: calls.append("find") or ["torso"]
    jersey.read_torsos = lambda torsos, roster, debug=False: calls.append("read") or []
    jersey.release = lambda: calls.append("reader let go")
    engine.release_models = lambda: calls.append("culling models let go")
    try:
        main.numbers_upload(files=[Upload("a.jpg"), Upload("b.jpg")], roster="8")
    finally:
        (main._number_reading_installed, jersey.find_torsos, jersey.read_torsos,
         jersey.release, engine.release_models) = real
    assert calls == ["find", "find", "culling models let go", "read", "read", "reader let go"], calls


def test_each_request_leaves_its_memory_by_step_for_health():
    """The server's memory cannot be reproduced on a development machine, so
    each heavy request records what it held at each step, and /health shows it."""
    import main

    readings = iter([100.0, 100.0, 180.0, 150.0] + [150.0] * 50)
    real = main._now_mb
    main._now_mb = lambda: next(readings)
    try:
        watch = main._Watch("test")
        watch.mark("middle")
        watch.done()
    finally:
        main._now_mb = real
    steps = main._last_memory.pop("test")
    assert [x["step"] for x in steps] == ["start", "middle", "end"], steps
    assert steps[0]["now_mb"] == 100 and steps[1]["now_mb"] in (100, 180, 150), steps
    assert all(x["most_since_last_step_mb"] >= x["now_mb"] for x in steps), steps
    assert "last" in main.health()["memory"]


def test_unreadable_files_are_counted_not_fatal():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        junk = d / "junk.jpg"
        junk.write_bytes(b"not an image at all")
        ok = _save(_textured(seed=11), d, "ok.jpg")
        metrics = engine.compute_metrics_batch([junk, ok])
        result = engine.rank_metrics(metrics, blur_threshold=0.0, top_n=5,
                                     duplicate_threshold=0)
        assert result["unreadable_skipped"] == 1
        assert result["total"] == 2
        assert [k["filename"] for k in result["keepers"]] == ["ok.jpg"]


def test_v2_ranker_still_puts_sharp_above_soft():
    """The regression the two-stage change could plausibly cause.

    Stage two dropped sharpness from the RANKING entirely, on the evidence that
    among frames which already passed the gate it predicts the photographer's
    preference slightly negatively. The risk that creates is specific: a soft
    frame is now held back only by the multiplicative gate, so if that gate were
    ever loosened, a blurry photo with a clean background could outrank a sharp
    one. Handing a photographer a blurry keeper is the single worst thing this
    app can do, so it gets a test rather than an argument.

    Needs more than LEARNED_MIN_BATCH frames or the learned ranker silently
    falls back to legacy and this would pass without testing anything. That is
    exactly why the older two-frame sharp-vs-blurred test does not cover it.
    """
    # Force v2 rather than asserting it is the default. v2 ships default-OFF
    # (the live ranker is validated on selection, v2 only on ordering), but its
    # behaviour must stay correct for whenever that flips, so the test sets the
    # mode it is testing instead of depending on a product decision.
    saved = engine.RANKER
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        paths, sharp_names = [], set()
        for s in range(6):
            base = _textured(seed=s + 20)
            p = _save(base, d, f"sharp{s}.jpg")
            paths.append(p)
            sharp_names.add(p.name)
            paths.append(_save(base.filter(ImageFilter.GaussianBlur(7)), d,
                               f"soft{s}.jpg"))
        try:
            engine.RANKER = "v2"
            metrics = engine.compute_metrics_batch(paths)
            assert len(metrics) >= engine.LEARNED_MIN_BATCH, "batch too small for v2"
            result = engine.rank_metrics(metrics, blur_threshold=40.0, top_n=12,
                                         duplicate_threshold=0)
        finally:
            engine.RANKER = saved
        order = [k["filename"] for k in result["keepers"]]
        rejected = set(result["rejected"])
        # No sharp frame may be discarded.
        assert not (sharp_names & rejected), f"gate deleted sharp frames: {sharp_names & rejected}"
        # Every surviving sharp frame must outrank every surviving soft one.
        sharp_ranks = [i for i, n in enumerate(order) if n in sharp_names]
        soft_ranks = [i for i, n in enumerate(order) if n not in sharp_names]
        if sharp_ranks and soft_ranks:
            assert max(sharp_ranks) < min(soft_ranks), (
                f"a soft frame outranked a sharp one under v2: {order}")


def test_ranker_can_be_reverted_without_a_deploy():
    """CLUTCHCULL_RANKER=legacy must fully restore the old ordering, because
    that env var is the entire rollback plan if the learned weights turn out to
    suit one photographer rather than photographers."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        paths = [_save(_textured(seed=s + 40), d, f"f{s}.jpg") for s in range(10)]
        metrics = engine.compute_metrics_batch(paths)
        saved = engine.RANKER
        try:
            engine.RANKER = "v2"
            v2 = [k["filename"] for k in engine.rank_metrics(
                metrics, blur_threshold=0.0, top_n=10, duplicate_threshold=0)["keepers"]]
            engine.RANKER = "legacy"
            lg = [k["filename"] for k in engine.rank_metrics(
                metrics, blur_threshold=0.0, top_n=10, duplicate_threshold=0)["keepers"]]
        finally:
            engine.RANKER = saved
        assert sorted(v2) == sorted(lg), "a mode changed WHICH frames survive, not just order"
        # Scores must actually differ, otherwise the flag is not wired up and
        # the rollback would be a no-op that looks like it worked. Needs RANKER
        # forced on, because _learned_scores returns None when it is off and
        # that None would read as "wired up correctly" when it means the
        # opposite.
        saved2 = engine.RANKER
        try:
            engine.RANKER = "v2"
            scores, parts = engine._learned_scores(
                [engine._dict_to_candidate(m) for m in metrics])
        finally:
            engine.RANKER = saved2
        assert scores is not None and parts is not None
        assert len(set(np.round(scores, 6))) > 1, "learned scores are all identical"


def test_breakdown_survives_a_change_of_feature_set():
    """Pins a crash that happened for real.

    score_breakdown was built from a hardcoded list of four feature names. The
    first time LEARNED_WEIGHTS changed, add_scores raised KeyError on the whole
    batch, which would have been a production outage triggered by nothing but a
    weight update. It is now derived from the weights themselves.

    Driven by mutating LEARNED_WEIGHTS to a deliberately odd set, because
    asserting on today's set would pass for the wrong reason."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        paths = [_save(_textured(seed=s + 60), d, f"f{s}.jpg") for s in range(10)]
        metrics = engine.compute_metrics_batch(paths)
        saved = engine.LEARNED_WEIGHTS
        try:
            # Includes a feature with no _LEARNED_BADGE entry on purpose: an
            # unmapped name must fall through to itself, not vanish or raise.
            engine.LEARNED_WEIGHTS = {"contrast": +0.5, "subject_area": -0.3}
            res = engine.rank_metrics(metrics, blur_threshold=0.0, top_n=10,
                                      duplicate_threshold=0)
        finally:
            engine.LEARNED_WEIGHTS = saved
        assert len(res["keepers"]) == 10, res
        for k in res["keepers"]:
            assert k["breakdown"], f"empty breakdown for {k['filename']}"
            assert k["badge"], f"no badge for {k['filename']}"


def test_learned_log_matches_the_training_transform():
    """The weights were fitted against tools/cross_shoot.py's log1p list. If the
    two ever diverge, inputs are mis-scaled and the ranking is wrong with
    nothing reporting an error. cross_shoot now imports this set; this test
    fails loudly if someone re-introduces a local copy."""
    src = (Path(__file__).resolve().parent.parent
           / "tools" / "cross_shoot.py").read_text()
    assert "engine.LEARNED_LOG" in src, (
        "cross_shoot.py must use engine.LEARNED_LOG, not its own list")
    # Everything log-transformed must be a raw variance-like quantity. A ratio
    # already bounded near 0-1 would be squashed to near-zero spread.
    for f in engine.LEARNED_LOG:
        assert f not in ("detail_ratio", "face_score", "subject_area",
                         "exposure_balance", "off_center", "edge_contact"), (
            f"{f} is already bounded; log1p would destroy its spread")


def test_new_features_are_bounded_and_present():
    """subject_area and separation were added because the photographer's own
    description of a good frame ('blurry background, clear subject, large in
    frame') was not measurable at all: the subject box was computed and then
    discarded. These pin the two invariants worth pinning."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        metrics = engine.compute_metrics_batch([
            _save(_textured(seed=7), d, "a.jpg"),
            _save(_textured(seed=7).filter(ImageFilter.GaussianBlur(6)), d, "b.jpg"),
        ])
        for m in metrics:
            assert "subject_area" in m and "separation" in m, f"missing on {m['filename']}"
            # A fraction of the frame cannot leave 0-1 no matter where
            # _pick_subject puts the box, including its out-of-frame fallbacks.
            assert 0.0 <= m["subject_area"] <= 1.0, m["subject_area"]
            # The +1 denominator in `separation` exists so a perfectly smooth
            # background cannot divide by zero. Also checks it is not NaN.
            assert m["separation"] >= 0.0 and m["separation"] == m["separation"]


def test_cached_metrics_without_new_fields_still_rank():
    """The /rank endpoint replays metrics the BROWSER stored, so a session that
    began before these fields existed must not KeyError. This is the exact
    class of break that would hit users mid-cull rather than on deploy."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        metrics = engine.compute_metrics_batch([
            _save(_textured(seed=11), d, "a.jpg"),
            _save(_textured(seed=12), d, "b.jpg"),
        ])
        stale = [{k: v for k, v in m.items()
                  if k not in ("subject_area", "separation")} for m in metrics]
        result = engine.rank_metrics(stale, blur_threshold=0.0, top_n=5,
                                     duplicate_threshold=0)
        assert len(result["keepers"]) == 2, result


# --- plain-python runner ----------------------------------------------------
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  ok    {t.__name__}")
        except AssertionError:
            failed += 1
            print(f"  FAIL  {t.__name__}")
            traceback.print_exc(limit=2)
        except Exception:
            failed += 1
            print(f"  ERROR {t.__name__}")
            traceback.print_exc(limit=2)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
