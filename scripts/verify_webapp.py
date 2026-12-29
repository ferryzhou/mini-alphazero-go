"""End-to-end Playwright Chromium verification for docs/play.html.

Serves docs/ over local HTTP (zero backend), runs real browser games against:
  1. Mini-AlphaZero 5x5 (local ONNX in Web Worker)
  2. Mini-AlphaZero 7x7 vs Pure MCTS (AI vs AI, Pause, Step, Undo, SGF)
  3. Online KataGo b10c128 on 9x9 (real Hugging Face fetch + ONNX Runtime Web)
  4. Mini-AlphaZero 7x7 vs Online KataGo 7x7 (2 plies)

Captures desktop dark, desktop light, and mobile screenshots to SCRATCH_DIR.
"""

from __future__ import annotations

import functools
import http.server
import os
import socketserver
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
SCRATCH_DIR = Path(
    os.environ.get(
        "SCREENSHOT_DIR",
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c48af35f-10fa-40ea-86d5-f37dadf062a1/scratch",
    )
)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_server():
    handler = functools.partial(QuietHandler, directory=str(DOCS_DIR))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def wait_for_move_count(page, target_count: int, timeout_s: float = 90.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        cnt = page.locator("#move-history-grid .hist-chip").count()
        if cnt >= target_count:
            return cnt
        err_vis = page.locator("#banner-error.visible").count()
        if err_vis > 0:
            raise AssertionError(
                f"Error banner shown while waiting for move {target_count}: "
                f"{page.locator('#banner-error-text').inner_text()}"
            )
        time.sleep(0.25)
    raise TimeoutError(
        f"Timed out after {timeout_s}s waiting for {target_count} moves "
        f"(got {page.locator('#move-history-grid .hist-chip').count()}; "
        f"status='{page.locator('#turn-primary-text').inner_text()} | "
        f"{page.locator('#turn-secondary').inner_text()}')"
    )


def get_moves(page) -> list[str]:
    return [t.strip() for t in page.locator("#move-history-grid .hist-chip").all_inner_texts()]


def main():
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    httpd, port = start_server()
    base_url = f"http://127.0.0.1:{port}"
    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1366, "height": 940})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: console_errors.append(f"[{msg.type}] {msg.text}")
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            print(f"[1/4] Opening {base_url}/play.html ...")
            page.goto(f"{base_url}/play.html", wait_until="domcontentloaded")
            page.wait_for_selector("#goban-container svg [data-coord='D4']", timeout=20000)

            # Wait briefly for initial 7x7 model init (not blocking)
            time.sleep(1.5)

            # Scenario 1: Human vs Mini-AlphaZero 5x5 (16 fast sims)
            print("[2/4] Testing Human vs Mini-AlphaZero 5x5 ...")
            page.locator("#size-5").click()
            page.locator("#select-black").select_option("human")
            page.locator("#select-white").select_option("az-5x5")
            page.locator("#cfg-w-sims").select_option("16")
            page.locator("#btn-start").click()
            page.wait_for_function(
                "() => document.querySelectorAll('#goban-container svg [data-coord]').length === 25 "
                "&& document.querySelector('#turn-secondary')?.textContent?.includes('Your turn')",
                timeout=45000,
            )
            page.locator("#goban-container svg [data-coord='C3']").click()
            wait_for_move_count(page, 2, timeout_s=45)
            moves_5 = get_moves(page)
            print(f"  5x5 moves: {moves_5}")
            assert "C3" in moves_5[0], f"Expected Black C3, got {moves_5[0]}"
            wr_text = page.locator("#wr-black").inner_text()
            top_rows = page.locator("#top-moves-body tr").count()
            assert wr_text != "B —", f"Winrate did not populate: {wr_text}"
            assert top_rows >= 1, "Top moves table did not populate"

            def set_theme(mode: str):
                is_light = page.evaluate("() => document.documentElement.classList.contains('light')")
                if (mode == "light" and not is_light) or (mode == "dark" and is_light):
                    page.locator("#btn-theme").click()
                    time.sleep(0.25)

            # Toggle ownership overlay and take desktop dark screenshot
            set_theme("dark")
            page.locator("#chk-ownership").check()
            time.sleep(0.3)
            page.screenshot(path=str(SCRATCH_DIR / "play_5x5_dark.png"), full_page=True)

            # Scenario 2: AI vs AI 7x7 (Mini-AlphaZero 7x7 vs Pure MCTS 50)
            print("[3/4] Testing AI vs AI (Mini-AZ 7x7 vs Pure MCTS) + Pause/Step/Undo/SGF ...")
            page.locator("#size-7").click()
            page.locator("#select-black").select_option("az-7x7")
            page.locator("#select-white").select_option("pure-mcts")
            page.locator("#cfg-b-sims").select_option("16")
            page.locator("#cfg-w-sims").select_option("50")
            page.locator("#btn-start").click()
            page.wait_for_function(
                "() => document.querySelectorAll('#goban-container svg [data-coord]').length === 49",
                timeout=15000,
            )
            wait_for_move_count(page, 4, timeout_s=60)
            page.locator("#btn-pause-resume").click()
            time.sleep(0.4)
            cnt_paused = page.locator("#move-history-grid .hist-chip").count()
            assert page.locator("#btn-pause-resume").inner_text().strip() == "Resume"
            page.locator("#btn-step").click()
            wait_for_move_count(page, cnt_paused + 1, timeout_s=45)
            cnt_after_step = page.locator("#move-history-grid .hist-chip").count()
            page.locator("#btn-undo").click()
            time.sleep(0.3)
            cnt_after_undo = page.locator("#move-history-grid .hist-chip").count()
            assert cnt_after_undo == cnt_after_step - 1, (
                f"Expected undo to reduce moves from {cnt_after_step} to {cnt_after_step - 1}, got {cnt_after_undo}"
            )
            with page.expect_download() as dl_info:
                page.locator("#btn-export-sgf").click()
            sgf_path = dl_info.value.path()
            sgf_text = Path(sgf_path).read_text()
            assert sgf_text.startswith("(;GM[1]FF[4]") and "SZ[7]" in sgf_text, f"Bad SGF: {sgf_text}"
            print(f"  7x7 AI-vs-AI OK (step={cnt_after_step}, undo={cnt_after_undo}, sgf_len={len(sgf_text)})")

            # Scenario 3: Online KataGo b10c128 on 9x9
            print("[4/4] Testing Online KataGo b10c128 on 9x9 (real Hugging Face fetch) ...")
            page.locator("#size-9").click()
            page.locator("#select-black").select_option("human")
            page.locator("#select-white").select_option("katago-online")
            page.locator("#cfg-w-sims").select_option("8")
            page.locator("#btn-start").click()
            page.wait_for_function(
                "() => document.querySelectorAll('#goban-container svg [data-coord]').length === 81 "
                "&& document.querySelector('#turn-secondary')?.textContent?.includes('Your turn')",
                timeout=120000,
            )
            page.locator("#goban-container svg [data-coord='E5']").click()
            wait_for_move_count(page, 2, timeout_s=120)
            moves_9 = get_moves(page)
            lead_9 = page.locator("#wr-lead").inner_text()
            wr_9 = page.locator("#wr-black").inner_text()
            backend_9 = page.locator("#backend-badge").inner_text()
            print(f"  KataGo 9x9 moves={moves_9}, wr={wr_9}, lead={lead_9}, backend={backend_9}")
            assert "pass" not in moves_9[1].lower(), f"KataGo should not pass on move 2: {moves_9}"
            assert "A1" not in moves_9[1] and "J9" not in moves_9[1], f"Unexpected 1-1 reply: {moves_9}"
            assert lead_9 != "—", f"Score lead did not populate: {lead_9}"

            # Capture desktop dark screenshot of 9x9 KataGo with ownership + top moves
            set_theme("dark")
            page.locator("#chk-ownership").check()
            time.sleep(0.3)
            page.screenshot(path=str(SCRATCH_DIR / "play_katago_9x9_dark.png"), full_page=True)

            # Switch to Light theme and capture screenshot
            set_theme("light")
            page.screenshot(path=str(SCRATCH_DIR / "play_katago_9x9_light.png"), full_page=True)

            # Bonus: Mini-AlphaZero 7x7 vs Online KataGo 7x7 (2 plies)
            print("[Bonus] Testing Mini-AlphaZero 7x7 vs Online KataGo 7x7 (2 plies) ...")
            page.locator("#preset-az7-vs-katago7").click()
            wait_for_move_count(page, 2, timeout_s=90)
            page.locator("#btn-pause-resume").click()
            moves_7k = get_moves(page)
            print(f"  7x7 Mini-AZ vs KataGo moves={moves_7k}")

            # Mobile viewport check (dark theme)
            set_theme("dark")
            page.set_viewport_size({"width": 390, "height": 844})
            time.sleep(0.3)
            overflow = page.evaluate(
                "() => document.documentElement.scrollWidth > window.innerWidth + 1"
            )
            page.screenshot(path=str(SCRATCH_DIR / "play_mobile_dark.png"), full_page=True)
            assert not overflow, "Horizontal overflow detected on 390px mobile viewport!"

            # Scenario 5: Full 5x5 AI-vs-AI game over + explicit WIN/LOSS card & resignation check
            print("[5/5] Testing full 5x5 Game Over WIN/LOSS card & Human-vs-AI Resign ...")
            page.set_viewport_size({"width": 1366, "height": 940})
            page.locator("#preset-az5-vs-mcts").click()
            page.wait_for_selector("#banner-gameover.visible", timeout=90000)
            time.sleep(0.3)
            headline = page.locator("#go-headline").inner_text()
            b_badge = page.locator("#go-black-badge").inner_text().strip()
            w_badge = page.locator("#go-white-badge").inner_text().strip()
            slot_b = page.locator("#outcome-black").inner_text().strip()
            slot_w = page.locator("#outcome-white").inner_text().strip()
            chip_cls = page.locator("#turn-stone-chip").get_attribute("class") or ""
            print(f"  5x5 gameover: headline={headline!r}, badges=({b_badge},{w_badge}), slots=({slot_b},{slot_w}), chip={chip_cls!r}")
            assert {b_badge, w_badge} in ({"WIN", "LOSS"}, {"DRAW"}), f"Unexpected badges: {b_badge}, {w_badge}"
            assert slot_b == b_badge and slot_w == w_badge, "Player slot outcome pills mismatch"
            assert "Wins" in headline or "Draw" in headline, f"Unexpected headline: {headline}"
            if b_badge == "WIN":
                assert "black" in chip_cls
            elif w_badge == "WIN":
                assert "white" in chip_cls
            set_theme("dark")
            page.screenshot(path=str(SCRATCH_DIR / "play_gameover_5x5_dark.png"), full_page=True)
            set_theme("light")
            page.screenshot(path=str(SCRATCH_DIR / "play_gameover_5x5_light.png"), full_page=True)

            # Verify Human vs AI Resign shows explicit White Wins by Resignation (Black LOSS, White WIN)
            page.locator("#preset-human-vs-az7").click()
            page.wait_for_function(
                "() => document.querySelectorAll('#goban-container svg [data-coord]').length === 49 "
                "&& document.querySelector('#turn-secondary')?.textContent?.includes('Your turn')",
                timeout=45000,
            )
            page.locator("#btn-resign").click()
            page.wait_for_selector("#banner-gameover.visible", timeout=5000)
            r_head = page.locator("#go-headline").inner_text()
            r_b = page.locator("#go-black-badge").inner_text().strip()
            r_w = page.locator("#go-white-badge").inner_text().strip()
            print(f"  Resign check: headline={r_head!r}, badges=({r_b},{r_w})")
            assert r_head == "White Wins by Resignation" and r_b == "LOSS" and r_w == "WIN"

            # Quick smoke check that index.html link works without errors
            page.locator("header a[href='index.html']").click()
            page.wait_for_load_state("domcontentloaded")
            assert page.locator("a[href='play.html']").count() >= 1

            browser.close()
    finally:
        httpd.shutdown()

    if page_errors:
        print("PAGE ERRORS:", *page_errors, sep="\n  ")
        sys.exit(1)
    if console_errors:
        print("CONSOLE ERRORS:", *console_errors, sep="\n  ")
        sys.exit(1)

    print("ALL PLAYWRIGHT E2E CHECKS PASSED WITH ZERO ERRORS!")
    print(f"Screenshots saved to {SCRATCH_DIR}")


if __name__ == "__main__":
    main()
