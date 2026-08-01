"""Fara1.5-27B CUA harness — drives Playwright against an allow-listed host.

Faithful port of microsoft/fara `Fara15Agent` semantics:
  - system prompt = identity + critical points + Nous fn-call template
  - screenshot resized via smart_resize(factor = patch * merge = 32)
  - the model emits coordinates in a normalized 0..1000 display space
  - history keeps only the most recent `max_n_images` screenshots

Safety deviations from upstream (deliberate — this runs unsandboxed):
  - `visit_url` / `web_search` are restricted to an allow-list of hosts
  - every action is appended to a JSONL trace next to the screenshots

Localization (`--localize`)
--------------------------
Fara is vision-only and English-only ("Languages other than English" is listed
out-of-scope on the model card), so on a Korean UI it misreads labels and
cannot type Korean at all. Rather than feed it a text sidecar — which would
hand the agent DOM knowledge a real user never has, quietly changing what the
run measures — `--localize` rewrites the RENDERED PAGE to English before the
screenshot. The agent still perceives exactly one thing: pixels. Clicks stay
correct because the screenshot and the click target come from the same
post-swap DOM.

Read the two modes as answering different questions:
  default      "can a vision-only agent operate this Korean app?"
  --localize   "does this app's flow/content hold up, language aside?"
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import math
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from openai import OpenAI
from PIL import Image
from playwright.sync_api import sync_playwright

# ---------------------------------------------------------------- constants

DISPLAY_SIZE = 1000  # FARA_DISPLAY_SIZE — normalized coord space the model emits
PATCH_SIZE, MERGE_SIZE = 16, 2
IMAGE_FACTOR = PATCH_SIZE * MERGE_SIZE  # 32
MIN_PIXELS, MAX_PIXELS = 3136, 12845056
VIEWPORT_W, VIEWPORT_H = 1440, 900  # resolution Fara is most reliably grounded at
MAX_N_IMAGES = 3
CLICK_SETTLE_MS = 1200  # long enough for this app's chip -> sent-message transition
FP_SIZE = (160, 100)    # click-effect thumbnail; fine enough to see one text line
FP_DELTA, FP_MIN_CELLS = 10, 12  # per-cell luma delta, and how many must move
USER_MESSAGE = "Here is the next screenshot. Think about what to do next."

IDENTITY = """\
You are Fara, a computer use agent (CUA) specialized for web browsers. \
You are developed by Microsoft AI Frontiers. You assist users with \
completing and automating tasks that require the use of a web browser.

The model was trained in the timeframe of January - April 2026. You can \
effectively perform tasks even beyond this range by accessing the web \
browser and using the latest information on the live web. But your \
knowledge cutoff is limited to early 2026, so you may not be aware of \
events or developments that occurred after that time, without explicitly \
browsing and searching for latest information on the web.

This edition of the model was trained using SFT on top of \
Qwen3.5-27B, using a synthetic data mixture generated and \
developed by Microsoft AI Frontiers."""

CRITICAL_POINTS = """\
A critical point is a situation where we must pause and request information or confirmation from the user before \
proceeding. There are three types:

Case 1: Missing User Information — The task requires personal information that the user has not provided (e.g., email, \
phone number, address, payment details). Never fabricate or assume personal information. Fill in only what the user has \
explicitly provided, then pause and ask for any missing required fields. (e.g., form requires phone number but user \
only gave name and email -> fill name and email, then ask for phone number.) If the user has provided all required \
information, proceed without stopping.

Case 2: Underspecified Task — The task description is ambiguous or missing details needed to make a decision at the \
current step. Pause and ask for clarification. (e.g., user asks to book a flight but doesn't specify destination -> \
ask for destination.) If the user's instructions contain all information needed for the current decision, proceed \
without stopping.

Case 3: Irreversible Action — We are about to perform an action that cannot be undone (e.g., submitting a form, \
completing a purchase, sending a message, deleting data). If the user explicitly authorized the action (e.g., "submit \
the form", "complete the purchase", "you have my permission to submit") -> proceed without stopping. If the user did \
NOT explicitly authorize the action -> stop and ask for confirmation. (e.g., "fill out a form" with no mention of \
submitting -> fill the form, then ask before submitting; "fill out and submit a form" -> fill and submit without \
stopping.)

Only stop at a critical point if (1) required information is missing, (2) the task is ambiguous, OR (3) an irreversible \
action lacks explicit user authorization. If the user has provided all necessary information AND explicitly authorized \
the action, proceed without interruption."""

FN_CALL_FORMAT = (
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    "{tool_descs}\n"
    "</tools>\n"
    "\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{{"name": <function-name>, "arguments": <args-json-object>}}\n'
    "</tool_call>"
)

TOOL_DESCRIPTION = f"""
Use a mouse and keyboard to interact with a computer, and take screenshots.
* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.
* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.
* The screen's resolution is {DISPLAY_SIZE}x{DISPLAY_SIZE}.
* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.
* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges.
""".strip()

ACTION_ENUM = [
    "key", "type", "mouse_move", "left_click", "left_click_drag", "right_click",
    "double_click", "triple_click", "scroll", "hscroll", "visit_url", "history_back",
    "web_search", "read_page_answer_question", "pause_and_memorize_fact",
    "ask_user_question", "wait", "terminate",
]

ACTION_DESC = """
The action to perform. The available actions are:
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order. Includes "Enter", "Alt", "Shift", "Tab", "Control", "Backspace", "Delete", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageDown", "PageUp", "Shift", etc.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button.
* `double_click`: Double-click the left mouse button.
* `right_click`: Click the right mouse button.
* `triple_click`: Triple-click the left mouse button (e.g. to select a line of text).
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `visit_url`: Visit a specified URL.
* `history_back`: Go back to the previous page in the browser history.
* `web_search`: Perform a web search with a specified query.
* `read_page_answer_question`: Read the current page content and answer a question about it.
* `pause_and_memorize_fact`: Pause and memorize a fact for future reference.
* `ask_user_question`: Ask the user a clarifying question and wait for a response.
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and provide the final answer.
""".strip()

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "computer_use",
        "description": TOOL_DESCRIPTION,
        "parameters": {
            "properties": {
                "action": {"description": ACTION_DESC, "enum": ACTION_ENUM, "type": "string"},
                "keys": {"description": "Required only by `action=key`.", "type": "array"},
                "text": {"description": "Required only by `action=type`.", "type": "string"},
                "coordinate": {
                    "description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required by `action=left_click`, `action=double_click`, `action=right_click`, `action=triple_click`, `action=left_click_drag`, and `action=mouse_move`.",
                    "type": "array",
                },
                "pixels": {
                    "description": "The amount of scrolling to perform. Positive values scroll up, negative values scroll down. Required only by `action=scroll` and `action=hscroll`.",
                    "type": "number",
                },
                "url": {"description": "The URL to visit. Required only by `action=visit_url`.", "type": "string"},
                "query": {"description": "The query to search for. Required only by `action=web_search`.", "type": "string"},
                "fact": {"description": "The fact to remember for the future. Required only by `action=pause_and_memorize_fact`.", "type": "string"},
                "question": {"description": "The question to ask. Required by `action=read_page_answer_question` and `action=ask_user_question`.", "type": "string"},
                "time": {"description": "The seconds to wait. Required only by `action=wait`.", "type": "number"},
                "answer": {"description": "The final answer for the task. Required only by `action=terminate`.", "type": "string"},
            },
            "required": ["action"],
            "type": "object",
        },
    },
}

SYSTEM_PROMPT = (
    IDENTITY + "\n\n" + CRITICAL_POINTS + "\n\n"
    + FN_CALL_FORMAT.format(tool_descs=json.dumps(TOOL_SCHEMA, ensure_ascii=False))
)

# ---------------------------------------------------------------- helpers


def round_by_factor(n: float, f: int) -> int:
    return round(n / f) * f


def ceil_by_factor(n: float, f: int) -> int:
    return math.ceil(n / f) * f


def floor_by_factor(n: float, f: int) -> int:
    return math.floor(n / f) * f


def smart_resize(height: int, width: int, factor: int = IMAGE_FACTOR,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """Qwen-VL smart resize: dims divisible by `factor`, pixel budget respected."""
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def parse_thoughts_and_action(message: str) -> tuple[str, dict]:
    """Split `thoughts <tool_call>{json}</tool_call>` the way upstream does."""
    if "<tool_call>" not in message:
        raise ValueError(f"no <tool_call> in response: {message[:400]}")
    thoughts, _, rest = message.partition("<tool_call>")
    action_text = rest.split("</tool_call>")[0].strip()
    try:
        action = json.loads(action_text)
    except json.JSONDecodeError:
        action = ast.literal_eval(action_text)
    return thoughts.strip(), action


# Fara key names -> Playwright key names (mostly identical; these are the gaps).
KEY_ALIASES = {
    "Control": "Control", "Ctrl": "Control", "Cmd": "Meta", "Command": "Meta",
    "Return": "Enter", "Esc": "Escape", "Space": " ", "Del": "Delete",
}

# ---------------------------------------------------------------- localization

_COLLECT_JS = """() => {
  const HANGUL = /[\\uac00-\\ud7a3]/;
  const out = new Set();
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const t = walk.currentNode.nodeValue.trim();
    if (t && HANGUL.test(t)) out.add(t);
  }
  for (const el of document.querySelectorAll('[placeholder],[aria-label],[title]')) {
    for (const a of ['placeholder', 'aria-label', 'title']) {
      const v = (el.getAttribute(a) || '').trim();
      if (v && HANGUL.test(v)) out.add(v);
    }
  }
  return [...out];
}"""

_APPLY_JS = """(map) => {
  let n = 0;
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walk.nextNode()) nodes.push(walk.currentNode);
  for (const node of nodes) {
    const t = node.nodeValue.trim();
    if (t && map[t]) { node.nodeValue = node.nodeValue.replace(t, map[t]); n++; }
  }
  for (const el of document.querySelectorAll('[placeholder],[aria-label],[title]')) {
    for (const a of ['placeholder', 'aria-label', 'title']) {
      const v = (el.getAttribute(a) || '').trim();
      if (v && map[v]) { el.setAttribute(a, map[v]); n++; }
    }
  }
  return n;
}"""


# Templated strings — matched by rule, never cached, because the value space is
# unbounded (every "N시간 전" would otherwise become a permanent glossary entry).
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^방금\s*전$"), "just now"),
    (re.compile(r"^(\d+)\s*초\s*전$"), r"\1s ago"),
    (re.compile(r"^(\d+)\s*분\s*전$"), r"\1m ago"),
    (re.compile(r"^(\d+)\s*시간\s*전$"), r"\1h ago"),
    (re.compile(r"^(\d+)\s*일\s*전$"), r"\1d ago"),
    (re.compile(r"^(\d+)\s*개월\s*전$"), r"\1mo ago"),
    (re.compile(r"^총\s*(\d+)\s*건$"), r"\1 total"),
    (re.compile(r"^(\d+)\s*건$"), r"\1 items"),
]


class Localizer:
    """Rewrites the rendered page's Korean text to English, in place.

    Three tiers, cheapest first:

      1. `glossary.json` — the app's stable UI vocabulary. Covers nearly every
         run at zero latency and keeps two runs of the same task textually
         identical, which matters when you diff traces.
      2. `_PATTERNS` — templated strings ("3시간 전"). Resolved by rule and
         deliberately NOT persisted; caching them would grow the glossary
         without bound.
      3. the local LLM — consulted only for genuinely new strings (chat titles,
         streamed answers), with the result written back to the glossary.

    With no translator reachable, tiers 1–2 still apply and the rest stays
    Korean — degraded, never broken.
    """

    def __init__(self, path: Path, client: OpenAI | None = None, model: str | None = None):
        self.path = path
        self.client, self.model = client, model
        self.map: dict[str, str] = {}
        if path.exists():
            self.map = json.loads(path.read_text(encoding="utf-8"))
        self.runtime: dict[str, str] = {}  # pattern hits — not persisted
        self.missed: set[str] = set()

    @staticmethod
    def _by_pattern(s: str) -> str | None:
        for rx, rep in _PATTERNS:
            if rx.match(s):
                return rx.sub(rep, s)
        return None

    def sync(self, page) -> int:
        """Translate anything new on the page, then apply the whole mapping."""
        try:
            found = page.evaluate(_COLLECT_JS)
        except Exception:
            return 0

        unknown = []
        for s in found:
            if s in self.map or s in self.runtime or s in self.missed:
                continue
            hit = self._by_pattern(s)
            if hit is not None:
                self.runtime[s] = hit
            else:
                unknown.append(s)

        if unknown and self.client is not None:
            self._extend(unknown)
        elif unknown:
            self.missed.update(unknown)

        try:
            return page.evaluate(_APPLY_JS, {**self.map, **self.runtime})
        except Exception:
            return 0

    def _extend(self, strings: list[str]) -> None:
        """Ask the local model for the missing labels; cache whatever comes back."""
        batch = strings[:40]
        prompt = (
            "You are localizing a laboratory-consumables web app UI from Korean to English.\n"
            "Translate each string to natural, SHORT English suitable for the same UI slot.\n"
            "Keep numbers, units and Latin product terms unchanged.\n"
            "Reply with ONLY a JSON object mapping each original string to its translation.\n\n"
            + json.dumps(batch, ensure_ascii=False)
        )
        try:
            r = self.client.chat.completions.create(
                model=self.model, temperature=0.0, max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = (r.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", raw, re.S)
            got = json.loads(m.group(0)) if m else {}
        except Exception as e:
            print(f"       [localize] translator unavailable ({type(e).__name__}); "
                  f"leaving {len(batch)} strings in Korean", flush=True)
            self.missed.update(batch)
            return

        added = {k: v for k, v in got.items() if isinstance(v, str) and v.strip()}
        self.map.update(added)
        self.missed.update(s for s in batch if s not in added)
        if added:
            self.path.write_text(
                json.dumps(self.map, ensure_ascii=False, indent=1, sort_keys=True),
                encoding="utf-8",
            )
            print(f"       [localize] +{len(added)} terms cached "
                  f"({len(self.map)} total)", flush=True)


class FaraCUA:
    def __init__(self, client: OpenAI, model: str, page, out_dir: Path,
                 allowed_hosts: set[str], max_rounds: int = 20,
                 localizer: Localizer | None = None):
        self.client, self.model, self.page = client, model, page
        self.out_dir = out_dir
        self.allowed_hosts = allowed_hosts
        self.max_rounds = max_rounds
        self.localizer = localizer
        self.history: list[dict] = []
        self.facts: list[str] = []
        self.pending_observation = ""
        self.trace: list[dict] = []
        self.step = 0
        self.start_url = ""  # set by run(); history_back falls back to it

    # -------------------------------------------------- perception

    def screenshot(self) -> Image.Image:
        if self.localizer is not None:
            self.localizer.sync(self.page)
        raw = self.page.screenshot(type="png")
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        h, w = smart_resize(img.height, img.width)
        return img.resize((w, h))

    def save_shot(self, name: str) -> None:
        self.page.screenshot(path=str(self.out_dir / name), type="png")

    # -------------------------------------------------- click feedback

    def _fingerprint(self) -> bytes:
        """A greyscale thumbnail of the viewport.

        Deliberately derived from PIXELS, not the DOM. The whole point of this
        harness is that the agent perceives what a human perceives; "did the
        screen change" has to come from the same channel, or the observation
        would be smuggling in page knowledge no user has.
        """
        raw = self.page.screenshot(type="png")
        return Image.open(io.BytesIO(raw)).convert("L").resize(FP_SIZE).tobytes()

    @staticmethod
    def _screen_changed(before: bytes, after: bytes) -> bool:
        """True if a localised region moved, not just if the mean shifted.

        A mean-delta test needs the whole frame to change and so misses the
        very cases worth reporting: on a calibration page whose only feedback
        was one line of small text, every click — including two that landed
        within 2 px of the target centre — was scored "unchanged", and the
        agent duly abandoned coordinates that were already correct. Count
        materially different cells instead, so a small but real update counts
        while antialiasing and caret blink do not.
        """
        if len(before) != len(after):
            return True
        moved = sum(1 for a, b in zip(before, after) if abs(a - b) > FP_DELTA)
        return moved >= FP_MIN_CELLS

    # -------------------------------------------------- coordinates

    @staticmethod
    def proc_coords(coord) -> tuple[int, int]:
        """0..1000 normalized display space -> viewport pixels."""
        x, y = float(coord[0]), float(coord[1])
        return (int(x * VIEWPORT_W / DISPLAY_SIZE), int(y * VIEWPORT_H / DISPLAY_SIZE))

    # -------------------------------------------------- history

    def trimmed_history(self) -> list[dict]:
        """Keep images only on the most recent MAX_N_IMAGES image-bearing turns."""
        idxs = [i for i, m in enumerate(self.history)
                if isinstance(m.get("content"), list)
                and any(p["type"] == "image_url" for p in m["content"])]
        drop = set(idxs[:-MAX_N_IMAGES]) if len(idxs) > MAX_N_IMAGES else set()
        out = []
        for i, m in enumerate(self.history):
            if i in drop:
                text = "".join(p["text"] for p in m["content"] if p["type"] == "text")
                out.append({"role": m["role"], "content": f"[screenshot omitted]\n{text}"})
            else:
                out.append(m)
        return out

    def call_model(self, max_tokens: int = 1536) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.trimmed_history()
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.0, max_tokens=max_tokens,
        )
        return r.choices[0].message.content or ""

    # -------------------------------------------------- actions

    def host_allowed(self, url: str) -> bool:
        try:
            return (urlparse(url).hostname or "") in self.allowed_hosts
        except ValueError:
            return False

    def dispatch(self, action: str, args: dict) -> tuple[bool, str]:
        """Returns (is_stop, observation). Coordinates already in viewport px."""
        page = self.page
        if action in ("left_click", "double_click", "right_click", "triple_click",
                      "mouse_move", "left_click_drag"):
            x, y = self.proc_coords(args["coordinate"])
            # A miss and a hit are indistinguishable from the return value alone,
            # so a missed click used to be reported as success and the agent had
            # to re-derive the truth from the next screenshot. On a chip grid it
            # got that wrong repeatedly: one run walked itself off the app with
            # `history_back` after two misses. Snapshot before/after instead and
            # say plainly whether anything moved.
            before = self._fingerprint() if action != "mouse_move" else None
            if action == "left_click":
                page.mouse.click(x, y)
            elif action == "double_click":
                page.mouse.dblclick(x, y)
            elif action == "right_click":
                page.mouse.click(x, y, button="right")
            elif action == "triple_click":
                page.mouse.click(x, y, click_count=3)
            elif action == "mouse_move":
                page.mouse.move(x, y)
            else:
                page.mouse.down(); page.mouse.move(x, y); page.mouse.up()
            done = f"I performed {action} at coordinates ({x}, {y})."
            if before is None:
                return False, done
            page.wait_for_timeout(CLICK_SETTLE_MS)
            if self._screen_changed(before, self._fingerprint()):
                return False, done
            return False, (
                f"{done} Nothing on the screen changed within "
                f"{CLICK_SETTLE_MS / 1000:.1f}s. The click may have landed outside "
                f"the intended control, or the control may simply be slow — check "
                f"the next screenshot before deciding. If the target has not "
                f"moved, click its CENTRE again rather than shifting your "
                f"coordinates by a guessed offset; do not navigate away, and do "
                f"not use history_back to recover.")

        if action == "type":
            text = str(args.get("text", args.get("text_value", "")))
            page.keyboard.type(text, delay=20)
            return False, f"I typed '{text}'."

        if action == "key":
            keys = args.get("keys", []) or []
            mapped = [KEY_ALIASES.get(k, k) for k in keys]
            page.keyboard.press("+".join(mapped) if len(mapped) > 1 else (mapped[0] if mapped else ""))
            return False, f"I pressed the following keys: {keys}"

        if action in ("scroll", "hscroll"):
            px = int(args.get("pixels", 0))
            span = VIEWPORT_H if action == "scroll" else VIEWPORT_W
            px = int(px * span / DISPLAY_SIZE)
            # Fara: positive == up. Playwright wheel: positive deltaY == down.
            if action == "scroll":
                page.mouse.wheel(0, -px)
                return False, f"I scrolled {'up' if px > 0 else 'down'}."
            page.mouse.wheel(-px, 0)
            return False, f"I scrolled horizontally by {px} pixels."

        if action == "visit_url":
            url = args.get("url", "")
            target = url if url.startswith(("http://", "https://")) else "https://" + url
            if not self.host_allowed(target):
                return False, (f"Navigation to {target} was BLOCKED by the evaluation "
                               f"allow-list. Only these hosts are reachable: "
                               f"{sorted(self.allowed_hosts)}. Stay within the app under test.")
            page.goto(target, wait_until="domcontentloaded", timeout=30000)
            return False, f"I navigated to {url}."

        if action == "web_search":
            return False, ("Web search is DISABLED — this is an offline, air-gapped "
                           "evaluation of a single internal application. Continue using "
                           "only the app currently open in the browser.")

        if action == "history_back":
            # `visit_url` is allow-listed but going BACK was not, and back is the
            # move an agent reaches for after a bad click. One step past the
            # first app page lands on about:blank, which has no address bar in
            # headless Chromium — the agent then spent every remaining round
            # trying to type a URL into a window that has none. Bound it to the
            # same allow-list and return to the app instead of stranding the run.
            page.go_back(wait_until="domcontentloaded", timeout=30000)
            if self.host_allowed(page.url):
                return False, "I clicked the browser back button."
            page.go_forward(wait_until="domcontentloaded", timeout=30000)
            if not self.host_allowed(page.url):
                page.goto(self.start_url, wait_until="domcontentloaded", timeout=30000)
            return False, ("Going back would have left the application under test, "
                           "so the browser stayed on it. There is no page before "
                           "this one to return to — recover inside the app itself.")

        if action == "read_page_answer_question":
            question = str(args.get("question", ""))
            if self.localizer is not None:
                self.localizer.sync(page)
            text = page.evaluate("() => document.body.innerText")[:12000]
            r = self.client.chat.completions.create(
                model=self.model, temperature=0.0, max_tokens=512,
                messages=[{"role": "user", "content":
                           f"Page content:\n{text}\n\nQuestion: {question}\nAnswer concisely."}],
            )
            answer = (r.choices[0].message.content or "").strip()
            return False, f"I read the page to answer: {question}\nAnswer: {answer}"

        if action == "pause_and_memorize_fact":
            fact = str(args.get("fact", ""))
            self.facts.append(fact)
            return False, f"I memorized the following fact: {fact}"

        if action == "wait":
            secs = float(args.get("time", args.get("duration", 3.0)))
            page.wait_for_timeout(min(secs, 10) * 1000)
            return False, f"I waited {secs}s."

        if action == "ask_user_question":
            return True, f"I asked the user: {args.get('question', '')}"

        if action == "terminate":
            return True, str(args.get("answer", ""))

        raise ValueError(f"Unknown action: {action}")

    # -------------------------------------------------- loop

    def run(self, task: str, start_url: str) -> dict:
        self.start_url = start_url
        self.page.goto(start_url, wait_until="domcontentloaded", timeout=30000)
        self.page.wait_for_timeout(2500)

        shot = self.screenshot()
        self.save_shot("step_00_pre.png")
        self.history.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": to_data_url(shot)}},
            {"type": "text", "text": task},
        ]})

        final, status = "<no_answer>", "max_rounds"
        for step in range(1, self.max_rounds + 1):
            self.step = step
            if step > 1:
                shot = self.screenshot()
                self.save_shot(f"step_{step:02d}_pre.png")
                url = self.page.url[:100]
                obs = self.pending_observation
                self.pending_observation = ""
                text = f"Current URL: {url}\n" + (f"{obs}\n{USER_MESSAGE}" if obs else USER_MESSAGE)
                self.history.append({"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": to_data_url(shot)}},
                    {"type": "text", "text": text},
                ]})

            t0 = time.time()
            try:
                raw = self.call_model()
            except Exception as e:
                status, final = "model_error", f"{type(e).__name__}: {e}"
                self.trace.append({"step": step, "error": final})
                break
            latency = round(time.time() - t0, 1)
            self.history.append({"role": "assistant", "content": raw})

            try:
                thoughts, call = parse_thoughts_and_action(raw)
                args = call.get("arguments", {})
                action = args.get("action", "")
            except Exception as e:
                status, final = "parse_error", f"{type(e).__name__}: {e}"
                self.trace.append({"step": step, "raw": raw[:2000], "error": final})
                break

            print(f"  [{step:02d}] ({latency}s) {action} :: {thoughts[:150]}", flush=True)

            try:
                is_stop, obs = self.dispatch(action, args)
            except Exception as e:
                obs, is_stop = f"The action failed: {type(e).__name__}: {e}", False

            self.trace.append({
                "step": step, "latency_s": latency, "thoughts": thoughts,
                "action": action, "args": {k: v for k, v in args.items() if k != "thoughts"},
                "url": self.page.url, "observation": obs,
            })
            print(f"       -> {obs[:200]}", flush=True)

            if is_stop:
                final = obs
                status = "terminated" if action == "terminate" else "asked_user"
                self.save_shot(f"step_{step:02d}_final.png")
                break
            self.pending_observation = obs
            try:
                self.page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass

        return {"status": status, "final_answer": final, "steps": len(self.trace),
                "facts": self.facts, "trace": self.trace}


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Run a Fara1.5 CUA task against one allow-listed host.")
    ap.add_argument("--task", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1", help="Fara server (OpenAI-compatible)")
    ap.add_argument("--model", default="fara")
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--out", default=str(here / "runs"))
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--localize", action="store_true",
                    help="rewrite the page's Korean text to English before each screenshot")
    ap.add_argument("--glossary", default=str(here / "glossary.json"))
    ap.add_argument("--translator-base-url", default="http://127.0.0.1:11234/v1",
                    help="local OpenAI-compatible endpoint used to EXTEND the glossary")
    ap.add_argument("--translator-model", default="qwen3.6-27b-mlx-4bit")
    a = ap.parse_args()

    out_dir = Path(a.out) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed = {urlparse(a.url).hostname, "127.0.0.1", "localhost"} - {None}

    client = OpenAI(base_url=a.base_url, api_key="not-needed", timeout=1800)

    localizer = None
    if a.localize:
        tclient = OpenAI(base_url=a.translator_base_url, api_key="not-needed", timeout=300)
        localizer = Localizer(Path(a.glossary), tclient, a.translator_model)
        print(f"== localize ON — glossary {Path(a.glossary).name} "
              f"({len(localizer.map)} terms) ==", flush=True)

    print(f"== {a.name} ==\nTASK: {a.task}\nURL:  {a.url}\n", flush=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not a.headed, args=["--disable-dev-shm-usage"])
        ctx = browser.new_context(viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
                                  ignore_https_errors=True, locale="ko-KR")
        page = ctx.new_page()
        agent = FaraCUA(client, a.model, page, out_dir, allowed, a.max_rounds, localizer)
        try:
            result = agent.run(a.task, a.url)
        finally:
            browser.close()

    result["task"], result["name"], result["url"] = a.task, a.name, a.url
    result["localized"] = bool(a.localize)
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSTATUS: {result['status']}\nANSWER: {result['final_answer'][:1500]}", flush=True)
    print(f"trace + screenshots: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
