# advanced_operator_clickplus.py
"""
Continuous Vision Operator with Robust Clicking
- Opens browser first, then runs a loop: see → decide → act → verify.
- Vision model: llava:13b (auto-pulls with Windows-safe UTF-8).
- New "precise click" pipeline:
    1) Coarse locate (full screen): bounding box + center.
    2) Move smoothly near target; take a crop.
    3) Refine inside crop; confirm; click with easing.
    4) Verify with before/after screenshots.
- Includes micro-offset retries if the first click doesn't register.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import re
import subprocess
import sys
import time
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyautogui
import requests
from PIL import Image

# ============================== CONFIG ===================================== #

@dataclass
class AgentConfig:
    ollama_host: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    vision_model: str = "llava:13b"     # requested
    max_retries: int = 3
    pause_between_actions: float = 0.25
    mouse_move_duration: float = 0.6    # smoother approach
    screenshot_dir: Path = Path(".")
    keep_last_n_screens: int = 12
    dry_run: bool = False               # do real actions by default
    timeout_chat: int = 180

    # Continuous loop
    loop_max_steps: int = 15
    loop_wait_between: float = 0.7

    # Browser
    start_url: str = "https://www.google.com"
    prefer_browser: str = "chrome"      # "chrome"|"edge"|"firefox"|"brave"|"system"

# ============================== OLLAMA CLIENT =============================== #

class OllamaClient:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.chat_url = f"{cfg.ollama_host}/api/chat"
        self.tags_url = f"{cfg.ollama_host}/api/tags"

    @staticmethod
    def _run(cmd: List[str], **kwargs) -> subprocess.CompletedProcess:
        kwargs.setdefault("text", True)
        kwargs.setdefault("encoding", "utf-8")
        kwargs.setdefault("errors", "replace")
        return subprocess.run(cmd, capture_output=True, **kwargs)

    def is_installed(self) -> bool:
        try:
            p = self._run(["ollama", "--version"], timeout=5)
            return p.returncode == 0
        except Exception:
            return False

    def server_running(self) -> bool:
        try:
            r = requests.get(self.tags_url, timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def start_server(self, wait_seconds: int = 15) -> bool:
        if self.server_running():
            print("✅ Ollama is running.")
            return True

        print("🚀 Starting Ollama server...")
        try:
            if platform.system() == "Windows":
                subprocess.Popen(
                    ["ollama", "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                )
            else:
                subprocess.Popen(
                    ["ollama", "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
        except Exception as e:
            print(f"❌ Failed to start Ollama: {e}")
            return False

        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if self.server_running():
                print("✅ Ollama server started.")
                return True
            time.sleep(1)
        print("❌ Ollama server did not become ready in time.")
        return False

    def models(self) -> List[str]:
        try:
            r = requests.get(self.tags_url, timeout=5)
            if r.status_code != 200:
                return []
            data = r.json()
            return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return []

    def has_model(self, model_name: str) -> bool:
        return any(model_name in m for m in self.models())

    def pull(self, model_name: str) -> bool:
        print(f"📥 Pulling model: {model_name}")
        try:
            p = subprocess.Popen(
                ["ollama", "pull", model_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert p.stdout is not None
            for line in p.stdout:
                print("   " + line.strip())
            p.wait()
            ok = p.returncode == 0
            print("✅ Model ready." if ok else "❌ Model pull failed.")
            return ok
        except Exception as e:
            print(f"❌ Error pulling model: {e}")
            return False

    # -------- Vision (multimodal chat) ---------------------------------------- #

    def multimodal_chat(
        self,
        model: str,
        prompt: str,
        images_b64: Optional[List[str]] = None,
        temperature: float = 0.2,
        ctx: int = 4096,
    ) -> str:
        msg: Dict[str, Any] = {"role": "user", "content": prompt}
        if images_b64:
            msg["images"] = images_b64
        payload = {
            "model": model,
            "messages": [msg],
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": ctx, "top_p": 0.9},
        }
        r = requests.post(self.chat_url, json=payload, timeout=self.cfg.timeout_chat)
        if r.status_code != 200:
            raise RuntimeError(f"multimodal_chat HTTP {r.status_code}: {r.text[:240]}")
        return r.json().get("message", {}).get("content", "").strip()


# ============================ VISION OPERATOR =============================== #

class VisionOperator:
    def __init__(self, cfg: Optional[AgentConfig] = None):
        self.cfg = cfg or AgentConfig()

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = self.cfg.pause_between_actions

        self.client = OllamaClient(self.cfg)
        self.screens: List[Dict[str, Any]] = []
        self.last_screenshot: Optional[Path] = None

        self._print_header()
        self._bootstrap()

    # ----- Setup --------------------------------------------------------------- #

    def _print_header(self) -> None:
        print("\n" + "=" * 80)
        print("🧠 CONTINUOUS VISION OPERATOR (Click+)")
        print("=" * 80)
        print("👁️  LLaVA 13B → Locate → Confirm → Refine → Smooth-click → Verify")
        print(f"⚙️  dry_run={self.cfg.dry_run}  (move mouse to top-left or Ctrl+C to abort)")
        print("=" * 80 + "\n")

    def _bootstrap(self) -> None:
        print("🔧 Environment check...")
        if not self.client.is_installed():
            print("⚠️  Ollama not found. Install from https://ollama.com")
            return
        if not self.client.start_server():
            print("❌ Cannot reach Ollama server.")
            return
        if not (self.client.has_model(self.cfg.vision_model) or self.client.pull(self.cfg.vision_model)):
            print(f"❌ Cannot get model {self.cfg.vision_model}")
            sys.exit(1)
        print("\n" + "=" * 80)
        print("✅ READY")
        print("=" * 80 + "\n")

    # ----- Utilities ----------------------------------------------------------- #

    @staticmethod
    def _now_str() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def take_screenshot(self, name: Optional[str] = None) -> Path:
        if name is None:
            name = f"screenshot_{self._now_str()}.png"
        out = self.cfg.screenshot_dir / name
        img = pyautogui.screenshot()
        img.save(out)
        self.last_screenshot = out
        self.screens.append({"timestamp": datetime.now(), "path": str(out), "context": "screenshot"})
        if len(self.screens) > self.cfg.keep_last_n_screens:
            self.screens = self.screens[-self.cfg.keep_last_n_screens :]
        return out

    @staticmethod
    def _b64(path: Path) -> str:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _vision(self, prompt: str, image_paths: List[Path], temperature: float = 0.2) -> str:
        imgs = [self._b64(p) for p in image_paths]
        return self.client.multimodal_chat(
            self.cfg.vision_model, prompt=prompt, images_b64=imgs, temperature=temperature, ctx=4096
        )

    # ----- Browser open -------------------------------------------------------- #

    def open_browser(self, prefer: str = "chrome", url: str = "https://www.google.com", new_window: bool = True) -> None:
        print(f"\n🌐 Opening browser [{prefer}] → {url}")
        system = platform.system()

        def exists(p: str) -> bool:
            return Path(p).exists()

        if system == "Windows":
            if prefer.lower() == "chrome":
                for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                          r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"]:
                    if exists(p):
                        subprocess.Popen([p, "--new-window", url] if new_window else [p, url])
                        time.sleep(2.0)
                        return
            if prefer.lower() == "edge":
                for p in [r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]:
                    if exists(p):
                        subprocess.Popen([p, "--new-window", url] if new_window else [p, url])
                        time.sleep(2.0)
                        return
            if prefer.lower() == "firefox":
                for p in [r"C:\Program Files\Mozilla Firefox\firefox.exe",
                          r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe"]:
                    if exists(p):
                        subprocess.Popen([p, "-new-window", url] if new_window else [p, url])
                        time.sleep(2.0)
                        return

        # Fallback
        webbrowser.open(url, new=1 if new_window else 0)
        time.sleep(2.0)

    # ----- Verification -------------------------------------------------------- #

    def verify_action(self, action_description: str, expected_result: str, before: Optional[Path] = None) -> Dict[str, Any]:
        print(f"   🔍 Verifying: {action_description}")
        after = self.take_screenshot()
        prompt = (
            f"Action performed: {action_description}\n"
            f"Expected result: {expected_result}\n\n"
            "You are given a BEFORE screenshot (if available) and an AFTER screenshot.\n"
            "Answer with this exact structure (concise):\n"
            "SUCCESS: YES/NO/PARTIAL\n"
            "EVIDENCE: [short]\n"
            "NEXT: [one suggestion or 'none']"
        )
        images: List[Path] = [after]
        if before and before.exists():
            images = [before, after]
        text = self._vision(prompt, images, temperature=0.2)
        m = re.search(r"SUCCESS:\s*(YES|NO|PARTIAL)", text, re.IGNORECASE)
        success = (m.group(1).upper() if m else "NO")

        def pick(tag: str) -> str:
            mm = re.search(fr"{tag}:\s*(.+)", text, re.IGNORECASE)
            return (mm.group(1).strip() if mm else "")

        result = {
            "success": success in ("YES", "PARTIAL"),
            "partial": success == "PARTIAL",
            "evidence": pick("EVIDENCE"),
            "next": pick("NEXT"),
            "raw": text,
        }
        if result["success"]:
            print(f"   ✅ Verified: {result['evidence'][:100]}")
        else:
            print(f"   ❌ Not verified: {result['evidence'][:100]}")
            if result["next"] and result["next"].lower() != "none":
                print(f"   💡 Next: {result['next'][:100]}")
        return result

    # ====================== PRECISION CLICK PIPELINE ========================== #

    def _coarse_locate(self, description: str) -> Optional[Dict[str, Any]]:
        """Ask llava:13b for a bounding box + center on the full screen."""
        shot = self.take_screenshot()
        size = pyautogui.size()
        prompt = (
            f'Find the UI element: "{description}". Screen: {size.width}x{size.height}.\n'
            "Return ONLY JSON: {\"center\":[x,y], \"box\":[x1,y1,x2,y2], \"confidence\":0..1}\n"
            "If unsure, return {\"center\":[0,0], \"box\":[0,0,0,0], \"confidence\":0}"
        )
        text = self._vision(prompt, [shot], temperature=0.2)
        data = self._safe_json(text)
        if not data: 
            return None
        cx, cy = (data.get("center") or [0, 0])[:2]
        conf = float(data.get("confidence", 0))
        if cx == 0 and cy == 0:
            return None
        if not (0 <= cx <= size.width and 0 <= cy <= size.height):
            return None
        # sanitize box
        box = data.get("box") or [cx-40, cy-20, cx+40, cy+20]
        x1, y1, x2, y2 = [int(max(0, v)) for v in box[:4]]
        x2 = min(x2, size.width - 1)
        y2 = min(y2, size.height - 1)
        return {"center": (int(cx), int(cy)), "box": (x1, y1, x2, y2), "confidence": conf, "shot": shot}

    def _refine_in_crop(self, description: str, crop_box: Tuple[int, int, int, int]) -> Optional[Tuple[int, int, float]]:
        """Crop around coarse area and ask for a refined local center."""
        full = Image.open(self.last_screenshot or self.take_screenshot())
        x1, y1, x2, y2 = crop_box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(full.width - 1, x2), min(full.height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = full.crop((x1, y1, x2, y2))
        crop_path = self.cfg.screenshot_dir / f"crop_{self._now_str()}.png"
        crop.save(crop_path)

        prompt = (
            f'In this CROP, locate: "{description}". The crop top-left is global ({x1},{y1}).\n'
            'Return ONLY JSON: {"local_center":[cx,cy], "box":[x1,y1,x2,y2], "confidence":0..1}\n'
            'If unsure, return {"local_center":[0,0], "box":[0,0,0,0], "confidence":0}'
        )
        text = self._vision(prompt, [crop_path], temperature=0.15)
        data = self._safe_json(text)
        if not data:
            return None
        lc = data.get("local_center") or [0, 0]
        conf = float(data.get("confidence", 0))
        if lc[0] == 0 and lc[1] == 0:
            return None
        # Convert to global
        gx = x1 + int(lc[0])
        gy = y1 + int(lc[1])
        return (gx, gy, conf)

    def _smooth_move_to(self, x: int, y: int, duration: float = None) -> None:
        duration = duration or self.cfg.mouse_move_duration
        if self.cfg.dry_run:
            print(f"   [dry-run] moveTo({x},{y}, duration={duration})")
            return
        try:
            pyautogui.moveTo(x, y, duration=duration, tween=pyautogui.easeInOutQuad)
        except Exception:
            pyautogui.moveTo(x, y, duration=duration)

    def smart_click_precise(self, description: str, button: str = "left") -> bool:
        """
        Robust clicker:
          - coarse locate (full screen)
          - move near, refine within crop
          - confirm twice if possible
          - smooth move & click; micro-offset retries
        """
        print(f"\n🖱️  Precise Click: {description}")
        size = pyautogui.size()
        before = self.take_screenshot()

        for attempt in range(1, self.cfg.max_retries + 1):
            # 1) Coarse locate
            coarse = self._coarse_locate(description)
            if not coarse:
                print(f"   Attempt {attempt}: coarse locate failed.")
                continue
            (cx, cy) = coarse["center"]
            x1, y1, x2, y2 = coarse["box"]
            # Expand box a bit to ensure the crop has context
            pad_x = max(30, (x2 - x1) // 4)
            pad_y = max(20, (y2 - y1) // 4)
            crop = (max(0, x1 - pad_x), max(0, y1 - pad_y),
                    min(size.width - 1, x2 + pad_x), min(size.height - 1, y2 + pad_y))

            # Approach smoothly to coarse center (helps the model next round)
            self._smooth_move_to(cx, cy, duration=max(0.35, self.cfg.mouse_move_duration))
            time.sleep(0.15)

            # 2) Refine inside crop
            refined = self._refine_in_crop(description, crop)
            if refined:
                rx, ry, rconf = refined
                # 3) Consensus: ensure refined is near coarse; if far, take average
                dist = ((rx - cx) ** 2 + (ry - cy) ** 2) ** 0.5
                tx, ty = (rx, ry) if dist < 120 else ((rx + cx) // 2, (ry + cy) // 2)
            else:
                print("   ⚠️  No refined result; using coarse center.")
                tx, ty = (cx, cy)

            # Bound check
            if not (0 <= tx <= size.width and 0 <= ty <= size.height):
                print(f"   ⚠️  Target out of bounds: ({tx},{ty})")
                continue

            # 4) Smooth click with small hover
            self._smooth_move_to(tx, ty, duration=max(0.45, self.cfg.mouse_move_duration))
            time.sleep(0.12)
            if self.cfg.dry_run:
                print(f"   [dry-run] click({tx},{ty}, button={button})")
            else:
                pyautogui.click(tx, ty, button=button)

            # 5) Verify
            check = self.verify_action(
                f"Click {description}",
                f"'{description}' becomes active/opens/changes focus",
                before=before,
            )
            if check["success"]:
                return True

            # 6) Micro-offset retries
            for dx, dy in [(6, 0), (-6, 0), (0, 6), (0, -6)]:
                mx, my = tx + dx, ty + dy
                self._smooth_move_to(mx, my, duration=0.25)
                time.sleep(0.05)
                if self.cfg.dry_run:
                    print(f"   [dry-run] click({mx},{my})")
                else:
                    pyautogui.click(mx, my, button=button)
                check2 = self.verify_action(
                    f"Click {description} offset",
                    "element responds or context changes",
                    before=before,
                )
                if check2["success"]:
                    return True

            print("   🔄 Retrying precise click pipeline...")

        return False

    # ======================= CONTINUOUS LOOP & DECISIONS ====================== #

    def decide_next_action(self, goal: str) -> Dict[str, Any]:
        """
        Ask the vision model (with screenshot) for the next ONE atomic action.
        Returns JSON: {action, target, param, expect, stop}
        """
        shot = self.take_screenshot()
        prompt = (
            "You control this computer with mouse and keyboard.\n"
            f"GOAL: {goal}\n"
            "Choose exactly ONE atomic action and return ONLY JSON:\n"
            '{ "action":"open_url|smart_click|smart_type|press_key|hotkey|scroll|wait|done",'
            '  "target":"<short locator or url>", "param":"<text/key/seconds/clicks>",'
            '  "expect":"<very short>", "stop":false }\n'
            "Example: {\"action\":\"hotkey\",\"target\":\"address bar\",\"param\":\"ctrl,l\",\"expect\":\"omnibox focused\",\"stop\":false}\n"
        )
        text = self._vision(prompt, [shot], temperature=0.2)
        data = self._safe_json(text)
        if not isinstance(data, dict) or not data.get("action"):
            return {"action": "wait", "target": "", "param": "0.8", "expect": "pause", "stop": False}
        return data

    def execute_atomic(self, action: str, target: str, param: str) -> None:
        a = self._map_action_alias(action)
        if a == "done":
            return
        if a == "open_url":
            url = param if str(param).startswith("http") else (target if str(target).startswith("http") else "")
            if url:
                self.open_url(url)
            else:
                print("   ⚠️  open_url: no URL provided")
        elif a == "smart_click":
            ok = self.smart_click_precise(target)
            if not ok:
                print("   ⚠️  precise click not verified")
        elif a == "smart_type":
            text = (param or "").strip().strip('"').strip("'")
            self.smart_type(text, target_description=target or None)
        elif a == "press_key":
            self.press_key(param or "enter")
        elif a == "hotkey":
            keys = [k.strip() for k in re.split(r"[,+]", str(param)) if k.strip()]
            if keys:
                self.press_hotkey(*keys)
            else:
                print("   ⚠️  hotkey requires keys (e.g., 'ctrl, l')")
        elif a == "scroll":
            clicks = int(param) if str(param).strip() else -400
            self.scroll(clicks)
        elif a == "wait":
            seconds = float(param) if str(param).strip() else 1.0
            self.wait(seconds)
        else:
            print(f"   ⚠️  unknown action: {a}")

    # ----- Low-level helpers --------------------------------------------------- #

    def open_url(self, url: str) -> None:
        print(f"\n🌐 Navigate current browser: {url}")
        if self.cfg.dry_run:
            print(f"   [dry-run] open url {url}")
        else:
            webbrowser.open(url, new=0)
        time.sleep(1.5)

    def smart_type(self, text: str, target_description: Optional[str] = None) -> bool:
        print(f"\n⌨️  Smart Type: {text!r}")
        if target_description:
            if not self.smart_click_precise(target_description):
                print("   ⚠️  Could not focus field; typing anyway.")
        before = self.take_screenshot()
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                if self.cfg.dry_run:
                    print(f"   [dry-run] type({text})")
                else:
                    pyautogui.write(text, interval=0.05)
                time.sleep(0.25)
                check = self.verify_action(
                    f"Type '{text}'",
                    "text appears in the intended input",
                    before=before,
                )
                if check["success"]:
                    return True
            except Exception as e:
                print(f"   ❌ Typing error: {e}")
            print(f"   🔄 Retry {attempt}/{self.cfg.max_retries}...")
            time.sleep(0.5)
        return False

    def press_key(self, key: str) -> None:
        print(f"\n⌨️  Press key: {key}")
        if self.cfg.dry_run:
            print(f"   [dry-run] press({key})")
            return
        pyautogui.press(key)

    def press_hotkey(self, *keys: str) -> None:
        name = " + ".join(keys)
        print(f"\n⌨️  Hotkey: {name}")
        if self.cfg.dry_run:
            print(f"   [dry-run] hotkey{keys}")
            return
        pyautogui.hotkey(*keys)

    def scroll(self, clicks: int) -> None:
        print(f"\n🖱️  Scroll: {clicks}")
        if self.cfg.dry_run:
            print(f"   [dry-run] scroll({clicks})")
            return
        pyautogui.scroll(clicks)

    def wait(self, seconds: float) -> None:
        print(f"\n⏳ Wait: {seconds:.1f}s")
        time.sleep(seconds)

    # ----- Loop --------------------------------------------------------------- #

    def auto_navigate(self, goal: str) -> None:
        self.open_browser(self.cfg.prefer_browser, self.cfg.start_url, new_window=True)
        print("\n🔁 Starting continuous loop (see → decide → act)...")
        for i in range(1, self.cfg.loop_max_steps + 1):
            print(f"\n— Step {i}/{self.cfg.loop_max_steps}")
            step = self.decide_next_action(goal)
            action = step.get("action", "wait")
            target = step.get("target", "")
            param = step.get("param", "")
            expect = step.get("expect", "")
            stop = bool(step.get("stop", False))
            print(f"   ▶ {action} | target={target!r} | param={param!r} | expect={expect!r} | stop={stop}")
            if stop or action.lower() == "done":
                print("   ⛳ Model indicates done.")
                break
            before = self.take_screenshot()
            self.execute_atomic(action, target, param)
            if action in {"smart_click", "smart_type", "open_url"}:
                self.verify_action(f"{action} {target or param}", expect or "progress toward goal", before=before)
            time.sleep(self.cfg.loop_wait_between)
        print("\n🏁 Loop finished.")

    # ----- helpers ------------------------------------------------------------ #

    @staticmethod
    def _map_action_alias(a: str) -> str:
        table = {
            "open": "open_url", "navigate": "open_url", "go": "open_url",
            "click": "smart_click", "smart_click": "smart_click",
            "type": "smart_type", "input": "smart_type",
            "press": "press_key", "key": "press_key",
            "keys": "hotkey", "hotkey": "hotkey",
            "scroll": "scroll", "wait": "wait",
            "done": "done", "stop": "done",
        }
        return table.get(a.lower(), a.lower())

    @staticmethod
    def _safe_json(s: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(s)
        except Exception:
            pass
        i = s.find("{"); j = s.rfind("}")
        if i != -1 and j != -1 and j > i:
            try:
                return json.loads(s[i:j+1])
            except Exception:
                return None
        return None


# ============================== MAIN ======================================= #

if __name__ == "__main__":
    # Move mouse to top-left corner or press Ctrl+C to abort at any time.
    cfg = AgentConfig(
        dry_run=False,                # set True to simulate without clicking/typing
        vision_model="llava:13b",
        loop_max_steps=15,
        prefer_browser="chrome",      # try "edge" if you prefer
        start_url="https://www.google.com",
    )
    agent = VisionOperator(cfg)
    try:
        agent.auto_navigate(
            goal="Get to Google, focus the search box or address bar, and be ready to accept a query."
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
