"""Free AI scene images for the video background, with free stock photos as a per-shot fallback.

All network access for images lives here. Providers (in order of IMAGE_PROVIDERS, default
"cloudflare"): Cloudflare Workers AI (FLUX.1 schnell, free daily allowance) and, only when you list
it, Pollinations. When a shot gets no AI picture (quota, failure, unusable prompt), the service looks for
a free stock photo (STOCK_PROVIDERS, default "pexels,pixabay") using the shot's `stock_query`.
Every failure degrades gracefully: a scene without an image is drawn by the built-in procedural
renderer, so the daily production never stops because of a picture.

Safety: prompts come from a model that read the tafsir, so they are sanitised (English only, no
sacred figures, no faces, no links) before reaching an image model, and a house style that forbids
faces and text is appended in code, not left to the model. Stock photos are filtered by their tags/alt
text to avoid people (a mitigation, not a guarantee: Pexels provides no tags).
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests
from PIL import Image

CF_API = "https://api.cloudflare.com/client/v4"
DEFAULT_CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
POLLINATIONS_URL = "https://image.pollinations.ai/prompt/"
KNOWN_PROVIDERS = ("cloudflare", "pollinations")
CF_QUOTA_CODES = {4006}                       # "daily free allocation exceeded"
RETRY_DELAYS = (2.0, 6.0)
MIN_IMAGE_SIDE = 256
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
PROMPT_MIN_CHARS, PROMPT_MAX_CHARS = 20, 400

PEXELS_URL = "https://api.pexels.com/v1/search"
PIXABAY_URL = "https://pixabay.com/api/"
KNOWN_STOCK = ("pexels", "pixabay")
STOCK_HOSTS = {"pexels": {"images.pexels.com"}, "pixabay": {"pixabay.com", "cdn.pixabay.com"}}
STOCK_USER_AGENT = "Quran-Cinematic-AI-Factory/1.0"

STYLE_SUFFIX = ("cinematic vertical illustration, soft dramatic lighting, rich colour palette, depth and atmosphere, "
                "no text, no letters, no logos, no faces, no portraits, people only as small distant silhouettes")
FORBIDDEN_PROMPT_TERMS = re.compile(
    r"\b(prophet|prophets|messenger|muhammad|mohammed|mohammad|allah|god|angel|angels|jesus|moses|abraham|noah|"
    r"quran|koran|bible|kaaba|kaabah|mecca|makkah|face|faces|portrait|selfie|nude|naked|topless|erotic|"
    r"blood|gore|corpse|weapon|weapons|gun|guns|swastika|flag|idol|idols|cross|logo|brand)\b|https?:|www\.",
    re.I)
STOCK_PEOPLE_TERMS = re.compile(
    r"\b(man|men|woman|women|lady|guy|person|people|boy|girl|child|children|kid|kids|baby|toddler|face|faces|"
    r"portrait|selfie|model|couple|family|crowd|human|student|worker|worshipper|hijab|bride|groom)\b", re.I)


class ImageGenerationError(RuntimeError):
    """A sanitised failure of one image request (never contains a secret)."""


class ImageQuotaError(ImageGenerationError):
    """The provider's free allowance (or rate limit) is exhausted: stop using it for this run."""


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def sanitize_image_prompt(text: Any) -> str:
    """Return a safe English prompt, or "" when the text must not be sent to an image model."""
    if not isinstance(text, str):
        return ""
    value = re.sub(r"\s+", " ", text).strip().strip("\"'")
    if not PROMPT_MIN_CHARS <= len(value) <= PROMPT_MAX_CHARS:
        return ""
    letters = [char for char in value if char.isalpha()]
    if not letters or sum(1 for char in letters if char.isascii()) / len(letters) < 0.95:
        return ""
    if FORBIDDEN_PROMPT_TERMS.search(value):
        return ""
    return value


def sanitize_theme(text: Any) -> str:
    """The video-wide visual theme (palette, light, setting): short, English, and as strictly filtered as a prompt."""
    if not isinstance(text, str):
        return ""
    value = re.sub(r"\s+", " ", text).strip().strip("\"'.")
    if not 3 <= len(value) <= 200:
        return ""
    letters = [char for char in value if char.isalpha()]
    if not letters or sum(1 for char in letters if char.isascii()) / len(letters) < 0.95:
        return ""
    return "" if FORBIDDEN_PROMPT_TERMS.search(value) else value


def sanitize_stock_query(text: Any) -> str:
    """1-5 English words for a stock-photo search; "" when unsafe, non-English or mentioning people."""
    if not isinstance(text, str) or not text.isascii():
        return ""
    value = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z ]+", " ", text)).strip().lower()
    words = value.split()
    if not 1 <= len(words) <= 5 or len(value) > 60:
        return ""
    if FORBIDDEN_PROMPT_TERMS.search(value) or STOCK_PEOPLE_TERMS.search(value):
        return ""
    return value


def build_final_prompt(prompt: str, theme: str = "") -> str:
    """Scene prompt + the video's shared theme (keeps all pictures one family) + the house style, added in code."""
    parts = [prompt.rstrip(". ")]
    if theme:
        parts.append(theme.rstrip(". "))
    parts.append(STYLE_SUFFIX)
    return ". ".join(parts)


def normalize_image(data: bytes, destination: Path) -> dict[str, Any]:
    """Validate downloaded bytes and store them as a clean RGB JPEG."""
    if not isinstance(data, (bytes, bytearray)) or not 2048 <= len(data) <= MAX_IMAGE_BYTES:
        raise ImageGenerationError("حجم الصورة المستلمة غير معقول.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ImageGenerationError("أبعاد الصورة المستلمة كبيرة جدًا.")
        image.load()
    except ImageGenerationError:
        raise
    except Exception:
        raise ImageGenerationError("الصورة المستلمة غير قابلة للقراءة.") from None
    if min(image.size) < MIN_IMAGE_SIDE:
        raise ImageGenerationError("الصورة المستلمة صغيرة جدًا.")
    image = image.convert("RGB")
    low, high = image.convert("L").resize((32, 32)).getextrema()
    if high - low < 12:
        raise ImageGenerationError("الصورة المستلمة شبه فارغة.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, "JPEG", quality=92)
    return {"width": image.width, "height": image.height,
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


class CloudflareProvider:
    """Cloudflare Workers AI REST API. FLUX.1 schnell returns a square image (it ignores size)."""
    name = "cloudflare"
    _sleep = staticmethod(time.sleep)

    def __init__(self, session: requests.Session | None = None):
        self.account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        self.token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        if not re.fullmatch(r"[0-9a-f]{32}", self.account) or not self.token:
            raise ImageGenerationError("CLOUDFLARE_ACCOUNT_ID أو CLOUDFLARE_API_TOKEN غير مضبوط أو غير صالح.")
        self.model = os.getenv("CF_IMAGE_MODEL", "").strip() or DEFAULT_CF_MODEL
        if not re.fullmatch(r"@cf/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", self.model):
            raise ImageGenerationError("CF_IMAGE_MODEL غير صالح.")
        self.send_size = env_flag("CF_IMAGE_SIZE_PARAMS")       # for SDXL-type models that accept width/height
        self.session = session or requests.Session()

    def _body(self, prompt: str, width: int, height: int, seed: int) -> dict[str, Any]:
        body: dict[str, Any] = {"prompt": prompt}
        if "flux" in self.model:
            body["steps"] = 4
        if self.send_size:
            body.update(width=int(width), height=int(height), seed=int(seed) % 2_147_483_647)
        return body

    def generate(self, prompt: str, width: int, height: int, seed: int) -> bytes:
        url = f"{CF_API}/accounts/{self.account}/ai/run/{self.model}"
        headers = {"Authorization": f"Bearer {self.token}"}
        body = self._body(prompt, width, height, seed)
        rate_limited = False
        last = "unknown"
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                response = self.session.post(url, headers=headers, json=body, timeout=(15, 120))
            except requests.RequestException as exc:
                last = type(exc).__name__
            else:
                status = response.status_code
                if status == 429:
                    if rate_limited:
                        raise ImageQuotaError("حد Cloudflare المجاني أو معدل الطلبات استُنفد.")
                    rate_limited, last = True, "HTTP 429"
                elif status in (401, 403):
                    raise ImageGenerationError("رفض Cloudflare المصادقة؛ تحقق من صلاحية Workers AI للرمز.")
                elif status >= 500 or status in (408, 425):
                    last = f"HTTP {status}"
                elif status != 200:
                    raise ImageGenerationError(f"Cloudflare أعاد HTTP {status}.")
                else:
                    return self._extract(response)
            if attempt < len(RETRY_DELAYS):
                self._sleep(RETRY_DELAYS[attempt])
        raise ImageGenerationError(f"فشل طلب صورة Cloudflare ({last}).")

    @staticmethod
    def _extract(response: Any) -> bytes:
        content_type = (response.headers.get("Content-Type", "") or "").split(";", 1)[0].lower()
        if content_type.startswith("image/"):
            return bytes(response.content)
        try:
            payload = response.json()
        except ValueError:
            raise ImageGenerationError("استجابة Cloudflare ليست JSON صالحًا.") from None
        if not isinstance(payload, dict):
            raise ImageGenerationError("بنية استجابة Cloudflare غير صالحة.")
        if payload.get("success") is False:
            errors = payload.get("errors") or [{}]
            code = errors[0].get("code") if isinstance(errors[0], dict) else None
            if code in CF_QUOTA_CODES:
                raise ImageQuotaError("حد Cloudflare المجاني اليومي استُنفد.")
            raise ImageGenerationError(f"رفض Cloudflare الطلب (code={code}).")
        result = payload.get("result")
        encoded = result.get("image") if isinstance(result, dict) else None
        if not isinstance(encoded, str) or not encoded:
            raise ImageGenerationError("استجابة Cloudflare لا تحتوي صورة.")
        try:
            return base64.b64decode(encoded, validate=False)
        except ValueError:
            raise ImageGenerationError("صورة Cloudflare بترميز base64 غير صالح.") from None


class PollinationsProvider:
    """Pollinations: no key, but rate limited and with terms that may change; opt-in only."""
    name = "pollinations"
    model = "flux"
    _sleep = staticmethod(time.sleep)

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()

    def generate(self, prompt: str, width: int, height: int, seed: int) -> bytes:
        url = POLLINATIONS_URL + quote(prompt, safe="")
        params = {"width": int(width), "height": int(height), "model": self.model, "nologo": "true", "seed": int(seed)}
        last = "unknown"
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                response = self.session.get(url, params=params, timeout=(15, 120))
            except requests.RequestException as exc:
                last = type(exc).__name__
            else:
                if response.status_code == 429:
                    raise ImageQuotaError("حد معدل Pollinations استُنفد.")
                if response.status_code == 200:
                    kind = (response.headers.get("Content-Type", "") or "").split(";", 1)[0].lower()
                    if not kind.startswith("image/"):
                        raise ImageGenerationError("استجابة Pollinations ليست صورة.")
                    return bytes(response.content)
                last = f"HTTP {response.status_code}"
                if response.status_code < 500:
                    break
            if attempt < len(RETRY_DELAYS):
                self._sleep(RETRY_DELAYS[attempt])
        raise ImageGenerationError(f"فشل طلب صورة Pollinations ({last}).")


class _StockProvider:
    """Common code for stock-photo APIs: search, host-checked download, never the same photo twice."""
    name = ""
    license_url = ""
    _sleep = staticmethod(time.sleep)

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": STOCK_USER_AGENT}

    def _request(self, url: str, **kwargs: Any) -> Any:
        last = "unknown"
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                response = self.session.get(url, headers=self._headers(), timeout=(15, 60), **kwargs)
            except requests.RequestException as exc:
                last = type(exc).__name__
            else:
                if response.status_code == 429:
                    raise ImageQuotaError(f"حد معدل {self.name} استُنفد.")
                if response.status_code == 200:
                    return response
                if response.status_code in (400, 401, 403):
                    raise ImageGenerationError(f"رفض {self.name} الطلب (HTTP {response.status_code}); تحقق من المفتاح.")
                last = f"HTTP {response.status_code}"
                if response.status_code < 500:
                    break
            if attempt < len(RETRY_DELAYS):
                self._sleep(RETRY_DELAYS[attempt])
        raise ImageGenerationError(f"فشل طلب {self.name} ({last}).")

    def _download(self, url: str) -> bytes:
        hosts = STOCK_HOSTS[self.name]
        if (urlparse(url).hostname or "") not in hosts:
            raise ImageGenerationError(f"مضيف صورة {self.name} غير مسموح.")
        try:
            response = self.session.get(url, headers={"User-Agent": STOCK_USER_AGENT}, timeout=(15, 90))
        except requests.RequestException as exc:
            raise ImageGenerationError(f"تعذر تنزيل صورة {self.name} ({type(exc).__name__}).") from None
        if response.status_code != 200:
            raise ImageGenerationError(f"تنزيل صورة {self.name} أعاد HTTP {response.status_code}.")
        if (urlparse(getattr(response, "url", url)).hostname or "") not in hosts:
            raise ImageGenerationError(f"تحويل غير مصرح عند تنزيل صورة {self.name}.")
        kind = (response.headers.get("Content-Type", "") or "").split(";", 1)[0].lower()
        if not kind.startswith("image/"):
            raise ImageGenerationError(f"استجابة {self.name} ليست صورة.")
        return bytes(response.content)

    def candidates(self, query: str) -> Any:
        raise NotImplementedError

    def fetch(self, query: str, used: set[str]) -> tuple[bytes, dict[str, Any]]:
        tried = 0
        for asset_id, url, meta in self.candidates(query):
            if f"{self.name}:{asset_id}" in used:
                continue
            tried += 1
            if tried > 3:
                break
            try:
                data = self._download(url)
            except ImageQuotaError:
                raise
            except ImageGenerationError:
                continue
            return data, {"asset_id": str(asset_id), **meta}
        raise ImageGenerationError(f"لا توجد نتيجة صالحة في {self.name}.")


class PexelsProvider(_StockProvider):
    name = "pexels"
    license_url = "https://www.pexels.com/license/"

    def __init__(self, session: requests.Session | None = None):
        super().__init__(session)
        self.key = os.getenv("PEXELS_API_KEY", "").strip()
        if not self.key:
            raise ImageGenerationError("PEXELS_API_KEY غير مضبوط.")

    def _headers(self) -> dict[str, str]:
        return {"Authorization": self.key, "User-Agent": STOCK_USER_AGENT}

    def candidates(self, query: str) -> Any:
        payload = self._request(PEXELS_URL, params={"query": query, "orientation": "portrait",
                                                    "size": "large", "per_page": 30}).json()
        for photo in payload.get("photos", []) if isinstance(payload, dict) else []:
            alt = photo.get("alt") or ""
            src = photo.get("src") or {}
            url = src.get("portrait") or src.get("large2x") or src.get("large")
            if not url or STOCK_PEOPLE_TERMS.search(alt):
                continue
            yield photo.get("id"), url, {"creator": photo.get("photographer", ""),
                                         "source_page": photo.get("url", ""), "alt": alt[:160]}


class PixabayProvider(_StockProvider):
    name = "pixabay"
    license_url = "https://pixabay.com/service/license-summary/"

    def __init__(self, session: requests.Session | None = None):
        super().__init__(session)
        self.key = os.getenv("PIXABAY_API_KEY", "").strip()
        if not self.key:
            raise ImageGenerationError("PIXABAY_API_KEY غير مضبوط.")

    def candidates(self, query: str) -> Any:
        payload = self._request(PIXABAY_URL, params={
            "key": self.key, "q": query, "image_type": "photo", "orientation": "vertical",
            "safe_search": "true", "min_width": 720, "min_height": 1080, "per_page": 30}).json()
        for hit in payload.get("hits", []) if isinstance(payload, dict) else []:
            tags = hit.get("tags") or ""
            url = hit.get("largeImageURL") or hit.get("webformatURL")
            if not url or STOCK_PEOPLE_TERMS.search(tags):
                continue
            yield hit.get("id"), url, {"creator": hit.get("user", ""), "source_page": hit.get("pageURL", ""),
                                       "alt": tags[:160]}


class SceneImageService:
    """One image per shot: AI first, then a free stock photo, and a shot without one is drawn procedurally."""
    pause_seconds = 1.0
    _sleep = staticmethod(time.sleep)

    def __init__(self, providers: list[Any] | None = None, stock_providers: list[Any] | None = None):
        self.notes: list[str] = []
        self.providers: list[Any] = providers if providers is not None else self._providers_from_env()
        self.stock_providers: list[Any] = stock_providers if stock_providers is not None else self._stock_from_env()
        self._used_stock: set[str] = set()
        self._stock_exhausted: set[str] = set()

    def _providers_from_env(self) -> list[Any]:
        if not env_flag("IMAGE_GEN_LICENSE_CONFIRMED") or urlparse(os.getenv("IMAGE_GEN_LICENSE_URL", "").strip()).scheme != "https":
            self.notes.append("توليد الصور معطل: اضبط IMAGE_GEN_LICENSE_CONFIRMED=true وIMAGE_GEN_LICENSE_URL (HTTPS) بعد مراجعة الشروط.")
            return []
        names = [part.strip().lower() for part in (os.getenv("IMAGE_PROVIDERS", "").strip() or "cloudflare").split(",") if part.strip()]
        providers: list[Any] = []
        for name in names:
            if name not in KNOWN_PROVIDERS:
                self.notes.append(f"مزوّد صور غير معروف: {name}.")
                continue
            try:
                providers.append(CloudflareProvider() if name == "cloudflare" else PollinationsProvider())
            except ImageGenerationError as exc:
                self.notes.append(f"{name}: {str(exc)[:160]}")
        if not providers:
            self.notes.append("لا يوجد مزوّد صور صالح؛ ستُرسم المشاهد إجرائيًا.")
        return providers

    def _stock_from_env(self) -> list[Any]:
        if not env_flag("STOCK_LICENSE_CONFIRMED"):
            self.notes.append("الصور الاحتياطية معطلة: اضبط STOCK_LICENSE_CONFIRMED=true بعد مراجعة شروط Pexels وPixabay.")
            return []
        names = [part.strip().lower() for part in (os.getenv("STOCK_PROVIDERS", "").strip() or "pexels,pixabay").split(",") if part.strip()]
        providers: list[Any] = []
        for name in names:
            if name not in KNOWN_STOCK:
                self.notes.append(f"مزوّد صور جاهزة غير معروف: {name}.")
                continue
            try:
                providers.append(PexelsProvider() if name == "pexels" else PixabayProvider())
            except ImageGenerationError as exc:
                self.notes.append(f"{name}: {str(exc)[:160]}")
        return providers

    def _generate_ai(self, key: str, prompt: str, theme: str, out_dir: Path, width: int, height: int,
                     exhausted: set[str]) -> dict[str, Any] | None:
        final_prompt = build_final_prompt(prompt, theme)
        seed = int(hashlib.sha256(f"{key}|{prompt}".encode("utf-8")).hexdigest()[:8], 16)
        for provider in self.providers:
            if provider.name in exhausted:
                continue
            try:
                data = provider.generate(final_prompt, width, height, seed)
                info = normalize_image(data, out_dir / f"{key}.jpg")
            except ImageQuotaError as exc:
                exhausted.add(provider.name)
                self.notes.append(f"{provider.name}: {exc}")
                continue
            except ImageGenerationError as exc:
                self.notes.append(f"{key}/{provider.name}: {str(exc)[:160]}")
                continue
            return {"path": str(out_dir / f"{key}.jpg"), "kind": "ai_generated_image", "provider": provider.name,
                    "model": getattr(provider, "model", ""), "prompt": prompt, **info}
        return None

    def _find_stock(self, key: str, raw_query: Any, out_dir: Path) -> dict[str, Any] | None:
        query = sanitize_stock_query(raw_query)
        if not query:
            self.notes.append(f"{key}: لا يوجد stock_query صالح.")
            return None
        for provider in self.stock_providers:
            if provider.name in self._stock_exhausted:
                continue
            try:
                data, meta = provider.fetch(query, self._used_stock)
                info = normalize_image(data, out_dir / f"{key}.jpg")
                self._used_stock.add(f"{provider.name}:{meta['asset_id']}")
            except ImageQuotaError as exc:
                self._stock_exhausted.add(provider.name)
                self.notes.append(f"{provider.name}: {exc}")
                continue
            except ImageGenerationError as exc:
                self.notes.append(f"{key}/{provider.name}: {str(exc)[:160]}")
                continue
            return {"path": str(out_dir / f"{key}.jpg"), "kind": "stock_photo", "provider": provider.name,
                    "model": "", "prompt": query, "license_url": provider.license_url,
                    "asset_id": meta["asset_id"], "creator": meta.get("creator", ""),
                    "source_page": meta.get("source_page", ""), **info}
        return None

    def generate_jobs(self, jobs: list[tuple], out_dir: Path, width: int, height: int,
                      theme: Any = "") -> dict[str, dict[str, Any]]:
        """jobs = [(key, ai_prompt[, stock_query])]. Each shot: AI image, else stock photo, else nothing (procedural)."""
        if not jobs or not (self.providers or self.stock_providers):
            return {}
        clean_theme = sanitize_theme(theme)
        results: dict[str, dict[str, Any]] = {}
        exhausted: set[str] = set()
        noted_exhausted = False
        for job in jobs:
            key, raw_prompt = job[0], job[1]
            query = job[2] if len(job) > 2 else ""
            item = None
            if self.providers:
                prompt = sanitize_image_prompt(raw_prompt)
                if prompt:
                    item = self._generate_ai(key, prompt, clean_theme, out_dir, width, height, exhausted)
                else:
                    self.notes.append(f"{key}: لا يوجد image_prompt صالح.")
            if item is None and self.stock_providers:
                item = self._find_stock(key, query, out_dir)
            if item is not None:
                results[key] = item
            all_ai_done = not self.providers or len(exhausted) == len(self.providers)
            if self.providers and all_ai_done and not noted_exhausted:
                noted_exhausted = True
                self.notes.append("استُنفدت حصص كل المزوّدين؛ ستُستعمل الصور الجاهزة أو المولّدة سابقًا للقطات المتبقية.")
            if not (all_ai_done and not self.stock_providers):
                self._sleep(self.pause_seconds)
        return results


# ------------------------------------------------------------------ tests
if __name__ == "__main__":
    import tempfile
    import unittest
    from unittest.mock import patch

    def png_bytes(size=(300, 300), flat=False):
        if flat:
            image = Image.new("RGB", size, (40, 40, 40))
        else:                                          # gradient + noise: compresses like a real picture
            from PIL import ImageChops
            gradient = Image.linear_gradient("L").resize(size)
            noise = Image.effect_noise(size, 40)
            image = Image.merge("RGB", (ImageChops.add(gradient, noise, scale=2), gradient, noise))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()

    class Resp:
        def __init__(self, status=200, payload=None, content=b"", content_type="application/json"):
            self.status_code, self._payload, self.content = status, payload, content
            self.headers = {"Content-Type": content_type}
        def json(self):
            if self._payload is None:
                raise ValueError("no json")
            return self._payload

    class Session:
        def __init__(self, responses):
            self.responses, self.calls = list(responses), []
        def post(self, url, **kwargs):
            self.calls.append(("post", url, kwargs)); return self.responses.pop(0)
        def get(self, url, **kwargs):
            self.calls.append(("get", url, kwargs)); return self.responses.pop(0)

    ENV = {"CLOUDFLARE_ACCOUNT_ID": "a" * 32, "CLOUDFLARE_API_TOKEN": "token-secret", "CF_IMAGE_MODEL": "",
           "CF_IMAGE_SIZE_PARAMS": ""}
    OK = {"success": True, "result": {"image": base64.b64encode(png_bytes()).decode()}}

    def cloudflare(responses):
        with patch.dict(os.environ, ENV):
            provider = CloudflareProvider(session=Session(responses))
        provider._sleep = lambda seconds: None
        return provider

    class SceneImageTests(unittest.TestCase):
        def test_prompt_sanitiser_keeps_safe_english_and_drops_everything_else(self):
            good = "A lone traveller walking a winding road toward a glowing sunrise over quiet hills"
            self.assertEqual(sanitize_image_prompt(f"  {good}  "), good)
            for bad in ("قصة طويلة بالعربية عن الصبر والأمل في الحياة اليومية", "short", "x" * 500,
                        "The prophet standing in the desert at dawn with light behind him",
                        "An angel above the clouds over a sleeping city at night",
                        "A close portrait of a sad man looking at the camera in the rain",
                        "A calm sea at dusk, see https://example.org for details", None, 42):
                self.assertEqual(sanitize_image_prompt(bad), "", bad)

        def test_final_prompt_appends_the_theme_and_the_house_style_in_code(self):
            final = build_final_prompt("A quiet window with rain on the glass.")
            self.assertTrue(final.endswith(STYLE_SUFFIX))
            self.assertIn("no faces", final)
            themed = build_final_prompt("A quiet window with rain on the glass.", "warm dusk light, olive trees")
            self.assertEqual(themed.count("warm dusk light"), 1)
            self.assertTrue(themed.index("rain on the glass") < themed.index("warm dusk") < themed.index("no faces"))

        def test_theme_sanitiser(self):
            self.assertEqual(sanitize_theme(" warm dusk light, quiet village road. "), "warm dusk light, quiet village road")
            for bad in ("", "x", "ألوان دافئة وهادئة", "the prophet at sunset", "https://x.example palette", None, "y" * 300):
                self.assertEqual(sanitize_theme(bad), "", bad)

        def test_stock_query_sanitiser(self):
            self.assertEqual(sanitize_stock_query(" Palm tree, sunset! "), "palm tree sunset")
            for bad in ("", "شجرة نخيل", "a woman walking", "the prophet at dawn", "one two three four five six", None, 5):
                self.assertEqual(sanitize_stock_query(bad), "", bad)

        def test_cloudflare_request_shape_and_json_image(self):
            provider = cloudflare([Resp(200, OK)])
            data = provider.generate("a prompt", 1080, 1920, 7)
            self.assertEqual(Image.open(io.BytesIO(data)).size, (300, 300))
            _, url, kwargs = provider.session.calls[0]
            self.assertEqual(url, f"{CF_API}/accounts/{'a' * 32}/ai/run/{DEFAULT_CF_MODEL}")
            self.assertEqual(kwargs["headers"], {"Authorization": "Bearer token-secret"})
            self.assertEqual(kwargs["json"], {"prompt": "a prompt", "steps": 4})        # no size for FLUX schnell

        def test_cloudflare_can_send_size_for_sdxl_type_models(self):
            with patch.dict(os.environ, {**ENV, "CF_IMAGE_MODEL": "@cf/stabilityai/stable-diffusion-xl-base-1.0",
                                         "CF_IMAGE_SIZE_PARAMS": "true"}):
                provider = CloudflareProvider(session=Session([Resp(200, OK)]))
            provider.generate("p", 768, 1344, 5)
            body = provider.session.calls[0][2]["json"]
            self.assertEqual((body["width"], body["height"], body["seed"]), (768, 1344, 5))
            self.assertNotIn("steps", body)

        def test_cloudflare_accepts_raw_image_bytes(self):
            raw = png_bytes()
            provider = cloudflare([Resp(200, None, raw, "image/png")])
            self.assertEqual(provider.generate("p", 1, 1, 1), raw)

        def test_cloudflare_errors(self):
            with self.assertRaises(ImageGenerationError):                                  # auth: no retry
                provider = cloudflare([Resp(401, {})]); provider.generate("p", 1, 1, 1)
            self.assertEqual(len(provider.session.calls), 1)
            provider = cloudflare([Resp(429, {}), Resp(429, {})])                          # second 429 = quota
            with self.assertRaises(ImageQuotaError):
                provider.generate("p", 1, 1, 1)
            provider = cloudflare([Resp(200, {"success": False, "errors": [{"code": 4006}]})])
            with self.assertRaises(ImageQuotaError):
                provider.generate("p", 1, 1, 1)
            provider = cloudflare([Resp(500, {}), Resp(502, {}), Resp(200, OK)])           # transient: retried
            self.assertTrue(provider.generate("p", 1, 1, 1))
            provider = cloudflare([Resp(500, {})] * 3)
            with self.assertRaises(ImageGenerationError):
                provider.generate("p", 1, 1, 1)
            with self.assertRaises(ImageGenerationError):
                cloudflare([Resp(200, {"success": True, "result": {}})]).generate("p", 1, 1, 1)

        def test_cloudflare_rejects_bad_credentials_and_model_names(self):
            for env in ({"CLOUDFLARE_ACCOUNT_ID": "short"}, {"CLOUDFLARE_API_TOKEN": ""}, {"CF_IMAGE_MODEL": "evil/model"}):
                with patch.dict(os.environ, {**ENV, **env}):
                    with self.assertRaises(ImageGenerationError, msg=str(env)):
                        CloudflareProvider()

        def test_pollinations_requires_image_content_type_and_reports_quota(self):
            provider = PollinationsProvider(Session([Resp(200, None, png_bytes(), "image/jpeg")]))
            self.assertTrue(provider.generate("a b/c", 1080, 1920, 3))
            _, url, kwargs = provider.session.calls[0]
            self.assertTrue(url.startswith(POLLINATIONS_URL + "a%20b%2Fc"))
            self.assertEqual((kwargs["params"]["width"], kwargs["params"]["nologo"]), (1080, "true"))
            with self.assertRaises(ImageGenerationError):
                PollinationsProvider(Session([Resp(200, None, b"<html>", "text/html")])).generate("p", 1, 1, 1)
            with self.assertRaises(ImageQuotaError):
                PollinationsProvider(Session([Resp(429, {})])).generate("p", 1, 1, 1)

        def test_pexels_skips_people_and_downloads_the_portrait_size(self):
            payload = {"photos": [
                {"id": 1, "alt": "A woman praying", "src": {"portrait": "https://images.pexels.com/a.jpg"}, "photographer": "x", "url": "https://p/1"},
                {"id": 2, "alt": "Palm tree at sunset", "src": {"portrait": "https://images.pexels.com/b.jpg"}, "photographer": "y", "url": "https://p/2"}]}
            with patch.dict(os.environ, {"PEXELS_API_KEY": "k"}):
                provider = PexelsProvider(session=Session([Resp(200, payload), Resp(200, None, png_bytes(), "image/jpeg")]))
            data, meta = provider.fetch("palm tree", set())
            self.assertEqual((meta["asset_id"], meta["creator"]), ("2", "y"))
            self.assertTrue(data)
            self.assertEqual(provider.session.calls[1][1], "https://images.pexels.com/b.jpg")
            self.assertEqual(provider.session.calls[0][2]["headers"]["Authorization"], "k")

        def test_pixabay_skips_tagged_people_and_foreign_hosts(self):
            payload = {"hits": [
                {"id": 1, "tags": "sea, man, person", "largeImageURL": "https://pixabay.com/a.jpg"},
                {"id": 2, "tags": "sea, sky", "largeImageURL": "https://evil.example/b.jpg"},
                {"id": 3, "tags": "sea, sky", "largeImageURL": "https://pixabay.com/c.jpg", "user": "u", "pageURL": "https://p"}]}
            with patch.dict(os.environ, {"PIXABAY_API_KEY": "k"}):
                provider = PixabayProvider(session=Session([Resp(200, payload), Resp(200, None, png_bytes(), "image/jpeg")]))
            _, meta = provider.fetch("sea", set())
            self.assertEqual(meta["asset_id"], "3")
            with self.assertRaises(ImageGenerationError):
                with patch.dict(os.environ, {"PIXABAY_API_KEY": ""}):
                    PixabayProvider()

        def test_stock_never_returns_a_photo_already_used(self):
            payload = {"hits": [{"id": 1, "tags": "sea", "largeImageURL": "https://pixabay.com/a.jpg"},
                                {"id": 2, "tags": "sea", "largeImageURL": "https://pixabay.com/b.jpg"}]}
            with patch.dict(os.environ, {"PIXABAY_API_KEY": "k"}):
                provider = PixabayProvider(session=Session([Resp(200, payload), Resp(200, None, png_bytes(), "image/jpeg")]))
            _, meta = provider.fetch("sea", {"pixabay:1"})
            self.assertEqual(meta["asset_id"], "2")

        def test_normalize_image_rejects_tiny_blank_corrupt_and_stores_a_jpeg(self):
            with tempfile.TemporaryDirectory() as temp:
                target = Path(temp) / "a" / "x.jpg"
                info = normalize_image(png_bytes((400, 600)), target)
                self.assertEqual((info["width"], info["height"]), (400, 600))
                self.assertEqual(Image.open(target).format, "JPEG")
                for bad in (png_bytes((100, 100)), png_bytes((300, 300), flat=True), b"not an image" * 400, b"x"):
                    with self.assertRaises(ImageGenerationError):
                        normalize_image(bad, Path(temp) / "bad.jpg")

        @staticmethod
        def jobs(count=4, bad_at=None):
            prompt = "A lone traveller walking a winding road toward a glowing sunrise over quiet hills"
            return [(f"scene-{i}", "الصبر" if i == bad_at else prompt) for i in range(1, count + 1)]

        class Fake:
            def __init__(self, name, behaviour):
                self.name, self.model, self.behaviour, self.calls = name, "m", behaviour, 0
            def generate(self, prompt, width, height, seed):
                self.calls += 1
                outcome = self.behaviour(self.calls)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        def run_service(self, providers, jobs=None, theme=""):
            service = SceneImageService(providers=providers, stock_providers=[])
            service._sleep = lambda seconds: None
            with tempfile.TemporaryDirectory() as temp:
                return service, service.generate_jobs(self.jobs() if jobs is None else jobs, Path(temp) / "images", 1080, 1920, theme)

        def test_service_generates_one_image_per_valid_job_and_skips_bad_prompts(self):
            first = self.Fake("cloudflare", lambda n: png_bytes())
            service, results = self.run_service([first], self.jobs(4, bad_at=2))
            self.assertEqual(sorted(results), ["scene-1", "scene-3", "scene-4"])
            self.assertEqual(first.calls, 3)
            self.assertTrue(any("scene-2" in note for note in service.notes))
            self.assertEqual(results["scene-1"]["provider"], "cloudflare")
            self.assertEqual(results["scene-1"]["kind"], "ai_generated_image")

        def test_service_sends_the_theme_to_the_provider(self):
            seen = []
            class Spy(self.Fake):
                def generate(self, prompt, width, height, seed):
                    seen.append(prompt)
                    return super().generate(prompt, width, height, seed)
            self.run_service([Spy("cloudflare", lambda n: png_bytes())], self.jobs(2), theme="warm dusk light, olive trees")
            self.assertTrue(all("warm dusk light" in prompt and prompt.endswith(STYLE_SUFFIX) for prompt in seen))
            self.assertEqual(len(seen), 2)

        def test_service_falls_back_to_the_next_provider_and_stops_using_an_exhausted_one(self):
            first = self.Fake("cloudflare", lambda n: ImageQuotaError("quota"))
            second = self.Fake("pollinations", lambda n: png_bytes())
            _, results = self.run_service([first, second])
            self.assertEqual(first.calls, 1)                                   # never asked again after quota
            self.assertEqual(second.calls, 4)
            self.assertTrue(all(item["provider"] == "pollinations" for item in results.values()))

        def test_service_stops_asking_when_every_provider_is_exhausted(self):
            only = self.Fake("cloudflare", lambda n: png_bytes() if n <= 2 else ImageQuotaError("quota"))
            service, results = self.run_service([only], self.jobs(8))
            self.assertEqual(sorted(results), ["scene-1", "scene-2"])
            self.assertEqual(only.calls, 3)                                    # the 3rd call hit the limit; no more requests
            self.assertTrue(any("استُنفدت" in note for note in service.notes))

        def test_service_survives_total_failure_and_bad_image_bytes(self):
            _, results = self.run_service([self.Fake("cloudflare", lambda n: ImageGenerationError("down"))])
            self.assertEqual(results, {})
            _, results = self.run_service([self.Fake("cloudflare", lambda n: b"garbage" * 500)])
            self.assertEqual(results, {})
            self.assertEqual(self.run_service([self.Fake("cloudflare", lambda n: png_bytes())], [])[1], {})

        def test_service_falls_back_to_stock_photos_and_never_reuses_one(self):
            class FakeStock:
                name, license_url = "pexels", "https://www.pexels.com/license/"
                def __init__(self):
                    self.calls = 0
                def fetch(self, query, used):
                    self.calls += 1
                    return png_bytes(), {"asset_id": str(self.calls), "creator": "c", "source_page": "https://p"}
            ai, stock = self.Fake("cloudflare", lambda n: ImageQuotaError("quota")), FakeStock()
            service = SceneImageService(providers=[ai], stock_providers=[stock])
            service._sleep = lambda seconds: None
            prompt = self.jobs(1)[0][1]
            with tempfile.TemporaryDirectory() as temp:
                results = service.generate_jobs([("scene-1", prompt, "palm tree sunset"), ("scene-2", None, "open book"),
                                                 ("scene-3", prompt, "")], Path(temp) / "i", 1080, 1920)
            self.assertEqual(sorted(results), ["scene-1", "scene-2"])
            self.assertEqual(results["scene-1"]["kind"], "stock_photo")
            self.assertEqual(results["scene-1"]["license_url"], "https://www.pexels.com/license/")
            self.assertNotEqual(results["scene-1"]["asset_id"], results["scene-2"]["asset_id"])
            self.assertEqual(ai.calls, 1)

        def test_stock_only_mode_works_without_any_ai_provider(self):
            class FakeStock:
                name, license_url = "pixabay", "https://pixabay.com/service/license-summary/"
                def fetch(self, query, used):
                    return png_bytes(), {"asset_id": "9", "creator": "u", "source_page": "https://p"}
            service = SceneImageService(providers=[], stock_providers=[FakeStock()])
            service._sleep = lambda seconds: None
            with tempfile.TemporaryDirectory() as temp:
                results = service.generate_jobs([("scene-1", "", "calm sea")], Path(temp) / "i", 1080, 1920)
            self.assertEqual(results["scene-1"]["provider"], "pixabay")

        def test_service_is_disabled_without_license_confirmation_or_credentials(self):
            env = {**ENV, "IMAGE_PROVIDERS": "", "IMAGE_GEN_LICENSE_CONFIRMED": "", "IMAGE_GEN_LICENSE_URL": "",
                   "STOCK_LICENSE_CONFIRMED": "", "PEXELS_API_KEY": "", "PIXABAY_API_KEY": ""}
            with patch.dict(os.environ, env):
                service = SceneImageService()
            self.assertEqual((service.providers, service.stock_providers), ([], []))
            self.assertTrue(service.notes)
            ready = {**env, "IMAGE_GEN_LICENSE_CONFIRMED": "true", "IMAGE_GEN_LICENSE_URL": "https://example.org/terms"}
            with patch.dict(os.environ, ready):
                self.assertEqual([p.name for p in SceneImageService().providers], ["cloudflare"])
            with patch.dict(os.environ, {**ready, "IMAGE_PROVIDERS": "cloudflare,pollinations,bogus"}):
                service = SceneImageService()
                self.assertEqual([p.name for p in service.providers], ["cloudflare", "pollinations"])
                self.assertTrue(any("bogus" in note for note in service.notes))
            with patch.dict(os.environ, {**ready, "CLOUDFLARE_API_TOKEN": ""}):
                self.assertEqual(SceneImageService().providers, [])
            with patch.dict(os.environ, {**ready, "IMAGE_GEN_LICENSE_URL": "http://insecure"}):
                self.assertEqual(SceneImageService().providers, [])
            stock = {**env, "STOCK_LICENSE_CONFIRMED": "true", "PEXELS_API_KEY": "k", "PIXABAY_API_KEY": "k2"}
            with patch.dict(os.environ, stock):
                self.assertEqual([p.name for p in SceneImageService().stock_providers], ["pexels", "pixabay"])
            with patch.dict(os.environ, {**stock, "PEXELS_API_KEY": "", "STOCK_PROVIDERS": "pexels,pixabay,nope"}):
                service = SceneImageService()
                self.assertEqual([p.name for p in service.stock_providers], ["pixabay"])
                self.assertTrue(any("nope" in note for note in service.notes))

    unittest.main()
