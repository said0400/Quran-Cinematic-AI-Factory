"""Applies the fixes to services.py and main.py (run from the project folder: python apply_patch.py).

1. hook/closing repeated inside the script parts  -> prompt + example + validation
2. stock_query for the Pexels/Pixabay fallback    -> schema + cleaning + prompt; main.py passes it on
3. recitation audio styling                       -> main.py calls audio_fx
Every old text must occur exactly once, otherwise NOTHING is written. Backups: services.py.bak, main.py.bak.
"""
import sys
from pathlib import Path

SERVICES = [
    ("import", r'''from scene_images import sanitize_image_prompt, sanitize_theme
''', r'''from scene_images import sanitize_image_prompt, sanitize_theme, sanitize_stock_query
'''),

    ("schema", r'''    "text_span": {"type": "STRING"}, "mood": {"type": "STRING"}, "image_prompt": {"type": "STRING"},
''', r'''    "text_span": {"type": "STRING"}, "mood": {"type": "STRING"}, "image_prompt": {"type": "STRING"},
    "stock_query": {"type": "STRING"},
'''),

    ("clean_scene", r'''            "image_prompt": sanitize_image_prompt(raw.get("image_prompt"))}''',
     r'''            "image_prompt": sanitize_image_prompt(raw.get("image_prompt")),
            "stock_query": sanitize_stock_query(raw.get("stock_query"))}'''),

    ("example_script", r'''
)


class GeminiContentService:''', r'''
    "\n(ملاحظة: الهوك والختام حقلان منفصلان، ولا يُكرَّران داخل أجزاء [كلام].)"
)


class GeminiContentService:'''),

    ("prompt_no_repeat", r'''"لا تكتب نص الآية داخل الكلام فالقارئ سيتلوه. "''',
     r'''"لا تكتب نص الآية داخل الكلام فالقارئ سيتلوه. "
            "الهوك والجملة الختامية حقلان مستقلان يُنطقان خارج parts: فلا يبدأ أول جزء كلام بالهوك أو بإعادة صياغته "
            "(يبدأ مباشرة بالتمهيد مثل «اسمع، قال تعالى:»)، ولا ينتهي آخر جزء كلام بالجملة الختامية أو بما يشبهها، "
            "بل ينتهي بفكرة الشرح نفسها. "'''),

    ("prompt_shot_fields", r'''وimage_prompt، وعناصر elements''', r'''وimage_prompt، وstock_query، وعناصر elements'''),

    ("prompt_stock_rule", r'''"قبل الإخراج راجع بصمت:''', r'''"stock_query لكل لقطة: من كلمتين إلى أربع بالإنجليزية تصف مشهدًا طبيعيًا أو جمادًا يصلح للبحث عن صورة فوتوغرافية "
            "(مثل «palm tree sunset» أو «open book window light»)، بلا أشخاص ولا وجوه ولا أسماء.\n\n"
            "قبل الإخراج راجع بصمت:'''),

    ("repeat_helper", r'''def validate_generated_script(data: Any,''', r'''REPEAT_RUN_WORDS = 4          # this many consecutive words repeated = the hook/closing was repeated inside the parts
REPEAT_WINDOW_WORDS = 30      # zone checked: start of the first speech part, end of the last one


def _repeats_run(zone: list[str], source: list[str]) -> bool:
    # True when REPEAT_RUN_WORDS consecutive words of `source` appear in a row inside `zone`.
    size = min(REPEAT_RUN_WORDS, len(source))
    if size < 3:
        return False
    runs = {tuple(source[i:i + size]) for i in range(len(source) - size + 1)}
    return any(tuple(zone[i:i + size]) in runs for i in range(len(zone) - size + 1))


def validate_generated_script(data: Any,'''),

    ("repeat_check", r'''    best = max(normalized, key=lambda item: (item["total_score"], item["scores"]["non_misleading"], item["scores"]["relevance"]))
''', r'''    best = max(normalized, key=lambda item: (item["total_score"], item["scores"]["non_misleading"], item["scores"]["relevance"]))
    hook_tokens = [token for _, token in _norm_tokens(best["text"])]
    cta_tokens = [token for _, token in _norm_tokens(cta)]
    first_tokens = [token for _, token in _norm_tokens(speech_texts[0])]
    last_tokens = [token for _, token in _norm_tokens(speech_texts[-1])]
    if _repeats_run(first_tokens[:REPEAT_WINDOW_WORDS], hook_tokens):
        raise ContentValidationError("الهوك مكرر داخل أول جزء كلام؛ يجب أن يبدأ الجزء بالتمهيد للآية مباشرة.")
    if _repeats_run(last_tokens[-REPEAT_WINDOW_WORDS:], cta_tokens):
        raise ContentValidationError("الختام مكرر داخل آخر جزء كلام؛ الجملة الختامية حقل مستقل.")
'''),

    ("repeat_test", r'''        def test_other_field_rules(self):''', r'''        def test_hook_and_closing_must_not_be_repeated_inside_the_parts(self):
            good = self.valid_content()
            parts = good["parts"]
            parts[0] = {"type": "speech", "text": good["hook_candidates"][0]["text"] + " اسمع، قال تعالى:"}
            with self.assertRaisesRegex(ContentValidationError, "الهوك"):
                self.validate(parts=parts)
            parts = self.valid_content()["parts"]
            parts[-1] = {"type": "speech", "text": parts[-1]["text"] + " تابعني لنتدبر دقة القرآن بحسبان"}
            with self.assertRaisesRegex(ContentValidationError, "الختام"):
                self.validate(parts=parts)
            self.validate()

        def test_other_field_rules(self):'''),
]

MAIN = [
    ("import", r'''from scene_images import SceneImageService
''', r'''from scene_images import SceneImageService
from audio_fx import fx_settings_from_env, process_recitation_clip
'''),

    ("recitation_fx", r'''        recitation_total = sum(item["seconds"] for item in items)
''', r'''        # Optional styling of the recited audio: all clips or none (never two different voices in one video).
        fx_settings, fx_reason = fx_settings_from_env()
        fx_reports: list[dict[str, Any]] = []
        fx_notes: list[str] = []
        if fx_settings:
            try:
                processed = [process_recitation_clip(item["audio"], work_dir / "fx" / f"{item['audio'].stem}.wav",
                                                     fx_settings["semitones"], fx_settings["dereverb"]) for item in items]
            except VideoError as exc:
                processed = []
                fx_notes.append(f"عُطّلت المعالجة وبقي الصوت الأصلي: {str(exc)[:200]}")
            for item, (path, report) in zip(items, processed):
                item["audio"], item["seconds"] = path, media_duration(path)
                fx_reports.append({"label": item["label"], **report})
        checks["recitation_fx"] = {"status": "applied" if fx_reports else "skipped", "reason": fx_reason,
                                   "clips": fx_reports, "notes": fx_notes}
        recitation_total = sum(item["seconds"] for item in items)
'''),

    ("stock_query_jobs", r'''[(key, shots[key].get("image_prompt")) for key in wanted]''',
     r'''[(key, shots[key].get("image_prompt"), shots[key].get("stock_query", "")) for key in wanted]'''),

    ("stock_count", r'''            "generated": len(scene_images),
''', r'''            "generated": len(scene_images),
            "stock_photos": sum(1 for item in scene_images.values() if item.get("kind") == "stock_photo"),
'''),

    ("media_items", r'''        for key, item in scene_images.items():
            media_items.append({"kind": "ai_generated_image", "scene": key, "provider": item["provider"],
                                "model": item["model"], "prompt": item["prompt"], "sha256": item["sha256"],
                                "license_url": os.getenv("IMAGE_GEN_LICENSE_URL"),
                                "license_status": "operator-confirmed current provider terms; AI-generated"})
''', r'''        for key, item in scene_images.items():
            if item.get("kind") == "stock_photo":
                media_items.append({"kind": "stock_photo", "scene": key, "provider": item["provider"],
                                    "asset_id": item["asset_id"], "creator": item.get("creator"),
                                    "source_page": item.get("source_page"), "query": item["prompt"],
                                    "sha256": item["sha256"], "license_url": item["license_url"],
                                    "license_status": "operator-confirmed provider license; stock photo"})
            else:
                media_items.append({"kind": "ai_generated_image", "scene": key, "provider": item["provider"],
                                    "model": item["model"], "prompt": item["prompt"], "sha256": item["sha256"],
                                    "license_url": os.getenv("IMAGE_GEN_LICENSE_URL"),
                                    "license_status": "operator-confirmed current provider terms; AI-generated"})
'''),

    ("fx_source", r'''        font_source = video_validation.get("font_source", {})
''', r'''        if fx_reports:
            row["media_sources"].append({"kind": "recitation_processing", "provider": "FFmpeg",
                                         "settings": fx_settings, "clips": fx_reports,
                                         "license_status": "operator-confirmed right to modify the recitation audio"})
        font_source = video_validation.get("font_source", {})
'''),
]


def apply(path: str, edits: list) -> str:
    text = Path(path).read_text(encoding="utf-8")
    for label, old, new in edits:
        count = text.count(old)
        if count != 1:
            sys.exit(f"{path}: [{label}] وُجد النص {count} مرة (المطلوب مرة واحدة). لم يُكتب أي شيء.")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    results = {name: apply(name, edits) for name, edits in (("services.py", SERVICES), ("main.py", MAIN))}
    for name, text in results.items():
        original = Path(name).read_text(encoding="utf-8")
        Path(name + ".bak").write_text(original, encoding="utf-8")
        Path(name).write_text(text, encoding="utf-8")
        compile(text, name, "exec")                      # fail loudly on a syntax error
    print("تم التعديل. النسخ الاحتياطية: services.py.bak وmain.py.bak")
    print("شغّل الآن: python services.py && python main.py --test")
