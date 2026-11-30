"""生成可独立打开的作文原稿、终稿对照页。"""

from difflib import SequenceMatcher
from html import escape


def _diff_marks(original: str, final: str) -> tuple[list[str], list[str], list[int], list[int], int]:
    old_marks = ["same"] * len(original)
    new_marks = ["same"] * len(final)
    old_changes = [0] * len(original)
    new_changes = [0] * len(final)
    change_count = 0

    for tag, old_start, old_end, new_start, new_end in SequenceMatcher(
        None, original, final, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        change_count += 1
        for index in range(old_start, old_end):
            old_marks[index] = "removed" if tag == "delete" else "replaced"
            old_changes[index] = change_count
        for index in range(new_start, new_end):
            new_marks[index] = "added" if tag == "insert" else "replaced"
            new_changes[index] = change_count

    return old_marks, new_marks, old_changes, new_changes, change_count


def _render_text(
    text: str,
    marks: list[str],
    changes: list[int],
    note_ids: list[list[int]] | None = None,
    note_starts: dict[int, list[int]] | None = None,
) -> str:
    result = []
    for index, character in enumerate(text):
        classes = [marks[index]]
        attributes = []
        if changes[index]:
            attributes.append(f'data-change="{changes[index]}"')
        if note_ids and note_ids[index]:
            classes.append("annotated")
            attributes.append(f'data-note="{" ".join(map(str, note_ids[index]))}"')
        if note_starts and index in note_starts:
            result.extend(f'<span id="note-{number}" class="note-anchor"></span>' for number in note_starts[index])
        attributes.append(f'class="{" ".join(classes)}"')
        result.append(f'<span {" ".join(attributes)}>{escape(character)}</span>')
    return "".join(result)


def build_essay_review_html(
    original: str,
    final: str,
    annotations: list[tuple[str, str]],
    essay_title: str = "",
) -> str:
    """对照真实文字差异，并把能定位的批注连到原稿。"""
    old_marks, new_marks, old_changes, new_changes, change_count = _diff_marks(
        original, final
    )
    note_ids: list[list[int]] = [[] for _ in original]
    note_starts: dict[int, list[int]] = {}
    cards = []
    search_after = 0
    for number, (quote, comment) in enumerate(annotations, start=1):
        quote = quote.strip()
        start = original.find(quote, search_after) if quote else -1
        if start < 0 and quote:
            start = original.find(quote)
        if start >= 0:
            search_after = start + len(quote)
            for index in range(start, start + len(quote)):
                note_ids[index].append(number)
            note_starts.setdefault(start, []).append(number)
            quote_html = f'<a href="#note-{number}" data-focus-note="{number}">“{escape(quote)}”</a>'
        else:
            quote_html = f'<span class="unlocated">原文定位失败：{escape(quote)}</span>' if quote else ""
        cards.append(
            f'<li class="comment-card"><span class="comment-number">{number:02d}</span>'
            f'<div>{quote_html}<p>{escape(comment)}</p></div></li>'
        )

    original_html = _render_text(original, old_marks, old_changes, note_ids, note_starts)
    final_html = _render_text(final, new_marks, new_changes)
    title = escape(essay_title or "作文")
    comments_html = "".join(cards) or '<li class="empty">暂无批注。</li>'
    unchanged = '<p class="unchanged">原稿与终稿相同。</p>' if not change_count else ""

    return f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · 作文修改对照</title>
<style>
:root {{ color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, "Noto Sans CJK SC", "Microsoft YaHei", sans-serif; color: #253044; background: #f4f6f9; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; }}
main {{ max-width: 1400px; margin: auto; padding: 32px 24px 64px; }}
header {{ margin-bottom: 24px; }}
.eyebrow {{ color: #64748b; font-size: 13px; letter-spacing: .12em; }}
h1 {{ margin: 8px 0 12px; font-size: clamp(26px, 3vw, 36px); }}
h2 {{ margin: 0 0 14px; font-size: 18px; }}
.legend {{ display: flex; gap: 10px; flex-wrap: wrap; color: #526175; font-size: 13px; }}
.legend span {{ padding: 5px 9px; border-radius: 6px; }}
.legend .removed-key {{ background: #fde9e8; color: #ad3432; }}
.legend .added-key {{ background: #def4e8; color: #146c43; }}
.legend .note-key {{ background: #fff0c2; color: #855a00; }}
.essay-panel, .comments {{ background: white; border: 1px solid #e2e8f0; border-radius: 12px; box-shadow: 0 3px 16px #182a4408; }}
.essay-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; align-items: start; }}
.essay-panel {{ padding: 22px 24px 28px; }}
.panel-label {{ margin-bottom: 15px; color: #64748b; font-size: 13px; }}
.essay-text {{ white-space: pre-wrap; overflow-wrap: anywhere; font-family: "Noto Serif CJK SC", "Songti SC", "SimSun", serif; font-size: 17px; line-height: 2; }}
.essay-text span {{ border-radius: 2px; }}
.essay-text .removed {{ background: #fde9e8; color: #a93432; text-decoration: line-through; }}
.essay-text .added {{ background: #def4e8; color: #146c43; }}
.essay-text .replaced {{ background: #fde9e8; color: #a93432; }}
.final-text .replaced {{ background: #def4e8; color: #146c43; }}
.essay-text .annotated {{ text-decoration: underline; text-decoration-color: #d59b13; text-decoration-thickness: 2px; text-underline-offset: 4px; }}
.note-anchor {{ scroll-margin-top: 24px; }}
.essay-text [data-change], .essay-text [data-note] {{ cursor: pointer; }}
.essay-text .focused {{ background: #bac7ff !important; }}
.unchanged {{ color: #526175; }}
.comments {{ margin-top: 18px; padding: 22px 24px; }}
.comments ol {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 12px; }}
.comment-card {{ display: flex; gap: 12px; padding: 14px; border: 1px solid #e6eaf0; border-radius: 8px; line-height: 1.7; }}
.comment-number {{ color: #9b6c00; font-weight: 700; }}
.comment-card a {{ color: #334e9f; text-decoration: underline; }}
.comment-card p {{ margin: 5px 0 0; white-space: pre-wrap; }}
.unlocated, .empty {{ color: #64748b; }}
@media (max-width: 760px) {{ main {{ padding: 18px 12px 36px; }} .essay-grid {{ grid-template-columns: 1fr; }} .essay-panel, .comments {{ padding: 18px; }} }}
@media print {{ @page {{ size: A4; margin: 15mm; }} :root {{ background: white; }} * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} main {{ max-width: none; padding: 0; }} .essay-grid {{ display: block; }} .essay-panel {{ margin-bottom: 12mm; }} .essay-panel, .comments {{ box-shadow: none; }} .essay-text {{ font-size: 12pt; }} .comment-card {{ break-inside: avoid; }} }}
</style>
</head>
<body>
<main>
<header><div class="eyebrow">作文修改对照</div><h1>{title}</h1>
<div class="legend"><span class="removed-key">原稿删改</span><span class="added-key">终稿新增</span><span class="note-key">有批注</span><span>共 {change_count} 处文字改动</span></div></header>
{unchanged}
<div class="essay-grid">
<section class="essay-panel"><div class="panel-label">原稿</div><div class="essay-text">{original_html}</div></section>
<section class="essay-panel"><div class="panel-label">终稿</div><div class="essay-text final-text">{final_html}</div></section>
</div>
<section class="comments"><h2>老师批注</h2><ol>{comments_html}</ol></section>
</main>
<script>
document.addEventListener('click', event => {{
  const note = event.target.closest('[data-focus-note]');
  const changed = event.target.closest('[data-change]');
  document.querySelectorAll('.focused').forEach(node => node.classList.remove('focused'));
  if (note) {{
    const number = note.dataset.focusNote;
    document.querySelectorAll('[data-note~="' + number + '"]').forEach(node => node.classList.add('focused'));
  }} else if (changed) {{
    const number = changed.dataset.change;
    document.querySelectorAll('[data-change="' + number + '"]').forEach(node => node.classList.add('focused'));
  }}
}});
</script>
</body>
</html>'''
