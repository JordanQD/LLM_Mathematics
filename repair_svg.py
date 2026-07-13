"""把被生成上限截断的 SVG 修复为可验证的最终交付文本。

这是一个保守的后处理步骤：只保留第一个 ``<svg>`` 根节点内的完整标签，
并按 XML 标签栈补齐已经开始但尚未结束的元素。原始模型输出始终保留在
``raw_generation``；修复记录写入 ``svg_repair``，因此不会把后处理结果伪装
成模型直接输出。
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


SVG_START_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
TAG_RE = re.compile(r"<!--[\s\S]*?-->|<\?.*?\?>|<!\[CDATA\[[\s\S]*?\]\]>|<[^>]*>")
OPEN_TAG_RE = re.compile(r"<\s*([A-Za-z_][\w:.-]*)\b")
CLOSE_TAG_RE = re.compile(r"<\s*/\s*([A-Za-z_][\w:.-]*)\s*>")


@dataclass(frozen=True)
class RepairResult:
    svg: str | None
    applied: bool
    reason: str | None
    closed_tags: list[str]
    dropped_unmatched_closing_tags: list[str]
    discarded_prefix_characters: int
    discarded_trailing_characters: int


def repair_svg_document(text: str) -> RepairResult:
    """提取第一个 SVG，并在安全的完整标签边界上补齐 XML 树。

    不猜测属性值或路径数据；若截断发生在标签中间，该不完整标签会被丢弃。
    之后只追加缺失的闭合标签，交由冻结 reward 继续检查安全性和内容质量。
    """

    start = SVG_START_RE.search(text)
    if start is None:
        return RepairResult(None, False, "未找到完整的 <svg> 起始标签", [], [], 0, 0)

    root_start = start.start()
    segment = text[root_start:]
    stack: list[str] = []
    pieces: list[str] = []
    closed_tags: list[str] = []
    dropped: list[str] = []
    cursor = 0
    consumed = 0
    root_closed = False

    for match in TAG_RE.finditer(segment):
        tag = match.group(0)
        # ``<`` 至完整标签之间若含有非空字符，意味着出现了无法可靠解释的
        # 伪标签；不再接收后续内容，避免构造伪造 XML。
        between = segment[cursor:match.start()]
        if "<" in between:
            break
        pieces.append(between)
        lower = tag.lower()
        if lower.startswith("<!--") or lower.startswith("<?") or lower.startswith("<![") or lower.startswith("<!"):
            pieces.append(tag)
        elif lower.startswith("</"):
            close = CLOSE_TAG_RE.fullmatch(tag)
            if close is None:
                break
            name = close.group(1)
            lowered = name.lower()
            stack_lower = [item.lower() for item in stack]
            if lowered not in stack_lower:
                dropped.append(name)
            else:
                while stack and stack[-1].lower() != lowered:
                    auto_name = stack.pop()
                    pieces.append(f"</{auto_name}>")
                    closed_tags.append(auto_name)
                stack.pop()
                pieces.append(tag)
                if not stack:
                    root_closed = True
        else:
            opening = OPEN_TAG_RE.match(tag)
            if opening is None:
                break
            name = opening.group(1)
            pieces.append(tag)
            if not tag.rstrip().endswith("/>"):
                stack.append(name)
        cursor = match.end()
        consumed = cursor

        # 第一个完整根 SVG 闭合后，丢弃后面的解释文字或第二个 SVG。
        if root_closed:
            break

    if not pieces:
        return RepairResult(None, False, "未形成可修复的 SVG 根节点", [], dropped, root_start, len(segment) - consumed)

    # 只有根节点本身完整闭合，才接受这棵树。这样不会把普通 XML 片段当作 SVG。
    has_svg_root = any(item.lower() == "svg" for item in stack) or root_closed
    if not has_svg_root:
        return RepairResult(None, False, "未形成可修复的 SVG 根节点", [], dropped, root_start, len(segment) - consumed)

    # 保留最后一个完整标签后的普通文本；若它包含 ``<``，说明末尾标签被截断，
    # 因而只保留其前的纯文本部分。
    trailing = segment[cursor:]
    if not root_closed and "<" not in trailing:
        pieces.append(trailing)
        consumed = len(segment)

    while stack:
        name = stack.pop()
        pieces.append(f"</{name}>")
        closed_tags.append(name)

    svg = "".join(pieces).strip()
    return RepairResult(
        svg=svg,
        applied=svg != text.strip(),
        reason=None,
        closed_tags=closed_tags,
        dropped_unmatched_closing_tags=dropped,
        discarded_prefix_characters=root_start,
        discarded_trailing_characters=len(segment) - consumed,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def repair_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    repaired_rows: list[dict[str, Any]] = []
    for row in rows:
        raw = str(row.get("raw_generation", row.get("generation", "")))
        result = repair_svg_document(raw)
        repaired = result.svg or raw
        repaired_rows.append(
            {
                **row,
                "raw_generation": raw,
                "generation": repaired,
                "svg_candidate": repaired if result.svg else row.get("svg_candidate"),
                "svg_repair": asdict(result),
            }
        )
    return repaired_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="保守修复被截断的 SVG 生成结果")
    parser.add_argument("--input", type=Path, required=True, help="generate.py 的原始 JSONL")
    parser.add_argument("--output", type=Path, required=True, help="修复后的 JSONL")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = repair_rows(read_jsonl(args.input))
    write_jsonl(args.output, rows)
    repaired_count = sum(bool(row["svg_repair"]["applied"]) for row in rows)
    print(json.dumps({"count": len(rows), "repaired_count": repaired_count, "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
