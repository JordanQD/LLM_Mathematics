"""SVG 徽标的程序化验证与奖励函数。

本模块只依赖 Python 标准库，便于在训练、离线评测和教师复现环境中直接使用。
奖励总分为 0～100。它重点衡量可解析性、安全性、基本构图质量和提示词中的
可程序化线索，不试图替代人工视觉审美。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SVG_NAMESPACE = "http://www.w3.org/2000/svg"
EXPECTED_VIEWBOX = (0.0, 0.0, 256.0, 256.0)

VISIBLE_TAGS = {
    "path",
    "circle",
    "ellipse",
    "rect",
    "polygon",
    "polyline",
    "line",
    "use",
    "text",
}

# defs、渐变、滤镜、裁剪和简单动画在教师数据中真实出现，因此允许使用。
ALLOWED_TAGS = VISIBLE_TAGS | {
    "svg",
    "g",
    "defs",
    "title",
    "desc",
    "linearGradient",
    "radialGradient",
    "stop",
    "clipPath",
    "mask",
    "filter",
    "feGaussianBlur",
    "feMerge",
    "feMergeNode",
    "feTurbulence",
    "feDisplacementMap",
    "feDropShadow",
    "feColorMatrix",
    "style",
    "animate",
}

FORBIDDEN_TAGS = {
    "script",
    "image",
    "foreignObject",
    "iframe",
    "object",
    "embed",
    "audio",
    "video",
    "a",
}

GEOMETRY_ATTRIBUTES = {
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "width",
    "height",
}

COLOR_ATTRIBUTES = {"fill", "stroke", "stop-color", "color", "flood-color"}
COLOR_RE = re.compile(
    r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla)\([^)]*\)|"
    r"\b(?:black|white|red|green|blue|yellow|orange|purple|pink|brown|gray|grey|"
    r"navy|teal|cyan|magenta|gold|silver|cream|coral|maroon|transparent)\b",
    re.IGNORECASE,
)
HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
EXTERNAL_URL_RE = re.compile(r"url\(\s*(['\"]?)(?!#)[^)]+\1\s*\)", re.IGNORECASE)

SHAPE_KEYWORDS: dict[str, set[str]] = {
    "circle": {"circle", "ellipse", "path"},
    "circular": {"circle", "ellipse", "path"},
    "round": {"circle", "ellipse", "rect", "path"},
    "ring": {"circle", "ellipse", "path"},
    "square": {"rect", "path"},
    "rectangle": {"rect", "path"},
    "line": {"line", "path", "polyline"},
    "triangle": {"polygon", "path"},
    "polygon": {"polygon", "path"},
    "star": {"polygon", "path"},
    "badge": {"circle", "ellipse", "rect", "path", "polygon"},
}


def _local_name(name: str) -> str:
    """去掉 XML namespace，返回本地标签或属性名。"""

    return name.rsplit("}", 1)[-1]


def _points_numbers(value: str) -> list[float]:
    return [float(item) for item in NUMBER_RE.findall(value)]


def _parse_viewbox(value: str | None) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    numbers = _points_numbers(value)
    if len(numbers) != 4 or not all(math.isfinite(number) for number in numbers):
        return None
    return tuple(numbers)  # type: ignore[return-value]


def _extract_colors(root: ET.Element, svg: str) -> set[str]:
    colors: set[str] = set()
    for element in root.iter():
        for raw_name, value in element.attrib.items():
            name = _local_name(raw_name)
            if name in COLOR_ATTRIBUTES or name == "style":
                colors.update(match.lower() for match in COLOR_RE.findall(value))
    # style 标签中的 CSS 不属于属性，单独扫描；排除 url(#gradient) 中的 id。
    for style in root.iter():
        if _local_name(style.tag) == "style" and style.text:
            colors.update(match.lower() for match in COLOR_RE.findall(style.text))
    # 对属性扫描未捕获但确实出现在 SVG 中的十六进制色做兜底。
    colors.update(match.lower() for match in HEX_RE.findall(svg))
    return colors


def _geometry_quality(root: ET.Element) -> tuple[float, list[str], dict[str, Any]]:
    """检查基础图元显式坐标；不猜测 path 的贝塞尔/圆弧参数语义。"""

    checked = 0
    severe = 0
    negative_sizes = 0
    non_finite = 0
    out_of_bounds_examples: list[dict[str, Any]] = []

    for element in root.iter():
        tag = _local_name(element.tag)
        # 教师数据常用超大 rect 作为无缝画布背景。只要它完整覆盖 256×256
        # viewBox 且宽高为正，就不把这些刻意的出血坐标视作失控。
        is_covering_background = False
        if tag == "rect":
            try:
                rect_x = float(element.attrib.get("x", "0"))
                rect_y = float(element.attrib.get("y", "0"))
                rect_width = float(element.attrib.get("width", "0"))
                rect_height = float(element.attrib.get("height", "0"))
                is_covering_background = bool(
                    rect_x <= 0
                    and rect_y <= 0
                    and rect_width > 0
                    and rect_height > 0
                    and rect_x + rect_width >= 256
                    and rect_y + rect_height >= 256
                )
            except ValueError:
                is_covering_background = False
        for raw_name, raw_value in element.attrib.items():
            name = _local_name(raw_name)
            if name not in GEOMETRY_ATTRIBUTES:
                continue
            numbers = _points_numbers(raw_value)
            if len(numbers) != 1:
                continue
            value = numbers[0]
            checked += 1
            if not math.isfinite(value):
                non_finite += 1
            if name in {"r", "rx", "ry", "width", "height"} and value < 0:
                negative_sizes += 1
            # 允许少量出血与滤镜空间；远超画布才视为严重越界。
            if is_covering_background and name in {"x", "y", "width", "height"}:
                continue
            if name in {"x", "x1", "x2", "cx"} and not -128 <= value <= 384:
                severe += 1
                out_of_bounds_examples.append({"tag": tag, "attribute": name, "value": value})
            elif name in {"y", "y1", "y2", "cy"} and not -128 <= value <= 384:
                severe += 1
                out_of_bounds_examples.append({"tag": tag, "attribute": name, "value": value})
            elif name in {"r", "rx", "ry", "width", "height"} and value > 512:
                severe += 1
                out_of_bounds_examples.append({"tag": tag, "attribute": name, "value": value})

        if tag in {"polygon", "polyline"} and "points" in element.attrib:
            numbers = _points_numbers(element.attrib["points"])
            checked += len(numbers)
            for index, value in enumerate(numbers):
                if not math.isfinite(value):
                    non_finite += 1
                elif not -128 <= value <= 384:
                    severe += 1
                    out_of_bounds_examples.append(
                        {"tag": tag, "attribute": "points", "value": value}
                    )

    issues: list[str] = []
    if non_finite:
        issues.append(f"存在 {non_finite} 个非有限坐标")
    if negative_sizes:
        issues.append(f"存在 {negative_sizes} 个负尺寸")
    if severe:
        issues.append(f"存在 {severe} 个严重越界坐标")

    if non_finite or negative_sizes:
        score = 0.0
    elif severe == 0:
        score = 8.0
    elif severe <= 2:
        score = 4.0
    else:
        score = 0.0
    return score, issues, {
        "coordinates_checked": checked,
        "severe_out_of_bounds": severe,
        "negative_sizes": negative_sizes,
        "non_finite_coordinates": non_finite,
        "out_of_bounds_examples": out_of_bounds_examples[:10],
    }


def _prompt_fidelity(prompt: str, svg: str, tags: set[str], colors: set[str]) -> tuple[float, dict[str, Any]]:
    """只检查可可靠程序化匹配的颜色代码与基础形状词，避免伪装成视觉模型。"""

    prompt_lower = prompt.lower()
    svg_lower = svg.lower()
    requested_hex = {value.lower() for value in HEX_RE.findall(prompt)}
    matched_hex = {value for value in requested_hex if value in svg_lower}

    requested_shapes = {
        keyword: expected
        for keyword, expected in SHAPE_KEYWORDS.items()
        if re.search(rf"\b{re.escape(keyword)}\b", prompt_lower)
    }
    matched_shapes = {
        keyword for keyword, expected in requested_shapes.items() if tags.intersection(expected)
    }

    evidence_count = len(requested_hex) + len(requested_shapes)
    match_count = len(matched_hex) + len(matched_shapes)
    if evidence_count == 0:
        # 没有可可靠检测的线索时给中性分，不惩罚复杂语义。
        score = 3.5
    else:
        score = 7.0 * match_count / evidence_count

    return round(score, 3), {
        "requested_hex_colors": sorted(requested_hex),
        "matched_hex_colors": sorted(matched_hex),
        "requested_shape_keywords": sorted(requested_shapes),
        "matched_shape_keywords": sorted(matched_shapes),
        "svg_color_count": len(colors),
    }


def evaluate_svg(prompt: str, svg: str) -> dict[str, Any]:
    """评估一段 SVG，返回 0～100 总分、子项得分、有效状态和问题列表。

    `is_valid` 表示 SVG 满足最低机器可用标准：格式完整、XML 可解析、根节点正确、
    不含危险内容且至少有一个可见图元。高分不等同于人工视觉质量高。
    """

    prompt = prompt or ""
    svg = svg or ""
    stripped = svg.strip()
    issues: list[str] = []
    scores = {
        "single_svg": 0.0,       # 10
        "xml_parse": 0.0,        # 15
        "root_element": 0.0,     # 8
        "namespace_viewbox": 0.0,  # 10
        "safety": 0.0,           # 12
        "visible_content": 0.0,  # 12
        "complexity": 0.0,       # 8
        "palette": 0.0,          # 5
        "geometry": 0.0,         # 8
        "non_degenerate": 0.0,   # 5
        "prompt_fidelity": 0.0,  # 7
    }
    details: dict[str, Any] = {
        "length_chars": len(stripped),
        "visible_element_count": 0,
        "unique_visible_element_count": 0,
        "colors": [],
        "unknown_tags": [],
    }

    if not stripped:
        issues.append("输出为空")
        return {
            "score": 0.0,
            "is_valid": False,
            "scores": scores,
            "issues": issues,
            "details": details,
            "reward_version": "1.0.0",
        }

    # 允许 XML 声明，但不允许 Markdown 围栏、解释文字或多个根级 SVG。
    single_pattern = re.compile(
        r"\A\s*(?:<\?xml[^>]*\?>\s*)?<svg\b[\s\S]*</svg>\s*\Z",
        re.IGNORECASE,
    )
    svg_open_count = len(re.findall(r"<svg\b", stripped, re.IGNORECASE))
    svg_close_count = len(re.findall(r"</svg\s*>", stripped, re.IGNORECASE))
    if single_pattern.fullmatch(stripped) and svg_open_count == 1 and svg_close_count == 1:
        scores["single_svg"] = 10.0
    else:
        issues.append("输出不是单个、完整且无额外文本的 SVG")

    try:
        root = ET.fromstring(stripped)
    except ET.ParseError as error:
        issues.append(f"XML 解析失败：{error}")
        # XML 不可解析时仍保留单 SVG 格式分，其余结构分为零。
        total = round(sum(scores.values()), 3)
        return {
            "score": total,
            "is_valid": False,
            "scores": scores,
            "issues": issues,
            "details": details,
            "reward_version": "1.0.0",
        }

    scores["xml_parse"] = 15.0
    root_name = _local_name(root.tag)
    namespace = root.tag[1:].split("}", 1)[0] if root.tag.startswith("{") else None
    if root_name == "svg":
        scores["root_element"] = 8.0
    else:
        issues.append(f"根元素是 {root_name!r}，不是 svg")

    viewbox = _parse_viewbox(root.attrib.get("viewBox"))
    namespace_ok = namespace == SVG_NAMESPACE or root.attrib.get("xmlns") == SVG_NAMESPACE
    viewbox_ok = viewbox == EXPECTED_VIEWBOX
    if namespace_ok:
        scores["namespace_viewbox"] += 4.0
    else:
        issues.append("缺少正确的 SVG xmlns")
    if viewbox_ok:
        scores["namespace_viewbox"] += 6.0
    else:
        issues.append("viewBox 不是 0 0 256 256")
    details["namespace_ok"] = namespace_ok
    details["viewbox"] = list(viewbox) if viewbox else None

    tags: list[str] = []
    visible_serializations: list[str] = []
    unsafe_reasons: list[str] = []
    unknown_tags: set[str] = set()
    for element in root.iter():
        tag = _local_name(element.tag)
        tags.append(tag)
        if tag in FORBIDDEN_TAGS:
            unsafe_reasons.append(f"禁止标签 <{tag}>")
        elif tag not in ALLOWED_TAGS:
            unknown_tags.add(tag)
        if tag in VISIBLE_TAGS:
            visible_serializations.append(ET.tostring(element, encoding="unicode"))

        for raw_name, value in element.attrib.items():
            name = _local_name(raw_name)
            lower_value = value.strip().lower()
            if name.lower().startswith("on"):
                unsafe_reasons.append(f"事件属性 {name}")
            if name in {"href", "src"} and lower_value and not lower_value.startswith("#"):
                unsafe_reasons.append(f"外部引用 {name}={value!r}")
            if lower_value.startswith(("javascript:", "data:", "http:", "https:", "//")):
                unsafe_reasons.append(f"危险或外部属性值 {name}={value!r}")
            if EXTERNAL_URL_RE.search(value):
                unsafe_reasons.append(f"外部 url() 引用 {value!r}")

    if unsafe_reasons:
        issues.extend(sorted(set(unsafe_reasons)))
    else:
        scores["safety"] = 12.0
    if unknown_tags:
        issues.append("存在未识别标签：" + ", ".join(sorted(unknown_tags)))
    details["unknown_tags"] = sorted(unknown_tags)

    visible_count = len(visible_serializations)
    unique_visible_count = len(set(visible_serializations))
    details["visible_element_count"] = visible_count
    details["unique_visible_element_count"] = unique_visible_count
    if visible_count == 0:
        issues.append("没有可见矢量元素")
    elif visible_count == 1:
        scores["visible_content"] = 6.0
        issues.append("只有一个可见元素，构图可能过于简单")
    else:
        scores["visible_content"] = 12.0

    if 3 <= visible_count <= 100:
        scores["complexity"] = 8.0
    elif 1 <= visible_count <= 160:
        scores["complexity"] = 4.0
        issues.append(f"可见元素数量 {visible_count} 不在建议范围 3～100")
    else:
        issues.append(f"可见元素数量 {visible_count} 异常")

    colors = _extract_colors(root, stripped)
    details["colors"] = sorted(colors)
    color_count = len(colors)
    if 2 <= color_count <= 16:
        scores["palette"] = 5.0
    elif color_count == 1 or 17 <= color_count <= 24:
        scores["palette"] = 2.5
        issues.append(f"配色数量 {color_count} 偏离建议范围 2～16")
    else:
        issues.append(f"配色数量 {color_count} 异常")

    geometry_score, geometry_issues, geometry_details = _geometry_quality(root)
    scores["geometry"] = geometry_score
    issues.extend(geometry_issues)
    details.update(geometry_details)

    repeated_ratio = 0.0 if not visible_count else 1.0 - unique_visible_count / visible_count
    details["repeated_visible_ratio"] = round(repeated_ratio, 4)
    long_run = bool(re.search(r"(.)\1{63,}", stripped, re.DOTALL))
    if len(stripped) < 80:
        issues.append("SVG 内容过短")
    elif long_run:
        issues.append("存在异常的长字符重复")
    elif visible_count >= 4 and repeated_ratio > 0.75:
        issues.append("可见元素高度重复，疑似退化输出")
    else:
        scores["non_degenerate"] = 5.0

    fidelity_score, fidelity_details = _prompt_fidelity(
        prompt, stripped, set(tags), colors
    )
    scores["prompt_fidelity"] = fidelity_score
    details["prompt_fidelity"] = fidelity_details

    is_valid = bool(
        scores["single_svg"] == 10.0
        and scores["xml_parse"] == 15.0
        and scores["root_element"] == 8.0
        and not unsafe_reasons
        and visible_count > 0
    )
    total = round(max(0.0, min(100.0, sum(scores.values()))), 3)
    return {
        "score": total,
        "is_valid": is_valid,
        "scores": scores,
        "issues": issues,
        "details": details,
        "reward_version": "1.0.0",
    }


def reward(prompt: str, svg: str) -> float:
    """返回 SVG 的 0～100 奖励分。"""

    return float(evaluate_svg(prompt, svg)["score"])


def _load_jsonl(path: Path) -> Iterable[tuple[int, str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages") or []
            prompt = next(
                (message.get("content", "") for message in messages if message.get("role") == "user"),
                "",
            )
            svg = next(
                (
                    message.get("content", "")
                    for message in reversed(messages)
                    if message.get("role") == "assistant"
                ),
                record.get("svg", ""),
            )
            yield line_number, prompt, svg


def summarize_jsonl(path: Path) -> dict[str, Any]:
    """对标准 messages JSONL 批量评分，供冻结 reward 前做分布检查。"""

    rows: list[dict[str, Any]] = []
    issue_counts: Counter[str] = Counter()
    for line_number, prompt, svg in _load_jsonl(path):
        result = evaluate_svg(prompt, svg)
        rows.append({"line": line_number, **result})
        issue_counts.update(result["issues"])

    scores = [row["score"] for row in rows]
    valid_count = sum(bool(row["is_valid"]) for row in rows)
    if not scores:
        raise ValueError(f"数据集为空：{path}")
    sorted_scores = sorted(scores)
    return {
        "path": str(path),
        "count": len(rows),
        "mean_score": round(statistics.fmean(scores), 3),
        "median_score": round(statistics.median(scores), 3),
        "min_score": min(scores),
        "max_score": max(scores),
        "p10_score": sorted_scores[int(0.1 * (len(sorted_scores) - 1))],
        "valid_count": valid_count,
        "valid_rate": round(valid_count / len(rows), 4),
        "lowest": sorted(rows, key=lambda row: row["score"])[:10],
        "issue_counts": dict(issue_counts.most_common()),
        "reward_version": "1.0.0",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="批量检查 JSONL 中的 SVG reward 分布")
    parser.add_argument("dataset", type=Path, help="messages 格式的 JSONL 文件")
    parser.add_argument("--output", type=Path, help="可选：将完整汇总写入 JSON")
    args = parser.parse_args()

    summary = summarize_jsonl(args.dataset)
    concise = {key: value for key, value in summary.items() if key != "lowest"}
    print(json.dumps(concise, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
