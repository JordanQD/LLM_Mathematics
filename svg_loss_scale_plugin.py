"""ms-swift 外部插件：提高 SVG 根闭合与回合结束 token 的训练权重。

普通 assistant-only SFT 中，一个样本通常有数百到数千个 SVG token，但
``</svg>`` 和 ``<end_of_turn>`` 只出现一次。复杂度受限 SFT 使用温和且不同的
权重：根闭合为 2，回合结束为 4；普通 SVG token 保持 1。
"""

from __future__ import annotations

from typing import Any

from swift.loss_scale import LossScale, loss_scale_map

# 与最终 checkpoint-351 训练时完全一致。常量直接放在提交插件中，避免依赖
# 项目开发目录或本机路径。
SVG_CLOSE_TOKEN_WEIGHT = 2.0
TURN_END_TOKEN_WEIGHT = 4.0


SVG_CLOSE = "</svg>"
GEMMA_END_OF_TURN = "<end_of_turn>"


class SvgEndpointLossScale(LossScale):
    """对 ``</svg>`` 与 Gemma 回合结束标记施加温和的不同权重。"""

    is_binary = False

    def get_loss_scale(self, context: Any, **kwargs: Any) -> tuple[list[Any], list[float]]:
        if not isinstance(context, str):
            return [context], [1.0]

        if context == GEMMA_END_OF_TURN:
            return [context], [TURN_END_TOKEN_WEIGHT]

        close_index = context.lower().rfind(SVG_CLOSE)
        if close_index < 0:
            return [context], [1.0]

        before = context[:close_index]
        close = context[close_index:close_index + len(SVG_CLOSE)]
        after = context[close_index + len(SVG_CLOSE):]
        parts: list[str] = []
        weights: list[float] = []
        if before:
            parts.append(before)
            weights.append(1.0)
        parts.append(close)
        weights.append(SVG_CLOSE_TOKEN_WEIGHT)
        if after:
            parts.append(after)
            weights.append(1.0)
        return parts, weights


# external_plugins 导入本文件后，--loss_scale svg_endpoint 即可使用。
loss_scale_map["svg_endpoint"] = SvgEndpointLossScale
