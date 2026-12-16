"""Build the README result figures from local experiment reports (standard library only)."""

import argparse
import json
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/figures"


def read(path):
    return json.loads((ROOT / "runs" / path).read_text(encoding="utf-8"))


def label(x, y, value, anchor="start", size=18, cls="ink"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
        f'class="{cls}">{escape(value)}</text>'
    )


def line(x1, y1, x2, y2, cls):
    return f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" class="{cls}"/>'


def dot(x, y, cls):
    return f'<circle cx="{x:.2f}" cy="{y}" r="6" class="{cls}"/>'


def bar(x1, x2, y, cls):
    x, width = min(x1, x2), abs(x2 - x1)
    return f'<rect x="{x:.2f}" y="{y - 6}" width="{width:.2f}" height="12" rx="2" class="{cls}"/>'


def delta(value, decimals=2):
    return (f"{value:+.{decimals}f}" if value else f"{0:.{decimals}f}").replace(
        "-", "−"
    )


def interval_rows(elems, rows, y_start, *, limits, ticks):
    lo, hi = limits

    def scale(v):
        return 222 + (v - lo) * 308 / (hi - lo)

    bottom = y_start + 40 * (len(rows) - 1) + 16
    for tick in ticks:
        x = scale(tick)
        elems += [
            line(x, y_start - 16, x, bottom, "link" if tick == 0 else "grid"),
            label(x, bottom + 22, delta(tick, 0), "middle", 16, "muted"),
        ]
    alt = []
    for i, (name, report) in enumerate(rows):
        y = y_start + 40 * i
        value = 100 * report["delta_top1"]
        lo95, hi95 = (100 * t for t in report["cluster_bootstrap_95"])
        text = f"{delta(value)} [{delta(lo95)}, {delta(hi95)}]"
        cls = "whisker" if lo95 > 0 else "link"
        elems += [
            label(22, y + 6, name),
            line(scale(lo95), y, scale(hi95), y, cls),
            line(scale(lo95), y - 5, scale(lo95), y + 5, cls),
            line(scale(hi95), y - 5, scale(hi95), y + 5, cls),
            dot(scale(value), y, "after" if lo95 > 0 else "neutral"),
            label(738, y + 6, text, "end", cls="strong"),
        ]
        alt.append(f"{name}：{text}")
    return alt


def save(name, title, desc, elements, height):
    css = """
    text{fill:#13263a;font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif;font-variant-numeric:tabular-nums}
    .bg,.before{fill:#f8fafc}.bg,.grid{stroke:#d3dfe9}.link,.before{stroke:#455b6d;stroke-width:1.5}
    .muted,.neutral{fill:#455b6d}.strong{font-weight:700}.before{stroke-width:2}
    .after,.gain{fill:#126657}.loss{fill:#a5402b}.reference{fill:#8197ad}
    .whisker{stroke:#126657;stroke-width:2}.split{stroke:#f8fafc;stroke-width:2}
    @media(prefers-color-scheme:dark){
      text{fill:#eef5fa}.bg,.before{fill:#13212e}.bg,.grid{stroke:#405463}.link,.before{stroke:#c1d0db}
      .muted,.neutral{fill:#c1d0db}.after,.gain{fill:#85d8c6}.loss{fill:#ffad98}.reference{fill:#8199ad}
      .whisker{stroke:#85d8c6}.split{stroke:#13212e}
    }"""
    content = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" '
            f'viewBox="0 0 760 {height}" role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
        f'<style>{css}</style><rect x=".5" y=".5" width="759" height="{height - 1}" rx="15" class="bg"/>',
        label(22, 37, title, size=25, cls="strong"),
        *elements,
        "</svg>",
    ]
    (DEST / name).write_text("\n".join(content) + "\n", encoding="utf-8")


def paired(name, title, legend, rows, limits, ticks):
    lo, hi = limits

    def scale(value):
        return 190 + 335 * (value - lo) / (hi - lo)

    elems = [
        label(22, 67, legend, cls="muted"),
        label(738, 67, "数值（%）", "end", cls="muted"),
    ]
    for t in ticks:
        x = scale(t)
        elems.extend(
            (line(x, 79, x, 184, "grid"), label(x, 209, str(t), "middle", 16, "muted"))
        )
    alt = []
    for i, (key, a, b) in enumerate(rows):
        y = 94 + 39 * i
        text = f"{a:.2f} / {b:.2f}"
        elems.extend(
            (
                label(22, y + 6, key),
                line(scale(a), y, scale(b), y, "link"),
                dot(scale(a), y, "before"),
                dot(scale(b), y, "after"),
                label(738, y + 6, text, "end", cls="strong"),
            )
        )
        alt.append(f"{key}：{text}")
    save(name, title, legend + "；" + "；".join(alt), elems, 224)


def benchmark(photos, video):
    def rates(report):
        reports, selected = report["reports"], report["selected_on_validation"]
        return [
            *(reports[key]["metrics"]["test"]["top1"] for key in ("A", "B")),
            *(
                reports[selected[key]]["metrics"]["test"]["both"]["top1"]
                for key in ("C", "D")
            ),
        ]

    official = video["all_video_test"]
    full = official["reports"]
    with_audio = official["n_with_audio"]
    without_audio = official["n_image_fallback"]
    all_videos = with_audio + without_audio
    cohorts = (
        ("按鸟种配对", f"{photos['pair_counts']['test']:,} 对", rates(photos)),
        ("有可用音轨的子集", f"{with_audio:,} 段", rates(video)),
        (
            "全部测试视频",
            f"{all_videos:,} 段",
            [
                full["A"]["metrics"]["top1"],
                None,
                full["C"]["metrics"]["top1"],
                full["D"]["metrics"]["top1"],
            ],
        ),
    )
    names = ("只看图像", "只听音频", "随机初始化融合", "对比对齐融合")
    elems = [
        label(
            22,
            67,
            "每个样本从 60 种鸟中选第一候选，按标注鸟种计分（Top-1）",
            cls="muted",
        ),
        label(179, 107, "独立照片与录音", cls="strong"),
        label(552, 107, "SSW60 视频测试集", "middle", cls="strong"),
        line(179, 119, 360, 119, "grid"),
        line(367, 119, 738, 119, "link"),
    ]
    alt = [
        "独立照片与录音按标注鸟种配对",
        (
            f"SSW60 视频测试集共 {all_videos:,} 段，其中 {with_audio:,} 段有可用音轨，"
            f"{without_audio:,} 段由融合模型仅用画面分类"
        ),
    ]
    for i, name in enumerate(names):
        elems.append(label(22, 201 + 37 * i, name))
    for j, (name, n, values) in enumerate(cohorts):
        left, width = 179 + 188 * j, 112
        elems += [
            label(left, 144, name, cls="strong"),
            label(left, 166, n, size=16, cls="muted"),
        ]
        for tick in (0, 50, 100):
            x = left + width * tick / 100
            elems += [
                line(x, 180, x, 321, "grid"),
                label(
                    x,
                    344,
                    f"{tick}%" if tick == 100 else str(tick),
                    "middle",
                    15,
                    "muted",
                ),
            ]
        best = max(v for v in values if v is not None)
        for i, value in enumerate(values):
            y = 195 + 37 * i
            text = "—" if value is None else f"{value:.2%}"
            if value is not None:
                elems.append(
                    bar(
                        left,
                        left + width * value,
                        y,
                        "after" if value == best else "reference",
                    )
                )
            elems.append(
                label(
                    left + 181,
                    y + 6,
                    text,
                    "end",
                    17,
                    "strong" if value == best else "ink",
                )
            )
            alt.append(f"{name}（{n}）{names[i]}：{text}")
    elems += [
        line(22, 359, 738, 359, "grid"),
        label(
            22,
            384,
            f"全部 {all_videos:,} 段 = {with_audio:,} 段有可用音轨 + {without_audio:,} 段缺可用音轨。",
            size=16,
            cls="muted",
        ),
        label(
            22,
            407,
            "缺可用音轨时，融合模型只看画面；只听音频的模型仅在视频子集上计分。",
            size=16,
            cls="muted",
        ),
    ]
    save(
        "benchmark-top1.svg",
        "鸟种分类准确率",
        "；".join(alt),
        elems,
        426,
    )


def signed_panel(elems, rows, left, right, ticks, y_start, row_gap):
    """Draw signed counts from a common zero, with a value column to the right."""
    lo, hi = ticks[0], ticks[-1]

    def scale(v):
        return left + (v - lo) * (right - left) / (hi - lo)

    zero = scale(0)
    bottom = y_start + (len(rows) - 1) * row_gap + 16
    for tick in ticks:
        x = scale(tick)
        elems += [
            line(x, y_start - 16, x, bottom, "link" if tick == 0 else "grid"),
            label(x, bottom + 22, delta(tick, 0), "middle", 15, "muted"),
        ]
    for i, value in enumerate(rows):
        y = y_start + i * row_gap
        cls = "gain" if value > 0 else "loss" if value < 0 else "neutral"
        elems += [
            bar(zero, scale(value), y, cls) if value else dot(zero, y, "neutral"),
            label(
                right + 68, y + 6, delta(value, 0), "end", 17, cls + " strong"
            ),
        ]


FUSION_MODULES = (
    ("concat", "拼接"),
    ("weighted", "加权求和"),
    ("cross_attention", "双向交叉注意力"),
)


def fixed_architecture(photos, video):
    """Compare test predictions with the fusion module held fixed within each row."""
    elems = [
        '<style>:root{--mark:#bc2635}@media(prefers-color-scheme:dark){:root{--mark:#ff8893}}</style>',
        label(
            22,
            68,
            "每行使用相同的测试样本和融合模块，只改变投影层的训练起点。",
            cls="muted",
        ),
        label(22, 107, "融合模块", cls="strong"),
        label(237, 107, "随机初始化", "end", 17, "strong"),
        label(353, 107, "对比对齐", "end", 17, "strong"),
        label(558, 107, "对齐后的准确率变化（百分点）", "middle", 17, "strong"),
    ]
    alt = []

    def x(v):
        return 530 + v * 42

    for group, (name, report) in enumerate(
        (
            ("独立照片与录音", photos),
            ("有可用音轨的 SSW60 视频", video),
        )
    ):
        top = 143 + 159 * group
        n = report["pair_counts"]["test"]
        cohort = f"{name} · {n:,} {'对' if group == 0 else '段'}"
        elems.append(label(22, top, cohort, cls="strong"))
        for tick in (-3, 0, 3):
            elems.append(
                line(
                    x(tick),
                    top + 11,
                    x(tick),
                    top + 109,
                    "link" if tick == 0 else "grid",
                )
            )
            if group == 1:
                elems.append(
                    label(x(tick), top + 131, delta(tick, 0), "middle", 15, "muted")
                )
        for i, (method, module) in enumerate(FUSION_MODULES):
            y = top + 27 + 35 * i
            random, aligned = (
                report["reports"][f"{key}_{method}"]["metrics"]["test"]["both"]["top1"]
                for key in ("C", "D")
            )
            comp = report["comparisons"][f"D_vs_C/{method}/both"]
            value = 100 * comp["delta_top1"]
            lo, hi = (100 * p for p in comp["cluster_bootstrap_95"])
            significant_gain = lo > 0
            interval_cls = "whisker" if significant_gain else "link"
            elems += [
                label(22, y + 6, module),
                label(237, y + 6, f"{random:.2%}", "end"),
                label(353, y + 6, f"{aligned:.2%}", "end"),
                line(x(lo), y, x(hi), y, interval_cls),
                line(x(lo), y - 4, x(lo), y + 4, interval_cls),
                line(x(hi), y - 4, x(hi), y + 4, interval_cls),
                dot(x(value), y, "after" if significant_gain else "neutral"),
                label(
                    737,
                    y + 6,
                    delta(value),
                    "end",
                    cls="strong gain" if significant_gain else "strong",
                ),
            ]
            alt.append(
                f"{cohort}，{module}：随机初始化 {random:.2%}，对比对齐 {aligned:.2%}，"
                f"差 {delta(value)} 个百分点（95% 区间 {delta(lo)} 至 {delta(hi)}）"
                + ("，显著提升" if significant_gain else "")
            )
    elems += [
        line(22, 450, 738, 450, "grid"),
        label(
            22,
            478,
            "点：准确率差值；线：95% 置信区间。",
            size=16,
            cls="muted",
        ),
    ]
    save(
        "alignment-classification.svg",
        "对比对齐能提高鸟种分类准确率吗？",
        "；".join(alt),
        elems,
        496,
    )


def fusion_selection(photos, video):
    """Show every validation candidate and the actual checkpoint selected per row."""
    elems = [
        label(
            22,
            68,
            "横向读：同一种训练方案比较三个模块。◆ 标出本行验证得分最高的模块。",
            size=17,
            cls="muted",
        ),
        label(22, 112, "投影层训练起点", cls="strong"),
    ]
    centers = (290, 460, 640)
    for (_, module), cx in zip(FUSION_MODULES, centers):
        elems.append(label(cx, 112, module, "middle", cls="strong"))
    alt = []
    for g, (cohort, report) in enumerate(
        (("独立照片与录音", photos), ("SSW60 视频", video))
    ):
        top = 154 + 139 * g
        elems += [
            line(22, top - 26, 738, top - 26, "grid"),
            label(22, top, cohort, cls="strong"),
        ]
        for i, (key, init) in enumerate((("C", "随机初始化"), ("D", "对比对齐"))):
            y = top + 32 + 42 * i
            elems.append(label(22, y + 6, init))
            selected = report["selected_on_validation"][key]
            for (method, module), cx in zip(FUSION_MODULES, centers):
                checkpoint = f"{key}_{method}"
                score = report["reports"][checkpoint]["selection"]["score"]
                chosen = checkpoint == selected
                if chosen:
                    elems.append(
                        f'<rect x="{cx - 74}" y="{y - 17}" width="148" height="34" rx="5" fill="none" class="whisker"/>'
                    )
                    elems.append(
                        f'<path d="M{cx - 58} {y}l5 -5 5 5 -5 5z" class="after"/>'
                    )
                elems.append(
                    label(
                        cx,
                        y + 6,
                        f"{score:.4f}",
                        "middle",
                        19,
                        "strong gain" if chosen else "ink",
                    )
                )
                alt.append(
                    f"{cohort}，{init}，{module}：{score:.4f}"
                    + ("（入选）" if chosen else "")
                )
    formula = (
        "验证集得分 = 0.50 × 声画 Macro-F1 + 0.25 × 图像 Macro-F1 + 0.25 × 音频 Macro-F1"
    )
    elems += [
        line(22, 407, 738, 407, "grid"),
        label(22, 437, formula, size=16, cls="muted"),
    ]
    save(
        "fusion-selection.svg",
        "三种融合模块在验证集上的得分",
        "；".join([*alt, formula]),
        elems,
        456,
    )


def video_audio_routing(report):
    groups = report["official_test"]
    full = groups["all"]
    n = full["n"]
    base, routed, image = (full[key] / n for key in ("fusion_D", "routed_D", "image_A"))
    scores = f"固定融合 {base:.2%} → 按需融合 {routed:.2%}"
    baseline = f"独立图像模型 {image:.2%}"
    scope = f"SSW60 官方测试集 · 全部 {n:,} 段视频"
    elems = [
        label(22, 67, scope, size=17, cls="muted"),
        label(22, 103, scores, size=22, cls="strong"),
        label(738, 103, baseline, "end"),
        label(
            22,
            133,
            "Top-1 准确率差值（百分点） · 横线表示 95% 置信区间",
            size=16,
            cls="muted",
        ),
    ]
    comparisons = [
        (name, report["routed_vs"][key])
        for name, key in (
            ("相对固定融合", "fusion_D"),
            ("相对独立图像模型", "image_A"),
        )
    ]
    intervals = interval_rows(
        elems, comparisons, 161, limits=(-0.5, 2.3), ticks=(0, 1, 2)
    )

    names = ("标为不可靠", "标为可靠", "无可用音轨")
    rows = [groups[key] for key in ("unreliable", "reliable", "missing")]
    changes = [r["routed_D"] - r["fusion_D"] for r in rows]
    net = f"全量净变化：{delta(full['routed_D'] - full['fusion_D'], 0)} 段"
    elems += [
        line(22, 257, 738, 257, "grid"),
        label(22, 287, "按音轨标签分组的正确识别数", size=20, cls="strong"),
        label(738, 287, net, "end", 18, "strong"),
        label(22, 329, "发布方音轨标签", size=17, cls="strong"),
        label(202, 329, "视频数", "end", 16, "muted"),
        label(334, 329, "固定融合（段）", "end", 17, "strong"),
        label(470, 329, "按需融合（段）", "end", 17, "strong"),
        label(738, 329, "净变化（段）", "end", 17, "strong"),
    ]
    breakdown = []
    for i, (name, row, change) in enumerate(zip(names, rows, changes)):
        y = 359 + 41 * i
        elems += [
            label(22, y + 6, name, cls="strong"),
            label(202, y + 6, f"{row['n']:,}", "end", 17, "muted"),
            label(334, y + 6, f"{row['fusion_D']:,}", "end", 18),
            label(470, y + 6, f"{row['routed_D']:,}", "end", 18),
        ]
        breakdown.append(
            f"{name}（{row['n']:,} 段）：正确识别数从固定融合的 {row['fusion_D']:,} 段"
            f"变为按需融合的 {row['routed_D']:,} 段，净变化 {delta(change, 0)} 段"
        )
    signed_panel(elems, changes, 500, 670, (-5, 0, 10, 20, 30), 359, 41)
    save(
        "video-audio-routing.svg",
        "按需融合的鸟种识别结果",
        "；".join([scope, scores, baseline, *intervals, net, *breakdown]),
        elems,
        495,
    )


def panel(x, y, width, height, cls):
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'rx="10" class="{cls}" stroke-width="1.6"/>')


def result_figure(name, title, subtitle, description, elements, height):
    """Match the white, 1120-unit canvas of the model and training diagrams."""
    css = """
    text{fill:#192d43;font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif;font-variant-numeric:tabular-nums}
    .head{font-weight:700}.muted{fill:#44576e}
    .blue{fill:#245895}.green{fill:#106854}.purple{fill:#694390}.warm{fill:#a34824}
    .img{fill:#e0efff;stroke:#5887b9}.audio{fill:#dcf3e9;stroke:#459580}
    .fit{fill:#fff0db;stroke:#cf8340}.op{fill:#f2eafb;stroke:#9875b9}
    .rule{stroke:#d7e1e9;stroke-width:1.5}.zero{stroke:#52667b;stroke-width:2}
    .gain{stroke:#147761;stroke-width:3}.neutral{stroke:#52667b;stroke-width:3}"""
    content = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
         f'viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc" lang="zh-CN">'),
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
        f'<style>{css}</style><rect width="1120" height="{height}" fill="#fff" rx="12"/>',
        label(24, 39, title, size=23, cls="head"),
        label(1096, 38, subtitle, "end", 18, "muted"),
        line(22, 58, 1098, 58, "rule"),
        *elements,
        "</svg>",
    ]
    (DEST / name).write_text("\n".join(content) + "\n", encoding="utf-8")


def joint_effects(report):
    results = report["results"]
    comparisons = report["comparisons"]
    headers = ("固定融合", "JS 阈值回退", "学习门控")
    elems = ['<style>.highlight{fill:#c62828;font-weight:700}.positive{stroke:#c62828;stroke-width:3}</style>',
             label(24, 102, "分类阶段损失", size=20, cls="head")]
    alt = ["红色上三角表示配对差值的 95% 区间完全高于 0；上表以同一行的固定融合为对照"]
    for j, (header, box, color) in enumerate(zip(headers, ("img", "op", "audio"),
                                                 ("blue", "purple", "green"), strict=True)):
        x = 260 + 280 * j
        elems.append(label(x + 127, 102, header, "middle", 21, "head " + color))
        for i, loss in enumerate(("CE", "CE + InfoNCE")):
            y = 120 + 72 * i
            score = results[f"E{3 * i + j}"]["all"]["top1"]["mean"]
            highlight = j == 2 and comparisons[f"E{3 * i + j}-E{3 * i}"]["cluster_bootstrap_95"][0] > 0
            alt.append(f"{loss}，{header} {score:.2%}")
            if j == 0:
                elems.append(label(24, y + 37, loss, size=21, cls="head"))
            elems += [panel(x, y, 254, 56, box),
                      label(x + 127, y + 38, f"{score:.2%}", "middle", 25,
                            "highlight" if highlight else "head " + color)]
            if highlight:
                elems.append(f'<path d="M{x+188} {y+21}l-8 15h16Z" class="highlight"/>')
    elems += [line(22, 274, 1098, 274, "rule"),
              label(24, 313, "配对比较 · 实验方案的 Top-1 减去对照方案的 Top-1", size=22, cls="head"),
              label(1096, 312, "正值表示实验方案更准确", "end", 18, "muted"),
              label(90, 360, "比较内容", "middle", 19, "head"),
              label(265, 360, "实验方案", "middle", 19, "head"),
              label(468, 360, "对照方案", "middle", 19, "head"),
              label(1096, 360, "差值与 95% 区间（百分点）", "end", 18, "head")]
    for name, start, count, box, color in (
        ("只换推理策略", 0, 3, "img", "blue"),
        ("只换训练损失", 3, 2, "op", "purple"),
        ("对比图像基线", 5, 1, "audio", "green"),
    ):
        top = 380 + start * 80
        elems += [panel(20, top, 140, 80 * count - 10, box),
                  label(90, top + 40 * count + 2, name, "middle", 19, "head " + color)]
    rows = [
        ("E2-E0", ("学习门控", "损失：CE"), ("固定融合", "损失：CE")),
        ("E5-E3", ("学习门控", "损失：CE + InfoNCE"), ("固定融合", "损失：CE + InfoNCE")),
        ("E5-E4", ("学习门控", "损失：CE + InfoNCE"), ("JS 阈值回退", "损失：CE + InfoNCE")),
        ("E3-E0", ("CE + InfoNCE", "推理：固定融合"), ("CE", "推理：固定融合")),
        ("E5-E2", ("CE + InfoNCE", "推理：学习门控"), ("CE", "推理：学习门控")),
        ("E5-A", ("声画模型 + 学习门控", "损失：CE + InfoNCE"), ("独立图像分类器", "BioCLIP 2 + 逻辑回归")),
    ]
    bounds = [100 * v for key, _, _ in rows for v in comparisons[key]["cluster_bootstrap_95"]]
    lo, hi = min(-1, int(min(bounds)) - 1), max(1, int(max(bounds)) + 1)

    def scale(v):
        return 592 + (v - lo) * 264 / (hi - lo)

    for tick in range(lo, hi + 1):
        x = scale(tick)
        elems += [line(x, 380, x, 850, "zero" if tick == 0 else "rule"),
                  label(x, 880, delta(tick, 0), "middle", 18, "muted")]
    for i, (key, candidate, reference) in enumerate(rows):
        y = 415 + 80 * i
        item = comparisons[key]
        value = 100 * item["delta_top1"]
        a, b = (100 * v for v in item["cluster_bootstrap_95"])
        interval = f"{delta(value)}  [{delta(a)}, {delta(b)}]"
        alt.append(f"{'，'.join(candidate)} 相对 {'，'.join(reference)}：{interval} 个百分点")
        cls, color = ("positive", "highlight") if a > 0 else ("neutral", "muted")
        if i:
            elems.append(line(175, y - 40, 1098, y - 40, "rule"))
        for x, (method, detail) in ((265, candidate), (468, reference)):
            elems += [label(x, y - 5, method, "middle", 20, "head"),
                      label(x, y + 22, detail, "middle", 17, "muted")]
        elems += [line(scale(a), y, scale(b), y, cls),
                  line(scale(a), y - 7, scale(a), y + 7, cls),
                  line(scale(b), y - 7, scale(b), y + 7, cls),
                  dot(scale(value), y, color),
                  label(1077, y + 7, interval, "end", 19, "head " + color)]
        if a > 0:
            elems.append(f'<path d="M1092 {y-7}l-7 13h14Z" class="highlight"/>')
    elems += [line(22, 902, 1098, 902, "rule"),
              label(560, 938, "圆点是平均差值，横线是按来源组重采样的区间。区间跨过 0 时，差异方向尚不确定。",
                    "middle", 19, "muted")]
    result_figure("joint-effects.svg", "鸟种分类 · 测试集 Top-1 准确率",
                  f'全部 {results["A"]["all"]["n"]:,} 段视频　·　{len(report["seeds"])} 个随机种子的均值',
                  "；".join(alt), elems, 965)


def quality_effects(report):
    results = report["results"]
    elems = [label(24, 104, "音轨分组", size=20, cls="head"),
             label(759, 104, "图像基线", "middle", 19, "head"),
             label(898, 104, "固定融合", "middle", 19, "head blue"),
             label(1037, 104, "学习门控", "middle", 19, "head green")]
    alt = []
    groups = [("reliable", "标记可靠"), ("unreliable", "标记不可靠"), ("missing", "无可用音轨")]
    scores = [[results[key][scope]["top1"]["mean"] * 100 for key in ("A", "E3", "E5")]
              for scope, _ in groups]
    largest_gain = max(learned - fixed for _, fixed, learned in scores)
    elems.append('<style>.highlight{fill:#c62828;font-weight:700}</style>')
    lo = 5 * int(min(v for row in scores for v in row) // 5)

    def scale(v):
        return 202 + (v - lo) * 454 / (100 - lo)

    for tick in range(lo, 101, 5):
        x = scale(tick)
        elems += [line(x, 117, x, 389, "rule"), label(x, 103, f"{tick}%", "middle", 17, "muted")]
    for i, ((scope, name), values) in enumerate(zip(groups, scores, strict=True)):
        y = 151 + i * 96
        count = results["A"][scope]["n"]
        base, fixed, learned = values
        highlight = largest_gain > 0 and learned - fixed == largest_gain
        a, b, c = map(scale, values)
        alt.append(f"{name} {count} 段：图像基线 {base:.2f}%，固定融合 {fixed:.2f}%，学习门控 {learned:.2f}%")
        elems += [label(24, y, name, size=20, cls="head"),
                  label(24, y + 28, f"{count:,} 段", size=18, cls="muted"),
                  line(b, y, c, y, "gain"),
                  f'<circle cx="{b:.2f}" cy="{y}" r="8" fill="white" stroke="#245895" stroke-width="3"/>',
                  dot(c, y, "green"),
                  f'<path d="M{a:.2f} {y+12}l-7 12h14Z" class="muted"/>',
                  label(759, y + 8, f"{base:.2f}%", "middle", 21, "head"),
                  label(898, y + 8, f"{fixed:.2f}%", "middle", 21, "head blue"),
                  label(1037, y + 8, f"{learned:.2f}%", "middle", 21,
                        "highlight" if highlight else "head green")]
        if highlight:
            elems.append(f'<path d="M1086 {y-6}l-7 13h14Z" class="highlight"/>')
            alt.append(f"{name}组相对固定融合提升最大")
    elems += [line(22, 399, 1098, 399, "rule"),
              label(24, 436, "灰色三角：图像基线　　空心圆：固定融合　　实心圆：学习门控",
                    size=18, cls="muted")]
    result_figure("joint-quality.svg", "音轨分组 · 哪些视频从门控中受益？",
                  "联合训练模型　·　按发布方标记比较 Top-1 准确率", "；".join(alt), elems, 463)


def retrieval_effects(report):
    metrics = report["retrieval"]
    elems = [label(24, 106, "查询范围", size=19, cls="head"),
             label(994, 106, "联合训练增量", "middle", 19, "head")]
    alt = []
    for tick in range(0, 101, 20):
        x = 325 + tick * 5.5
        elems += [line(x, 121, x, 418, "rule"), label(x, 106, f"{tick}%", "middle", 17, "muted")]
    for i, k in enumerate((1, 5, 10)):
        y = 142 + 109 * i
        key = f"R@{k}"
        ce, joint = (100 * metrics[name]["species"][key]["mean"] for name in ("ce", "joint"))
        alt.append(f"Recall@{k}：CE {ce:.2f}%，联合训练 {joint:.2f}%")
        elems += [label(24, y + 27, f"Recall@{k}", size=21, cls="head"),
                  label(994, y + 27, delta(joint - ce) + " 个百分点", "middle", 19, "head green")]
        for j, (v, name, style, color) in enumerate(((ce, "仅 CE", "img", "blue"),
                                                    (joint, "CE + InfoNCE", "audio", "green"))):
            row = y + j * 38
            elems += [label(302, row + 6, name, "end", 18, "head " + color),
                      panel(325, row - 11, round(v * 5.5, 2), 22, style),
                      label(341 + v * 5.5, row + 7, f"{v:.2f}%", size=20, cls="head " + color)]
    elems += [line(22, 438, 1098, 438, "rule"),
              label(560, 475, "例：第一条同物种结果排在第 3 位，则 Recall@1 未命中，Recall@5 和 Recall@10 均命中。",
                    "middle", 18, "muted")]
    result_figure("joint-retrieval.svg", "跨模态检索 · 同物种命中率",
                  f'{report["results"]["A"]["paired"]["n"]:,} 对声画　·　两个检索方向等权平均',
                  "；".join(alt), elems, 503)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-only", action="store_true")
    args = parser.parse_args()
    if args.joint_only or (ROOT / "runs/ssw60-video-joint/summary.json").is_file():
        report = read("ssw60-video-joint/summary.json")
        joint_effects(report)
        quality_effects(report)
        retrieval_effects(report)
    if args.joint_only:
        return
    rows = []
    for name, track, metric in (
        ("独立媒体 · 同种", "ssw60-standalone60", "species"),
        ("视频 · 同种", "ssw60-video", "species"),
        ("视频 · 同片段", "ssw60-video", "instance"),
    ):
        report = read(f"{track}/alignment/metrics.json")
        rows.append(
            (
                name,
                *(
                    100 * mean(v[metric]["R@1"] for v in report[key].values())
                    for key in ("test_retrieval_untrained", "test_retrieval_aligned")
                ),
            )
        )
    paired(
        "aligned-retrieval.svg",
        "跨模态检索：第一条结果的命中率（双向平均）",
        "空心：随机投影　实心：同物种对比学习后",
        rows,
        (0, 100),
        (0, 25, 50, 75, 100),
    )
    photos = read("ssw60-standalone60/benchmark/metrics.json")
    video = read("ssw60-video/benchmark/metrics.json")
    reliability = read("ssw60-video/reliability.json")
    benchmark(photos, video)
    fixed_architecture(photos, video)
    fusion_selection(photos, video)
    video_audio_routing(reliability)


if __name__ == "__main__":
    main()
