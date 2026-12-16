"""Build the README result figures from local experiment reports (standard library only)."""

import argparse
import json
from pathlib import Path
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
    video_audio_routing(read("ssw60-video/reliability.json"))


if __name__ == "__main__":
    main()
