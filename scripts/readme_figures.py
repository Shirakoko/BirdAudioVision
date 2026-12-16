"""Build the README result figures from local experiment reports (standard library only)."""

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
    :root{--bg:#f8fafc;--ink:#13263a;--axis:#455b6d;--grid:#d3dfe9;--mark:#126657;--loss:#a5402b;--soft:#8197ad}
    @media(prefers-color-scheme:dark){:root{--bg:#13212e;--ink:#eef5fa;--axis:#c1d0db;--grid:#405463;--mark:#85d8c6;--loss:#ffad98;--soft:#8199ad}}
    text{fill:var(--ink);font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif;font-variant-numeric:tabular-nums}
    .bg{fill:var(--bg);stroke:var(--grid)}.grid{stroke:var(--grid)}.link{stroke:var(--axis);stroke-width:1.5}
    .muted{fill:var(--axis)}.strong{font-weight:700}.before{fill:var(--bg);stroke:var(--axis);stroke-width:2}
    .after,.gain{fill:var(--mark)}.loss{fill:var(--loss)}.neutral{fill:var(--axis)}.reference{fill:var(--soft)}
    .whisker{stroke:var(--mark);stroke-width:2}.split{stroke:var(--bg);stroke-width:2}"""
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


def signed_panel(elems, rows, left, right, limit, y_start, row_gap, *, decimals=2):
    """Draw an aligned zero-centered panel with a fixed value column to its right."""
    zero = (left + right) / 2

    def scale(v):
        return zero + (right - left) / 2 * v / limit

    bottom = y_start + (len(rows) - 1) * row_gap + 16
    for tick in (-limit, 0, limit):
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
                right + 68, y + 6, delta(value, decimals), "end", 17, cls + " strong"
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


def audio_quality(report):
    groups = report["official_test"]
    names = ("标为可靠", "标为不可靠", "无可用音轨", "全部视频")
    rows = [groups[key] for key in ("reliable", "unreliable", "missing", "all")]
    gains = [100 * (r["fusion_D"] - r["image_A"]) / r["n"] for r in rows]
    changes = [r["routed_D"] - r["fusion_D"] for r in rows]
    elems = [
        label(22, 68, "SSW60 官方视频 · 发布方音轨标签用于测试分组", cls="muted"),
        label(199, 105, "原融合 − 仅画面", cls="strong"),
        label(488, 105, "冲突回退 − 原融合", cls="strong"),
        label(199, 129, "Top-1 差（百分点）", size=16, cls="muted"),
        label(488, 129, "答对段数变化", size=16, cls="muted"),
        line(22, 289, 738, 289, "grid"),
    ]
    alt = []
    for i, (name, row, gain, change) in enumerate(zip(names, rows, gains, changes)):
        y = 158 + 49 * i
        elems += [
            label(22, y + 1, name, cls="strong"),
            label(22, y + 22, f"{row['n']:,} 段", size=16, cls="muted"),
        ]
        alt.append(
            f"{name}（{row['n']:,} 段）：原融合比仅画面 {delta(gain)} 个百分点，"
            f"回退比原融合 {delta(change, 0)} 段"
        )
    signed_panel(elems, gains, 199, 374, 5, 158, 49)
    signed_panel(elems, changes, 488, 663, 30, 158, 49, decimals=0)
    save(
        "video-audio-quality-gain.svg",
        "音轨质量与冲突回退的效果",
        "；".join(alt),
        elems,
        360,
    )


def main():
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
    audio_quality(reliability)

    report = reliability["routed_vs"]
    elems = [
        label(
            22,
            67,
            "点：Top-1 差值　线：按来源组重采样的 95% 区间（百分点）",
            cls="muted",
        )
    ]
    rows = [("回退 − 原融合", report["fusion_D"]), ("回退 − 仅画面", report["image_A"])]
    alts = interval_rows(elems, rows, 102, limits=(-0.5, 2.3), ticks=(0, 1, 2))
    full = reliability["official_test"]["all"]
    scores = "　·　".join(
        f"{name} {full[key] / full['n']:.2%}"
        for key, name in (
            ("routed_D", "冲突回退"),
            ("fusion_D", "原融合"),
            ("image_A", "独立图像基线"),
        )
    )
    elems += [line(22, 194, 738, 194, "grid"), label(22, 222, scores, cls="strong")]
    save(
        "routing-gain.svg",
        f"冲突回退的准确率差值 · {full['n']:,} 段测试视频",
        "；".join([*alts, scores]),
        elems,
        237,
    )


if __name__ == "__main__":
    main()
