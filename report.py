import os, re
from pathlib import Path
import numpy as np
from common import spec, variants


def render(obj, out):
    import pymupdf as pdf

    main = {k: np.array(a) for k, a in obj["main"].items()}
    ablation = {k: np.array(a) for k, a in obj["table4"].items()}
    V = variants
    version = "CCSR-org-0"
    j = spec["rules"][2]
    sharing = "每种画风随机选 20 类内容，各有 1 张候选与查询共用参考画。四组共用候选、查询和打分规则。两套测试集的 CCSR 使用相同模型和参数。"
    content = "内容融合 ImageBind、InternVL 与学习表征。"
    extra = "开发集按 CCSR 逐格偏差与跨组波动选参。表 4 误差按完整版 80%、消融合计 20% 加权。两套测试集重复使用，属于探索性比较。"
    style = "画风融合 InternVL，两者均用 MMR 重排。"
    joint = f"联合检索用门控组合表征与 InternVL 初选 {j[1]} 张，再按预测参考画匹配数调整画风判别项。每条查询有 3 张联合正例。特征融合、判别和重排为扩展。"
    seed_text = "、".join(map(str, spec["seeds"]))
    base = [
        "csd",
        "clipL",
        "clip",
        "gda_dino",
        "gda_moco",
        "gda_sscd",
        "dino16",
        "dino8",
        "iv",
        "ib",
        "CCSR",
    ]
    names = [
        "CSD ViT-L/14",
        "CLIP ViT-L/14*",
        "CLIP ViT-B/16",
        "GDA (DINO)",
        "GDA (MoCo)",
        "GDA (SSCD)",
        "DINO ViT-B/16",
        "DINO ViT-B/8",
        "InternVL-C",
        "ImageBind",
        "CCSR",
    ]
    labels = dict(zip(base, names))
    labels.update(wo_PR="w/o PR", wo_RE="w/o RE", wo_CO="w/o CO")
    tasks = ["Content", "Style", "Style-Content"]
    sections = [
        (1, "Style and content retrieval", "画风与内容检索", [1, 0]),
        (2, "Joint style-content retrieval", "画风与内容联合检索", [2]),
        (4, "Ablation study", "消融实验", [1, 0, 2]),
    ]

    notes = {
        1: [
            "表 1、2 采用同一主集。每类从 COCO 按主体面积筛选原照片，训练、候选、查询各用 6、3、1 张，互不重复。用 InST 生成 80 类内容、27 种画风。",
            "各方法共用 6,480 张候选和 2,160 条查询。每种画风有 38 张训练图与查询共用参考画，候选未用该画。"
            + content
            + style,
            "* 原表标为 ViT-B/14，按图 7 采用 ViT-L/14。数值单位为 %，组内最高值加粗。Recall 统计前 k 至少一次命中，AP 按前 k 实际命中数归一。",
        ],
        2: [
            joint,
            f"CCSR 和消融模型均使用种子 {seed_text}。门控先用 240 条指令预训练 500 步，再与检索模型联合更新 20,000 步。报告五次均值。",
            "消融设置沿用同一训练流程。w/o PR 固定提示为零，w/o RE 去掉提示平方范数正则，w/o CO 用正负平衡的 L1 损失替代对比损失。",
        ],
        4: [
            "表 4 另用 480 张候选原照片和 160 张查询原照片。四组模型共用 6,480 张候选和 2 组各 2,160 条查询，两组等权平均。查询参考画在训练中出现过。",
            sharing,
            extra,
        ],
    }
    doc = pdf.open()
    pg = doc.new_page(width=748, height=1060)
    ink = (0.075, 0.14, 0.22)
    accent = (0.00, 0.36, 0.34)
    dim = (0.22, 0.29, 0.36)
    pale = (0.92, 0.95, 0.96)
    line = (0.75, 0.81, 0.83)

    def text(x, y, s, size=10, bold=False, col=ink, center=False):
        font = "hebo" if bold else "helv"
        if center:
            x -= pdf.get_text_length(s, fontname=font, fontsize=size) / 2
        pg.insert_text((x, y), s, fontname=font, fontsize=size, color=col)

    def rect(x, y, w, h, c):
        pg.draw_rect((x, y, x + w, y + h), color=None, fill=c)

    def rule(y, w=0.55, c=line):
        pg.draw_line((30, y), (718, y), color=c, width=w)

    fontfile = Path(
        os.environ.get("CCSR_FONT", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    )
    if fontfile.is_file():
        font = pdf.Font(fontfile=str(fontfile))
        args = dict(fontname="wqy", fontfile=str(fontfile))
    else:
        font = pdf.Font("china-s")
        args = dict(fontname="china-s")

    def cn(x, y, s):
        size = min(9.1, 687 / font.text_length(s, fontsize=1))
        pg.insert_text((x, y), s, fontsize=size, color=dim, **args)

    values = []
    seen = {}
    y = 31
    for no, en, ch, ts in sections:
        db = ablation if no == 4 else main
        multi = no == 1
        ab = no == 4
        methods = V if ab else base
        groups = 2 if multi else 1
        text(30, y, f"Table {no}", 14, True, accent)
        text(95, y, en, 14, True)
        y += 10
        head = 47 if multi else 32
        rect(30, y, 688, head, pale)
        rule(y, 1.1, ink)
        mx = 143 if ab else 38
        w = 47 if multi else (80 if ab else 94)
        x0 = 718 - w * 6 * groups
        if ab:
            text(38, y + 19, "Task", 10, True)
        text(mx, y + head / 2 + 3, "Model", 10, True)
        if multi:
            for i, t in enumerate(ts):
                text(x0 + w * (3 + 6 * i), y + 11, tasks[t], 10, True, accent, True)
            y += 15
        for j in range(groups * 2):
            x = x0 + w * 3 * j
            text(
                x + 1.5 * w, y + 11, ["mAP@k", "Recall@k"][j % 2], 9.5, True, ink, True
            )
            for ix, k in enumerate(["1", "5", "10"]):
                text(x + (ix + 0.5) * w, y + 26, k, 9, False, dim, True)
        y += 32
        rule(y, 0.8, ink)
        h = 18.9
        for group in ([[t] for t in ts] if ab else [ts]):
            if ab:
                rule(y, 0.6, dim)
                text(
                    38,
                    y + 2 * h + 3,
                    tasks[group[0]],
                    10,
                    True,
                    accent,
                )
            for i, m in enumerate(methods):
                if m == "CCSR":
                    rect(mx - 8, y, 726 - mx, h, (0.88, 0.95, 0.94))
                elif i % 2:
                    rect(mx - 8, y, 726 - mx, h, (0.967, 0.978, 0.983))
                text(mx, y + 12.9, labels[m], 10, m == "CCSR")
                for u, t in enumerate(group):
                    row = db[m][t]
                    if m == "CCSR":
                        if ab:
                            assert np.array_equal(ablation["CCSR"][t], row)
                        else:
                            seen[t] = row
                    for j, a in enumerate(row):
                        best = a == max(db[r][t, j] for r in methods)
                        x = x0 + w * (6 * u + j + 0.5)
                        val = f"{a:.2f}"
                        values.append(val)
                        text(x, y + 12.9, val, 10, best, accent if best else ink, True)
                y += h
        rule(y, 1, ink)
        for s in notes[no]:
            y += 14
            cn(31, y, s)
        y += 33
    assert len(values) == 270 and len(seen) == 3
    assert y - 31 < 1050
    pg.set_cropbox(pdf.Rect(0, 0, 748, y - 9))
    doc.subset_fonts()
    dest = str(out / (version + ".pdf"))
    doc.set_metadata(
        {
            "title": version + " | CCSR | Tables 1, 2, 4",
            "subject": "Independent reconstruction with a learned Transformer gate and five training seeds",
        }
    )
    doc.save(dest, deflate=True, garbage=4, no_new_id=True)
    with pdf.open(dest) as d:
        assert re.findall(r"(?m)^\d+\.\d{2}$", d[0].get_text()) == values
    print("Verified", len(values), "cells")

    def extract(f):
        with pdf.open(f) as doc:
            assert len(doc) == 1
            text = doc[0].get_text()
            assert re.findall(r"Table (\d+)", text) == ["1", "2", "4"]
            return re.findall(r"(?m)^\d+\.\d{2}$", text)

    now = extract(dest)
    assert now[:120] + now[132:192] == [
        f"{x:.2f}"
        for ts in ([1, 0], [2])
        for k in base[:-1]
        for t in ts
        for x in main[k][t]
    ]
    assert now[120:132] + now[192:198] == [
        f"{x:.2f}" for t in [1, 0, 2] for x in main["CCSR"][t]
    ]
    assert now[198:] == [
        f"{x:.2f}" for t in [1, 0, 2] for k in V for x in ablation[k][t]
    ]
    print("Checked 180 baseline values, 18 main and 72 ablation values", dest)
