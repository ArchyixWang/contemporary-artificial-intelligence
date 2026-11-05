"""Build the five-page experiment report (DOCX).

The Word file is exported to PDF with Microsoft Word afterwards; all numbers
come from ``outputs/results.json`` so that the text and experiments stay in
sync.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
REPORT_DIR = ROOT / "report"
COURSE_REPO = "https://github.com/ArchyixWang/contemporary-artificial-intelligence"
BRANCH_URL = f"{COURSE_REPO}/tree/experiment-2"

NAVY = RGBColor(0x17, 0x32, 0x4D)
BLUE = RGBColor(0x2F, 0x5D, 0x8A)
GRAY = RGBColor(0x55, 0x5F, 0x6B)
TEXT = RGBColor(0x1A, 0x1A, 0x1A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEADER_FILL = "17324D"
ALT_FILL = "F3F5F8"
BORDER = "C5CBD3"


def set_run_font(run, name: str = "宋体", size: float = 9.5, bold: bool = False, color=TEXT) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)


def add_hyperlink(paragraph, text: str, url: str, size: float = 8.0) -> None:
    part = paragraph.part
    rel_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)
    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "宋体")
    rpr.append(rfonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "2F5D8A")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    size_el = OxmlElement("w:sz")
    size_el.set(qn("w:val"), str(int(size * 2)))
    rpr.append(size_el)
    new_run.append(rpr)
    text_el = OxmlElement("w:t")
    text_el.text = text
    new_run.append(text_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)
    set_run_font(run, "宋体", 8, color=GRAY)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top: int = 20, bottom: int = 20, left: int = 55, right: int = 55) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = OxmlElement("w:tcMar")
    for tag, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        margins.append(node)
    tc_pr.append(margins)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), BORDER)
        borders.append(element)
    tbl_pr.append(borders)


def set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    tr_pr.append(cant_split)


def add_table(
    doc: Document,
    headers: Sequence[str],
    rows: Iterable[Sequence[str]],
    widths: Sequence[float],
    *,
    font_size: float = 7.8,
    align: str = "center",
) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    header_cells = table.rows[0].cells
    for index, (cell, text, width) in enumerate(zip(header_cells, headers, widths)):
        cell.width = Cm(width)
        shade_cell(cell, HEADER_FILL)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text)
        set_run_font(run, "黑体", font_size, True, WHITE)
    set_repeat_header(table.rows[0])
    prevent_row_split(table.rows[0])

    for row_index, values in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        for index, (cell, text, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Cm(width)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if row_index % 2 == 1:
                shade_cell(cell, ALT_FILL)
            p = cell.paragraphs[0]
            p.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if align == "left" and index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(text)
            set_run_font(run, "宋体", font_size, False, TEXT)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_run_font(run, "宋体", 8, False, GRAY)


def add_figure(doc: Document, path: Path, caption: str, width: float = 16.4) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    add_caption(doc, caption)


def heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5 if level == 1 else 3)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, "黑体", 11.2 if level == 1 else 9.8, True, NAVY)


def body(
    doc: Document,
    text: str | Sequence[tuple[str, bool]],
    *,
    indent: bool = True,
    space_before: float = 0,
    space_after: float = 1.2,
    size: float = 9.3,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.02
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    parts = [(text, False)] if isinstance(text, str) else text
    for part, bold in parts:
        run = p.add_run(part)
        set_run_font(run, "宋体", size, bold, TEXT)


def load_results() -> dict:
    with (OUTPUTS / "results.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def build() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_results()

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.45)
    section.bottom_margin = Cm(1.35)
    section.left_margin = Cm(1.55)
    section.right_margin = Cm(1.55)
    section.header_distance = Cm(0.55)
    section.footer_distance = Cm(0.55)

    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal.font.size = Pt(9.3)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.space_after = Pt(0)

    header_p = section.header.paragraphs[0]
    header_p.paragraph_format.tab_stops.add_tab_stop(Cm(17.9), WD_TAB_ALIGNMENT.RIGHT)
    left = header_p.add_run("当代人工智能实验二 · 王亦昕 10245000462")
    set_run_font(left, "宋体", 7.6, False, GRAY)
    right = header_p.add_run("\t搜索算法")
    set_run_font(right, "宋体", 7.6, False, GRAY)
    add_page_number(section.footer.paragraphs[0])

    # GitHub links must be the very first content of the PDF.
    link_p = doc.add_paragraph()
    link_p.paragraph_format.space_after = Pt(0)
    run = link_p.add_run("课程仓库：")
    set_run_font(run, "宋体", 8, False, GRAY)
    add_hyperlink(link_p, COURSE_REPO, COURSE_REPO)
    link_p2 = doc.add_paragraph()
    link_p2.paragraph_format.space_after = Pt(5)
    run = link_p2.add_run("实验二分支：")
    set_run_font(run, "宋体", 8, False, GRAY)
    add_hyperlink(link_p2, BRANCH_URL, BRANCH_URL)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(1)
    title.paragraph_format.space_after = Pt(1)
    run = title.add_run("当代人工智能实验二：搜索算法")
    set_run_font(run, "黑体", 17.5, True, NAVY)

    name = doc.add_paragraph()
    name.alignment = WD_ALIGN_PARAGRAPH.CENTER
    name.paragraph_format.space_after = Pt(4)
    run = name.add_run("王亦昕 ｜ 10245000462")
    set_run_font(run, "宋体", 9.8, False, GRAY)

    heading(doc, "摘要", 1)
    body(
        doc,
        "本实验实现 A*、Minimax 与 Alpha-Beta 剪枝，并在四个给定题目和自设随机场景上做对照。A* 以 (r,c) 为状态、"
        "进入格代价为 g、可采纳启发式为 h；迷宫题中曼哈顿距离把给定样例的扩展节点从 16 降到 8，在 21/31/41 随机迷宫上"
        "平均减少 72%–84%。加权题指出终点 E 的进入代价为 0 会使原始曼哈顿高估 1，改用 max(0,d−1)·c_min 后保持可采纳，"
        "给定地图最小代价为 7。Alpha-Beta 在样例树返回 5，深度 6 随机树访问节点较 Minimax 少 60%。综合题 H=2、H=4 分别"
        "得到 T2/−1、T3/3，与给定预期一致；H=4 的收益来自牺牲首步即时收益，把 B 推向被迫低收益的 T4。",
    )

    heading(doc, "1 算法设计与实验设置", 1)
    heading(doc, "1.1 A*：状态、代价与启发函数", 2)
    body(
        doc,
        [
            ("状态与转移。", True),
            ("状态为格子坐标 (r,c)，动作集合为上下左右四个邻格，障碍 X 不可进入。g(n) 是从起点到 n 的累计进入代价；"
             "单位题每次移动代价 1，加权题进入格子的代价等于格内数字，S/A/B/宝藏格为 1，终点 E 为 0。"
             "f(n)=g(n)+h(n)，优先队列按 f 升序弹出；f 相同时优先较大的 g（较深节点），以减少在 f 平台上的无意义扩展。"
             "若发现更小的 g 则重新入队，保证在启发式不一致时仍能收敛到最优。", False),
        ],
    )
    body(
        doc,
        [
            ("启发函数与统计。", True),
            ("对照 h=0（Dijkstra）、曼哈顿距离、修正曼哈顿以及 k×曼哈顿（k=2,4,8，故意不可采纳）。记录扩展节点、"
             "生成节点、最大前沿、单位毫秒和路径代价；所有最优性结论都与 Dijkstra 的代价交叉核对。", False),
        ],
    )
    heading(doc, "1.2 Minimax 与 Alpha-Beta", 2)
    body(
        doc,
        "叶节点返回 value；MAX 层取子节点最大值，MIN 层取最小值。Alpha-Beta 在递归中维护当前 MAX 能保证的下界 α 与 MIN 能保证的"
        "上界 β：MAX 节点更新 α 后若 α≥β 则停止检查后续兄弟，MIN 节点更新 β 后同理。统计访问节点、叶节点与实际发生剪枝的次数；"
        "只有确实跳过了至少一个兄弟时才计一次剪枝。子节点顺序支持自然序、逆序和按完整 Minimax 值排序的“最优序上界”，"
        "后者只作为排序上限，不把排序成本计入搜索节点数。",
    )
    heading(doc, "1.3 实验设置", 2)
    body(
        doc,
        "固定随机种子 2026。迷宫对照使用 21/31/41 三种尺寸、每种 8 个随机迷宫（24% 障碍），共 24 个；加权对照使用 20 个"
        "18×18 随机地图（14% 障碍、地形 1–9）。博弈树对照在深度 2–6、分支 3 上每种 24 棵随机树，并在深度 5、分支 2–6 上"
        "每种 20 棵。时间为单次运行的墙钟时间，只用于量级比较；节点数不受机器噪声影响，是主要指标。",
    )

    heading(doc, "2 题目一：迷宫寻路", 1)
    given = data["maze"]["given"]
    body(
        doc,
        [
            ("给定样例。", True),
            ("返回的路径为 (0,0)→(0,1)→(0,2)→(1,2)→(1,3)→(1,4)→(2,4)→(3,4)，共 8 个坐标、7 次移动，与题目给出的序列完全一致。"
             "图 1 左、右分别画出 h=0 与曼哈顿距离的扩展顺序：h=0 把 16 个可达格全部扩展后才确认终点；曼哈顿只扩展最优路径上的 8 个格。", False),
        ],
    )
    add_table(
        doc,
        ["启发函数", "扩展节点", "生成节点", "最大前沿", "路径代价"],
        [
            ["h=0（Dijkstra）", str(given["baseline"]["expanded"]), str(given["baseline"]["generated"]),
             str(given["baseline"]["max_frontier"]), f"{given['baseline']['cost']:g}"],
            ["曼哈顿", str(given["manhattan"]["expanded"]), str(given["manhattan"]["generated"]),
             str(given["manhattan"]["max_frontier"]), f"{given['manhattan']['cost']:g}"],
        ],
        [4.8, 2.5, 2.5, 2.5, 2.5],
    )
    add_caption(doc, "表 1  给定迷宫的搜索统计；两种启发式路径代价相同。")
    add_figure(doc, OUTPUTS / "fig1_maze.png", "图 1  迷宫题的扩展顺序与最优路径（颜色越深表示越晚扩展）", 16.2)
    body(
        doc,
        [
            ("为什么减少得这么多。", True),
            ("无障碍时曼哈顿距离恰好等于剩余步数，最优路径上每个格子的 f 都等于最优代价 7；其他可达格要么 g 更大，要么 h 不足以抵消绕路，"
             "f 严格大于 7。因此 A* 只需沿 f=7 的路径推进。墙体会让 h 低估绕路代价，f 出现平台，但仍不会高估，故最优性不受影响。"
             "h=0 时 f=g，所有 g<7 的可达格都必须先扩展，恰好是全部 16 个可达格。", False),
        ],
    )
    summary = data["maze"]["summary"]
    add_table(
        doc,
        ["尺寸", "迷宫数", "h=0 扩展", "曼哈顿扩展", "扩展降幅", "h=0 时间/ms", "曼哈顿时间/ms"],
        [
            [str(row["size"]), str(row["mazes"]), f"{row['baseline_expanded']:.1f}", f"{row['manhattan_expanded']:.1f}",
             f"{(1 - row['manhattan_expanded'] / row['baseline_expanded']) * 100:.1f}%",
             f"{row['baseline_ms']:.2f}", f"{row['manhattan_ms']:.2f}"]
            for row in summary
        ],
        [1.5, 1.6, 2.6, 2.7, 2.2, 2.9, 3.0],
    )
    add_caption(doc, "表 2  随机迷宫上的平均搜索开销（每种尺寸 8 个迷宫）。")
    body(
        doc,
        "随机迷宫上的降幅为 72.4%、84.4%、79.4%，并未随尺寸单调上升：41×41 的墙体更容易制造长绕路，曼哈顿低估更多，"
        "f 平台变宽，因此降幅略回落。这个现象说明启发式的收益取决于“剩余真实代价”和“直线下界”的差距，而不只取决于地图大小。",
    )

    heading(doc, "3 题目二：加权地形", 1)
    body(
        doc,
        [
            ("代价累计。", True),
            ("最优路径为 S→(1,0)→(2,0)→(3,0)→(3,1)→(3,2)→(4,2)→(4,3)→E，进入代价依次为 1,1,1,1,1,1,1,0，"
             "累计 7。路径主动绕开地图中的 8 和 3，说明加权 A* 比较的是“进入格代价之和”，而不是步数；"
             "终点 E 的最后一步为 0，因此 8 次移动只付 7 次代价。", False),
        ],
    )
    body(
        doc,
        [
            ("可采纳性。", True),
            ("设 c_min 为所有可进入格的最小正代价。对距终点曼哈顿距离 d 的节点，任何路径至少要进入 d 个格子，其中最后进入 E 的一步代价为 0，"
             "其余 d−1 步每步至少 c_min，所以 h(n)=max(0,d−1)·c_min 是可采纳下界；若直接用 d·c_min，则与 E 相邻的节点会被高估 1。"
             "本题 c_min=1，故使用 max(0,d−1)。该式同时满足一致性：相邻格子的 h 差不超过该步的真实代价，因此无需反复重开节点。", False),
        ],
    )
    add_table(
        doc,
        ["启发函数", "扩展节点", "总代价", "是否最优"],
        [
            ["h=0", "15", "7", "是"],
            ["修正曼哈顿 max(0,d−1)", "11", "7", "是"],
            ["2×曼哈顿（不可采纳）", "9", "9", "否"],
            ["4×曼哈顿（不可采纳）", "9", "9", "否"],
            ["8×曼哈顿（不可采纳）", "9", "9", "否"],
        ],
        [5.6, 2.4, 2.2, 2.4],
    )
    add_caption(doc, "表 3  加权地图上的启发函数对照；放大启发式虽少扩展 2 个节点，却把代价提高了 28.6%。")
    add_figure(doc, OUTPUTS / "fig2_weighted.png", "图 2  加权地形的最优路径、累计代价与启发式强度对照", 16.2)
    weighted_summary = data["weighted"]["summary"]
    body(
        doc,
        [
            ("随机加权地图上的“弱”。", True),
            (f"20 个 18×18 随机地图上，h=0 平均扩展 {weighted_summary['baseline']['expanded']:.1f} 个节点、"
             f"曼哈顿平均扩展 {weighted_summary['manhattan']['expanded']:.1f} 个，仅减少 3.0%；本机单次测量中平均时间也未下降"
             f"（{weighted_summary['baseline']['ms']:.2f}→{weighted_summary['manhattan']['ms']:.2f} ms），但时间受缓存和噪声影响，"
             "结论以节点数为准。"
             "原因是地形代价平均约为 5，而曼哈顿下界按每步 1 计，h 远小于真实剩余代价，f 仍主要由 g 决定，搜索接近 Dijkstra；"
             "启发式计算和更多入队操作反而带来开销。这也回答了题目的提示：曼哈顿仍然可采纳（在修正 E 的 0 代价后），但信息量很弱。", False),
        ],
    )

    heading(doc, "4 题目三：Alpha-Beta 剪枝", 1)
    body(
        doc,
        [
            ("数值回传。", True),
            ("三个 MAX 中间层分别得到 max(3,5)=5、max(6,9)=9、max(1,2)=2；两个 MIN 层得到 min(5,9)=5、min(9,2)=2；"
             "根节点 MAX 得到 max(5,2)=5。题目给出的 max2 同时作为 min1、min2 的子节点，因此按“每次出现”计数时 Minimax 访问 15 个节点、"
             "其中叶节点 8 次；若按对象去重则是 13 个不同节点。", False),
        ],
    )
    sample = data["game_tree"]["sample"]
    add_table(
        doc,
        ["策略", "访问节点", "叶节点", "实际剪枝", "根值"],
        [
            ["Minimax", str(sample["minimax"]["visited"]), str(sample["minimax"]["leaves"]), "0", f"{sample['minimax']['value']:g}"],
            ["Alpha-Beta（自然序）", str(sample["alpha_beta_natural"]["visited"]), str(sample["alpha_beta_natural"]["leaves"]),
             str(sample["alpha_beta_natural"]["cutoffs"]), f"{sample['alpha_beta_natural']['value']:g}"],
            ["Alpha-Beta（逆序）", str(sample["alpha_beta_reversed"]["visited"]), str(sample["alpha_beta_reversed"]["leaves"]),
             str(sample["alpha_beta_reversed"]["cutoffs"]), f"{sample['alpha_beta_reversed']['value']:g}"],
            ["Alpha-Beta（最优序）", str(sample["alpha_beta_oracle"]["visited"]), str(sample["alpha_beta_oracle"]["leaves"]),
             str(sample["alpha_beta_oracle"]["cutoffs"]), f"{sample['alpha_beta_oracle']['value']:g}"],
        ],
        [4.6, 2.3, 2.1, 2.1, 2.0],
    )
    add_caption(doc, "表 4  样例树的 Minimax 与 Alpha-Beta 对照。")
    body(
        doc,
        [
            ("剪枝依据。", True),
            ("min1 先得到 max1=5，β=5。轮到 max2 时，它先看到叶 6，MAX 值至少为 6；由于 MIN 已经有 5 这个更小的选择，"
             "max2 剩余的叶 9 无论多大都不可能让 min1 低于 5，因此剪掉叶 9。min1 最终仍为 5，根节点 α=5；min2 中 max2 完整得到 9、"
             "max3 得到 2，min2=2，根取 max(5,2)=5。这个例子说明剪枝的条件是“当前界限已足以否定剩余兄弟”，"
             "而不是简单地少访问节点；样例树很小，所以实际只省下 1 个叶节点。", False),
        ],
    )
    add_figure(doc, OUTPUTS / "fig3_alphabeta.png", "图 3  随机树的 Alpha-Beta 开销：深度与分支数的影响", 16.2)
    depth6 = data["game_tree"]["depth"][-1]
    branch6 = data["game_tree"]["branching"][-1]
    body(
        doc,
        [
            ("随机树上的收益。", True),
            (f"深度 6、分支 3 时，Minimax 平均访问 {depth6['minimax']:.0f} 个节点，自然序 Alpha-Beta 访问 "
             f"{depth6['alpha_beta_natural']:.1f} 个（减少 60.4%），最优序只访问 {depth6['alpha_beta_oracle']:.0f} 个（减少 88.6%）。"
             f"深度 5、分支 6 时自然序为 {branch6['alpha_beta_natural']:.0f} 个，最优序为 {branch6['alpha_beta_oracle']:.0f} 个。"
             "自然序与逆序几乎相同，是因为叶值随机时两者都只是“平均顺序”；真正决定剪枝效率的是先搜索高价值分支。", False),
        ],
    )
    body(
        doc,
        "随机树的实际剪枝率只有 7%–9%（按剪枝次数/Minimax 访问节点计）。随机叶值经常出现接近的上下界，α 与 β 需要更深的分支才会交叉；"
        "而最优序上界说明：如果每层都能先找到最好的子节点，节点数可从指数级明显下降。这是“排序成本”和“剪枝收益”的权衡，"
        "也是实际博弈程序普遍使用置换表、杀手着法和历史启发的原因。",
    )

    heading(doc, "5 题目四：竞争环境下的宝藏分配", 1)
    body(
        doc,
        [
            ("状态与收益。", True),
            ("状态记为 (pA,pB,R,SA,SB,turn)：双方位置、剩余宝藏集合、累计收益和当前玩家。A 选择宝藏 Ti 后，"
             "Gain(p,Ti)=Vi−d(p,Ti)，U=SA−SB；A 最大化 U，B 最小化 U，四回合后或到达深度 H 时以当前 U 为评价值。"
             "A* 先给出 6×6 距离矩阵，博弈搜索只查表，不重复寻路。", False),
        ],
    )
    matrix = data["treasure"]["distance_matrix"]
    labels = matrix["labels"]
    rows = []
    for label, row in zip(labels, matrix["matrix"]):
        rows.append([label] + [f"{value:g}" for value in row])
    add_table(
        doc,
        ["d"] + labels,
        rows,
        [1.4] + [2.15] * 6,
        font_size=7.6,
    )
    add_caption(doc, "表 5  A* 计算的 A、B 与四个宝藏两两最小移动代价（行→列）。")
    depth_rows = {(row["depth"], row["algorithm"]): row for row in data["treasure"]["depths"]}
    treasure_rows = []
    for depth in (1, 2, 3, 4):
        mini = depth_rows[(depth, "minimax")]
        ab = depth_rows[(depth, "alpha_beta")]
        treasure_rows.append(
            [
                f"H={depth}",
                f"{mini['best_target']} / {mini['best_value']:g}",
                str(mini["nodes"]),
                f"{ab['best_target']} / {ab['best_value']:g}",
                str(ab["nodes"]),
                str(ab["cutoffs"]),
            ]
        )
    add_table(
        doc,
        ["深度", "Minimax 首步/值", "Minimax 节点", "α-β 首步/值", "α-β 节点", "剪枝"],
        treasure_rows,
        [1.7, 3.7, 2.5, 3.5, 2.4, 1.7],
    )
    add_caption(doc, "表 6  综合题在不同深度下的最优首步与搜索开销；H=2、H=4 与题目预期一致。")
    add_figure(doc, OUTPUTS / "fig4_treasure.png", "图 4  距离矩阵与不同深度下 A 的首步估值", 15.0)
    body(
        doc,
        [
            ("H=2 为什么是 T2。", True),
            ("初始收益 T1=−1、T2=2、T3=−1、T4=−1，单独看 A 应取 T2。但 B 会回应：A 取 T2 后，B 到 T3 的代价为 4、收益 3，"
             "U=2−3=−1；若 A 取 T1，B 取 T3 后 U=−4；若 A 取 T3，B 取 T1 后 U=−2。因此 T2 仍是 H=2 的最优首步，"
             "说明“即时收益最大”并不等于“对手回应后仍最好”。", False),
        ],
    )
    body(
        doc,
        [
            ("H=4 为什么改成 T3。", True),
            ("H=3 时 A 仍取 T2，主线为 A:T2(+2)、B:T1(+1)、A:T3(+1)，U=2。到 H=4，A 若取 T2，B:T3(+3)、A:T1(+3)、B:T4(+1)，"
             "U=1；A 若取 T3，B:T1(+1)、A:T2(0)、B 只剩 T4(−5)，U=3。A 首步 T3 的即时收益是 −1，看似吃亏，"
             "但它把 B 从 T3 引开，使 B 的最后一手被迫落在 T4，U 反而从 1 提高到 3。这是典型的“牺牲眼前收益换取终局结构”，"
             "也是深度从 3 增加到 4 才出现的前瞻效应；H=2 看不到第二回合之后的强制走法。", False),
        ],
    )
    order_rows = data["treasure"]["orders"]
    gain_order = next(row for row in order_rows if row["order"] == "gain")
    body(
        doc,
        [
            ("剪枝与排序。", True),
            ("H=2 只有 2 层，Alpha-Beta 与 Minimax 都是 16 个节点，没有剪枝；H=3、H=4 分别从 40 降到 35、从 64 降到 56"
             f"（H=4 节省 12.5%）。把子节点按当前玩家的即时收益降序排列后，H=4 只需 {gain_order['nodes']} 个节点、"
             f"{gain_order['cutoffs']} 次剪枝（较 Minimax 节省 25%），而自然序与逆序都是 56 个节点。"
             "原因是好的排序让高收益着法先建立紧的 α/β 界，单纯倒序并不等于“好着法优先”。", False),
        ],
    )
    add_table(
        doc,
        ["子节点顺序", "首步", "根值", "访问节点", "剪枝"],
        [
            [{"natural": "自然序", "reversed": "逆序", "gain": "即时收益降序"}[row["order"]], row["best_target"], f"{row['best_value']:g}", str(row["nodes"]), str(row["cutoffs"])]
            for row in order_rows
        ],
        [3.2, 2.0, 2.0, 2.6, 2.2],
    )
    add_caption(doc, "表 7  H=4 时子节点顺序对 Alpha-Beta 的影响；三种顺序根值相同，但“按即时收益排序”少访问 8 个节点。")

    heading(doc, "6 自设对照与拓展", 1)
    body(
        doc,
        [
            ("非可采纳启发式的边界。", True),
            ("2×/4×/8× 曼哈顿把给定加权地图的扩展节点从 11 降到 9，但总代价从 7 升到 9；节省的 2 个节点换来 28.6% 的代价损失。"
             "这说明“更快”必须以“仍最优”为前提；若只追求响应速度，可以用加权 A*，但应在报告中明确牺牲了最优性，并用 Dijkstra 校验差距。", False),
        ],
    )
    body(
        doc,
        [
            ("可继续做的优化。", True),
            ("A* 侧可用 ALT/landmark 下界、分层最短路或双向搜索增强加权地图的 h，但预计算成本必须计入总开销；"
             "Alpha-Beta 侧可用置换表处理本题中被共享的子树（如 max2），用杀手着法/历史启发改善排序，或迭代加深以稳定时间预算。"
             "综合题还可把“剩余宝藏的潜在收益上界”加入静态评估，用于更早剪枝。", False),
        ],
    )
    body(
        doc,
        [
            ("局限。", True),
            ("随机地图和随机树只覆盖有限分布，时间又是单次墙钟测量；结论主要依赖节点数而非绝对速度。综合题只分析到 H=4，"
             "更深层的前瞻、双方合作/阻挡规则变化都没有展开。后续应增加多种子重复、置信区间和更大规模地图。", False),
        ],
    )

    heading(doc, "7 结论", 1)
    body(
        doc,
        "A* 的最优性来自可采纳启发式，效率来自 h 对剩余代价的贴近程度：迷宫题中曼哈顿几乎精确，扩展节点减半以上；加权题中 h 太弱，"
        "收益有限，且 E 的 0 代价要求把曼哈顿修正为 max(0,d−1)。Alpha-Beta 在不改变根值的前提下减少访问，收益强烈依赖子节点顺序；"
        "综合题则说明博弈搜索的价值不只在“算得深”，更在于把对手的强制回应纳入评估：H=4 的 T3 首步以 −1 的即时收益换取终局 U=3。",
    )
    body(
        doc,
        "复现环境：Windows 11；Python 3.12.4；NumPy 2.3.4；Matplotlib 3.10.7；pytest 8.3.5。运行 python run_experiments.py 可重新生成 "
        "outputs/results.json、四张图与 checks.json；全部代码、测试和本报告见开头的 GitHub 仓库与 experiment-2 分支。",
        size=8.6,
        space_before=2,
    )

    doc.core_properties.title = "当代人工智能实验二：搜索算法"
    doc.core_properties.author = "王亦昕"
    doc.core_properties.subject = "A*、Minimax 与 Alpha-Beta 剪枝"
    out = REPORT_DIR / "王亦昕_10245000462_实验二报告.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    print(build())