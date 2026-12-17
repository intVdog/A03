# -*- coding: utf-8 -*-
"""生成物流回单智能签名审核系统技术文档。"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "物流回单智能签名审核系统技术文档.docx"
IMG = ROOT / "docs" / "ui-camera.png"

NAVY = RGBColor(0x17, 0x36, 0x5D)
BLUE = RGBColor(0x1F, 0x4E, 0x79)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT_GRAY = RGBColor(0x7F, 0x7F, 0x7F)
BLACK = RGBColor(0x22, 0x22, 0x22)


def set_run(run, size=12, bold=False, color=BLACK, italic=False,
            latin="Times New Roman", east="宋体"):
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)


def set_style_font(style, latin, east, size=None, bold=None, color=None):
    style.font.name = latin
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)


def body(text, indent=True, space_after=4, size=12):
    p = doc.add_paragraph(style="Normal")
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(24)
    run = p.add_run(text)
    set_run(run, size=size)
    return p


def h1(text):
    p = doc.add_paragraph(style="Heading 1")
    pf = p.paragraph_format
    pf.space_before = Pt(18)
    pf.space_after = Pt(8)
    pf.keep_with_next = True
    run = p.add_run(text)
    set_run(run, size=16, bold=True, color=NAVY, latin="Arial", east="黑体")
    return p


def h2(text):
    p = doc.add_paragraph(style="Heading 2")
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    run = p.add_run(text)
    set_run(run, size=13, bold=True, color=BLUE, latin="Arial", east="黑体")
    return p


def caption(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    pf.line_spacing = 1.15
    run = p.add_run(text)
    set_run(run, size=9.5, color=GRAY, bold=True)
    return p


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def cell_text(cell, text, header=False, align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.first_line_indent = Pt(0)
    run = p.add_run(str(text))
    set_run(run, size=9.5, bold=header, color=RGBColor(0xFF, 0xFF, 0xFF) if header else BLACK)


def add_table(cap, headers, rows, widths):
    caption(cap)
    table = doc.add_table(rows=1, cols=len(headers), style="Table Grid")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        shade(cell, "17365D")
        cell_text(cell, h, header=True)
        cell.width = Cm(widths[i])
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tr_pr.append(tbl_header)
    cant = OxmlElement("w:cantSplit")
    tr_pr.append(cant)
    for ridx, row in enumerate(rows):
        cells = table.add_row().cells
        tr_pr = table.rows[-1]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        for i, value in enumerate(row):
            cells[i].width = Cm(widths[i])
            if ridx % 2 == 1:
                shade(cells[i], "F2F6FA")
            cell_text(cells[i], value)
    # vertical centering after shading to keep OOXML child order valid
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    # repeat all row widths at column level
    for i, width in enumerate(widths):
        table.columns[i].width = Cm(width)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(4)
    return table


def code_block(lines):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.6)
    pf.space_before = Pt(3)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.15
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        run = p.add_run(line)
        set_run(run, size=9.5, color=RGBColor(0x1F, 0x1F, 0x1F),
                latin="Consolas", east="宋体")
    return p


def add_field(paragraph, instr, placeholder="1"):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr_el)
    run._r.append(sep)
    run._r.append(txt)
    run._r.append(end)


doc = Document()

# ---- 页面设置 ----
section = doc.sections[0]
section.page_width = Cm(21.0)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.5)
section.bottom_margin = Cm(2.3)
section.left_margin = Cm(2.6)
section.right_margin = Cm(2.6)
section.header_distance = Cm(1.35)
section.footer_distance = Cm(1.25)
section.different_first_page_header_footer = True

# ---- 样式 ----
normal = doc.styles["Normal"]
set_style_font(normal, "Times New Roman", "宋体", 12, False, BLACK)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(4)
for sname in ("Heading 1", "Heading 2"):
    st = doc.styles[sname]
    st.font.italic = False
    st.paragraph_format.keep_with_next = True

# ---- 页眉页脚 ----
header = section.header
header.is_linked_to_previous = False
hp = header.paragraphs[0]
hp.text = ""
hp.paragraph_format.space_after = Pt(0)
hp.paragraph_format.tab_stops.add_tab_stop(Cm(15.8), 2)  # 2 = right
r = hp.add_run("物流回单智能签名审核系统技术文档")
set_run(r, size=8.5, color=GRAY, latin="Arial", east="宋体")
r = hp.add_run("\tV1.0")
set_run(r, size=8.5, color=GRAY, latin="Arial", east="宋体")

footer = section.footer
footer.is_linked_to_previous = False
fp = footer.paragraphs[0]
fp.text = ""
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("第 ")
set_run(r, size=8.5, color=GRAY)
add_field(fp, "PAGE", "1")
r = fp.add_run(" 页 / 共 ")
set_run(r, size=8.5, color=GRAY)
add_field(fp, "NUMPAGES", "1")
r = fp.add_run(" 页")
set_run(r, size=8.5, color=GRAY)

# ---- 封面 ----
band = doc.add_table(rows=1, cols=1)
band.alignment = WD_TABLE_ALIGNMENT.CENTER
band.autofit = False
band_cell = band.cell(0, 0)
band_cell.width = Cm(15.8)
shade(band_cell, "17365D")
band.rows[0].height = Cm(0.28)
band_cell.text = ""

for _ in range(7):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.0

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(8)
r = p.add_run("技 术 文 档")
set_run(r, size=11, bold=True, color=BLUE, latin="Arial", east="黑体")

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
p.paragraph_format.line_spacing = 1.1
r = p.add_run("物流回单智能签名审核系统")
set_run(r, size=26, bold=True, color=NAVY, latin="Arial", east="黑体")

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
p.paragraph_format.space_after = Pt(18)
r = p.add_run("检测、位置、质量与防伪的级联审核方案")
set_run(r, size=15, color=RGBColor(0x44, 0x54, 0x6A), latin="Arial", east="黑体")

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(2)
r = p.add_run("YOLO 签名检测 / MobileNetV3-Small 质量分级 / HMAC 防伪校验 / 实时多帧审核")
set_run(r, size=10.5, color=GRAY, latin="Arial", east="宋体")

for _ in range(8):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.0

for label, value in [
    ("文档版本", "V1.0"),
    ("编制日期", "2026年12月"),
    ("项目代号", "A03"),
    ("文档性质", "内部技术资料"),
]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(label + "：")
    set_run(r, size=10.5, color=LIGHT_GRAY, latin="Arial", east="宋体")
    r = p.add_run(value)
    set_run(r, size=10.5, color=NAVY, latin="Arial", east="宋体")

doc.add_page_break()

note = doc.add_paragraph()
note.paragraph_format.space_before = Pt(0)
note.paragraph_format.space_after = Pt(10)
note.paragraph_format.line_spacing = 1.35
r = note.add_run(
    "说明：本文档对应系统 V1.0 版本；评测数据取自 outputs 目录；测试环境为 12 核 CPU，无 GPU。"
    "实时摄像头固定签名栏特写，多帧窗口取最佳帧，不做三帧平均。"
)
set_run(r, size=9.5, color=GRAY, italic=True)

# ---- 一、系统总体设计 ----
h1("一、系统总体设计")
h2("1. 建设背景与目标")
body("本文档面向物流回单智能签名审核系统的设计、开发、测试和运维人员，说明系统的模块边界、关键算法、接口约定、数据来源、验收口径和已知限制。系统围绕回单签名建立一条从图像采集到最终判决的证据链，回答四个问题：回单上是否有签名，签名是否位于规定签名栏，签名质量是否达到要求，回单来源是否可信。")
body("物流回单在结算和归档环节承担凭证作用，实际业务中常见漏签、错签、签名模糊、笔画断裂、印章遮挡、拍摄反光、翻拍和伪造来源等情况。人工审核依赖经验，标准难以统一，在大批量场景中还难以稳定给出可追溯的拒绝原因。系统将审核目标拆成可以分别观测和度量的子问题，由决策层统一汇总，避免把结论建立在单一模型分数上。")
body("系统建设目标如下：签名检测准确率不低于 80%，当前实测为 99.35%；单张 CPU 推理满足批量处理需求；支持图片、扫描件、多页 PDF、浏览器摄像头和本地摄像头；实时场景只要求签名栏与防伪码同时清晰入镜；对证据不足的样本输出转人工，降低错误放行；模型权重、置信度阈值、位置模板、质量阈值和防伪策略均可通过配置替换。")
body("系统定位为轻量级本地化审核系统。检测模型采用 YOLOv8n，质量模型采用 MobileNetV3-Small，二者在 12 核 CPU 环境下可以完成完整流程。实时审核固定为签名栏特写，窗口始终保留最新连续 3 帧，每帧完整审核后取判定最佳帧，不对三帧置信度或质量做平均，避免单帧漏检被平均逻辑放大。")

h2("2. 总体架构与设计原则")
body("系统主链路为：输入图像 → 采集预处理 → 防伪码校验 → YOLO 签名检测 → 签名栏位置校验 → 质量分级 → 决策层 → 审核结果。防伪码校验使用基于哈希的消息认证码，即 HMAC，执行来源门控。批量与实时入口共用检测、位置、质量和决策模块，差异主要在采集方式、位置校验是否启用、质量分级是否使用多裁切测试时增强，即 TTA，以及是否维护多帧窗口。")
add_table(
    "表 1 系统模块与职责",
    ["模块", "主要职责"],
    [
        ["采集与预处理", "接收图片、PDF 和摄像头画面，执行纸张边缘检测、透视校正、空白、反光、阴影和清晰度检查"],
        ["防伪码校验", "解码二维码，验证 HMAC 签名，核对签发登记表，无有效码时执行来源门控"],
        ["YOLO 签名识别", "输出签名框、原始分和校准分，提供低置信增强、低光救援和预检框局部复核"],
        ["签名栏位置校验", "使用模板规则或版面分析判断签名是否落入签名栏，特写模式主动关闭"],
        ["质量分级", "计算传统图像指标，融合 MobileNetV3-Small 双头模型，输出清晰度和完整性"],
        ["决策与结果", "执行双阈值三分判决，输出类别、原因、风险分、标注图和接口载荷"],
        ["多帧实时审核", "预检、最新连续 3 帧窗口、最佳帧选择、状态失效、离线队列"],
        ["批量与异步任务", "命令行多进程、Web 后台队列、多页 PDF、进度查询和离线补传"],
        ["训练与评测", "数据构建、检测与质量训练、阈值标定、置信度校准、回归与验收"],
        ["前端与接口", "单页上传审核、实时摄像头、批量队列、主题、叠加层和 JSON API"],
    ],
    [3.8, 12.0],
)
body("模块设计遵循四条原则。第一是级联解耦，检测、位置、质量、防伪与决策分别有独立输入输出和配置项，任何一层都可以单独替换或降级。第二是拒识优先，清晰度、完整性或置信度落在中间区间时转入人工，而不是强行判为合格。第三是结果可解释，每条判决保留原因码、风险分、逐帧状态和耗时。第四是配置驱动，模型权重、阈值、模板、防伪开关和批量策略都放在配置文件中。")
body("实时模式还有两条额外约束。采集端固定签名栏特写，减少整页边缘检测和位置模板对局部画面的误判；窗口始终是最新连续 3 帧，但取其中判定最佳的一帧，不做跨帧平均。预检和滚动帧通过单循环串行提交，避免旧预检覆盖新结论。")

# ---- 二、图像采集与预处理模块 ----
h1("二、图像采集与预处理模块")
h2("1. 输入入口与采集方式")
body("系统支持四类输入入口。Web 首页用于单张图片、批量图片和多页 PDF，提供示例库、真值对照、结果叠加和批量队列；Web 实时摄像头用于签名栏特写；命令行批处理脚本面向大量图片、目录和 PDF；本地摄像头脚本面向 USB 摄像头、手机 IP Webcam 和 RTSP 视频流。")
body("上传入口接受 PNG、JPG、BMP、TIFF 等常见图片格式和多页 PDF。PDF 由系统调用 poppler 的 pdftoppm 按 200 DPI 渲染为逐页图片，每页作为独立样本进入审核，保留文件名和页码。批量任务按页返回状态、结论和错误，长 PDF 受页数上限和任务总大小限制。")
body("浏览器摄像头采用 1920×1080 的目标分辨率，持续请求连续自动对焦、自动曝光和 30 fps 目标帧率，支持摄像头选择和数码变焦。浏览器只有在安全上下文中才允许访问摄像头，本机使用 127.0.0.1 或 localhost，局域网部署需要 HTTPS。无法开放浏览器权限的手机场景可以使用本地摄像头脚本读取 IP Webcam 地址。")
body("实时页面只提供签名栏特写入口，不提供整页、模板和单帧审核。签名与防伪码需要同时完整入镜并保留边距；系统会在预检阶段提示画面过近、签名裁切、反光、阴影、空白、二维码不可读和未检测到签名等问题。")

h2("2. 纸张校正与现场质量检查")
body("采集预处理由 capture.py 实现。批量照片和整页上传在满足条件时会先估计纸张四边形，进行透视校正，再将检测框、签名栏和二维码框通过透视变换的逆矩阵映射回原图。边缘检测只对存在明显背景且四角不是全白纸的图像启用，扫描件和合成回单不会误裁边。")
body("现场质量检查覆盖空白、反光、阴影、光照不均和对焦。实现时先把图像缩到最长边 512 像素，再计算拉普拉斯方差、墨迹比例、高光比例、暗部比例和九宫格亮度不均匀度。空白判定使用墨迹比例低于 0.0015 且拉普拉斯方差低于 120；高光比例超过 0.16 时给出反光告警；暗部比例超过 0.16 或亮度不均匀度超过 2.2 时给出阴影告警；拉普拉斯方差低于 55 时给出模糊告警。")
body("这些指标用于采集引导和预检门控，不替代阶段3的质量分级。预检会把反光、阴影、空白、二维码缺失或无法解码、未检测到签名、清晰度处于边界等结果转换成中文建议，供摄像头提示和自动采样逻辑使用。")
body("实时特写模式不执行整页透视校正，也不执行位置校验。原因在于签名和防伪码已经占据画面主体，整页边缘检测可能把表格线当作纸张边缘，透视校正会引入不必要的形变和坐标误差。特写只做图像质量检查、二维码探测、签名检测和清晰度完整性预判。")

# ---- 三、YOLO 识别模块 ----
h1("三、YOLO 识别模块")
h2("1. 模型与训练数据")
body("YOLO 识别模块负责回答回单上有没有签名以及签名框的位置。当前部署权重是 YOLOv8n v2，单类别输出，模型文件大小约 6.49 MB。检测器对外返回签名框、原始分数、校准后分数、耗时和结果来源，供位置校验、质量分级、页面叠加和调用方使用。")
body("训练数据由公开签名数据集和项目合成数据组成。公开数据包含 Ultralytics/Signature 以及 LibreYOLO/signatures-xc8up；项目合成回单覆盖表格线、红章与签名重叠、细笔画、模糊、断笔、错位和未签名负样本；中英文手写回单用于提升真实笔迹上的召回。部署模型使用训练集 1617 张、验证集 379 张和测试集 307 张，测试集包含合成回单 150 张、文档扫描 37 张以及中英文手写 120 张。")
body("部署模型在 CPU 上完成 10 个 epoch 的微调，输入 512 像素，批大小 16，训练耗时约 0.91 小时。检测性能使用平均精度均值 mAP、图像级准确率和召回率衡量，结果如表 2 所示。")
add_table(
    "表 2 检测模型主要指标",
    ["指标", "数值"],
    [
        ["测试集 mAP@0.5", "0.925"],
        ["测试集 mAP@0.5:0.95", "0.683"],
        ["验证集 mAP@0.5", "0.966"],
        ["验证集 mAP@0.5:0.95", "0.725"],
        ["图像级准确率", "99.35%"],
        ["图像级召回率", "99.24%"],
        ["无签名图片误检", "0"],
    ],
    [7.6, 8.2],
)
body("从表 2 可以看出，部署模型的图像级有无签名准确率为 99.35%，召回率为 99.24%，无签名图片上的误检为零。合成回单和扫描件表现稳定，真实手写仍是主要难点；低置信增强和置信度校准主要面向这类样本。")
body("检测权重可以通过 detector.weights 替换，支持 Ultralytics 权重和 ONNX。更换检测权重后需要重新拟合置信度校准，否则界面上的分数与阈值映射会不一致；若校准文件缺失，系统会退回原始分数。")

h2("2. 推理流程与置信度校准")
body("切片辅助推理即 SAHI，默认优先使用整图检测，因为训练图像多为整页或签名特写，强制切片会放大表格线、印章和文字，偏离模型尺度。SAHI 模式设置为 auto，只有图像最长边达到 6000 像素时才启用。进入切片模式后，图像按 512×512 切片，重叠率 0.35，切片结果映射回原图后执行类无关非极大值抑制，即 NMS，并允许以 8 张为一批推理。强制开启 SAHI 的对照实验显示，合成回单的图像级准确率从 98.3% 降到 80.0%，空白回单上出现 12 个误检，因此切片只作为超大扫描件的补充能力。")
body("针对手机照片中签名相对整幅画面很小的情况，系统增加了低置信度切片兜底。当整图检测已有候选框且最高分低于 0.5 时，补充一次 512 切片检测；如果切片结果的最高分更高，并且两个最佳框存在重叠，则分数取切片结果，几何框取两者的并集。取并集是为了避免切片只框住签名的一条横画，导致质量模块误判为断裂。兜底只在已有候选时触发，空白单据不会因为切片产生新误检。")
body("低置信度增强是另一层兜底。当最高原始分低于 0.75 时，系统会在灰度图、BGR 最大通道和反锐化图上再检测一次；只有候选框与原最佳框重叠且分数足够高时，才替换原结果。特写模式还会增加伽马提亮和 LAB 自动对比度视图。如果特写画面整图没有任何候选且平均亮度低于 120，则至少需要两个增强视图给出相互重叠的框，才接受检测结果，以降低低光条件下由单次增强引入偶然误检的风险。")
body("实时滚动帧如果完全漏检，会使用预检刚给出的签名位置做局部复核。复核区域在预检框基础上向四周扩展预检框宽高的 65%，并保证至少 8% 的上下文，再在扩展区域上执行特写检测。这个复核只在当前高清帧完全没有候选时触发，不会把旧框直接当作当前结果，也不会在签名被擦除后凭空恢复。")
body("检测结果在进入决策前还会做一次二维码区域过滤。二维码纹理容易被误检成签名，命中防伪码时，落在二维码框内的检测会被剔除。该过滤减少二维码被当作签名的误报，也让质量分级只处理真实签名候选。")
body("置信度方面，原始 YOLO 分数偏保守。系统在检测验证集上拟合 Platt 映射，把逻辑回归形式作用在 logit 分数上。校准后 Brier 分数从验证集的 0.0653 降至 0.0459，测试集从 0.0675 降至 0.0522。界面和报表使用校准后概率，原始分数仍保存在 detection.raw_score、API 的 best_score_raw 与 det_score_raw 以及 CSV 字段中。决策阈值仍按原始分数配置，运行时映射到校准空间。")
body("检测器默认原始置信度下限为 0.25。进入决策层的候选如果置信度低于 0.40，会触发 low_det_conf 并转为人工。低置信增强、特写救援和局部感兴趣区域复核都以不突破这个判定安全边界为前提。")

# ---- 四、签名栏位置校验模块 ----
h1("四、签名栏位置校验模块")
h2("1. 校验方法")
body("位置模块回答签名是否落在回单规定的签名栏内。系统提供模板规则、版面分析和关闭三种模式。模板规则在 configs/templates.yaml 中定义归一化签名栏坐标，检测框中心落入任一外扩后的签名栏即视为通过；默认外扩比例为 0.02，最小重叠比例为 0.5，并要求中心点落入签名栏。模板规则确定性强、无需训练，是批量整页审核的默认方式。")
body("对于版式不固定的回单，版面分析模式使用自适应二值化、水平与垂直形态学开运算修补断线、霍夫直线检测和连通域分析，按尺寸、长宽比以及偏下偏右的版面先验筛选候选单元格，取最可能的签名栏。模板自动选择模式则把版面分析候选与模板库逐个比较，当交并比达到 0.9 时采用对应模板，否则回退默认模板。新版 A4 打印回单使用 print_a4 模板，模板坐标采用归一化形式，避免分辨率变化造成规则失效。")
body("在 122 张有签名样本上，模板模式的位置校验准确率为 100%，版面分析模式为 90.2%，版面分析出现 9 个误拒和 3 个误接受。版面分析的目标是提供空间约束信号，不承担最终判决，因此在模板未知或证据不足时，系统允许降级为不做位置校验。")
body("位置模块的输入是检测最佳框、模板名和图像尺寸，输出是状态、方法、命中模板、签名栏框、重叠比例和原因。任何不可用情况返回 skipped，不阻塞后续质量分级和决策。")

h2("2. 特写模式与降级策略")
body("特写模式没有完整版面信息。如果继续使用整页位置模板，局部画面中的签名往往会被判为不在签名栏。实时特写因此固定关闭位置校验并跳过整页透视校正。决策层对 skipped 的处理是：当检测置信度和质量证据都足够时允许合格；当检测置信度偏低或质量处于不确定区间时，附加 position_unchecked 原因并转人工。这样既不把局部特写误判为位置异常，也不让位置信息缺失完全失去约束。")
body("在 12 张签名与防伪码特写回归样本上，旧版整页位置校验只有 8 张通过，关闭位置校验后 12 张全部通过，检测和二维码解码均为 12/12。这个结果说明位置校验在整页场景有效，但在特写场景必须主动关闭。")
body("整页上传和批量审核仍默认执行位置校验。对于模板不稳定的业务，可以把 position_fail_is_manual 设为 true，将位置失败从直接不合格改为转人工；也可以改用版面分析或关闭位置校验。位置模块的准确率数据和建议模板应在业务版式变更后重新验证。")

# ---- 五、质量分级模块 ----
h1("五、质量分级模块")
h2("1. 指标与融合模型")
body("质量分级模块判断签名是否清晰、是否完整，输出清晰度和完整性两路状态及置信度。传统指标提供可解释的客观特征，神经网络学习手写笔迹、合成字体和印章干扰之外的形态差异，两者在特征层融合。质量模型的大小约 4.56 MB。")
body("签名感兴趣区域，即 ROI，其传统指标包括拉普拉斯方差、笔画填充率、最大连通域占比、碎连通域数量、平均笔画宽度和墨迹比例。单次质量判定时，签名区域按检测框外扩 0.10 裁切，再缩放到固定高度 128 计算指标，避免分辨率变化导致拉普拉斯方差漂移。")
body("融合模型采用 MobileNetV3-Small 主干，输出 576 维视觉特征，再与 5 维手工特征拼接，经全连接层映射到两个二分类头。两个头分别输出清晰度和完整性概率，而不是输出合格与不合格四分类。拆分原因在于清晰度边界、完整性边界和合格边界并不一致，模糊样本和断笔样本也常常同时出现，用四分类会迫使标注在互不重叠的类别间做选择。")
body("质量模型使用 1267 个训练 ROI 和 271 个验证 ROI，训练 30 个 epoch，前 4 轮冻结主干，批大小 32，输入 224 像素，CPU 训练约 22 分钟。规则评分器和神经网络评分器实现统一接口，可以通过 quality.mode 在 auto、mobilenet 和 rule 之间切换；当权重不可用且模式为 auto 时自动回退规则评分。")
add_table(
    "表 3 质量分级验证指标",
    ["分类头", "验证准确率", "ROC-AUC", "自动判定准确率"],
    [
        ["清晰度", "96.7%", "0.989", "98.4%"],
        ["完整性", "92.6%", "0.970", "93.9%"],
    ],
    [3.2, 4.2, 4.2, 4.2],
)
body("两个分类头的验证准确率平均值约为 94.65%。清晰度的表现优于完整性，完整性主要困难在断笔和连笔的边界，以及签名被表格线、印章或拍摄阴影切分的情况。质量分级只在检测到签名时执行；没有签名时，清晰度和完整性状态为 skipped，决策由签名缺失直接给出。")

h2("2. 双阈值与特写 TTA")
body("每个分类头都输出概率并使用双阈值。概率高于高阈值判为通过，低于低阈值判为不通过，落在中间区间则进入转人工。阈值由标定脚本在目标通过召回率下反解，并写入质量模型权重。当前验证集上清晰度准确率为 96.7%，完整性准确率为 92.6%。")
body("实时特写使用多裁切 TTA。对同一个签名框，以 0.05、0.10、0.20 三个外扩比例分别裁切，再分别计算清晰度和完整性概率，最后对概率取平均。该平均只发生在同一个 ROI 的不同裁切尺度之间，不涉及跨帧置信度或跨帧质量平均。为控制耗时，系统先使用默认 0.10 裁切；如果两个分类头都明确通过，则立即返回，不再执行另外两次裁切；只有边界样本才执行完整的三裁切融合。显示用的传统指标取最接近默认比例的裁切结果，避免指标随不同尺度跳动。")
body("质量模块的判决不会独立给出最终审核结论。它向决策层提供 clarity、completeness、clarity_conf、completeness_conf、metrics 和 probs，由决策层结合防伪、签名、位置与检测置信度统一处理。")

# ---- 六、防伪码校验模块 ----
h1("六、防伪码校验模块")
h2("1. 签发与校验流程")
body("防伪码模块使用 HMAC 验证回单是否由业务系统签发。系统在回单签发环节生成带 HMAC 的二维码令牌，打印在回单固定位置，并把订单号、签发时间和随机数登记到登记表。审核时从画面中解码二维码，验证签名是否合法，再核对订单是否存在于登记表。默认策略为 provenance.enabled 和 decision.require_provenance 同时开启，只要没有有效防伪码，结论一律不合格。")
body("令牌格式为 SR1.body.signature。body 是包含订单号、签发时间戳和随机数的紧凑 JSON；signature 是使用 32 字节密钥对 body 做 HMAC-SHA256 后截断为 12 字节的结果。密钥保存在 configs/anti_counterfeit.key，首次运行自动生成并设置为 600 权限；登记表保存在 data/issued/ledger.jsonl。签发脚本负责批量写入登记表，审核端只读。")
body("二维码探测使用多后端组合。优先在画面底部左右区域使用 zxing-cpp 与 OpenCV 检测，再使用微信开源 QR 检测器做半分辨率和超分辨率尝试，最后做整图兜底。低分辨率场景会对二维码区域裁剪放大后重试。实时预检使用完整二维码探测路径，并在预检返回中给出二维码是否解码、二维码框和建议。")
body("当二维码区域命中后，系统会过滤落在二维码框内的签名误检，避免二维码纹理被当成签名。该过滤依赖二维码框坐标，因此在二维码框未检出时不会盲目扩大过滤范围。")
add_table(
    "表 4 防伪码状态与决策影响",
    ["状态", "含义", "决策影响"],
    [
        ["valid", "解码成功，HMAC 通过，订单存在于登记表", "满足来源要求"],
        ["missing", "画面中未解码到二维码", "要求来源时判不合格，原因 no_provenance"],
        ["invalid", "二维码存在但 HMAC 或登记表校验失败", "要求来源时判不合格，原因 invalid_provenance"],
        ["skipped", "未开启防伪校验或未执行", "要求来源时按 no_provenance 处理"],
    ],
    [3.0, 6.8, 6.0],
)
body("默认运行不允许无码回单通过。调试、质量评测和历史回单抽检可以通过命令行参数或配置关闭来源门控；正式审核默认保持开启，避免把来源不明的图片误当成合格回单。")

h2("2. 安全边界")
body("防伪码证明的是来源可信，而不是图片由人拍摄。生成模型无法拿到签发密钥，因此无法生成可通过验签的二维码；但这不代表系统能识别所有人工智能生成图像。任何没有经过业务系统签发的回单，包括翻拍、扫描和人工智能生成图片，都会因为缺少有效码而被拒绝。")
body("当前机制的主要边界是复制攻击。攻击者可以把真实回单上的二维码复制到伪造画面中，令牌本身仍能通过验签，因为当前令牌不绑定订单金额、货物内容或签名区域哈希。下一步需要把令牌与订单内容、签名区域哈希绑定，引入一次性使用记录、重复检测和时间窗口。")
body("另一个边界是密钥管理。当前采用对称 HMAC，审核端与签发端持有相同密钥；生产环境应改为非对称签名，审核端只保留公钥，并增加密钥轮换、权限隔离和审计记录。二维码的物理尺寸也会影响识别，整页 1080p 画面里二维码过小可能无法稳定解码，因此实时模式要求二维码和签名同时清晰入镜，或者使用更高分辨率采集。")
body("如果业务回单不是由本系统签发，这层防伪无法直接落地。系统可以保留检测、位置和质量模块，但来源门控应改为业务侧已有的校验方式；否则所有回单都会因缺少本系统令牌而被判为不合格。")

# ---- 七、决策与结果输出模块 ----
h1("七、决策与结果输出模块")
h2("1. 判决规则")
body("决策层把来源、签名、位置、质量和检测置信度合成为最终结论。判决结果为合格、不合格和转人工三种；业务类别为无签名、合格、不合格和待人工四类。转人工对应待人工类别，类别细分原因会同时写入 category_detail。")
body("处理顺序如下：先检查来源门控，要求防伪而来源不是 valid 时直接不合格；然后检查签名，没有签名时直接不合格；再检查位置、清晰度和完整性，任一硬性条件失败时给出对应原因；最后检查不确定证据，质量处于双阈值中间、检测置信度低于 0.40 或位置未校验且证据不足时转人工；以上条件都满足时判为合格。")
body("位置失败默认直接不合格，可通过 position_fail_is_manual 改为转人工。检测器默认置信度下限为 0.25，低于 0.40 的候选会触发 low_det_conf。质量不确定性来自双阈值中间区间。位置未校验本身不必然导致转人工，只有在质量不确定或检测置信度偏低时才附加 position_unchecked。")
body("每条不合格或转人工结果都会带原因码和风险分。风险分由原因权重累加并截断到 1，权重在 decision.weights 中配置；合格样本的风险分为 1 减去检测、清晰度、完整性三者置信度的最小值，主要用于排序和运营分析，不改变三分判决本身。")
add_table(
    "表 5 主要原因码",
    ["原因码", "含义", "判决影响"],
    [
        ["no_signature", "未检测到签名", "不合格"],
        ["position", "签名位置异常", "不合格，可配置转人工"],
        ["blur", "签名模糊", "不合格"],
        ["broken", "签名不完整", "不合格"],
        ["uncertain_quality", "质量处于双阈值中间", "转人工"],
        ["low_det_conf", "检测置信度低于 0.40", "转人工"],
        ["position_unchecked", "位置未校验且证据不足", "转人工"],
        ["no_provenance", "无防伪码或未执行防伪", "不合格"],
        ["invalid_provenance", "防伪码验签或登记表失败", "不合格"],
        ["consensus_uncertain", "多帧窗口签名证据不足多数", "合格降为转人工"],
        ["read_error", "图片读取失败", "待人工"],
    ],
    [3.8, 7.6, 4.4],
)

h2("2. 结果结构")
body("审核结果采用分层字段和扁平字段并存的结构。分层字段包括 detections、slot、quality、provenance、preprocess、timings、decision 和 consensus；扁平字段保留 best_score、category、category_detail、reasons 等便于兼容的字段。页面使用分层字段绘制检测框、二维码框、质量状态、类别和原因标签。")
body("每个结果可以序列化为 JSON，批量结果可以写入 CSV，单张结果可以保存带中文结论条的标注图。实时窗口额外返回 consensus 字段，包含帧数、选中帧、逐帧状态、签名票数、二维码有效票数、判决分布和策略标识。命令行的 JSON 和 CSV 使用同一组原因码，方便后续统计和审计。")
body("系统预留了可选的视觉语言模型复核接口。该接口默认关闭，只在 verdict 为 manual 或按配置全量复核时调用，兼容 OpenAI 风格的 chat completions 接口。复核结果只作为人工审核的辅助证据，不参与默认三分判决；启用前需要配置 base_url、model 和密钥环境变量。")
body("原因码会直接映射到页面提示。例如 no_signature 提示把签名栏完整入镜，no_provenance 提示二维码缺失或来源不可信，blur 提示对焦，broken 提示笔画被裁切。这样运营人员可以按原因分流处理，而不是只看到一个不合格结论。")

# ---- 八、多帧实时审核模块 ----
h1("八、多帧实时审核模块")
h2("1. 采集与预检")
body("浏览器实时审核采用低分辨率预检和高清滚动帧两段式。预检固定签名栏特写，接口 /api/precheck 不接收模板、位置和整页校正参数；服务端把图像缩到最长边 1600 像素以内，执行图像质量检查、完整二维码探测、YOLO 检测和清晰度完整性预判，返回是否就绪、图像尺寸、二维码框、签名框、检测框和中文建议。")
body("预检约每 0.45 秒执行一次。只有预检就绪且自动采样开启时，浏览器才把 1920×1080 的当前帧以约每 0.5 秒一次提交到 /api/camera/frame。预检和滚动帧由同一个实时循环串行执行；一条请求未返回前不会发出下一条，避免并发和旧结论覆盖。这个改动同时解决了近距离特写时预检与滚动帧争抢推理线程导致的顿挫。")
body("页面顶部状态只显示实时结论、采样中或未连接；预检状态不会覆盖已经显示的最终结论。预检就绪但存在提醒时，提醒仍显示在提示区，例如反光、阴影、清晰度边界、二维码或签名不在画面中。")
body("启动摄像头时按钮在授权期间禁用，设备切换会清空旧面板并等待新视频流。实时页面不提供整页、模板和单帧审核入口。采集端会持续尝试自动对焦和自动曝光，支持设备选择和数码变焦；浏览器不支持的能力对应控件保持隐藏。")

h2("2. 最新三帧窗口与最佳帧")
body("服务端为每个浏览器会话维护最近连续 3 帧的完整审核结果。缓存只保存结果，不保存原图；会话缓存最多保留 50 个会话，按最近使用顺序淘汰。每一帧都完整执行防伪码、检测、位置状态、质量分级和决策，不足 3 帧时返回 sampling 和已采样帧数，不给出综合结论。")
body("窗口随新帧滑动。每提交一帧，旧的一帧被移出，当前判定始终基于最近连续 3 帧。达到 3 帧后，服务端逐帧比较并选择判定最佳的一帧作为最终代表帧。选择优先级依次是防伪码有效、有签名检出、判决合格、判决转人工、质量通过数、检测置信度、推理耗时。最终结果使用选中帧的检测框、质量结果、来源状态和置信度，不做三帧平均值。")
body("签名仍然保留多数保护。如果选中帧有签名并且本应合格，但 3 帧中只有少数帧检出了签名，系统把合格降为转人工，并附加 consensus_uncertain。选中帧的签名框和检测结果不会被清空，因此界面仍能看到签名证据。3 帧中有 2 帧或 3 帧检出签名时，多数保护成立；3 帧都没有签名时按无签名处理。")
body("服务端返回的 consensus 字段包含 n_frames、selected_frame、frame_details、signature_votes、signature_majority、qr_valid_votes、verdict_counts 和 policy。前端显示最新连续 3 帧的合格、不合格、待人工分布、签名票数、防伪有效票数和逐帧状态，不显示三帧平均置信度。")
body("实时界面如图 1 所示。页面左侧显示签名框和二维码框叠加，右侧显示最终结论、类别、最佳帧置信度、逐帧状态和窗口统计。这里的最佳帧置信度来自选中帧，而不是三帧均值。")
add_table(
    "表 6 三帧窗口与最佳帧处理示例",
    ["窗口状态", "签名票数", "处理结果"],
    [
        ["好 好 好", "3/3", "取好帧，合格"],
        ["好 好 空", "2/3", "取好帧，多数成立，合格"],
        ["好 空 空", "1/3", "保留好帧签名框，合格降为待人工"],
        ["空 空 空", "0/3", "无签名，不合格"],
        ["空 空 好", "1/3", "保留签名框，待人工"],
        ["空 好 好", "2/3", "取好帧，合格"],
    ],
    [4.5, 3.0, 8.3],
)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(8)
p.paragraph_format.space_after = Pt(3)
p.paragraph_format.keep_with_next = True
run = p.add_run()
run.add_picture(str(IMG), width=Cm(15.0))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(8)
r = p.add_run("图 1 实时摄像头审核界面")
set_run(r, size=9.5, color=GRAY)
body("表中好表示有签名且证据完整的帧，空表示无签名或空白帧。示例用于说明窗口滑动和判定结果，不替代具体样本的二维码、质量或位置状态。")

h2("3. 状态管理、检测救援与离线队列")
body("实时状态管理以画面就绪度为前提。当二维码、签名或画面质量不再满足预检条件时，连续两次未就绪会把当前结论改为未就绪，清空叠加层，并把会话切换到新的窗口；旧会话的迟到响应通过会话标识丢弃。画面恢复后，系统丢弃旧窗口，从新的连续 3 帧重新采样。这个机制避免回单被移走后页面仍保留旧的合格结论。")
body("实时检测稳定性由几种机制共同保证。页面按 1080p 采集并持续请求连续对焦，低置信时追加多视图增强，特写低光时要求至少两个增强视图一致，滚动帧完全漏检时使用预检签名框做局部 ROI 复核。预检框复核只提供检测位置，不直接产生当前帧签名，防止旧框在签名被擦除后继续生效。")
body("断网时，浏览器预检请求会进入离线分支，约每 8 秒抓取一组 3 帧并写入 IndexedDB 离线队列。联网后队列自动调用 /api/audit_consensus 补传，每个队列项仍以签名栏特写和最佳帧规则审核。在线时则使用 /api/camera/frame 的滚动窗口接口。这样慢网和短暂断网不会丢失现场证据，也不会把离线帧混入在线窗口。")
body("本地摄像头脚本适用于 USB、手机 IP Webcam 和 RTSP。脚本固定签名栏特写，不做浏览器预检和最新 3 帧窗口，每帧直接运行完整审核，默认请求 1920×1080 并打印实际采集尺寸。它支持无窗口模式、JSONL 输出和定时保存标注截图，适合服务器或离线演示；浏览器摄像头要求安全上下文，局域网手机访问通常需要 HTTPS，否则使用该脚本更稳定。")

# ---- 九、批量审核与异步任务模块 ----
h1("九、批量审核与异步任务模块")
h2("1. 批量入口与执行")
body("命令行入口是 scripts/run_audit.py，支持单张图片、目录和多页 PDF。多进程数量由 --workers 指定，未指定时根据样本数和 CPU 数自动选择，样本达到 4 个时默认最多使用 4 个进程。每个进程初始化一份检测和质量模型，避免模型在进程间共享。批量输出包括汇总、CSV、JSON 和标注图；--no-provenance、--rectify、--position、--weights、--grader 等参数可以临时改变来源门控、校正、位置或评分器。")
body("Web 批量入口是 /api/jobs。上传的图片和 PDF 进入后台队列，由单个后台 worker 顺序处理，模型在进程内常驻。单 worker 的设计是因为 PyTorch 模型和当前后处理并不保证线程安全，串行执行可以避免并发导致的显存、内存和结果一致性问题。任务状态包括 queued、running、done 和 error，前端轮询进度并在完成后展示逐项结果。")
body("Web 批量任务最多接受 100 个文件，上传总大小上限约 300 MB，PDF 总页数上限约 250 页。单文件上传上限约 25 MB，实时帧上传上限约 80 MB。PDF 页面按 200 DPI 渲染，缺失 pdftoppm 时会返回明确的依赖提示，而不是静默跳过。")
body("浏览器还提供 IndexedDB 离线队列。上传任务和摄像头断网时抓取的帧都可以进入队列，联网后自动补传；队列项与后台 job_id 配合，页面刷新后可以继续查询进度或重新提交。服务进程重启后，未完成的内存任务不会自动恢复，这一点在生产化部署时需要额外的持久化队列。")
h2("2. 输出、失败与离线补传")
body("单张审核输出包含图像名称、判决、类别、原因、分层证据、耗时和可选标注图。批量结果在单张结果之上增加文件顺序、来源名称和汇总统计，便于计算合格率、原因分布和人工工作量。实时窗口的结果与单张审核共用同一套分层字段，因此可以复用前端展示和离线补传逻辑。")
body("失败样本不会被丢弃。图片解码失败、PDF 渲染失败、模型加载失败和任务输入超限都会写入 errors 或 error 字段，并转换为待人工类别。批量任务中的单个文件失败不会中断整个队列；任务级异常会把状态置为 error 并保留已完成结果。")
body("批量入口和 Web 任务使用相同的检测、位置、质量和决策代码，差别只在并发方式和来源门控。大批量场景优先使用命令行多进程，交互式审核和浏览器批量场景使用 Web 队列；实时逐帧审核使用独立的摄像头滚动接口，不把实时帧写入批处理任务。")

# ---- 十、模型训练、校准与评测模块 ----
h1("十、模型训练、校准与评测模块")
h2("1. 数据构建与训练流程")
body("检测数据、质量数据和手写评测数据分别构建。检测数据包括公开签名图片、项目合成回单和中英文手写信封样本；质量数据由签名 ROI 裁切、传统指标和人工标注构成，并保留真实手写图片用于预标注；手写评测集独立于训练集，覆盖中文、英文和无签名三类。合成回单刻意复现红章重叠、细笔画、模糊、断笔和错位，减少模型只在干净合成字上表现好的风险。")
body("检测训练使用 Ultralytics 的 YOLOv8n 微调流程，读取 data/detection/data.yaml，输出权重后再由 tools/fit_calibration.py 拟合 Platt 校准。质量训练使用 MobileNetV3-Small 双头结构，读取 ROI 图片和标签，输出清晰度与完整性两个头的检查点。阈值由 tools/calibrate_thresholds.py 在验证集上按目标通过召回率标定并写回权重。")
body("常用训练和标定命令如下。")
code_block([
    "python tools/train_detector.py --model weights/yolov8n.pt --epochs 10 --imgsz 512 --batch 16",
    "python tools/build_quality_dataset.py",
    "python tools/train_quality.py --epochs 30",
    "python tools/fit_calibration.py",
    "python tools/calibrate_thresholds.py --write-ckpt --write-config",
])
body("训练和评测结果写入 outputs 目录，权重放在 weights 目录，配置文件在 configs 目录。当前检测权重为 signature_yolo_best.pt，当前质量权重为 quality_mobilenetv3s.pt。模型文件大小分别为约 6.49 MB 和 4.56 MB；ONNX 导出后的检测模型约 12.71 MB，质量模型约 4.45 MB。")
h2("2. 指标、校准与回归")
body("检测测试集包含 307 张图片，覆盖合成回单、文档扫描和中英文手写，部署模型的图像级准确率为 99.35%，召回率为 99.24%，无签名图片误检为 0。质量验证集包含 271 个 ROI，清晰度验证准确率为 96.7%，完整性为 92.6%。在 150 张与训练集不重叠的合成回单上，质量维度的端到端判决准确率为 92.7%，其中有无签名、位置、清晰度、完整性分别为 100%、100%、100% 和 96.6%。")
body("中英文手写评测集包含中文 99 张、英文 78 张和无签名 23 张。中文签名的端到端判决准确率约 82.8%，英文约 91.0%，位置校验准确率为 100%。检测置信度校准把中文手写平均分从 0.822 提升到 0.978，英文从 0.815 提升到 0.975；原始分数仍保留用于阈值映射和溯源。")
body("置信度校准和阈值标定绑定当前检测权重。更换检测权重后必须重新拟合 Platt 参数，否则 Brier 分数、界面置信度和人工阈值都会偏离。更换质量权重后需要重新核对双阈值和验证集指标。tools/regression_check.py 可以在权重或阈值升级后重新运行检测、位置、质量、手写、性能和校准检查；当前基线要求业务指标不下降。")
add_table(
    "表 7 训练与评测摘要",
    ["项目", "设置", "结果"],
    [
        ["检测器训练", "YOLOv8n v2，10 轮，512 像素，批大小 16", "CPU 训练约 0.91 小时"],
        ["质量模型训练", "MobileNetV3-Small，30 轮，224 像素，前 4 轮冻结", "CPU 训练约 22 分钟"],
        ["检测测试", "307 张，含合成、扫描、中英文手写", "mAP@0.5 为 0.925，图像级准确率 99.35%"],
        ["质量验证", "271 个 ROI", "清晰度 96.7%，完整性 92.6%"],
        ["端到端质量审核", "150 张合成回单", "判决准确率 92.7%"],
        ["中英文手写评测", "200 张，中文 99，英文 78，无签名 23", "端到端 82.8% 与 91.0%"],
        ["特写回归", "12 张签名与防伪码特写", "12/12 合格，旧位置校验 8/12"],
        ["Brier 校准", "检测验证集与测试集", "0.0653→0.0459，0.0675→0.0522"],
    ],
    [4.0, 6.4, 5.4],
)

# ---- 十一、系统部署与接口模块 ----
h1("十一、系统部署与接口模块")
h2("1. 运行环境与启动方式")
body("当前测试和开发环境为 12 核 CPU，无 GPU。项目使用 micromamba 管理 Python 环境，脚本 scripts/env.sh 负责激活环境，当前环境中的主要版本为 Python 3.10.22、PyTorch 2.14.1+cpu、OpenCV 5.0.0、NumPy 2.2.6 和 Pillow 12.3.0。Web 服务使用 Python 标准库 HTTP 服务，前端使用原生 HTML、CSS 和 JavaScript，无构建步骤和 CDN 依赖。")
body("一键启动命令如下。")
code_block(["./start.sh"])
body("默认服务地址为 http://127.0.0.1:7860，可通过环境变量 HOST 和 PORT 修改。也可以直接执行 python app/webapp.py --port 7860。实时摄像头可以通过首页顶栏切换，或者直接访问 /camera。批量审核可以使用 scripts/run_audit.py，实时脚本可以使用 scripts/camera_audit.py。")
body("运行依赖包括 PyTorch、Ultralytics、OpenCV、NumPy、Pillow、requests、可选 zxing-cpp 和系统级 poppler-utils。Web UI 自动化测试额外需要 puppeteer-core 和 Chrome；实时摄像头测试使用浏览器虚拟摄像头和签名栏特写样图。")
h2("2. 界面、接口与配置")
body("前端是一个单页应用。首页覆盖示例审核、单张上传、批量队列、结果详情和真值对照；摄像头视图覆盖实时预检、滚动窗口、叠加层、停止、自动实时、自动采样、设备选择和数码变焦。界面支持亮色和暗色主题，切换结果写入浏览器本地存储；顶栏按钮可以返回审核或在浏览器内切换摄像头。")
add_table(
    "表 8 主要 HTTP 接口",
    ["路径", "作用"],
    [
        ["GET /", "返回统一前端页面"],
        ["GET /camera", "打开同一前端并默认进入摄像头视图"],
        ["GET /api/health", "返回模型、配置和流水线健康状态"],
        ["GET /api/samples", "返回示例回单和真值"],
        ["GET /api/templates", "返回可用位置模板"],
        ["POST /api/precheck", "执行签名栏特写低分辨率预检"],
        ["POST /api/camera/frame", "提交一帧高清图，维护最近连续 3 帧窗口"],
        ["POST /api/audit", "审核单张图片或示例，支持整页和特写"],
        ["POST /api/audit_consensus", "一次提交 2 至 4 帧做多帧审核"],
        ["POST /api/jobs", "提交批量图片或多页 PDF 异步任务"],
        ["GET /api/jobs/<id>", "查询异步任务进度和结果"],
    ],
    [5.4, 10.4],
)
body("接口返回同时包含扁平字段和分层结构。分层结构包括 detections、slot、quality、provenance、preprocess、timings、decision 和 consensus；前端可以据此叠加检测框、签名栏、二维码框和逐帧状态。POST /api/audit 支持整页和特写两种语义；POST /api/camera/frame 固定使用特写；POST /api/precheck 只服务于实时特写预检。")
body("模型、规则和阈值通过配置替换。检测器在 configs/default.yaml 的 detector.weights 中指定，质量模型在 quality.checkpoint 和 quality.mode 中指定，位置规则在 position.method 和 position.template 中指定，来源门控在 provenance.enabled 和 decision.require_provenance 中指定，质量阈值和检测阈值由对应权重或工具生成。ONNX 导出使用 tools/export_onnx.py，部署配置使用 configs/deploy_onnx.yaml。任务队列上限、文件上传上限和摄像头窗口上限在服务端常量中控制。")
body("性能方面，当前验收环境下，含防伪码校验的单张平均耗时为 724.9 ms，95 分位延迟即 P95 为 891.7 ms，吞吐约 1.38 张/秒，按 CPU 2 元每小时估算单票推理成本约 0.000403 元。P95 目标为不超过 1000 ms。主要耗时来自检测、二维码探测和质量 TTA；关闭防伪码后的历史基准约为每张 92 ms，适合已经确认带码且只做质量抽检的场景。实时浏览器使用预检门控和最新 3 帧窗口，避免对未就绪画面反复执行完整流程。")

# ---- 十二、测试验收与后续规划 ----
h1("十二、测试验收与后续规划")
h2("1. 测试体系与验收")
body("测试分为五组：检测、位置、质量和端到端评测；特写、多帧窗口和摄像头 UI 测试；离线队列与批量入口测试；验收脚本和回归脚本；以及人工抽检和对照实验。所有测试都能在本地 CPU 环境复现，脚本和输出文件位于 tools 与 outputs 目录。")
body("关键验收结果如表 9 所示。验收脚本输出 5 项通过、0 项未通过；其余指标作为基线记录，用于版本比较。实时摄像头固定签名栏特写，不使用整页位置校验；多帧窗口保留最近连续 3 帧并取最佳帧，不做三帧平均。")
add_table(
    "表 9 验收与基线结果",
    ["验收项", "要求", "当前结果", "结论"],
    [
        ["签名检测准确率", "≥80%", "99.35%", "通过"],
        ["单张推理耗时", "满足批量处理", "724.9 ms", "通过"],
        ["P95 延迟", "≤1000 ms", "891.7 ms", "通过"],
        ["ONNX 导出", "支持", "检测 12.71 MB，质量 4.45 MB", "通过"],
        ["默认防伪门控", "无有效码即不合格", "默认开启", "通过"],
        ["检测 mAP@0.5", "基线", "0.925", "已验证"],
        ["端到端质量判决", "基线", "92.67%", "已验证"],
        ["中文手写端到端", "基线", "82.8%", "已验证"],
        ["英文手写端到端", "基线", "91.0%", "已验证"],
        ["实时特写", "固定签名栏特写", "12/12", "已验证"],
        ["最新三帧窗口", "最近连续 3 帧取最佳帧", "窗口状态测试通过", "已验证"],
    ],
    [5.0, 3.2, 5.6, 2.0],
)
body("特写回归包含 12 张签名与防伪码特写，检测 12/12、二维码有效 12/12、预检就绪 12/12、合格 12/12；同一批图像走旧整页位置校验只有 8/12 合格。回归还验证了低光检测、擦除签名加旧框提示不误检、预检签名框 ROI 复核。多帧测试验证了最佳帧选择、无平均字段、1/3 签名时保留签名框但转人工。滚动窗口测试验证了窗口在好帧和空帧之间滑动时的结果变化。")
body("摄像头 UI 测试验证了仅特写入口、无整页和模板入口、无单帧旧入口、无三帧平均标签、最终结论不被预检覆盖、旧结论失效与恢复、停止后占位提示和叠加层清理，并检查浏览器控制台无错误。离线队列测试验证了摄像头断网抓拍 3 帧并入队、联网后队列清空；批量测试验证了 PDF 逐页审核和离线补传；主界面、PDF、验收和回归测试均通过。")
h2("2. 已知限制与后续规划")
body("来源安全方面，当前防伪码只能证明回单由持有密钥的系统签发，不能证明图片由人拍摄，也不能识别所有人工智能生成图像。复制攻击、二维码重用和对称密钥仍是限制。后续需要把令牌与订单内容、签名区域哈希绑定，增加一次性使用、重复检测、有效期和非对称签名，并建立密钥轮换和审计机制。")
body("采集和版式方面，位置模板需要针对实际回单版式重新标注；模板缺失或版面分析失败时系统会退回 skipped。特写模式固定跳过位置校验，因此只解决有没有签名和签名质量问题，不回答签名在整页中的位置是否异常。整页审核仍需要模板或版面分析支持；新回单版式出现后应重新验证模板和误拒率。")
body("模型和数据方面，真实手写和低光场景仍是检测难点，原始检测分数低于合成字，当前通过校准和增强视图缓解。质量完整性头的验证准确率为 92.6%，端到端质量判决为 92.7%，仍会有一部分边界样本进入人工。后续应继续补充真实手写签收单、印章遮挡、低光、运动模糊和断笔样本，并加强困难负样本和人工复核回流。")
body("实时采集方面，浏览器摄像头需要安全上下文，局域网手机直接打开 HTTP 页面会禁用摄像头，需要使用 HTTPS 或本地摄像头脚本。CPU 逐帧推理延迟限制了高分辨率下的帧率，最新 3 帧窗口无法消除所有单帧漏检，预检框复核和低光多视图救援只能降低概率；少数帧有签名时仍可能因多数保护转为人工。页面要求签名与防伪码同时清晰入镜，过近会造成裁切和失焦。")
body("部署运维方面，当前 Web 服务定位为本机单实例工具，尚未实现身份认证、权限隔离和 TLS 终止；批量任务队列驻留进程内存，单 worker 适合中等规模，服务重启后未完成任务不保留。生产化部署需要增加认证授权、HTTPS、持久化任务队列、日志审计、密钥管理和监控告警，并根据吞吐目标评估多进程或 GPU 部署。")
body("后续规划集中在四个方向：第一是来源安全，完成内容绑定、一次性校验、重复检测和非对称签名；第二是数据和模型，扩充真实手写数据，提升完整性、低光和遮挡场景，并继续压缩模型体积；第三是采集和交互，完善 HTTPS 手机入口、模板管理、摄像头预检稳定性和更多版式支持；第四是运维，增加权限、监控、任务持久化和审计报表。当前版本已经具备完整的检测、位置、质量、防伪、决策、批量、实时和验收链路，后续工作将围绕来源可信度、边界样本和生产化能力持续迭代。")

# ---- 文档属性 ----
doc.core_properties.title = "物流回单智能签名审核系统技术文档"
doc.core_properties.subject = "YOLO 检测、位置校验、质量分级、防伪校验与实时审核"
doc.core_properties.author = "项目组"
doc.core_properties.keywords = "物流回单, 签名审核, YOLO, MobileNetV3-Small, 防伪码, 实时审核"
doc.core_properties.category = "技术文档"
doc.core_properties.comments = "对应系统 V1.0 版本"

doc.save(OUT)
print(f"saved: {OUT}")
