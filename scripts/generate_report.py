from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "SemantiScope_Project_Report.pdf"
SCREENSHOT_DIR = ROOT / "assets" / "screenshots"


def image(path: Path, width_cm: float = 16.2) -> Image:
    img = Image(str(path))
    ratio = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width_cm * cm
    img.drawHeight = img.drawWidth * ratio
    return img


def build() -> None:
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CNTitle",
            parent=styles["Title"],
            fontName="STSong-Light",
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CNHeading",
            parent=styles["Heading2"],
            fontName="STSong-Light",
            fontSize=15,
            leading=20,
            textColor=colors.HexColor("#0f766e"),
            spaceBefore=12,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CNBody",
            parent=styles["BodyText"],
            fontName="STSong-Light",
            fontSize=10.5,
            leading=16,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CNCaption",
            parent=styles["BodyText"],
            fontName="STSong-Light",
            fontSize=9,
            leading=12,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        )
    )

    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="SemantiScope Project Report",
    )

    story = [
        Paragraph("SemantiScope 项目说明报告", styles["CNTitle"]),
        Paragraph(
            "SemantiScope 是一个面向语义表示验证、模型对比和文本分析原型开发的交互式 Web 系统。"
            "项目采用 Streamlit 构建，集成 TF-IDF、LSA、Word2Vec、GloVe、FastText 与句向量均值池化，"
            "用于在同一工作台中观察统计表示、神经词向量、预训练类比关系和 OOV 鲁棒性。",
            styles["CNBody"],
        ),
        Paragraph("一、项目定位", styles["CNHeading"]),
        Paragraph(
            "系统被包装为可复用的工业级语义表示与对比分析平台，而不是一次性脚本。用户可以粘贴 500-1000 词英文语料，"
            "实时训练局部模型，调整窗口大小、训练架构和向量维度，并在各模块中观察相似词、潜在语义空间、词类比和句子相似度。",
            styles["CNBody"],
        ),
        Paragraph("二、AI 辅助开发 Prompt 摘要", styles["CNHeading"]),
    ]

    prompt_rows = [
        ["模块", "核心 Prompt / 实现目标"],
        ["TF-IDF 与 LSA", "按句切分英文语料，计算 TF-IDF 矩阵，展示 Top 5 关键词，并用 TruncatedSVD 将词汇投影到二维空间。"],
        ["Word2Vec", "调用 gensim Word2Vec 实时训练，支持 CBOW 与 Skip-Gram 切换，使用窗口滑块并输出 Top 5 相似词。"],
        ["GloVe", "提供 A-B+C 词类比计算器，支持 glove-twitter-25 在线加载，并提供两词语义相似度评分。"],
        ["FastText 与 Sent2Vec", "训练 FastText 处理 OOV，比较 Word2Vec 的未登录词失败，并用均值池化模拟句向量相似度。"],
    ]
    table = Table(prompt_rows, colWidths=[3.2 * cm, 12.8 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEADING", (0, 0), (-1, -1), 13),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([table, Spacer(1, 0.4 * cm), Paragraph("三、系统运行截图", styles["CNHeading"])])

    screenshots = [
        ("01-tfidf-lsa.png", "图 1：TF-IDF 权重矩阵与 LSA 二维词汇投影"),
        ("02-word2vec.png", "图 2：Word2Vec 架构切换与相似词查询"),
        ("03-glove-analogy.png", "图 3：GloVe 词类比计算器，示例 king - man + woman -> queen"),
        ("04-fasttext-sent2vec.png", "图 4：FastText OOV 处理与句向量相似度"),
    ]
    for idx, (file_name, caption) in enumerate(screenshots):
        if idx in (1, 2):
            story.append(PageBreak())
        story.append(image(SCREENSHOT_DIR / file_name))
        story.append(Paragraph(caption, styles["CNCaption"]))

    story.extend(
        [
            PageBreak(),
            Paragraph("四、实验观察与工程总结", styles["CNHeading"]),
            Paragraph(
                "TF-IDF 模块能够清晰暴露语料中的高权重业务词，LSA 投影则把共现模式相似的词推向邻近区域，"
                "适合观察矩阵分解如何压缩词汇空间。Word2Vec 模块中，CBOW 和 Skip-Gram 在小语料上会给出不同的邻域排序，"
                "说明训练目标会影响局部语义结构。GloVe 类比模块验证了向量空间中可解释的线性关系，系统默认提供轻量演示向量，"
                "也支持在网络条件允许时加载 gensim 的 glove-twitter-25。FastText 模块展示了子词 n-gram 对拼写错误和未登录词的鲁棒性，"
                "句向量均值池化则提供了一个简单、可解释的 Sent2Vec 思路原型。",
                styles["CNBody"],
            ),
            Paragraph(
                "工程层面，项目加入了依赖清单、截图脚本、报告生成脚本、异常处理和远程模型降级策略。"
                "这些设计让系统不仅能完成算法验证，也能作为一个可部署、可演示、可扩展的文本语义分析工作台继续迭代。",
                styles["CNBody"],
            ),
        ]
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)


if __name__ == "__main__":
    build()
