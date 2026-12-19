"""Build the editable Member 4 report from frozen, independently checked evidence.

This publishing tool requires python-docx and Pillow in the author's document
environment. It does not fit models or alter the frozen clustering outputs.
Render the resulting DOCX in Word or LibreOffice to produce its matching PDF.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import zipfile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "outputs/clustering/completion"
EXTRA = ROOT / "outputs/clustering/report"
DEST = ROOT / "docs/clustering/Member_4_Report.docx"
TEAL = "007C79"
INK = "243E48"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def f(value, digits=3):
    return f"{float(value):,.{digits}f}"


def native_notes(path, notes):
    """Create real Word footnotes and source hyperlinks, without an external template."""
    with zipfile.ZipFile(path) as package:
        parts = {item.filename: package.read(item.filename) for item in package.infolist()}
    body = etree.fromstring(parts["word/document.xml"])
    notes_root = etree.Element(qn("w:footnotes"), nsmap=NS)
    for identifier, kind in [(-1, "separator"), (0, "continuationSeparator")]:
        item = etree.SubElement(notes_root, qn("w:footnote"), {qn("w:id"): str(identifier), qn("w:type"): kind})
        etree.SubElement(etree.SubElement(etree.SubElement(item, qn("w:p")), qn("w:r")), qn(f"w:{kind}"))
    relns = "http://schemas.openxmlformats.org/package/2006/relationships"
    relation_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    note_rels = etree.Element(f"{{{relns}}}Relationships", nsmap={None: relns})
    for index, (marker, text, link_title, url) in enumerate(notes, 1):
        matches = body.xpath(".//w:t[text()=$value]", namespaces=NS, value=marker)
        assert len(matches) == 1, (marker, len(matches))
        run = matches[0].getparent()
        for child in list(run):
            run.remove(child)
        prop = etree.SubElement(run, qn("w:rPr"))
        etree.SubElement(prop, qn("w:rStyle"), {qn("w:val"): "FootnoteReference"})
        etree.SubElement(prop, qn("w:vertAlign"), {qn("w:val"): "superscript"})
        etree.SubElement(run, qn("w:footnoteReference"), {qn("w:id"): str(index)})
        note = etree.SubElement(notes_root, qn("w:footnote"), {qn("w:id"): str(index)})
        paragraph = etree.SubElement(note, qn("w:p"))
        pprop = etree.SubElement(paragraph, qn("w:pPr"))
        etree.SubElement(pprop, qn("w:pStyle"), {qn("w:val"): "FootnoteText"})
        number = etree.SubElement(paragraph, qn("w:r"))
        props = etree.SubElement(number, qn("w:rPr"))
        etree.SubElement(props, qn("w:vertAlign"), {qn("w:val"): "superscript"})
        etree.SubElement(number, qn("w:footnoteRef"))
        target = etree.SubElement(etree.SubElement(paragraph, qn("w:r")), qn("w:t"))
        target.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        target.text = " " + text + (" " if url else "")
        if url:
            relation = f"rId{index}"
            etree.SubElement(note_rels, f"{{{relns}}}Relationship", Id=relation, Type=relation_type + "hyperlink", Target=url, TargetMode="External")
            hyperlink = etree.SubElement(paragraph, qn("w:hyperlink"), {qn("r:id"): relation})
            run = etree.SubElement(hyperlink, qn("w:r"))
            props = etree.SubElement(run, qn("w:rPr"))
            etree.SubElement(props, qn("w:color"), {qn("w:val"): TEAL})
            etree.SubElement(props, qn("w:u"), {qn("w:val"): "single"})
            etree.SubElement(run, qn("w:t")).text = link_title
    document_rels = etree.fromstring(parts["word/_rels/document.xml.rels"])
    etree.SubElement(document_rels, f"{{{relns}}}Relationship", Id="rIdM4Footnotes", Type=relation_type + "footnotes", Target="footnotes.xml")
    types = etree.fromstring(parts["[Content_Types].xml"])
    etree.SubElement(types, "{http://schemas.openxmlformats.org/package/2006/content-types}Override", PartName="/word/footnotes.xml", ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml")
    modified = {"word/document.xml": body, "word/footnotes.xml": notes_root,
                "word/_rels/footnotes.xml.rels": note_rels, "word/_rels/document.xml.rels": document_rels, "[Content_Types].xml": types}
    for key, tree in modified.items():
        parts[key] = etree.tostring(tree, encoding="UTF-8", xml_declaration=True, standalone=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        for key, value in parts.items():
            package.writestr(key, value)


class Report:
    def __init__(self):
        self.doc = Document()
        self.notes = []
        self.figures = 0
        self.tables = 0
        self.page_titles = []
        section = self.doc.sections[0]
        section.page_width, section.page_height = Inches(8.27), Inches(11.69)
        section.top_margin, section.bottom_margin = Inches(.67), Inches(.66)
        section.left_margin, section.right_margin = Inches(.79), Inches(.73)
        section.header_distance = Inches(.25)
        section.footer_distance = Inches(.27)
        styles = self.doc.styles
        normal = styles["Normal"]
        normal.font.name, normal.font.size = "Calibri", Pt(11)
        normal.font.color.rgb = RGBColor.from_string(INK)
        normal.paragraph_format.line_spacing = 1.1
        normal.paragraph_format.space_after = Pt(7)
        normal.paragraph_format.widow_control = True
        for name, size in [("Title", 25), ("Heading 1", 17), ("Heading 2", 12.5)]:
            styles[name].font.name = "Calibri"
            styles[name].font.size = Pt(size)
            styles[name].font.color.rgb = RGBColor.from_string(TEAL)
            styles[name].paragraph_format.keep_with_next = True
            styles[name].paragraph_format.space_before = Pt(8 if name == "Heading 2" else 0)
            styles[name].paragraph_format.space_after = Pt(7)
        styles["Caption"].font.name = "Calibri"
        styles["Caption"].font.size = Pt(9)
        styles["Caption"].font.italic = False
        styles["Caption"].font.color.rgb = RGBColor.from_string("42616A")
        styles["Caption"].paragraph_format.line_spacing = 1.04
        styles["Caption"].paragraph_format.space_after = Pt(7)
        for name in ["Footnote Text", "Footnote Reference"]:
            if name not in styles:
                styles.add_style(name, 1 if name == "Footnote Text" else 2)
        styles["Footnote Text"].font.name = "Calibri"
        styles["Footnote Text"].font.size = Pt(8.5)
        styles["Footnote Text"].paragraph_format.line_spacing = 1.0
        styles["Footnote Text"].paragraph_format.space_after = Pt(3)
        styles["Footnote Reference"].font.superscript = True
        compression = OxmlElement("w:doNotAutoCompressPictures")
        self.doc.settings.element.append(compression)
        head = section.header.paragraphs[0]
        head.paragraph_format.space_after = Pt(2)
        run = head.add_run("CSE382  /  CITY HOTEL BOOKING STUDY")
        run.font.size, run.font.color.rgb = Pt(8), RGBColor.from_string("68858C")
        footer = section.footer.paragraphs[0]
        footer.paragraph_format.space_before = Pt(0)
        footer.add_run("Member 4  •  K-Means and GMM").font.size = Pt(8)
        footer.add_run("\t")
        footer.paragraph_format.tab_stops.add_tab_stop(Inches(6.6), 2)
        self.field(footer, "PAGE", "1")
        for run in footer.runs:
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor.from_string("68858C")
        self.doc.core_properties.title = "K-Means and Gaussian mixture segmentation — Member 4"
        self.doc.core_properties.author = "Ainour Hesham Abdelkader Elshamy"
        self.doc.core_properties.subject = "CSE382 team report contribution"
        self.doc.core_properties.keywords = "K-Means, GMM, hotel bookings, clustering, leakage audit, fair comparison"

    @staticmethod
    def field(paragraph, instruction, result):
        run = paragraph.add_run()
        begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
        code = OxmlElement("w:instrText"); code.set(qn("xml:space"), "preserve"); code.text = " " + instruction + " "
        sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
        value = OxmlElement("w:t"); value.text = str(result)
        end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
        for element in (begin, code, sep, value, end):
            run._r.append(element)

    def p(self, text, bold=False):
        paragraph = self.doc.add_paragraph()
        paragraph.add_run(text).bold = bold
        return paragraph

    def note(self, paragraph, text, title="", url=""):
        marker = f"[[M4FN{len(self.notes) + 1}]]"
        paragraph.add_run(marker)
        self.notes.append((marker, text, title, url))

    def page(self, title):
        if self.page_titles:
            self.doc.add_page_break()
        self.page_titles.append(title)
        self.doc.add_heading(title, level=1)

    def sub(self, title):
        self.doc.add_heading(title, level=2)

    def figure(self, filename, caption, width=6.6):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.keep_with_next = True
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image = paragraph.add_run().add_picture(str(EXTRA / "figures" / filename), width=Inches(width))
        image._inline.docPr.set("descr", caption)
        self.figures += 1
        paragraph = self.doc.add_paragraph(style="Caption")
        paragraph.add_run("Figure M4.").bold = True
        self.field(paragraph, "SEQ M4Figure \\* ARABIC", self.figures)
        paragraph.add_run("  " + caption)

    def table(self, title, columns, rows, widths=None, size=9.5):
        self.tables += 1
        caption = self.doc.add_paragraph(style="Caption")
        caption.paragraph_format.keep_with_next = True
        caption.add_run(f"Table M4.{self.tables}  ").bold = True
        caption.add_run(title)
        table = self.doc.add_table(rows=1, cols=len(columns))
        table.autofit = False
        if widths:
            for column, width in zip(table.columns, widths):
                column.width = Inches(width)
        header = table.rows[0]
        repeat = OxmlElement("w:tblHeader"); header._tr.get_or_add_trPr().append(repeat)
        for cell, text in zip(header.cells, columns):
            cell.text = str(text)
            shading = OxmlElement("w:shd"); shading.set(qn("w:fill"), TEAL)
            cell._tc.get_or_add_tcPr().append(shading)
        for index, values in enumerate(rows):
            row = table.add_row()
            prevent = OxmlElement("w:cantSplit"); row._tr.get_or_add_trPr().append(prevent)
            for cell, value in zip(row.cells, values):
                cell.text = str(value)
                if index % 2 == 0:
                    shading = OxmlElement("w:shd"); shading.set(qn("w:fill"), "EEF5F4")
                    cell._tc.get_or_add_tcPr().append(shading)
        for row_index, row in enumerate(table.rows):
            if widths:
                for cell, width in zip(row.cells, widths):
                    cell.width = Inches(width)
            for cell in row.cells:
                tcpr = cell._tc.get_or_add_tcPr()
                margins = OxmlElement("w:tcMar")
                for key in ["top", "bottom", "left", "right"]:
                    margin = OxmlElement(f"w:{key}"); margin.set(qn("w:w"), "65"); margin.set(qn("w:type"), "dxa"); margins.append(margin)
                tcpr.append(margins)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(2)
                    paragraph.paragraph_format.space_before = Pt(2)
                    paragraph.paragraph_format.line_spacing = 1.02
                    for run in paragraph.runs:
                        run.font.size = Pt(size)
                        if row_index == 0:
                            run.bold = True
                            run.font.color.rgb = RGBColor(255, 255, 255)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)
        return table

    def code(self, lines):
        for line in lines:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(line)
            run.font.name, run.font.size = "Consolas", Pt(9)

    def save(self):
        DEST.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(DEST)
        native_notes(DEST, self.notes)
        print(f"Saved {DEST.name}: {self.figures} figures, {self.tables} native tables, {len(self.notes)} footnotes.")


def main():
    global DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST,
                        help="New draft DOCX path. Existing documents are never overwritten.")
    args = parser.parse_args()
    DEST = args.output.resolve()
    if DEST.exists():
        parser.error("The edited Word report is the publication source. Use --output with a new filename to generate a separate draft.")
    result = read_json(DATA / "results.json")
    coverage = read_json(DATA / "coverage.json")
    figures = read_json(EXTRA / "figure_checks.json")
    comparison = read_csv(ROOT / "outputs/clustering/member5/comparison.csv")
    search = read_csv(DATA / "search.csv")
    sample = read_csv(EXTRA / "sample_budget.csv")
    protocol = read_json(EXTRA / "sample_budget_protocol.json")
    assert coverage["eligible"] == 79163
    assert len(search) == 69 and len(comparison) == 36 and len(sample) == 9
    assert protocol["freeze_sha256"] == hashlib.sha256((DATA / "freeze.json").read_bytes()).hexdigest()
    assert protocol["hierarchical_validation_assignments_reproduced"]
    names = {"kmeans_baseline": "K-Means baseline", "kmeans_optimized": "K-Means optimized",
             "gmm_baseline": "GMM baseline", "gmm_optimized": "GMM optimized",
             "hierarchical_baseline": "Hierarchy baseline", "hierarchical_optimized": "Hierarchy optimized"}
    order = list(names)
    selected = ["kmeans_optimized", "gmm_optimized", "hierarchical_optimized"]

    def comp(model, scope, space):
        return next(row for row in comparison if row["model"] == model and row["scope"] == scope and row["space"] == space)

    def candidate(identifier):
        return next(row for row in search if row["id"] == identifier)

    r = Report()
    r.page("K-Means and Gaussian mixture segmentation")
    r.p("MEMBER 4  •  TEAM 63", True)
    r.p("Ainour Hesham Abdelkader Elshamy  |  23P0111  |  CSE382 Introduction to Machine Learning")
    r.p("This contribution develops two complementary descriptions of City Hotel bookings. Four-group K-Means distinguishes service and party-size needs. A two-component Gaussian mixture model (GMM) describes advance versus near-arrival booking timing and quantifies ambiguous membership. Both final pipelines assign all 79,163 eligible H2 bookings.")
    r.table("Contribution at a glance", ["Population", "Evidence", "Final configurations"], [["79,330 raw bookings\n79,163 eligible bookings", "69 targeted trials\n8 stability investigations", "K-Means • 4 groups, 5 inputs\nGMM • 2 components, 2 inputs"]], [2.0, 2.15, 2.5], size=10)
    r.figure("01_protocol.png", "Study flow. Development selection precedes complete-cohort descriptive fitting. Eligibility is independent of booking price and cancellation outcomes.", 6.6)
    r.sub("Purpose and principal findings")
    r.p("Optimization improved Silhouette and Davies–Bouldin over the corresponding baselines in both shared scoring views. The final K-Means solution retains a distinct larger-party segment. The GMM exposes a gradual timing boundary, with 14.15% of bookings below a maximum responsibility of 0.80. These are useful descriptive patterns with overlap, rather than proven natural customer classes.")
    r.p("The comparison with Member 5 evaluates the existing hierarchical pipeline on identical scoring rows, then adds an isolated experiment with a common 5,000-booking estimator-fitting budget. Figures and captions distinguish validation results from full-population descriptive results throughout. All report plots are generated at 300 dpi from the recorded evidence.")

    r.page("M4.1  Population, cleaning and feature design")
    p = r.p("H2 contains 79,330 City Hotel bookings and 31 source columns. The unit of analysis is a booking, since H2 does not identify unique customers. The recorded PMS values may include reservation amendments. Segments therefore describe the supplied snapshot rather than an event log of original booking decisions.")
    r.note(p, "Nuno António, Ana Almeida, and Luís Nunes, “Hotel booking demand datasets,” Data in Brief 22 (2019), 41–49. DOI 10.1016/j.dib.2018.11.126.", "Dataset article", "https://doi.org/10.1016/j.dib.2018.11.126")
    r.p("The clustering cohort excludes 167 rows with no positive recorded guest count. Missing Children is treated as zero only for this eligibility rule. Within fitted preprocessing, the fitting-set median fills missing Children before party-size engineering. Zero-night bookings, duplicate bookings and valid extreme values remain in the cohort. Raw row 8456, previously excluded for ADR, is restored because price does not define clustering eligibility.")
    r.table("Selected inputs and exact distance construction", ["Input", "Engineering and transform", "K-Means", "GMM"], [
        ["Lead time", "LeadTime → log(1 + x) → fitting mean/SD", "Weight 1", "Weight 1"],
        ["Total nights", "Weekend + weekday nights → log(1 + x) → fitting mean/SD", "Weight 1", "Weight 1"],
        ["Total guests", "Adults + imputed Children + Babies → fitting mean/SD", "Weight 1", "Omitted"],
        ["Special requests", "Square root → fitting mean/SD → ×√0.65", "Weight 0.65", "Omitted"],
        ["Weekend ratio", "Weekend nights / total nights, with zero for a zero-night stay → ×√0.65", "Weight 0.65", "Omitted"],
    ], [1.1, 3.3, 1.2, 1.05])
    r.p("Weights refer to contribution to squared Euclidean distance. A weight of 0.65 is implemented by multiplying the coordinate by √0.65 = 0.80623. The weekend ratio stays on its natural [0, 1] scale. Categories do not enter either selected estimator. Market, customer and room information remain available for post-fit profiles and the shared mixed scoring view.")
    r.sub("How the estimators form groups")
    r.p("K-Means minimizes within-group squared distances by alternating nearest-center assignment and mean-center updates. GMM fits a weighted sum of Gaussian densities using expectation–maximization. Its E-step computes component responsibilities and its M-step updates weights, means and covariances. Diagonal covariance omits within-component cross-covariances in the transformed space. Hard GMM labels choose the largest responsibility; soft membership retains the overlap.")
    r.sub("Baselines and independent preprocessing")
    r.p("The K-Means baseline uses four groups in a 33-column mixed encoding that includes numeric, nominal and recorded-history fields. The GMM baseline uses four diagonal components in the five-dimensional numeric representation. Each candidate learns its own imputation, scaling, encoding and any PCA exclusively from development fitting rows. No clustering cleaning step rewrites the shared supervised dataset.")
    r.p("Feature definitions and fitted lineage are retained in src/clustering/configs/feature_definitions.json and completion/models/<configuration>/features.json. Original-unit profiles preserve missingness for interpretation, so an imputed model value is not presented as an observed guest count.")

    r.page("M4.2  Leakage audit and evaluation boundaries")
    r.table("Population roles", ["Population", "Rows", "Permitted role"], [
        ["Development fitting", "44,329", "Learn preprocessing and estimator parameters"],
        ["Reused validation", "9,499", "Compare representations, counts and stability"],
        ["Historic clustering test", "9,501", "Previously revealed benchmark only"],
        ["Inherited supervised test", "15,833", "Excluded from model selection"],
        ["Complete descriptive cohort", "79,163", "Fit frozen estimators and describe supplied H2"],
    ], [1.85, .7, 4.1])
    r.p("The 63,329 inherited training bookings are partitioned by normalized groups of 15 original clustering inputs, using seed 42 and nominal 70/15/15 proportions. Grouping keeps identical original input signatures together. The historical test was already revealed during the benchmark investigation. Revised models are therefore reported on reused validation without an untouched-test claim.")
    r.table("Controls and remaining limitations", ["Audit item", "Control or interpretation"], [
        ["Outcome and target leakage", "IsCanceled, ADR, ReservationStatus and ReservationStatusDate are blocked from fit and selection."],
        ["Post-booking operational fields", "AssignedRoomType, BookingChanges and DepositType are blocked. Waiting-list duration is deferred without a common observation cutoff."],
        ["Fitted transformations", "Children median, means, SDs, bounded scales, category mappings and PCA are learned on fitting rows only."],
        ["Shared-data protection", "Source hashes are checked. The supervised test CSV is hashed for isolation auditing, not parsed to choose clustering settings."],
        ["Descriptive expansion", "After freezing settings, raw allowlisted predictors enter the complete-cohort estimator fit. This includes rows previously reserved for supervised testing, only for this isolated descriptive task."],
        ["Reduced-input aliases", "5,558/9,499 validation rows match a fitting encoding for selected K-Means; 9,116/9,499 do so for GMM. Original-group separation does not prevent aliases after feature reduction."],
        ["Temporal availability", "Recorded guest, request and stay fields may reflect amendments. Deployment requires a fresh decision-time availability audit."],
    ], [1.55, 5.1], size=9.25)
    r.p("Full-cohort preprocessing remains fitted on the original 44,329 development fitting rows. Only the estimators are refitted on the complete cohort. Full-cohort quality scores are in-sample descriptive evidence and do not estimate future-hotel performance. No later descriptive outcome is fed back into supervised model selection.")

    r.page("M4.3  Metrics and common scoring spaces")
    p = r.p("Unsupervised quality requires several views of compactness, separation, repeatability and interpretability. Cluster labels have no ground-truth accuracy in this study. Calinski–Harabasz (CH) is an additional internal score computed directly from assignments and feature values, so it requires no new estimator fit.")
    r.note(p, "Scikit-learn, “Clustering performance evaluation,” user guide, consulted December 18, 2026. Metric definitions are applied within a fixed evaluation population and feature geometry.", "Official clustering metric guide", "https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation")
    r.table("How the metrics are used", ["Measure", "Direction", "Meaning and comparison rule"], [
        ["Silhouette", "Higher", "Per booking (b − a) / max(a, b), comparing own-group cohesion with the nearest other group. Report mean on the same fixed 3,000-booking panel."],
        ["Davies–Bouldin (DBI)", "Lower", "Average worst ratio of within-group scatter to centroid separation. Compute on all scoring rows."],
        ["Calinski–Harabasz (CH)", "Higher", "Between-group / within-group dispersion, adjusted by group count and row count. Compute on all scoring rows. Compare only within a population and space."],
        ["K-Means inertia", "Lower", "Sum of squared distances to assigned centers on fitting rows. Useful for an elbow within one representation; it normally falls as K increases."],
        ["AIC / BIC", "Lower", "AIC = 2p − 2ℓ; BIC = p log(n) − 2ℓ. Compare GMM densities fitted to the same transformed inputs and rows."],
        ["Validation log-likelihood", "Higher", "Average held-validation log density in the candidate's feature space. Its units change when the representation changes."],
        ["Adjusted Rand index (ARI)", "Higher", "Chance-adjusted agreement between two partitions of the same rows, independent of arbitrary label numbering."],
        ["Matched Jaccard", "Higher", "Intersection / union for matched groups. The weakest group reveals instability hidden by a high overall agreement."],
        ["GMM responsibility / entropy", "Context", "Model-based component membership and normalized uncertainty. Neither is a calibrated probability that a semantic segment is correct."],
    ], [1.35, .65, 4.65], size=9.25)
    r.table("Shared geometries used to compare different pipelines", ["View", "Fixed feature budget"], [
        ["Behaviour reference", "Lead time 25%, nights 20%, guests 15%, requests 15%, weekend share 10%, child-presence flag 10%, parking-request flag 5%. Numeric bounds use the fitting 99th percentile."],
        ["Mixed reference", "75% of the behaviour budget plus nominal MarketSegment 10%, CustomerType 6.5%, ReservedRoomType 5.5%, and Meal 3%."],
    ], [1.35, 5.3])
    r.p("Both reference transforms are fitted once on the development fitting set. Identical rows and identical ordered Silhouette panels are used for every pipeline within a scope. Native-space metrics are useful within a representation. The references encode explicit modelling priorities, so neither constitutes a universally neutral notion of distance.")

    r.page("M4.4  K-Means investigation and count selection")
    r.p("The targeted completion ledger contains 33 K-Means configurations across numeric, mixed and PCA representations, within a total of 69 trials for both algorithms. It supplements the archived 185-trial investigation. The final compact representation was assessed for K = 2–6. The separate behavioural K = 1 inertia anchor is not a compact-representation elbow point.")
    r.figure("02_kmeans_count.png", "K-Means count investigation on the same 44,329 fitting and 9,499 validation bookings. Native and reference curves use different geometries. The dotted line marks the selected K = 4.")
    r.p("Inertia decreases smoothly and does not identify a uniquely decisive elbow. K = 2 gives higher behaviour Silhouette but coarser segments. At K = 4, native Silhouette is 0.275 and the smallest validation group remains 11.23%. Adding groups lowers reference Silhouette and divides existing patterns without a demonstrated operational gain.")
    alt = candidate("kmeans-bounded_numeric-3-lloyd-10")
    chosen = candidate("kmeans-compact-4-lloyd-10")
    r.table("The remaining three- versus four-group choice", ["Candidate", "Behaviour SS", "Mixed SS", "Decision"], [
        ["Bounded numeric, K = 3", f(alt["behaviour_reference_silhouette"]), f(alt["mixed_reference_silhouette"]), "Stronger reference separation, fewer operational distinctions"],
        ["Compact numeric, K = 4", f(chosen["behaviour_reference_silhouette"]), f(chosen["mixed_reference_silhouette"]), "Retains a stable, distinct larger-party group"],
    ], [1.7, .85, .8, 3.3])
    r.p("The final choice is a documented trade-off in favour of useful detail, rather than the maximum Silhouette candidate. Settings are k-means++ initialization, n_init = 10, Lloyd updates, max_iter = 300, tol = 10⁻⁴ and seed 42. The complete-cohort fit converged in 14 iterations, with inertia 151,247.81 in the selected native geometry.")

    r.page("M4.5  GMM component and covariance investigation")
    p = r.p("The 36 GMM trials examine timing, timing-plus-party, requests, transformed numeric and PCA representations, with diagonal, full or tied covariance where specified. The selected model uses two diagonal components on standardized log lead time and log nights. Regularization of 0.005 stabilizes each covariance estimate.")
    r.note(p, "Scikit-learn, “Gaussian mixture models,” user guide, consulted December 18, 2026. AIC/BIC compare fitted density models with a parameter penalty; covariance choice affects model flexibility.", "Official Gaussian mixture guide", "https://scikit-learn.org/stable/modules/mixture.html")
    r.figure("04_gmm_selection.png", "GMM selection criteria within the same two timing inputs. AIC/BIC and validation density favour more flexible models; common behavioural separation favours the broad two-component description.", 6.35)
    rows = []
    for key, title in [("gmm-timing-2-diag-0.005-3", "2 diagonal • selected"), ("gmm-timing-2-full-0.005-3", "2 full"), ("gmm-timing-4-full-0.005-3", "4 full")]:
        row = candidate(key)
        rows.append([title, f(row["aic"], 0), f(row["bic"], 0), f(row["evaluation_log_likelihood"]), f(row["behaviour_reference_silhouette"])])
    r.table("Selected density versus more flexible alternatives", ["Timing model", "AIC", "BIC", "Val. log density", "Behaviour SS"], rows, [1.65, 1.05, 1.05, 1.55, 1.35])
    r.p("In AIC/BIC, p is the number of free model parameters, ℓ is the total fitting log-likelihood and n is the number of fitting bookings. Their development values here cannot be compared directly with full-cohort AIC/BIC, which use a different n.")
    r.p("BIC does not select two diagonal components. Larger and full-covariance models improve density fit while reducing behavioural separation. Two diagonal components were retained for broad timing interpretation, stable assignments and simplicity. The final model uses n_init = 3, kmeans initialization, max_iter = 200, tol = 0.001 and seed 42. Its complete-cohort fit converged in seven EM iterations.")

    r.page("M4.6  Feature sensitivity and the PCA audit")
    r.figure("03_feature_selection.png", "Selected representation alternatives on reused validation. Earlier mixed/PCA partitions have stronger mixed-view separation; timing GMM and compact K-Means address a different behavioural interpretation.", 6.55)
    r.p("The earlier eight-group K-Means anchor has mixed Silhouette 0.229 but behaviour Silhouette −0.055. A simple market partition scores about 0.297 in the mixed view and −0.076 in the behaviour view. Better-looking separation can therefore reflect categorical shifts. The five-PC GMM has a strong behaviour score but its group-subsampling ARI falls to 0.634.")
    r.figure("05_pca.png", "PCA retains 60.0%, 77.9% and 92.1% with 3, 5 and 9 components. In the earlier benchmark PCA, recorded history, market and customer type jointly dominate the squared loadings of the first two axes.", 6.55)
    r.p("PCA is an investigated modelling option and a separate display tool. Neither selected pipeline uses PCA as an estimator input. High retained variance does not establish useful segments. The earlier categorical effect and the stability results explain the move to small numeric representations without dismissing the alternative market-led description.")

    r.page("M4.7  Baseline-to-optimized results")
    r.figure("06_baseline_comparison.png", "Full-cohort descriptive comparison on the same 79,163 bookings. All three optimized pipelines improve Silhouette and DBI over their corresponding baselines in both shared views. Hierarchy evidence is credited to Member 5.", 6.3)
    rows = []
    for model in order:
        b = comp(model, "complete_descriptive_in_sample", "behaviour_reference")
        m = comp(model, "complete_descriptive_in_sample", "mixed_reference")
        rows.append([names[model], f(b["silhouette"]), f(b["davies_bouldin"]), f(m["silhouette"]), f(m["davies_bouldin"])])
    r.table("Full descriptive quality, with a common scoring population", ["Configuration", "Beh. SS ↑", "Beh. DBI ↓", "Mixed SS ↑", "Mixed DBI ↓"], rows, [2.05, 1.1, 1.2, 1.1, 1.2])
    r.p("These improvements combine feature design and estimator choices, so they cannot be attributed to algorithmic tuning alone. Both K-Means fits use four groups, while the optimized GMM and hierarchy reduce four baseline groups to two. The hierarchical tree still uses a 5,000-booking fitting subset, a distinction examined explicitly in M4.14–M4.16.")

    r.page("M4.8  What the projected separation means")
    r.figure("07_projections.png", "The same 3,000 full-cohort panel bookings in a common mixed PCA (top) and each selected model's own PCA (bottom). X marks are fitted native-space centers. GMM contours are 90% probability ellipses under each projected Gaussian, not empirical cluster boundaries.", 5.7)
    r.figure("08_original_axes.png", "Recorded lead time and stay length preserve interpretable units. Colours map to each model's numbered groups. Points are neither jittered nor removed to improve visual separation.", 6.3)
    r.p("Common PCA retains 37.51% of variation; K-Means model PCA retains 63.76%. The GMM rotation retains 100% of its two inputs. Integer nights, guests and requests create repeated coordinates and visible bands. There are only 1,179 distinct lead–night pairs in this panel. Bands and overlapping projections must be interpreted alongside full-space scores and original-unit profiles.")

    r.page("M4.9  Four operational booking profiles")
    r.figure("09_kmeans_distributions.png", "K-Means profiles in recorded units. Curves show within-group bin frequencies; dashed lines describe the whole eligible cohort. Connected bins aid reading and do not imply a continuous fitted density.", 6.55)
    r.table("Final K-Means groups on all 79,163 eligible bookings", ["Group and description", "Bookings", "Share", "Median lead / nights", "Mean guests / requests"], [
        ["0 • Longer stays with requests", "20,211", "25.53%", "84 days / 3", "1.91 / 1.35"],
        ["1 • Larger parties", "9,362", "11.83%", "73 days / 3", "3.22 / 0.97"],
        ["2 • Short-notice short stays", "14,543", "18.37%", "5 days / 1", "1.54 / 0.48"],
        ["3 • Advance bookings with few requests", "35,047", "44.27%", "120 days / 3", "1.80 / 0.00"],
    ], [2.25, .8, .7, 1.45, 1.45])
    r.p("Group 0 can inform service-staffing hypotheses for longer, request-rich stays. Group 1 highlights bedding and room-capacity needs; around 51.4% have a child or infant among bookings with observed composition. Group 2 concentrates rapid turnover and late pickup. Group 3 captures advance block demand with few recorded requests, which may still change before arrival.")
    r.p("Names are assigned after fitting to summarize average patterns. They are not rules that every booking must satisfy. The very low request level in Group 3 is a feature-driven result that should be made explicit when explaining its apparent separation.")

    r.page("M4.10  Timing components and market context")
    r.figure("10_gmm_distributions.png", "GMM hard-group timing profiles. Near-arrival bookings concentrate below 30 lead days; advance arrivals cover a much broader lead-time range.", 6.5)
    r.table("Final two-component GMM hard assignments", ["Component", "Bookings / share", "Median lead / nights", "Mean guests / requests"], [
        ["0 • Advance arrivals", "60,402 / 76.30%", "109 days / 3", "2.00 / 0.52"],
        ["1 • Near-arrival bookings", "18,761 / 23.70%", "6 days / 2", "1.79 / 0.62"],
    ], [1.9, 1.55, 1.6, 1.6])
    r.figure("12_market_profiles.png", "Market composition is inspected after the selected numeric fits. The six rows describe two separate partitions of the same bookings. Categories do not enter either selected estimator.", 6.5)
    r.p("Near-arrival bookings contain 16.8% Direct bookings versus 7.7% overall. K-Means request-rich and larger-party groups are predominantly Online TA, whereas the advance/few-requests group has substantial Groups and Offline TA/TO shares. These associations help name and interpret segments. They do not establish causes or prove a marketing intervention would work.")

    r.page("M4.11  Uncertainty and per-booking separation")
    r.figure("11_uncertainty.png", "Membership diagnostics for all 79,163 GMM assignments. A maximum responsibility below 0.80 flags an ambiguous model allocation. Normalized entropy is zero for decisive membership and one for equal two-component membership.", 6.5)
    r.p("Mean maximum responsibility is 0.921. There are 11,198 bookings (14.15%) below 0.80, rising to 23.19% within the near-arrival hard group. Mean normalized entropy is 0.296. Soft responsibilities are retained for all bookings and can distribute planning totals between components instead of forcing a sharp timing boundary.")
    r.figure("18_silhouette.png", "Actual per-booking Silhouette values in the common behaviour space on the same 3,000-booking full-cohort panel. The dashed line is each model's panel mean. Groups are sorted internally; vertical sizes reflect panel counts.", 6.1)
    r.p(f"Negative Silhouette occurs for {figures['silhouette_panel_checks']['kmeans_optimized']['negative_share']:.2%} of K-Means panel bookings and {figures['silhouette_panel_checks']['gmm_optimized']['negative_share']:.2%} of GMM panel bookings. This signals overlap in this reference view. The plot means exactly reproduce the published 0.209 and 0.283 scores; neither panel percentages nor model responsibilities are classification error rates.")

    r.page("M4.12  Repeatability and full-population refitting")
    r.p("Eight shortlisted configurations were rerun with seeds 17, 31 and 73. Each also received three 80% subsamples of the original fitting groups, preserving whole original-input groups. Preprocessing is relearned for each perturbation and predictions are compared on the same validation bookings.")
    r.figure("13_stability.png", "Seed and group-subsample agreement for selected and alternative models. Three points of each colour are shown per model. ARI summarizes global agreement; weakest matched Jaccard exposes the most affected group.", 6.55)
    rows = []
    for key, title in [("kmeans-compact-4-lloyd-10", "K-Means compact, K = 4"), ("kmeans-bounded_numeric-3-lloyd-10", "K-Means bounded, K = 3"), ("gmm-timing-2-diag-0.005-3", "GMM timing, K = 2"), ("gmm-pca5-3-tied-0.005-3", "GMM five PCs, K = 3")]:
        runs = read_json(DATA / "stability" / f"{key}.json")["runs"]
        rows.append([title, f(min(x["ari"] for x in runs if x["kind"] == "seed")), f(min(x["ari"] for x in runs if x["kind"] == "sample")), f(min(x["min_jaccard"] for x in runs))])
    r.table("Worst agreement across the recorded perturbations", ["Candidate", "Seed ARI", "Sample ARI", "Weakest Jaccard"], rows, [2.6, 1.05, 1.1, 1.9])
    rows = []
    for key in ["kmeans_optimized", "gmm_optimized", "gmm_baseline"]:
        item = result[key]
        rows.append([names[key], f(item["development_to_full_validation_ari"]), f(min(x["jaccard"] for x in item["matched_validation_clusters"]))])
    r.table("Development versus complete-cohort refit, matched on validation IDs", ["Model", "ARI", "Weakest matched Jaccard"], rows, [2.65, 1.2, 2.8])
    r.p("The selected K-Means and GMM partitions remain close after full fitting, with ARIs 0.993 and 0.963. The baseline GMM is much more population-sensitive. These results establish repeatability under the tested perturbations; they do not validate temporal transfer, a different hotel, or business impact. Comparable multi-sample hierarchical stability has not been demonstrated.")

    r.page("M4.13  A fair comparison with hierarchical clustering")
    p = r.p("Member 5's contribution supplies the hierarchical method, search evidence, dendrograms and saved assignments. Its selected compact average-linkage Euclidean tree has two groups. This section compares that pipeline with the selected K-Means and GMM using stable booking IDs and the same scoring implementation.")
    r.note(p, "Member 5, “Member 5 Report,” CSE382 City Hotel project, internal report, 17 pages, especially sections 6–7. Hierarchical results are independently reconciled to outputs/clustering/member5/comparison.csv, search.csv and saved assignments. The selected tree and dendrogram remain Member 5's contribution.")
    r.table("Main comparison controls and fitting differences", ["Property", "K-Means", "GMM", "Hierarchy"], [
        ["Native representation", "5 compact numeric inputs", "2 timing inputs", "5 compact numeric inputs"],
        ["Selected groups", "4", "2", "2"],
        ["Preprocessing fit rows", "44,329", "44,329", "44,329"],
        ["Development estimator fit", "44,329", "44,329", "Same fixed 5,000-row subset"],
        ["Full descriptive estimator", "Refit on 79,163", "Refit on 79,163", "Retain 5,000-row tree"],
        ["New-row assignment", "Nearest fitted centroid", "Largest responsibility", "Nearest group mean in fitted space"],
        ["Tree-sample rows", "Ordinary predictions", "Ordinary predictions", "Keep their tree-cut labels"],
        ["Scoring populations", "9,499 validation and 79,163 full, identical IDs across all methods", "Same", "Same"],
        ["Scoring transforms", "Identical behaviour and mixed references and Silhouette panels", "Same", "Same"],
    ], [1.8, 1.6, 1.4, 1.85], size=9.25)
    r.sub("What the main comparison answers")
    r.p("It compares the existing end-to-end segmentations on common scoring data. Identical evaluation rows, preprocessing scope, reference geometry and metrics make the reported geometric differences interpretable. Different estimator-fitting budgets, representations, group counts and assignment rules remain visible and prevent attribution to the algorithm alone.")
    r.sub("Why the hierarchy uses a sample")
    r.p("A 5,000-booking tree requires about 12.5 million pairwise distances, compared with more than 3 billion for the complete cohort. A uniform sample without replacement, seed 42, keeps this computation practical. The search crosses compact/timing inputs, Ward Euclidean, average Euclidean and average Manhattan linkage, and K = 2–6, for 30 trials.")
    r.p("Every validation group must cover at least 1%. Selection maximizes the lower reference Silhouette, then uses the lower worst DBI and fewer groups to break ties. The nearest-mean extension is an approximation for new rows. It is not a rebuilt full-population dendrogram or exact average-linkage insertion. These fitting differences are retained in the primary comparison and controlled only in part by the extra budget experiment.")

    r.page("M4.14  Three-algorithm quality comparison")
    r.figure("14_optimized_comparison.png", "Selected full-cohort pipelines in both common scoring views. Higher SS/CH and lower DBI are preferable. Different metrics express different geometric preferences, so the figure does not support a single universal winner.", 6.55)
    rows = []
    for space, label in [("behaviour_reference", "Behaviour"), ("mixed_reference", "Mixed")]:
        for model in selected:
            row = comp(model, "complete_descriptive_in_sample", space)
            rows.append([label, names[model].replace(" optimized", ""), f(row["silhouette"]), f(row["davies_bouldin"]), f(row["calinski_harabasz"], 1)])
    r.table("Full descriptive scores on 79,163 bookings", ["View", "Pipeline", "SS ↑", "DBI ↓", "CH ↑"], rows, [1.15, 1.75, 1.1, 1.1, 1.55])
    rows = []
    for model in selected:
        b = comp(model, "reused_validation", "behaviour_reference")
        m = comp(model, "reused_validation", "mixed_reference")
        rows.append([names[model].replace(" optimized", ""), f"{f(b['silhouette'])} / {f(b['davies_bouldin'])}", f"{f(m['silhouette'])} / {f(m['davies_bouldin'])}"])
    r.table("Reused validation on 9,499 bookings, SS / DBI", ["Pipeline", "Behaviour", "Mixed"], rows, [2.2, 2.2, 2.25])
    r.p("Hierarchy has the highest Silhouette and lowest DBI in both views. GMM has the highest CH in both full-cohort views. K-Means preserves four operational distinctions and has lower mixed-view DBI than GMM, despite lower Silhouette. The validation and full-population rankings are similar, while their numerical values belong to different evaluation scopes.")

    r.page("M4.15  Granularity, balance and agreement")
    r.figure("15_cluster_sizes.png", "The final partitions differ in granularity. Cluster numbers and colours are local to each model; matching colours across rows do not imply matched booking groups.", 6.4)
    r.figure("17_agreement.png", "Left, K-Means × hierarchy counts and within-hierarchy column percentages on all eligible bookings. Right, the proportion of GMM timing assignments within each hierarchical group. Group identity is reconciled by booking ID.", 6.4)
    r.p("The hierarchical minority contains 3,427 bookings (4.33%), averaging 3.57 guests and 47.7 lead days, compared with 1.88 guests and 112.7 days in its 95.67% majority. About 90.7% of the hierarchical minority also belongs to the K-Means larger-party segment. Only 33.2% of the broader K-Means larger-party segment lies in that minority.")
    r.p("This overlap suggests related party-size structure with different boundaries. Hierarchy concentrates a distinctive small group while leaving most bookings together. K-Means preserves request and timing distinctions inside that majority. GMM answers a separate timing question. Cluster balance is an interpretation diagnostic, not a requirement that every segment be equally sized.")

    r.page("M4.16  Supplementary equal-fitting-budget check")
    r.p("This extra experiment addresses a narrower fairness question. What happens when each selected estimator is fitted on exactly the same 5,000 bookings? It does not replace the main results or select new models. All final settings and the 44,329-row preprocessing fitting scope remain fixed.")
    r.figure("16_equal_budget.png", "Main development fits versus the shared 5,000-booking estimator-fitting subset, scored on identical validation IDs and panels. Filled circles are main-study values; open squares are supplementary values.", 6.5)
    rows = []
    for name, label in [("kmeans", "K-Means"), ("gmm", "GMM"), ("hierarchical", "Hierarchy")]:
        for space, short in [("behaviour_reference", "Behaviour"), ("mixed_reference", "Mixed")]:
            row = next(x for x in sample if x["algorithm"] == name and x["scoring_space"] == space)
            rows.append([label, short, f(row["silhouette"]), f(row["davies_bouldin"]), f(row["calinski_harabasz"], 1)])
    r.table("Supplementary validation scores, 5,000 estimator-fitting rows each", ["Pipeline", "View", "SS ↑", "DBI ↓", "CH ↑"], rows, [1.35, 1.3, 1.1, 1.2, 1.7])
    r.p("The subset is the exact ordered Member 5 sample, drawn without replacement using seed 42. All estimators run on the same machine with one numerical thread. Each is scored on the same 9,499 validation bookings with the same 3,000 Silhouette panel. The hierarchical validation labels reproduce the published labels exactly.")
    r.p("K-Means behaviour Silhouette changes from 0.199 to 0.200 and GMM from 0.297 to 0.296. The conclusions are therefore insensitive to this one fitting-budget adjustment. Feature spaces, group counts, objectives and prediction rules still differ. A single sample cannot establish algorithm superiority or hierarchical sample stability. No main-study assignments, configurations or fitted artifacts are overwritten.")

    r.page("M4.17  Runtime, limitations and practical use")
    rows = []
    for model in order:
        row = comp(model, "complete_descriptive_in_sample", "behaviour_reference")
        rows.append([names[model], f(row["fit_rows"], 0), f(row["fit_seconds"], 4)])
    r.table("Recorded full-description estimator-fitting times", ["Pipeline", "Estimator fit rows", "Seconds"], rows, [2.8, 2.0, 1.85])
    r.p("Main K-Means/GMM times use two numerical threads and exclude preprocessing and scoring. Hierarchical times measure tree construction on 5,000 rows and exclude cutting, assignment and scoring. Historical measurements can differ by machine and execution context, so this table describes recorded workloads rather than a controlled speed ranking.")
    rows = []
    for name, label in [("kmeans", "K-Means"), ("gmm", "GMM"), ("hierarchical", "Hierarchy")]:
        row = next(x for x in sample if x["algorithm"] == name and x["scoring_space"] == "behaviour_reference")
        rows.append([label, f(row["fit_seconds"], 4), f(row["inference_seconds"], 4)])
    r.table("Same-machine supplementary run, one thread", ["Estimator on 5,000 rows", "Fit seconds", "Predict 9,499 rows, seconds"], rows, [2.7, 1.35, 2.6])
    r.p("The supplementary run controls machine, threads and fitting rows. These are single-run measurements, exclude preparation, and retain each pipeline's selected feature count and fitting objective. Inference timings are too small to support fine-grained performance claims.")
    r.sub("Limits that govern interpretation")
    r.p("Selection reused validation after the historic benchmark test was revealed. Encoded aliases are common after feature reduction. Full-population scores are in-sample; no out-of-period validation or causal business evaluation was performed. The geometric references encode chosen feature weights and internal indices tend to favour compact distance-based groups.")
    r.p("A hierarchical minority can be valuable without being balanced, but its 95.67% majority limits broad segmentation detail. Hierarchical multi-sample stability remains untested. GMM components are a convenient density approximation, and hard names conceal some membership uncertainty. H2 is a single hotel's historical booking snapshot, so deployment requires a timing audit and evaluation on a later, representative population.")
    r.p("For the current project, use K-Means to discuss party, requests and turnover; use GMM to discuss timing and uncertainty; use the hierarchical minority to discuss a concentrated larger-party pattern. Treat proposed operational actions as hypotheses for later validation.")

    r.page("M4.18  Reproducibility and evidence handoff")
    r.p("Run commands from the repository root using the pinned Python 3.13 environment. The recorded numerical stack is Python 3.13.13, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.1 and joblib 1.6.0. requirements.txt pins the project packages. Source hashes and saved model settings are checked before restoring published assignments.")
    r.sub("Restore, verify and demonstrate the selected version")
    r.code(["python -m pip install -r requirements.txt", "python -m src.clustering.completion restore", "python -m unittest discover -s tests -v", "python -m src.clustering.completion_dashboard", "python main.py"])
    r.p("Restore recreates trusted local pipelines and checks their labels and probabilities against the published assignment ledger. The GUI uses saved pipelines for ordinary booking inputs. The standalone outputs/clustering/completion/index.html dashboard works offline without model artifacts and retains the interactive profile and plot controls.")
    r.sub("Reproduce the additional report analysis")
    r.code(["python -m src.clustering.research.report_experiments", "python -m src.clustering.research.report_figures"])
    r.p("These commands use the selected freeze, write only the separate outputs/clustering/report/ directory, and verify that the primary freeze is unchanged. Figures include exact Silhouette-mean checks and booking-ID reconciliations. Repeating the study may change recorded runtimes. Rendering this editable report additionally requires python-docx and Pillow in a publishing environment, then python -m src.clustering.research.build_report and export to PDF in Word or LibreOffice.")
    r.table("Evidence locations relative to the project root", ["Location", "Content"], [
        ["outputs/clustering/completion/", "protocol.json, freeze.json, coverage.json, results.json, search.csv, comparison.csv and assignments.csv"],
        ["completion/models/ and stability/", "Fitted feature lineage, profiles, sampled projections, distributions and perturbation records"],
        ["outputs/clustering/member5/", "Combined 36-row comparison, hierarchical search, assignments, profiles, panels and dendrograms"],
        ["outputs/clustering/report/", "Equal-budget protocol and assignments, sample_budget.csv, figure_checks.json and 18 report figures"],
        ["src/clustering/ and configs/", "Selection, fitting, comparison, profile, dashboard and report-generation source"],
        ["docs/clustering/", "This editable team-report section, matching PDF, technical report and comparison note"],
    ], [2.8, 3.85], size=9.25)
    r.p("The historical review benchmark is preserved at commit 64613329d2471e3e773d586559bde2753675dea7, with compact evidence in outputs/clustering/review_benchmark/. Locally serialized pipelines, caches and virtual environments are excluded from Git and the course ZIP. No extra copies of datasets or model binaries are needed for this report.")

    r.page("M4.19  Requirement coverage and final assessment")
    p = r.p("The supplied project description governs course requirements. This contribution covers the following clustering deliverables; combined supervised analysis, packaging and the live presentation remain team tasks. The hierarchical algorithm and its dendrogram are supplied by Member 5 and are cited rather than claimed as Member 4's implementation.")
    r.note(p, "CSE382, “Project Description and Milestones,” supplied course brief, especially sections 6, 9–13 and 16–20. This mapping identifies contribution evidence; it does not certify completion of every teammate's deliverable.")
    r.table("Clustering contribution coverage", ["Course item", "Report evidence", "Runnable or saved evidence"], [
        ["H2-only segmentation and cleaning", "M4.1–M4.2", "Eligibility ledger, raw-ID reconciliation and allowlisted source contract"],
        ["Outcome-independent features and leakage audit", "M4.1–M4.2", "Feature lineage, protected hashes and frozen protocol"],
        ["K-Means baseline and optimization", "M4.4, M4.7", "33 K-Means trials, chosen configuration, both complete-cohort fits"],
        ["GMM baseline and optimization", "M4.5, M4.7, M4.11", "36 GMM trials, responsibilities, likelihood, AIC/BIC and uncertainty"],
        ["Counts, required quality indices and runtime", "M4.3–M4.5, M4.14, M4.17", "SS/DBI, extra CH, inertia and timing ledgers with scoring scope"],
        ["PCA and visual interpretation", "M4.6, M4.8–M4.11", "Retained variance, original axes, centres, ellipses and loading audit"],
        ["Complete K-Means coverage", "Opening, M4.1, M4.7, M4.9", "79,163 assignments per selected and baseline configuration; zero silent drops"],
        ["Third clustering algorithm comparison", "M4.13–M4.16", "Member 5 baseline/selected hierarchy, shared comparisons and extra 5,000-row check"],
        ["Usable viewer and reproducibility", "M4.18", "Offline HTML, team GUI, restore/inference CLI and verified evidence paths"],
        ["Submission handoff", "M4.18", "Source, configuration and results retained; serialized models and caches omitted"],
    ], [2.0, 1.4, 3.25], size=9.25)
    r.sub("Final assessment")
    r.p("The current contribution supports a defensible final submission. The analysis explains why earlier plots looked more separated, tests representation and count alternatives, quantifies repeatability and uncertainty, and preserves complete descriptive coverage. The final four-group K-Means and two-component GMM are supported choices for different operational questions.")
    r.p("The evidence does not identify a universally best clustering algorithm. Hierarchy leads on common Silhouette and DBI, GMM leads on full-cohort CH, and K-Means supplies additional party and request distinctions. The extra equal-budget experiment preserves this interpretation. Further tuning is not required to complete this report; any future deployment study should prioritize temporal validation and measured operational usefulness.")
    r.p("All figures and numerical tables are derived from the frozen study and the explicitly separated report supplement. No selected configuration, main assignment ledger or teammate artifact is changed by the report build.")
    assert r.figures == 18
    r.save()


if __name__ == "__main__":
    main()
