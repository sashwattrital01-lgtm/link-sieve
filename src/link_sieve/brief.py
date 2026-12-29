"""One-page review brief. The planner, UI and report share one calculation."""

from io import BytesIO
from textwrap import wrap

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from link_sieve.engine import ScenarioRequest, evaluate_capture_curve
from link_sieve.evidence import EvidenceBundle
from link_sieve.planner import Plan

INK = "#152438"
MUTED = "#475b70"
GREEN = "#067c72"
PURPLE = "#7453bf"
MODELS = {"logreg": "Logistic regression", "hist_gbdt": "Boosted trees"}


def render_brief(bundle: EvidenceBundle, request: ScenarioRequest, plan: Plan) -> bytes:
    stream = BytesIO()
    doc = Canvas(stream, pagesize=(600, 820), invariant=True)
    doc.setTitle("LinkSieve | Review plan " + plan.plan_id)
    doc.setAuthor("LinkSieve")
    summary = plan.scenario
    run = summary.run
    m = summary.models[run.ranker]
    goal = plan.goals[run.ranker]
    alt = "hist_gbdt" if run.ranker == "logreg" else "logreg"
    peer = summary.models[alt]

    def line(x, y, content, size=10, color=INK, bold=False):
        doc.setFillColor(HexColor(color))
        doc.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        doc.drawString(x, 820 - y, str(content))

    def rule(y):
        doc.setStrokeColor(HexColor("#d4dee7"))
        doc.setLineWidth(0.65)
        doc.line(40, 820 - y, 560, 820 - y)

    def rate(r):
        return f"{r.value:.1%}" if r.defined else "N/A"

    doc.setFillColor(HexColor(INK))
    doc.rect(0, 708, 600, 112, stroke=0, fill=1)
    line(40, 33, "LINKSIEVE    /    SECURITY ANALYTICS", 10, "#68e7cb", True)
    line(40, 69, "Phishing review plan", 25, "#ffffff", True)
    line(
        40,
        93,
        f"{run.start_date}  to  {run.end_date}    /    {run.inclusive_days} days    /    {run.daily_slots:,} reviews per day    /    {run.budget:,} slots",
        10,
        "#dbebfa",
    )
    line(40, 141, "SCENARIO", 10, GREEN, True)
    group = "Matched homepages" if request.filters.matched else "All test links"
    line(
        40,
        162,
        f"{group}   /   {run.cohort_rows:,} links   /   {run.cohort_phishing:,} phishing   /   Minimum score {run.threshold:g}",
        11,
        INK,
        True,
    )
    filters = []
    for k, v in request.filters.normalized().items():
        if k == "matched" or v is None or v == []:
            continue
        filters.append(
            k.replace("_", " ") + " = " + (", ".join(v) if isinstance(v, list) else str(v))
        )
    details = "  |  ".join(filters) or "No additional filters"
    for i, part in enumerate(wrap(details, width=107)):
        line(40, 181 + 11 * i, part, 9, MUTED)
    rule(216)
    for x, title in zip(
        [40, 220, 287, 345, 420, 493],
        ["Model", "Reviews", "Caught", "Missed", "False alarms", "Precision"],
    ):
        line(x, 237, title, 9, MUTED, True)
    for y, r, color in [(260, m, GREEN), (281, peer, PURPLE)]:
        for x, v in zip(
            [40, 220, 287, 345, 420, 493],
            [
                MODELS[r.model_id],
                f"{r.selected_count:,}",
                f"{r.tp:,}",
                f"{r.fn:,}",
                f"{r.fp:,}",
                rate(r.precision),
            ],
        ):
            line(x, y, v, 10, color, True)
    rule(298)
    line(40, 328, f"Captured {rate(m.recall)} of known phishing", 16, INK, True)
    line(
        40,
        348,
        "Full ranked queues before the score floor. The dot shows the active review cutoff.",
        10,
        MUTED,
    )
    if run.cohort_phishing:
        curves = evaluate_capture_curve(bundle, request, points=180)
        for tick in range(0, 101, 25):
            top = 490 - 1.17 * tick
            rule(top)
            line(14, top + 3, f"{tick}%", 8, MUTED)
        for ranker, color in [(run.ranker, GREEN), (alt, PURPLE)]:
            path = doc.beginPath()
            path.moveTo(40, 330)
            for pt in curves.models[ranker]:
                path.lineTo(40 + 520 * pt.cohort_fraction, 330 + 117 * (pt.recall or 0))
            doc.setStrokeColor(HexColor(color))
            doc.setLineWidth(1.8)
            doc.setDash([] if ranker == run.ranker else [4, 3])
            doc.drawPath(path)
        doc.setDash([])
        doc.setFillColor(HexColor(GREEN))
        doc.circle(
            40 + 520 * m.selected_count / run.cohort_rows,
            330 + 117 * (m.recall.value or 0),
            4,
            stroke=0,
            fill=1,
        )
        line(40, 508, "0 reviews", 9, MUTED)
        line(476, 508, f"{run.cohort_rows:,} reviews", 9, MUTED)
    else:
        line(40, 401, "No phishing cases in this cohort. Capture is undefined.")
    line(
        40,
        542,
        f"Target  /  {plan.target_percent}% capture with {MODELS[run.ranker]}",
        13,
        INK,
        True,
    )
    if goal.status == "reachable":
        line(
            40,
            564,
            f"Minimum {goal.minimum_reviews:,} reviews, or {goal.daily_slots:,} per day. Other tie orders may require up to {goal.worst_order_slots:,} per day.",
            10,
        )
    elif goal.status == "floor":
        line(
            40,
            564,
            f"The floor admits {goal.eligible_hits:,} phishing cases. Lower it to {goal.floor_limit:g} or less to reach the target.",
            10,
        )
    else:
        line(40, 564, "No phishing cases in the selected cohort.", 10)
    line(
        40,
        584,
        f"{m.unselected_breakdown.deferred_capacity_phishing:,} missed due to capacity. {m.unselected_breakdown.below_threshold_phishing:,} missed below the floor.",
        10,
    )
    rule(607)
    line(40, 634, "READING THE RESULT", 10, GREEN, True)
    for i, t in enumerate(
        [
            "Dates size a staffing budget on an undated, held-out cohort. Scores determine rank, then opaque IDs",
            "break ties. Unreviewed links have no safety guarantee. The source has strong collection bias.",
            "The matched test restricts both classes to HTTPS www homepages. It also changes class prevalence.",
            "These historical outcomes do not predict future arrivals or guarantee performance in a new inbox.",
        ]
    ):
        line(40, 654 + 15 * i, t, 10, MUTED)
    rule(723)
    line(
        40,
        746,
        "Source: A. Prasad and S. Chandra, UCI PhiUSIIL (967), CC BY 4.0. Derived scores and aggregates.",
        9,
        MUTED,
    )
    doc.linkURL(bundle.manifest["source"]["page_url"], (40, 67, 540, 86), relative=0)
    line(
        40,
        768,
        f"{run.run_id}    /    {run.evidence_version}    /    goal {plan.target_percent}%",
        9,
        INK,
        True,
    )
    line(40, 788, "Source SHA-256  " + bundle.manifest["source"]["zip_sha256"], 8, MUTED)
    doc.save()
    return stream.getvalue()
