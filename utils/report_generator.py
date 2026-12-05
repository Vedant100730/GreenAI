"""Create a compact PDF summary from one persisted experiment."""
from io import BytesIO


def generate_pdf_report(experiment: dict) -> bytes:
    """Build a report using recorded values only; missing measurements say unavailable."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    result = experiment.get("result", {})
    hardware = experiment.get("hardware", {})
    config = experiment.get("config", {})
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 54
    pdf.setFont("Helvetica-Bold", 17)
    pdf.drawString(48, y, "Green AI Optimizer - Experiment Report")
    y -= 32
    values = [
        ("Experiment ID", experiment.get("id", "unsaved")),
        ("Recorded", experiment.get("created_at", "not recorded")),
        ("Model", experiment.get("model_name", "unknown")),
        ("Dataset", experiment.get("dataset", "unknown")),
        ("Accuracy", _format(result.get("accuracy"), "{:.2%}")),
        ("Mean inference latency", _format(result.get("mean_latency_ms"), "{:.4f} ms/example")),
        ("Throughput", _format(result.get("throughput_per_second"), "{:.2f} examples/s")),
        ("Energy / 1,000 inferences", _format(result.get("energy_wh_per_1000_inferences"), "{:.8g} Wh")),
        ("Estimated CO2", _format(result.get("co2_kg"), "{:.8g} kg")),
        ("Energy note", result.get("warning") or "CodeCarbon estimates; not a laboratory measurement."),
        ("Platform", hardware.get("platform", "unknown")),
        ("Processor", hardware.get("processor", "unknown")),
        ("Configuration", str(experiment.get("config", {}))),
        ("Optimization", str(config.get("optimization", "not recorded"))),
        ("Break-even inferences", str(result.get("break_even_inferences", "unavailable"))),
        ("Green AI Score", str(result.get("green_ai_score", "unavailable"))),
        ("Pareto status", str(result.get("pareto_status", "unavailable"))),
        ("Recommendation", str(result.get("recommendation", "not recorded"))),
    ]
    pdf.setFont("Helvetica", 10)
    for label, value in values:
        if y < 60:
            pdf.showPage()
            y = height - 54
            pdf.setFont("Helvetica", 10)
        pdf.drawString(48, y, f"{label}: {value}")
        y -= 22
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(48, 40, "Energy and emissions are estimates for the machine that ran this experiment.")
    pdf.save()
    return buffer.getvalue()


def _format(value, template: str) -> str:
    return template.format(value) if isinstance(value, (int, float)) else "Unavailable"
