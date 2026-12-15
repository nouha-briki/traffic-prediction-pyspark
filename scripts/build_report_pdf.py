from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "rapport.pdf"


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Projet Big Data - Prediction du trafic I-94", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Rapport academique", styles["Heading1"]),
        Paragraph("Ce rapport presente les choix, les resultats reels et les limites du projet Metro Interstate Traffic Volume.", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("1. Dataset", styles["Heading2"]),
        Paragraph("Dataset officiel UCI ID 492. 48 177 observations valides apres le nettoyage, periode du 2 octobre 2012 au 1er octobre 2018.", styles["BodyText"]),
        Paragraph("2. Methode", styles["Heading2"]),
        Paragraph("PySpark, Spark DataFrames, fenetres temporelles, Spark MLlib, split chronologique 80/20 et classification en quatre quantiles.", styles["BodyText"]),
        Paragraph("3. Resultats de regression", styles["Heading2"]),
    ]
    table = Table([
        ["Variante", "Modele", "RMSE", "MAE", "R2"],
        ["Avec lags", "Random Forest", "282.51", "179.27", "0.9794"],
        ["Sans lags", "Random Forest", "527.40", "297.20", "0.9281"],
    ])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#44546A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [table, Spacer(1, 12), Paragraph("4. Classification", styles["Heading2"]),
              Paragraph("Random Forest: accuracy 85.86 %, F1 85.89 %. Seuils issus du train: 1150, 3303 et 4906.", styles["BodyText"]),
              Paragraph("5. Streaming", styles["Heading2"]),
              Paragraph("Le streaming a traite 41 fichiers CSV et produit 41 fichiers JSON de predictions dans reports/results/stream_predictions/. Les checkpoints sont conserves dans checkpoints/.", styles["BodyText"]),
              Paragraph("6. Limites", styles["Heading2"]),
              Paragraph("Une seule autoroute, donnees historiques 2012-2018, granulometrie horaire, pas d'accidents ni travaux, simulation locale et informations meteorologiques limitees.", styles["BodyText"]),
              Paragraph("7. Conclusion", styles["Heading2"]),
              Paragraph("Les variables historiques apportent une forte amelioration. Le modele sans lags reste utilisable pour la simulation continue.", styles["BodyText"])]
    SimpleDocTemplate(str(OUTPUT), pagesize=A4).build(story)


if __name__ == "__main__":
    build()
