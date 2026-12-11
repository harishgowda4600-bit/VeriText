
import sys
from pathlib import Path

from flask import (
    Flask, render_template, request,
    redirect, url_for, flash
)
from werkzeug.utils import secure_filename

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from src.training.predict import predict_text
from webapp.extractors import extract_text
from webapp.database import (
    initialize_database,
    save_prediction,
    get_all_history,
    get_dashboard_stats,
    delete_history
)


app = Flask(__name__)

app.secret_key = "veritext-local-development-key"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "pdf", "doc", "docx",
    "png", "jpg", "jpeg", "webp"
}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# Initialize database
initialize_database()


@app.route("/")
def dashboard():
    stats = get_dashboard_stats()
    history = get_all_history()[:5]

    return render_template(
        "dashboard.html",
        stats=stats,
        history=history,
        page="dashboard"
    )


@app.route("/analyze", methods=["GET", "POST"])
def analyze():

    if request.method == "POST":

        uploaded_file = request.files.get("file")

        if not uploaded_file or uploaded_file.filename == "":
            flash("Please select a file.", "error")
            return redirect(url_for("analyze"))

        original_filename = secure_filename(uploaded_file.filename)

        if not allowed_file(original_filename):
            flash("Unsupported file format.", "error")
            return redirect(url_for("analyze"))

        try:
            file_bytes = uploaded_file.read()

            if not file_bytes:
                flash("The uploaded file is empty.", "error")
                return redirect(url_for("analyze"))

            extracted_text = extract_text(
                original_filename,
                file_bytes
            )

            if not extracted_text.strip():
                flash("No readable text was found in this file.", "error")
                return redirect(url_for("analyze"))

            return render_template(
                "analyze.html",
                extracted_text=extracted_text,
                filename=original_filename,
                page="analyze"
            )

        except Exception as error:
            flash(str(error), "error")
            return redirect(url_for("analyze"))

    return render_template(
        "analyze.html",
        extracted_text="",
        filename="",
        page="analyze"
    )


@app.route("/predict", methods=["POST"])
def predict():

    text = request.form.get("text", "").strip()
    filename = request.form.get("filename", "Pasted Text")

    if not text:
        flash("Please enter text to analyze.", "error")
        return redirect(url_for("analyze"))

    try:
        result = predict_text(text)

        save_prediction(result, filename)

        return render_template(
            "result.html",
            result=result,
            filename=filename,
            page="result"
        )

    except Exception as error:
        flash(f"Prediction failed: {error}", "error")
        return redirect(url_for("analyze"))


@app.route("/history")
def history():
    records = get_all_history()

    return render_template(
        "history.html",
        history=records,
        page="history"
    )


@app.route("/history/delete/<int:record_id>", methods=["POST"])
def remove_history(record_id):
    delete_history(record_id)
    flash("History record deleted.", "success")
    return redirect(url_for("history"))


@app.route("/model")
def model_details():
    return render_template(
        "model_details.html",
        page="model"
    )


@app.route("/about")
def about():
    return render_template(
        "about.html",
        page="about"
    )


@app.errorhandler(413)
def file_too_large(error):
    flash("File size exceeds the 10 MB limit.", "error")
    return redirect(url_for("analyze"))


if __name__ == "__main__":
    app.run(debug=True)
