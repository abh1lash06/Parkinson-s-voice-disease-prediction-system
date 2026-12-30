"""VoiceScreen — Voice-based Parkinson's screening estimate prototype (Flask, port 3000)."""

from __future__ import annotations

import os
import secrets
from functools import wraps
from typing import Any, Callable, Dict, Optional

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from voicescreen.audio import (
    AudioValidationError,
    extract_features_from_wav,
    process_uploaded_audio,
)
from voicescreen.db import (
    close_db,
    create_screening_result,
    create_user,
    delete_all_results_for_user,
    delete_result_for_user,
    get_screening_result_for_user,
    get_user_by_email,
    get_user_by_id,
    init_db,
    list_results_for_user,
    update_user_profile,
    verify_user_credentials,
)
from voicescreen.ml import (
    get_feature_display_rows,
    load_model_metrics,
    predict_screening,
)
from voicescreen.pdf_report import generate_pdf_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_AUDIO_DIR = os.path.join(BASE_DIR, "sample_audio")

READING_PROMPTS = [
    "The rainbow is a division of white light into many beautiful colors.",
    "Today is a bright and sunny day for a calm walk outside.",
    "Please call Stella and ask her to bring these things with her from the store.",
]

SAMPLE_CLIPS = [
    {
        "id": "vowel_high",
        "filename": "sample_vowel_high.wav",
        "test_type": "vowel",
        "label": "Held-Out Vowel Sample (PD Cohort)",
        "prompt_text": "Sustained /a/ vowel (5–10 seconds)",
    },
    {
        "id": "vowel_low",
        "filename": "sample_vowel_low.wav",
        "test_type": "vowel",
        "label": "Held-Out Vowel Sample (Control Cohort)",
        "prompt_text": "Sustained /a/ vowel (5–10 seconds)",
    },
    {
        "id": "reading_low",
        "filename": "sample_reading_low.wav",
        "test_type": "reading",
        "label": "Held-Out Reading Sample (Control Cohort)",
        "prompt_text": "Read passage aloud (up to 10 seconds)",
    },
    {
        "id": "reading_high",
        "filename": "sample_reading_high.wav",
        "test_type": "reading",
        "label": "Held-Out Reading Sample (PD Cohort)",
        "prompt_text": "Read passage aloud (up to 10 seconds)",
    },
]


def _load_or_create_secret_key(base_dir: str) -> str:
    env_key = os.environ.get("VOICESCREEN_SECRET_KEY") or os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    secret_file = os.path.join(base_dir, "instance", ".secret_key")
    os.makedirs(os.path.dirname(secret_file), exist_ok=True)
    if os.path.exists(secret_file):
        with open(secret_file, "r", encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    key = secrets.token_hex(32)
    with open(secret_file, "w", encoding="utf-8") as f:
        f.write(key)
    return key


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=_load_or_create_secret_key(BASE_DIR),
        DATABASE=os.path.join(BASE_DIR, "instance", "voicescreen.db"),
        MAX_CONTENT_LENGTH=15 * 1024 * 1024,  # 15 MB upload cap
    )
    if test_config:
        app.config.update(test_config)

    app.teardown_appcontext(close_db)

    with app.app_context():
        init_db(app.config["DATABASE"])

    def current_user() -> Optional[Dict[str, Any]]:
        uid = session.get("user_id")
        if not uid:
            return None
        return get_user_by_id(int(uid))

    @app.context_processor
    def inject_globals() -> Dict[str, Any]:
        return {
            "user": current_user(),
            "model_metrics": load_model_metrics(),
        }

    def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(view)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not session.get("user_id") or current_user() is None:
                session.clear()
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Authentication required."}), 401
                flash("Please sign in to access VoiceScreen.", "warning")
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapped

    # ---------------- Public Pages ----------------

    @app.route("/favicon.ico")
    def favicon() -> Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<rect width="64" height="64" rx="14" fill="#0b2545"/>'
            '<path d="M14 34h8l5-14 8 24 6-16 4 6h5" fill="none" '
            'stroke="#2dd4bf" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>'
            "</svg>"
        )
        return Response(svg, mimetype="image/svg+xml")

    @app.route("/")
    def home() -> str:
        return render_template("home.html")

    @app.route("/register", methods=["GET", "POST"])
    def register() -> Any:
        if current_user():
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            full_name = (request.form.get("full_name") or "").strip()
            email = (request.form.get("email") or "").strip().lower()
            password = request.form.get("password") or ""
            age_raw = (request.form.get("age") or "").strip()

            if not full_name or not email or not password:
                flash("Full name, email, and password are required.", "error")
                return render_template("register.html"), 400
            if len(password) < 8:
                flash("Password must be at least 8 characters.", "error")
                return render_template("register.html"), 400
            if get_user_by_email(email):
                flash("An account with that email already exists.", "error")
                return render_template("register.html"), 400

            age: Optional[int] = None
            if age_raw:
                try:
                    age = int(age_raw)
                    if age < 18 or age > 120:
                        raise ValueError()
                except ValueError:
                    flash("Please enter a valid age between 18 and 120.", "error")
                    return render_template("register.html"), 400

            user_id = create_user(email=email, full_name=full_name, password=password, age=age)
            session.clear()
            session["user_id"] = user_id
            flash("Account created. Welcome to VoiceScreen!", "success")
            return redirect(url_for("dashboard"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        if current_user():
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            email = (request.form.get("email") or "").strip().lower()
            password = request.form.get("password") or ""
            user = verify_user_credentials(email, password)
            if not user:
                flash("Invalid email or password.", "error")
                return render_template("login.html"), 401
            session.clear()
            session["user_id"] = user["id"]
            flash(f"Welcome back, {user['full_name']}.", "success")
            return redirect(url_for("dashboard"))

        return render_template("login.html")

    @app.route("/logout", methods=["GET", "POST"])
    def logout() -> Any:
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("home"))

    # ---------------- Authenticated App Pages ----------------

    @app.route("/dashboard")
    @login_required
    def dashboard() -> str:
        user = current_user()
        assert user is not None
        recent_results = list_results_for_user(user["id"], limit=5)
        all_results = list_results_for_user(user["id"])
        return render_template(
            "dashboard.html",
            recent_results=recent_results,
            total_count=len(all_results),
        )

    @app.route("/test/vowel")
    @login_required
    def test_vowel() -> str:
        samples = [
            s
            for s in SAMPLE_CLIPS
            if s["test_type"] == "vowel"
            and os.path.exists(os.path.join(SAMPLE_AUDIO_DIR, s["filename"]))
        ]
        return render_template("test_vowel.html", samples=samples)

    @app.route("/test/reading")
    @login_required
    def test_reading() -> str:
        samples = [
            s
            for s in SAMPLE_CLIPS
            if s["test_type"] == "reading"
            and os.path.exists(os.path.join(SAMPLE_AUDIO_DIR, s["filename"]))
        ]
        return render_template(
            "test_reading.html",
            prompts=READING_PROMPTS,
            default_prompt=READING_PROMPTS[0],
            samples=samples,
        )

    @app.route("/results/<int:result_id>")
    @login_required
    def view_result(result_id: int) -> str:
        user = current_user()
        assert user is not None
        result = get_screening_result_for_user(result_id, user["id"])
        if not result:
            abort(404)
        feature_rows = get_feature_display_rows(result["features"])
        return render_template(
            "result.html",
            result=result,
            feature_rows=feature_rows,
        )

    @app.route("/results/<int:result_id>/pdf")
    @login_required
    def download_result_pdf(result_id: int) -> Response:
        user = current_user()
        assert user is not None
        result = get_screening_result_for_user(result_id, user["id"])
        if not result:
            abort(404)
        pdf_bytes = generate_pdf_report(result, user)
        filename = f"VoiceScreen_{result.get('result_code', result_id)}.pdf"
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.route("/history")
    @login_required
    def history() -> str:
        user = current_user()
        assert user is not None
        results = list_results_for_user(user["id"])
        return render_template("history.html", results=results)

    @app.route("/history/<int:result_id>/delete", methods=["POST"])
    @login_required
    def delete_history_item(result_id: int) -> Any:
        user = current_user()
        assert user is not None
        deleted = delete_result_for_user(result_id, user["id"])
        if not deleted:
            abort(404)
        flash("Screening result deleted.", "info")
        return redirect(url_for("history"))

    def _build_profile_context(user: Dict[str, Any]) -> Dict[str, Any]:
        results = list_results_for_user(user["id"], limit=50)
        total_recordings = len(results)
        latest_result = results[0] if results else None
        last_screening_date = (
            latest_result["created_at"][:10] if latest_result else None
        )
        quality_scores = [
            float(r.get("features", {}).get("voiced_fraction", 0.0)) * 100.0
            for r in results
            if isinstance(r.get("features"), dict)
            and r["features"].get("voiced_fraction") is not None
        ]
        avg_quality_score = (
            round(sum(quality_scores) / len(quality_scores), 1)
            if quality_scores
            else None
        )
        trend_points = [
            {
                "id": r["id"],
                "date": r["created_at"][:10],
                "likelihood_pct": float(r["likelihood_pct"]),
                "jitter": round(float(r.get("features", {}).get("jitter", 0.0)) * 100.0, 2),
                "shimmer": round(float(r.get("features", {}).get("shimmer", 0.0)) * 100.0, 2),
                "hnr": round(float(r.get("features", {}).get("hnr", 0.0)), 1),
                "test_type": r["test_type"],
            }
            for r in reversed(results[:10])
        ]
        return {
            "results": results[:6],
            "total_recordings": total_recordings,
            "last_screening_date": last_screening_date,
            "latest_result": latest_result,
            "avg_quality_score": avg_quality_score,
            "trend_points": trend_points,
        }

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile() -> Any:
        user = current_user()
        assert user is not None

        if request.method == "POST":
            full_name = (request.form.get("full_name") or "").strip()
            age_raw = (request.form.get("age") or "").strip()
            notes = (request.form.get("notes") or "").strip()
            new_password = request.form.get("new_password") or ""

            if not full_name:
                flash("Full name cannot be empty.", "error")
                return render_template("profile.html", **_build_profile_context(user)), 400

            age: Optional[int] = None
            if age_raw:
                try:
                    age = int(age_raw)
                    if age < 18 or age > 120:
                        raise ValueError()
                except ValueError:
                    flash("Age must be a number between 18 and 120.", "error")
                    return render_template("profile.html", **_build_profile_context(user)), 400

            if new_password and len(new_password) < 8:
                flash("New password must be at least 8 characters.", "error")
                return render_template("profile.html", **_build_profile_context(user)), 400

            update_user_profile(
                user_id=user["id"],
                full_name=full_name,
                age=age,
                notes=notes,
                new_password=new_password or None,
            )
            flash("Profile updated successfully.", "success")
            return redirect(url_for("profile"))

        return render_template("profile.html", **_build_profile_context(user))

    @app.route("/profile/delete-data", methods=["POST"])
    @login_required
    def profile_delete_data() -> Any:
        user = current_user()
        assert user is not None
        deleted_count = delete_all_results_for_user(user["id"])
        flash(
            f"Deleted {deleted_count} screening record(s) from your profile.",
            "success",
        )
        return redirect(url_for("profile"))

    @app.route("/profile/export", methods=["GET"])
    @login_required
    def profile_export() -> Any:
        user = current_user()
        assert user is not None
        results = list_results_for_user(user["id"], limit=500)
        payload = {
            "profile": {
                "full_name": user["full_name"],
                "email": user["email"],
                "age": user.get("age"),
                "notes": user.get("notes"),
                "created_at": user["created_at"],
            },
            "screenings": [
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "test_type": r["test_type"],
                    "likelihood_pct": r["likelihood_pct"],
                    "confidence_pct": r["confidence_pct"],
                    "risk_band": r["risk_band"],
                    "duration_sec": r.get("duration_sec"),
                    "features": r.get("features"),
                }
                for r in results
            ],
        }
        return Response(
            json.dumps(payload, indent=2),
            mimetype="application/json",
            headers={
                "Content-Disposition": "attachment; filename=voicescreen-my-data.json"
            },
        )

    # ---------------- Audio Analysis & Sample Endpoints ----------------

    @app.route("/api/samples", methods=["GET"])
    @login_required
    def api_samples() -> Response:
        available = [
            {
                "id": s["id"],
                "test_type": s["test_type"],
                "label": s["label"],
                "prompt_text": s["prompt_text"],
            }
            for s in SAMPLE_CLIPS
            if os.path.exists(os.path.join(SAMPLE_AUDIO_DIR, s["filename"]))
        ]
        return jsonify({"samples": available})

    @app.route("/api/analyze", methods=["POST"])
    @login_required
    def api_analyze() -> Any:
        user = current_user()
        assert user is not None

        test_type = (request.form.get("test_type") or "vowel").strip().lower()
        if test_type not in {"vowel", "reading"}:
            return jsonify({"error": "Invalid test_type. Must be 'vowel' or 'reading'.", "code": "invalid_test_type"}), 422

        speech_mode = 1 if test_type == "reading" else 0
        prompt_text = (request.form.get("prompt_text") or "").strip()
        input_source = (request.form.get("input_source") or "upload").strip().lower()
        if input_source not in {"microphone", "upload"}:
            input_source = "upload"

        uploaded = request.files.get("audio")
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "No audio file provided.", "code": "missing_file"}), 422

        file_bytes = uploaded.read()
        try:
            analysis = process_uploaded_audio(
                file_bytes=file_bytes,
                original_filename=uploaded.filename,
                speech_mode=speech_mode,
            )
            likelihood_pct, confidence_pct, risk_band = predict_screening(
                analysis.feature_vector
            )
            saved = create_screening_result(
                user_id=user["id"],
                test_type=test_type,
                prompt_text=prompt_text,
                input_source=input_source,
                raw_duration_sec=analysis.raw_duration_sec,
                trimmed_duration_sec=analysis.trimmed_duration_sec,
                likelihood_pct=likelihood_pct,
                confidence_pct=confidence_pct,
                risk_band=risk_band,
                features=analysis.features,
            )
        except AudioValidationError as exc:
            return jsonify({"error": exc.message, "code": exc.code}), 422
        except Exception as exc:
            app.logger.exception("Unhandled error in /api/analyze")
            return jsonify({"error": f"Server audio processing error: {exc}", "code": "server_error"}), 500

        return jsonify(
            {
                "result_id": saved["id"],
                "result_code": saved["result_code"],
                "likelihood_pct": saved["likelihood_pct"],
                "confidence_pct": saved["confidence_pct"],
                "risk_band": saved["risk_band"],
                "redirect_url": url_for("view_result", result_id=saved["id"]),
            }
        )

    @app.route("/api/analyze/sample", methods=["POST"])
    @login_required
    def api_analyze_sample() -> Any:
        user = current_user()
        assert user is not None

        payload = request.get_json(silent=True) or request.form
        sample_id = (payload.get("sample_id") or "").strip()
        sample = next((s for s in SAMPLE_CLIPS if s["id"] == sample_id), None)
        if not sample:
            return jsonify({"error": "Unknown sample clip ID.", "code": "invalid_sample"}), 422

        sample_path = os.path.join(SAMPLE_AUDIO_DIR, sample["filename"])
        if not os.path.exists(sample_path):
            return jsonify({"error": "Sample audio file not found on disk.", "code": "missing_sample"}), 404

        speech_mode = 1 if sample["test_type"] == "reading" else 0
        try:
            analysis = extract_features_from_wav(
                sample_path, speech_mode=speech_mode, validate=True
            )
        except AudioValidationError as exc:
            return jsonify({"error": exc.message, "code": exc.code}), 422

        likelihood_pct, confidence_pct, risk_band = predict_screening(
            analysis.feature_vector
        )
        saved = create_screening_result(
            user_id=user["id"],
            test_type=sample["test_type"],
            prompt_text=sample["prompt_text"],
            input_source="sample",
            raw_duration_sec=analysis.raw_duration_sec,
            trimmed_duration_sec=analysis.trimmed_duration_sec,
            likelihood_pct=likelihood_pct,
            confidence_pct=confidence_pct,
            risk_band=risk_band,
            features=analysis.features,
        )

        return jsonify(
            {
                "result_id": saved["id"],
                "result_code": saved["result_code"],
                "likelihood_pct": saved["likelihood_pct"],
                "confidence_pct": saved["confidence_pct"],
                "risk_band": saved["risk_band"],
                "redirect_url": url_for("view_result", result_id=saved["id"]),
            }
        )

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 3000))
    app.run(host="0.0.0.0", port=port, debug=False)
