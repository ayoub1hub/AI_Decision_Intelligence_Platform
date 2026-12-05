"""Integrated Streamlit application for the AI Decision Intelligence Platform."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "platform_data"
KB_DIR = ROOT / "Knowledge base"
RAG_DIR = ROOT / "RAG"

MODULES = [
    "Numerical Computing Lab",
    "Data Engineering",
    "NLP",
    "RAG",
    "Knowledge base",
    "Machine Learning",
    "Computer Vision",
    "LLM",
    "Agentic AI",
    "PoC-Vertex AI",
]
for module in reversed(MODULES):
    source = ROOT / module / "src"
    if source.is_dir() and str(source) not in sys.path:
        sys.path.insert(0, str(source))

st.set_page_config(
    page_title="Decision Intelligence Platform",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
      .hero {padding: 1.4rem 1.6rem; border-radius: 18px;
        background: linear-gradient(120deg, rgba(38,83,110,.18), rgba(67,132,121,.12));
        border: 1px solid rgba(128,128,128,.22); margin-bottom: 1.2rem;}
      .hero p {margin-bottom: 0; opacity: .78;}
      div[data-testid="stMetric"] {background: rgba(128,128,128,.06); padding: 1rem;
        border-radius: 14px; border: 1px solid rgba(128,128,128,.14);}
    </style>
    """,
    unsafe_allow_html=True,
)


def _module_status() -> list[tuple[str, bool]]:
    checks = {
        "Données": ROOT / "Data Engineering" / "src" / "data_engine",
        "NLP": ROOT / "NLP" / "src" / "nlp_engine",
        "RAG": ROOT / "RAG" / "src" / "rag_engine",
        "Base documentaire": KB_DIR / "src" / "knowledge_base",
        "Machine Learning": ROOT / "Machine Learning" / "src" / "ml_engine",
        "Vision": ROOT / "Computer Vision" / "src" / "cv_engine",
        "Agents": ROOT / "Agentic AI" / "src" / "agent_engine",
        "Calcul numérique": ROOT / "Numerical Computing Lab" / "src" / "numerical_lab",
        "LLM": ROOT / "LLM" / "src" / "llm_engine",
        "Vertex AI": ROOT / "PoC-Vertex AI" / "src" / "vertex_poc",
    }
    return [(name, path.is_dir()) for name, path in checks.items()]


def _show_error(exc: Exception) -> None:
    st.error(str(exc))


def _home() -> None:
    st.markdown(
        "<div class='hero'><h1>Decision Intelligence Platform</h1>"
        "<p>Un espace local pour préparer des données, explorer des documents,"
        " entraîner des modèles et tester des assistants IA.</p></div>",
        unsafe_allow_html=True,
    )
    statuses = _module_status()
    columns = st.columns(5)
    for index, (name, ready) in enumerate(statuses):
        with columns[index % 5]:
            st.metric(name, "Code présent" if ready else "À installer")
    st.subheader("Choisir un espace de travail")
    cols = st.columns(3)
    cards = [
        ("Données & modèles", "Importer un tableau, le nettoyer, entraîner un modèle et faire des calculs."),
        ("Texte & connaissances", "Nettoyer et explorer du texte, gérer tes documents et poser des questions."),
        ("Images & agents", "Entraîner un classifieur d’images et essayer un agent à outils limités."),
    ]
    for col, (title, description) in zip(cols, cards, strict=True):
        with col:
            st.markdown(f"### {title}\n{description}")
    st.info(
        "Les fichiers importés et les modèles créés restent dans ce dossier sur cet ordinateur. "
        "Les appels à OpenAI ou Groq envoient les données du prompt au fournisseur. "
        "Choisis Ollama pour utiliser un modèle local."
    )
    st.caption("Les API en ligne et les modèles qui téléchargent des poids nécessitent Internet.")


def _data_workspace() -> None:
    st.title("Données & modèles")
    st.caption("Data Engineering · Machine Learning · Calcul numérique · Inférence locale")
    data_tab, model_tab, numerical_tab, serving_tab = st.tabs(
        ["Préparer les données", "Entraîner & prédire", "Calcul numérique", "Servir un modèle"]
    )

    with data_tab:
        uploaded = st.file_uploader("Importer un fichier CSV", type=["csv"], key="data_csv")
        if uploaded is not None:
            try:
                frame = pd.read_csv(io.BytesIO(uploaded.getvalue()))
                st.session_state["platform_frame"] = frame
                st.session_state["platform_filename"] = uploaded.name
            except Exception as exc:  # noqa: BLE001 - show malformed user files in the UI
                _show_error(exc)
        frame = st.session_state.get("platform_frame")
        if frame is not None:
            st.markdown(f"**Fichier :** {st.session_state.get('platform_filename', 'données')}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Lignes", f"{len(frame):,}")
            c2.metric("Colonnes", len(frame.columns))
            c3.metric("Doublons", int(frame.duplicated().sum()))
            st.dataframe(frame.head(100), width="stretch")
            try:
                from data_engine.transformation.cleaning import clean_basic
                from data_engine.validation.checks import run_checks

                quality = run_checks(frame)
                left, right = st.columns(2)
                with left:
                    st.markdown("#### Qualité des données")
                    st.json(
                        {
                            "valeurs_manquantes": quality.missing_by_col,
                            "valeurs_atypiques": quality.outliers_by_col,
                            "problèmes_de_cohérence": quality.consistency_issues,
                        }
                    )
                with right:
                    st.markdown("#### Nettoyage")
                    cleaned = clean_basic(frame)
                    st.write(f"{len(frame) - len(cleaned)} ligne(s) retirée(s) (doublons).")
                    st.download_button(
                        "Télécharger le CSV nettoyé",
                        cleaned.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"cleaned_{st.session_state.get('platform_filename', 'data.csv')}",
                        mime="text/csv",
                    )
                    if st.button("Enregistrer dans le stockage analytique local", key="save_cleaned_dataset"):
                        try:
                            from data_engine.storage.sql_store import save_to_duckdb

                            output_dir = DATA_DIR / "processed"
                            output_dir.mkdir(parents=True, exist_ok=True)
                            safe_stem = Path(st.session_state.get("platform_filename", "data.csv")).stem
                            parquet_path = output_dir / f"{safe_stem}_cleaned.parquet"
                            database_path = output_dir / "analytics.duckdb"
                            cleaned.to_parquet(parquet_path, index=False)
                            save_to_duckdb(cleaned, database_path, table="uploaded_data")
                            st.success(
                                "Données enregistrées dans "
                                f"{parquet_path.relative_to(ROOT)} et {database_path.relative_to(ROOT)}."
                            )
                        except Exception as exc:  # noqa: BLE001 - storage dependencies are optional per environment
                            _show_error(exc)
                if {"title", "authors", "categories"}.issubset(cleaned.columns):
                    from data_engine.transformation.features import engineer_features

                    with st.expander("Créer les caractéristiques arXiv"):
                        feature_data = cleaned.copy()
                        for date_column in ("published_date", "updated_date"):
                            if date_column in feature_data:
                                feature_data[date_column] = pd.to_datetime(
                                    feature_data[date_column], errors="coerce"
                                )
                        enriched = engineer_features(feature_data)
                        st.dataframe(enriched.head(50), width="stretch")
                        st.download_button(
                            "Télécharger les données enrichies",
                            enriched.to_csv(index=False).encode("utf-8-sig"),
                            file_name="arxiv_features.csv",
                            mime="text/csv",
                        )
            except Exception as exc:  # noqa: BLE001 - module setup or input issues
                st.warning(f"Le contrôle qualité n’est pas disponible : {exc}")
        else:
            st.info("Importe un CSV pour commencer. Un jeu d’exemple est disponible dans Machine Learning/data.")

    with model_tab:
        frame = st.session_state.get("platform_frame")
        if frame is None:
            st.info("Importe d’abord un CSV dans l’onglet Préparer les données.")
        elif len(frame.columns) < 2:
            st.warning("Le fichier doit avoir une colonne cible et au moins une colonne de caractéristiques.")
        else:
            from ml_engine.training import save_artifact, train_model

            with st.form("train_model_form"):
                target = st.selectbox("Colonne à prédire", list(frame.columns))
                task_label = st.selectbox("Type de problème", ["Classification", "Régression"])
                task = "classification" if task_label == "Classification" else "regression"
                model_names = (
                    ["random_forest", "logistic_regression"]
                    if task == "classification"
                    else ["linear_regression", "random_forest"]
                )
                model_name = st.selectbox("Modèle", model_names)
                train_clicked = st.form_submit_button("Entraîner et évaluer", type="primary")
            if train_clicked:
                try:
                    result = train_model(frame, target, task=task, model_name=model_name)
                    model_path = DATA_DIR / "models" / "latest_tabular.joblib"
                    save_artifact(result, model_path)
                    st.session_state["platform_model_path"] = str(model_path)
                    st.session_state["platform_model"] = {
                        "estimator": result.estimator,
                        "feature_columns": result.feature_columns,
                    }
                    st.success(f"Modèle entraîné et enregistré localement : {model_path.relative_to(ROOT)}")
                    st.json(result.metrics)
                except Exception as exc:  # noqa: BLE001 - report model/data errors
                    _show_error(exc)
            model = st.session_state.get("platform_model")
            if model:
                st.markdown("#### Essayer une prédiction")
                feature_cols = list(model["feature_columns"])
                values: dict[str, object] = {}
                cols = st.columns(min(3, len(feature_cols)))
                for idx, name in enumerate(feature_cols):
                    series = frame[name]
                    with cols[idx % len(cols)]:
                        if pd.api.types.is_numeric_dtype(series):
                            default = float(series.dropna().median()) if series.notna().any() else 0.0
                            values[name] = st.number_input(str(name), value=default, key=f"pred_{name}")
                        else:
                            choices = series.dropna().astype(str).unique().tolist()
                            values[name] = st.selectbox(
                                str(name), choices or [""], key=f"pred_{name}"
                            )
                if st.button("Calculer la prédiction", key="score_one"):
                    try:
                        prediction = model["estimator"].predict(pd.DataFrame([values]))[0]
                        st.success(f"Prédiction : **{prediction}**")
                    except Exception as exc:  # noqa: BLE001
                        _show_error(exc)

    with numerical_tab:
        roots_tab, systems_tab, ode_tab = st.tabs(["Trouver une racine", "Résoudre un système", "Résoudre une EDO"])
        with roots_tab:
            st.write("Trouver une racine réelle avec les méthodes de dichotomie ou de Newton.")
            _root_finding_panel()
        with systems_tab:
            st.write("Résoudre un système linéaire A x = b.")
            matrix_text = st.text_area("Matrice A (une ligne par ligne, valeurs séparées par des virgules)", "4,1\n1,3", key="system_matrix")
            vector_text = st.text_input("Vecteur b (valeurs séparées par des virgules)", "1,2", key="system_vector")
            solver = st.selectbox("Méthode", ["Gauss", "LU", "Jacobi", "Gauss-Seidel"], key="system_solver")
            if st.button("Résoudre le système", key="solve_system"):
                try:
                    import numpy as np
                    from numerical_lab.linear_systems import (
                        gauss_seidel,
                        gauss_solve,
                        jacobi,
                        lu_factor,
                        lu_solve,
                    )

                    matrix = np.asarray([[float(value.strip()) for value in row.split(",")] for row in matrix_text.splitlines() if row.strip()])
                    vector = np.asarray([float(value.strip()) for value in vector_text.split(",")])
                    if solver == "LU":
                        result = lu_solve(lu_factor(matrix), vector)
                    else:
                        solve = {"Gauss": gauss_solve, "Jacobi": jacobi, "Gauss-Seidel": gauss_seidel}[solver]
                        result = solve(matrix, vector)
                    st.success("Solution : " + ", ".join(f"{value:.8g}" for value in result.solution))
                    st.caption(f"{result.iterations} étape(s) · {result.n_eval} opérations estimées")
                except Exception as exc:  # noqa: BLE001
                    _show_error(exc)
        with ode_tab:
            st.write("Intégrer une équation différentielle y′ = f(t, y) sur un intervalle.")
            equation = st.selectbox("Équation", ["y′ = y", "y′ = −2y"])
            ode_method = st.selectbox("Méthode", ["RK45 adaptatif", "Runge–Kutta 4", "Euler"])
            ode_left, ode_right = st.columns(2)
            t_end = ode_right.number_input("Temps final", min_value=0.1, value=2.0, key="ode_end")
            step = ode_left.number_input("Pas", min_value=0.001, value=0.05, key="ode_step")
            if st.button("Calculer la trajectoire", key="solve_ode"):
                try:
                    import numpy as np
                    from numerical_lab.ode import euler, rk4, rk45

                    rate = 1.0 if equation == "y′ = y" else -2.0
                    function = lambda _t, y: rate * y
                    if ode_method == "RK45 adaptatif":
                        result = rk45(function, (0.0, t_end), [1.0])
                    elif ode_method == "Runge–Kutta 4":
                        result = rk4(function, (0.0, t_end), [1.0], h=step)
                    else:
                        result = euler(function, (0.0, t_end), [1.0], h=step)
                    trajectory = pd.DataFrame({"t": result.info["t"], "y": np.asarray(result.info["y"])[:, 0]})
                    st.line_chart(trajectory.set_index("t"))
                    st.success(f"Valeur finale : {float(np.asarray(result.solution).ravel()[0]):.8g}")
                except Exception as exc:  # noqa: BLE001
                    _show_error(exc)
    with serving_tab:
        st.write("Charger un artefact ML local et tester la route de prédiction compatible Vertex AI.")
        st.warning("Charge uniquement un modèle que tu as créé ou dont tu connais la provenance. Les fichiers joblib/pickle peuvent contenir du code exécutable.")
        trusted_artifact = st.checkbox("Je fais confiance à ce fichier modèle", key="vertex_trust_model")
        artifact = st.file_uploader("Artefact modèle (.joblib)", type=["joblib", "pkl"], key="vertex_artifact")
        artifact_path = None
        if artifact and trusted_artifact:
            path = DATA_DIR / "uploads" / artifact.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(artifact.getvalue())
            artifact_path = path
        elif artifact:
            st.info("Confirme la provenance du modèle avant de le charger.")
        elif st.session_state.get("platform_model_path"):
            artifact_path = Path(st.session_state["platform_model_path"])
            st.caption(f"Modèle entraîné dans cette session : {artifact_path.relative_to(ROOT)}")
        if artifact_path and artifact_path.exists():
            try:
                from vertex_poc.service import PredictionService

                service = PredictionService.from_path(artifact_path)
                raw = st.text_area(
                    "Données au format JSON",
                    value='[{"age":30,"income":45000,"loan_amount":12000,"employment_type":"salaried"}]',
                    height=110,
                )
                if st.button("Tester le service de prédiction"):
                    records = json.loads(raw)
                    st.json({"predictions": service.predict_instances(records)})
            except Exception as exc:  # noqa: BLE001
                _show_error(exc)


def _root_finding_panel() -> None:
    """Small UI over the numerical lab's root-finding functions."""
    examples = {
        "x² − 2 = 0": (lambda x: x * x - 2, lambda x: 2 * x, 0.0, 2.0, 1.0),
        "x³ − x − 2 = 0": (lambda x: x**3 - x - 2, lambda x: 3 * x * x - 1, 1.0, 2.0, 1.5),
        "cos(x) − x = 0": (
            lambda x: __import__("math").cos(x) - x,
            lambda x: -__import__("math").sin(x) - 1,
            0.0,
            1.0,
            0.5,
        ),
    }
    from numerical_lab.root_finding import dichotomy, newton, secant

    label = st.selectbox("Équation de démonstration", list(examples))
    method = st.radio("Méthode", ["Dichotomie", "Newton", "Sécante"], horizontal=True)
    a, b, x0 = st.columns(3)
    lower = a.number_input("Borne gauche", value=float(examples[label][2]))
    upper = b.number_input("Borne droite", value=float(examples[label][3]))
    initial = x0.number_input("Point de départ pour Newton", value=float(examples[label][4]))
    if st.button("Résoudre", key="solve_equation", type="primary"):
        try:
            function, derivative = examples[label][0], examples[label][1]
            if method == "Dichotomie":
                result = dichotomy(function, lower, upper)
            elif method == "Newton":
                result = newton(function, derivative, initial)
            else:
                result = secant(function, lower, upper)
            st.success(f"Solution : {result.solution:.10g}")
            st.caption(f"{result.iterations} itération(s) · {result.n_eval} évaluations")
        except Exception as exc:  # noqa: BLE001
            _show_error(exc)


def _documents_panel() -> None:
    st.markdown("#### Ta base documentaire locale")
    st.caption("Ajoute des notes .txt ou .md. Elles sont conservées dans la base SQLite sur cet ordinateur.")
    files = st.file_uploader("Ajouter des documents", type=["txt", "md"], accept_multiple_files=True)
    source_name = st.text_input("Étiquette de source", value="mes-notes")
    if files and st.button("Enregistrer les documents", type="primary"):
        try:
            from knowledge_base.models import Document
            from knowledge_base.store import DocumentStore

            database = KB_DIR / "data" / "processed" / "personal.sqlite3"
            with DocumentStore(database) as store:
                added = 0
                for item in files:
                    content = item.getvalue().decode("utf-8-sig").strip()
                    if content:
                        store.add(Document(title=Path(item.name).stem, content=content, source=source_name))
                        added += 1
            st.success(f"{added} document(s) ajouté(s).")
        except (UnicodeDecodeError, OSError, ValueError) as exc:
            _show_error(exc)

    query = st.text_input("Chercher dans les titres et le texte")
    try:
        from knowledge_base.store import DocumentStore

        database = KB_DIR / "data" / "processed" / "personal.sqlite3"
        with DocumentStore(database) as store:
            docs = store.search(query, limit=20) if query else store.list_documents(limit=20)
        if docs:
            st.write(f"{len(docs)} document(s) affiché(s)")
            for doc in docs:
                with st.expander(f"{doc.title} · {doc.source or 'sans étiquette'}"):
                    st.write(doc.content[:5000])
        else:
            st.info("Aucun document pour le moment. Ajoute un fichier texte ou Markdown ci-dessus.")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"La base documentaire n’est pas disponible : {exc}")


def _nlp_panel() -> None:
    st.markdown("#### Outils NLP")
    st.caption("Nettoyage linguistique et exploration TF-IDF, exécutés localement.")
    raw_text = st.text_area("Texte à nettoyer", height=140, key="nlp_input")
    if st.button("Nettoyer le texte", key="clean_nlp"):
        try:
            from nlp_engine.preprocessing.cleaner import clean_text

            st.code(clean_text(raw_text) if raw_text else "Saisis du texte pour commencer.")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Installe les dépendances NLP pour utiliser cet outil : {exc}")
    corpus_file = st.file_uploader("Explorer un corpus texte (.txt)", type=["txt"], key="nlp_corpus")
    semantic_query = st.text_input("Question pour la recherche sémantique", key="nlp_semantic_query")
    if corpus_file:
        try:
            from nlp_engine.preprocessing.cleaner import clean_text
            from nlp_engine.vectorization.tfidf import TfidfModel

            documents = [line.strip() for line in corpus_file.getvalue().decode("utf-8-sig").splitlines() if line.strip()]
            if len(documents) >= 2 and st.button("Explorer les termes du corpus"):
                cleaned = [clean_text(item) for item in documents]
                model = TfidfModel(max_features=30, min_df=1, max_df=1.0)
                matrix = model.fit_transform(cleaned)
                rows = []
                for index, item in enumerate(documents):
                    rows.extend({"document": index + 1, "terme": term, "score": score} for term, score in model.top_terms_in_row(matrix, index, 5))
                st.dataframe(pd.DataFrame(rows), width="stretch")
            if len(documents) >= 2 and semantic_query and st.button("Rechercher par sens", key="nlp_semantic_search"):
                from nlp_engine.search import SemanticSearch
                from nlp_engine.vectorization import EmbeddingModel

                embedder = EmbeddingModel()
                with st.spinner("Chargement du modèle sémantique et recherche…"):
                    vectors = embedder.encode(documents, show_progress=True)
                    search = SemanticSearch(vectors, documents, model=embedder)
                    results = search.search(semantic_query, top_k=min(5, len(documents)))
                for item in results:
                    st.markdown(f"**Pertinence : {item.score:.3f}** — {item.text}")
            elif len(documents) < 2:
                st.info("Ajoute au moins deux lignes de texte dans ce fichier.")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"L’exploration du corpus n’est pas disponible : {exc}")


def _rag_panel() -> None:
    st.markdown("#### Assistant documentaire (RAG)")
    source = st.radio("Documents à consulter", ["Collection arXiv", "Mes documents locaux"], horizontal=True)
    provider = st.selectbox("Modèle de langage", ["ollama", "groq", "openai"], format_func=lambda value: {"ollama": "Ollama local", "groq": "Groq", "openai": "OpenAI"}[value])
    default_model = {"ollama": "llama3.2", "groq": "openai/gpt-oss-20b", "openai": "gpt-4o-mini"}[provider]
    model_name = st.text_input("Nom du modèle", value=default_model)
    api_key = ""
    if provider in {"groq", "openai"}:
        api_key = st.text_input("Clé API (gardée en mémoire pendant cette session)", type="password")
    top_k = st.slider("Nombre de passages à consulter", 1, 10, 5)
    question = st.text_input("Ta question", key="rag_question")
    if st.button("Chercher et répondre", type="primary", key="rag_ask"):
        if not question.strip():
            st.warning("Écris une question.")
            return
        if provider in {"groq", "openai"} and not api_key:
            st.warning("Ajoute la clé API du fournisseur choisi.")
            return
        try:
            from rag_engine.config import load_config
            from rag_engine.generator import LLMClient
            from rag_engine.pipeline import RAGPipeline

            cfg = load_config(RAG_DIR / "configs" / "dev.yaml")
            if provider in {"groq", "openai"}:
                os.environ["PLATFORM_LLM_API_KEY"] = api_key
                api_key_env = "PLATFORM_LLM_API_KEY"
            else:
                api_key_env = ""
            if source == "Collection arXiv":
                from rag_engine.retriever import Retriever

                retriever = Retriever(
                    RAG_DIR / cfg.retriever.index_path,
                    model_name=cfg.retriever.model_name,
                )
                label_filter = None
            else:
                from rag_engine.retriever import KnowledgeBaseRetriever

                database = KB_DIR / "data" / "processed" / "personal.sqlite3"
                retriever = KnowledgeBaseRetriever(
                    database,
                    model_name=cfg.retriever.model_name,
                    chunk_size=cfg.retriever.chunk_size,
                    chunk_overlap=cfg.retriever.chunk_overlap,
                )
                label_filter = None
            llm = LLMClient(provider=provider, model=model_name, api_key_env=api_key_env, max_tokens=1024)
            pipeline = RAGPipeline(retriever=retriever, llm=llm, top_k=top_k)
            with st.spinner("Recherche des passages et préparation de la réponse…"):
                answer = pipeline.ask(question, top_k=top_k, label_filter=label_filter)
            st.markdown(answer.text)
            st.caption(f"Sources : {len(answer.sources)} · Modèle : {answer.model} · Jetons : {answer.tokens_total}")
            for number, document in enumerate(answer.sources, 1):
                with st.expander(f"Source {number} · {document.title}"):
                    st.caption(f"{document.label} · pertinence {document.score:.3f}")
                    st.write(document.abstract)
            close = getattr(retriever, "close", None)
            if close:
                close()
        except Exception as exc:  # noqa: BLE001 - credentials/index/model errors should be actionable
            st.error(f"Impossible d’interroger cette source : {exc}")


def _text_workspace() -> None:
    st.title("Texte & connaissances")
    st.caption("Base documentaire · NLP · RAG · génération de texte")
    documents_tab, nlp_tab, rag_tab, llm_tab = st.tabs(
        ["Mes documents", "Outils NLP", "Questions & réponses", "Chat LLM"]
    )
    with documents_tab:
        _documents_panel()
    with nlp_tab:
        _nlp_panel()
    with rag_tab:
        _rag_panel()
    with llm_tab:
        st.markdown("#### Génération de texte")
        prompt = st.text_area("Message", height=120, key="llm_prompt")
        provider = st.selectbox("Fournisseur", ["ollama", "groq", "openai"], key="llm_provider")
        model_defaults = {"ollama": "llama3.2", "groq": "openai/gpt-oss-20b", "openai": "gpt-4o-mini"}
        model = st.text_input("Modèle", value=model_defaults[provider], key="llm_model")
        key = st.text_input("Clé API", type="password", key="llm_key") if provider != "ollama" else ""
        if st.button("Générer", key="llm_generate", type="primary"):
            try:
                from llm_engine.client import LLMClient, LLMConfig

                if provider != "ollama":
                    if not key:
                        st.warning("Une clé API est nécessaire pour ce fournisseur.")
                        return
                    os.environ["PLATFORM_LLM_API_KEY"] = key
                config = LLMConfig(
                    provider=provider,
                    model=model,
                    api_key_env="PLATFORM_LLM_API_KEY" if provider != "ollama" else "",
                    max_tokens=1024,
                )
                with st.spinner("Le modèle prépare une réponse…"):
                    response = LLMClient(config).generate([{"role": "user", "content": prompt}])
                st.markdown(response.content)
                st.caption(f"Modèle : {response.model} · Jetons : {response.total_tokens}")
            except Exception as exc:  # noqa: BLE001
                _show_error(exc)


def _safe_extract_zip(upload: bytes, destination: Path) -> None:
    """Extract a small image dataset archive without allowing zip path traversal."""
    maximum_total = 250 * 1024 * 1024
    with zipfile.ZipFile(io.BytesIO(upload)) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        if sum(item.file_size for item in members) > maximum_total:
            raise ValueError("L’archive dépasse la limite de 250 Mo décompressés.")
        root = destination.resolve()
        for member in members:
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError("L’archive contient un chemin de fichier non autorisé.")
            if member.file_size > 25 * 1024 * 1024:
                raise ValueError("Une image dépasse la limite de 25 Mo.")
        archive.extractall(destination)


def _vision_panel() -> None:
    st.markdown("#### Classer des images")
    st.caption("Pour entraîner un modèle, importe un ZIP organisé en dossiers, un dossier par classe.")
    archive = st.file_uploader("Jeu d’images (.zip)", type=["zip"], key="cv_zip")
    if archive and st.button("Entraîner le classifieur d’images", key="cv_train", type="primary"):
        try:
            from cv_engine.training import save_artifact, train_model

            with tempfile.TemporaryDirectory(prefix="platform_images_") as temp:
                extracted = Path(temp)
                _safe_extract_zip(archive.getvalue(), extracted)
                folders = [path for path in extracted.iterdir() if path.is_dir()]
                dataset = folders[0] if len(folders) == 1 and not any(p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} for p in extracted.iterdir()) else extracted
                result = train_model(dataset)
                model_path = DATA_DIR / "models" / "latest_vision.joblib"
                save_artifact(result, model_path)
            st.session_state["vision_model_path"] = str(model_path)
            st.success(f"Modèle entraîné sur {result['images']} images, {len(result['classes'])} classes.")
            st.json(result["metrics"])
        except Exception as exc:  # noqa: BLE001
            _show_error(exc)
    model_path = st.session_state.get("vision_model_path")
    if not model_path:
        default_path = DATA_DIR / "models" / "latest_vision.joblib"
        model_path = str(default_path) if default_path.exists() else None
    if model_path:
        images = st.file_uploader(
            "Images à classer", type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
            accept_multiple_files=True, key="cv_predict_images",
        )
        if images and st.button("Classer les images", key="cv_predict"):
            try:
                from cv_engine.features import extract_features
                from cv_engine.training import load_artifact

                artifact = load_artifact(model_path)
                import numpy as np
                from PIL import Image

                records = []
                previews = st.columns(min(4, len(images)))
                for idx, image_file in enumerate(images):
                    image = Image.open(io.BytesIO(image_file.getvalue()))
                    feature = extract_features(image, image_size=tuple(artifact["image_size"]))
                    prediction = artifact["estimator"].predict(np.asarray([feature]))[0]
                    records.append({"image": image_file.name, "classe_prédite": str(prediction)})
                    with previews[idx % len(previews)]:
                        st.image(image, caption=f"{image_file.name} · {prediction}", width="stretch")
                st.dataframe(pd.DataFrame(records), width="stretch")
            except Exception as exc:  # noqa: BLE001
                _show_error(exc)


def _agent_panel() -> None:
    st.markdown("#### Agent à outils limités")
    st.caption("L’agent peut utiliser uniquement sa calculatrice arithmétique. Le modèle peut être local ou hébergé.")
    task = st.text_input("Demande", value="Calcule (12 * 8) + 5 et explique le résultat.")
    provider = st.selectbox("Modèle pour l’agent", ["ollama", "groq", "openai"], key="agent_provider")
    defaults = {"ollama": "llama3.2", "groq": "openai/gpt-oss-20b", "openai": "gpt-4o-mini"}
    model = st.text_input("Nom du modèle", value=defaults[provider], key="agent_model")
    key = st.text_input("Clé API", type="password", key="agent_key") if provider != "ollama" else ""
    if st.button("Lancer l’agent", type="primary", key="run_agent"):
        try:
            from agent_engine.agent import Agent
            from agent_engine.tools import Tool, ToolRegistry, safe_calculate
            from llm_engine.client import LLMClient, LLMConfig

            if provider != "ollama":
                if not key:
                    st.warning("Une clé API est nécessaire pour ce fournisseur.")
                    return
                os.environ["PLATFORM_LLM_API_KEY"] = key
            llm = LLMClient(
                LLMConfig(provider=provider, model=model,
                          api_key_env="PLATFORM_LLM_API_KEY" if provider != "ollama" else "")
            )
            tools = ToolRegistry([Tool("calculator", "Calcule une expression arithmétique simple", safe_calculate)])
            agent = Agent(llm, tools, max_steps=3)
            approved = st.checkbox("J’autorise l’agent à utiliser sa calculatrice pour cette demande", key="agent_approval")
            with st.spinner("L’agent prépare son plan…"):
                result = agent.run(task, approve_tool=(lambda _tool, _args: approved))
            if result.status == "completed":
                st.markdown(result.answer)
            elif result.status == "approval_required":
                st.info("L’agent demande une autorisation avant d’utiliser un outil.")
            elif result.status == "approval_denied":
                st.warning("L’action a été refusée.")
            else:
                st.warning(result.answer)
            if result.steps:
                with st.expander("Actions effectuées"):
                    for step in result.steps:
                        st.write(f"{step.tool_name}({step.arguments}) → {step.output}")
        except Exception as exc:  # noqa: BLE001
            _show_error(exc)


def _service_workspace() -> None:
    st.title("Images & agents")
    st.caption("Computer Vision · Agentic AI · services de langage")
    vision_tab, agent_tab = st.tabs(["Vision par ordinateur", "Agent IA"])
    with vision_tab:
        _vision_panel()
    with agent_tab:
        _agent_panel()


with st.sidebar:
    st.markdown("## ◈ Plateforme IA")
    selected = st.radio(
        "Espaces",
        ["Accueil", "Données & modèles", "Texte & connaissances", "Images & agents"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Mode local · Python 3.14 recommandé")
    st.caption("Les clés API sont demandées au moment de l’appel et ne sont pas enregistrées dans les fichiers du projet.")

if selected == "Accueil":
    _home()
elif selected == "Données & modèles":
    _data_workspace()
elif selected == "Texte & connaissances":
    _text_workspace()
else:
    _service_workspace()

