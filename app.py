"""Visual-Memory-RAG Studio: Advanced multimodal visual retrieval, memory explorer, and grounded generation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from src.config import GLOBAL_CONFIG, HardwareProfile
from src.explain import explain_result
from src.generator import VisualAnswerGenerator
from src.memory import QueryEvidence, VisualMemoryManager
from src.retrieval import SearchResult, VisualRetriever


def build_app(retriever: VisualRetriever, default_k: int = 5) -> gr.Blocks:
    memory = retriever.memory
    generator = VisualAnswerGenerator()
    hardware = HardwareProfile.detect()

    # Pre-sync memory catalog
    memory.sync_directory(GLOBAL_CONFIG.images_dir)

    def search_and_generate(
        query: str,
        k: int,
        collection_filter: str,
        min_score: float,
        deduplicate: bool,
        answer_style: str
    ):
        if not query.strip():
            return (
                [],
                None,
                None,
                None,
                "⚠️ Veuillez saisir une question ou un terme de recherche.",
                "En attente..."
            )

        try:
            coll_filter = None if collection_filter == "Toutes" else collection_filter
            search_resp = retriever.search_detailed(
                query=query,
                k=int(k),
                collection_filter=coll_filter,
                min_score=float(min_score),
                deduplicate=deduplicate
            )
            results = search_resp.results
        except Exception as exc:
            return (
                [],
                None,
                None,
                None,
                f"❌ Erreur lors de la recherche : {exc}",
                "Erreur de recherche."
            )

        gallery = []
        annotated_main = None
        heatmap_main = None
        crop_main = None
        evidence_list: list[QueryEvidence] = []

        for rank, result in enumerate(results, start=1):
            path = result.path
            if path and Path(path).exists():
                caption = f"#{rank} · score={result.score:.3f} · {Path(path).name}"
                gallery.append((path, caption))
                
                # First result visual deep-dive
                if annotated_main is None:
                    explanation = explain_result(path, result)
                    annotated_main = (
                        explanation.annotated_image,
                        [((int(explanation.box[0] * explanation.annotated_image.width if max(explanation.box) <= 1.0 else explanation.box[0]),
                           int(explanation.box[1] * explanation.annotated_image.height if max(explanation.box) <= 1.0 else explanation.box[1]),
                           int(explanation.box[2] * explanation.annotated_image.width if max(explanation.box) <= 1.0 else explanation.box[2]),
                           int(explanation.box[3] * explanation.annotated_image.height if max(explanation.box) <= 1.0 else explanation.box[3])),
                          explanation.mode)]
                    )
                    heatmap_main = explanation.heatmap_image
                    crop_main = explanation.focused_crop

                    evidence_list.append(QueryEvidence(
                        rank=rank,
                        doc_id=str(result.doc_id),
                        file_name=Path(path).name,
                        file_path=path,
                        score=result.score,
                        explanation_mode=explanation.mode,
                        bbox=explanation.box
                    ))
            else:
                evidence_list.append(QueryEvidence(
                    rank=rank,
                    doc_id=str(result.doc_id),
                    file_name=f"Doc_{result.doc_id}",
                    file_path=str(path or ""),
                    score=result.score
                ))

        # Generate Grounded Answer
        style_key = "concise" if "Concis" in answer_style else "structured"
        grounded = generator.generate(query=query, results=results, style=style_key)

        # Record in Visual Memory
        memory.record_turn(
            query=query,
            answer=grounded.text,
            evidence=evidence_list,
            collection_filter=coll_filter,
            k=int(k)
        )

        status_text = (
            f"✅ **{len(results)} document(s) trouvé(s)** en `{search_resp.latency_ms:.1f} ms` "
            f"({search_resp.filtered_out} candidat(s) filtré(s) ou dédupliqué(s)).\n"
            f"Indice actif : `{search_resp.index_name}` | Confiance de synthèse : `{grounded.confidence * 100:.1f}%`"
        )

        return gallery, annotated_main, heatmap_main, crop_main, grounded.text, status_text

    def refresh_memory_stats():
        memory.sync_directory(GLOBAL_CONFIG.images_dir)
        total_docs = len(memory.documents)
        collections = memory.get_collections()
        duplicates = memory.find_visual_duplicates(threshold_distance=4)
        history_turns = len(memory.history)

        summary_md = (
            f"### 📊 État de la Mémoire Visuelle\n\n"
            f"- **Documents indexés au catalogue** : `{total_docs}`\n"
            f"- **Collections enregistrées** : `{', '.join(collections)}`\n"
            f"- **Historique des échanges mémorisés** : `{history_turns}`\n"
            f"- **Doublons ou quasi-doublons visuels détectés** : `{len(duplicates)} paire(s)`\n"
        )

        dup_rows = []
        for d1, d2, dist in duplicates:
            dup_rows.append(f"- `{d1.file_name}` ↔ `{d2.file_name}` (Différence de Hamming dHash : **{dist}**)")
        dup_md = "\n".join(dup_rows) if dup_rows else "Aucun doublon visuel flagrant détecté dans le catalogue."

        return summary_md, dup_md, gr.update(choices=["Toutes"] + collections)

    def handle_upload(files, target_collection: str, index_now: bool):
        if not files:
            return "Aucun fichier sélectionné.", gr.update()
        
        target_dir = GLOBAL_CONFIG.images_dir
        uploaded_names = []
        for file in files:
            src_path = Path(file.name if hasattr(file, "name") else file)
            dest_path = target_dir / src_path.name
            try:
                import shutil
                shutil.copy2(src_path, dest_path)
                memory.register_file(dest_path, collection=target_collection or "default")
                uploaded_names.append(dest_path.name)
            except Exception as e:
                return f"Erreur lors de la copie de {src_path.name}: {e}", gr.update()

        msg = f"✅ {len(uploaded_names)} fichier(s) téléversé(s) avec succès dans `data/images/` : {', '.join(uploaded_names)}."
        if index_now:
            try:
                retriever.index(str(target_dir), retriever.index_name or "demo", overwrite=True, collection_name=target_collection)
                msg += f"\n⚡ Indexation automatique Byaldi/ColPali effectuée pour la collection '{target_collection}'."
            except Exception as exc:
                msg += f"\n⚠️ Échec de la ré-indexation automatique : {exc}"

        return msg, gr.update(choices=["Toutes"] + memory.get_collections())

    def download_session_markdown():
        md_text = memory.export_session_markdown()
        out_path = GLOBAL_CONFIG.memory_root / "session_report.md"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        return str(out_path)

    # ------------------ GRADIO INTERFACE LAYOUT ------------------
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate"
    )

    with gr.Blocks(title="Visual-Memory-RAG Studio", theme=theme) as demo:
        gr.Markdown(
            """
            # 👁️ Visual-Memory-RAG Studio
            ### Système multimodal OCR-free avec mémoire visuelle, late-interaction (ColPali/ColQwen2) et synthèse ancrée.
            """
        )

        with gr.Tabs():
            # ================= TAB 1: VISUAL Q&A =================
            with gr.Tab("🔍 Recherche & Synthèse VLM"):
                with gr.Row():
                    with gr.Column(scale=4):
                        query_box = gr.Textbox(
                            label="Votre question ou recherche visuelle",
                            placeholder="Ex. Quel schéma illustre l'architecture du modèle ou le flux de données ?",
                            lines=2
                        )
                        with gr.Row():
                            example_btn1 = gr.Button("📊 Flux de données", size="sm")
                            example_btn2 = gr.Button("🏗️ Architecture du modèle", size="sm")
                            example_btn3 = gr.Button("📈 Évaluation & Métriques", size="sm")
                    
                    with gr.Column(scale=2):
                        collection_dropdown = gr.Dropdown(
                            label="Filtrer par Collection",
                            choices=["Toutes"] + memory.get_collections(),
                            value="Toutes"
                        )
                        with gr.Row():
                            k_slider = gr.Slider(1, 10, value=default_k, step=1, label="Top-K")
                            min_score_slider = gr.Slider(0.0, 50.0, value=0.0, step=0.5, label="Score min")
                        with gr.Row():
                            dedup_checkbox = gr.Checkbox(label="Déduplication dHash", value=True)
                            style_radio = gr.Radio(["Synthèse structurée", "Résumé concis"], label="Style", value="Synthèse structurée")
                        
                        search_btn = gr.Button("🚀 Rechercher & Analyser", variant="primary")

                status_box = gr.Markdown("Prêt.")

                gr.Markdown("### 📝 Réponse Multimodale Ancrée (Grounded Answer)")
                answer_box = gr.Markdown("Saisissez une question pour obtenir une réponse synthétisée avec références visuelles.")

                with gr.Row():
                    with gr.Column(scale=3):
                        gr.Markdown("### 🖼️ Galerie des documents visuels classés")
                        result_gallery = gr.Gallery(
                            label="Résultats classés",
                            columns=3,
                            height=360,
                            object_fit="contain"
                        )
                    with gr.Column(scale=3):
                        gr.Markdown("### 🎯 Inspection du Top 1 (Preuve principale)")
                        with gr.Tabs():
                            with gr.Tab("Zone d'intérêt délimitée"):
                                annotated_display = gr.AnnotatedImage(label="Zone clé identifiée")
                            with gr.Tab("Heatmap d'attention visuelle"):
                                heatmap_display = gr.Image(label="Saliency / Densité d'attention", type="pil")
                            with gr.Tab("Zoom Haute Résolution"):
                                crop_display = gr.Image(label="Zoom ciblé sur la région clé", type="pil")

            # ================= TAB 2: VISUAL MEMORY =================
            with gr.Tab("🧠 Mémoire Visuelle & Explorer"):
                gr.Markdown("Gestion du catalogue d'images, détection de redondance et métadonnées.")
                refresh_mem_btn = gr.Button("🔄 Synchroniser et Actualiser la Mémoire", variant="secondary")
                with gr.Row():
                    mem_stats_box = gr.Markdown()
                    duplicates_box = gr.Markdown()

            # ================= TAB 3: INGESTION STUDIO =================
            with gr.Tab("📥 Ingestion & Indexation"):
                gr.Markdown("### Ajouter de nouveaux documents ou images au corpus")
                with gr.Row():
                    with gr.Column():
                        file_uploader = gr.File(
                            label="Déposez vos images (.png, .jpg, .webp) ou fichiers PDF",
                            file_count="multiple",
                            file_types=["image", ".pdf"]
                        )
                        target_coll_input = gr.Textbox(label="Nom de la collection de destination", value="default")
                        index_now_checkbox = gr.Checkbox(label="Lancer l'indexation immédiatement", value=False)
                        upload_btn = gr.Button("📥 Importer dans le corpus", variant="primary")
                    with gr.Column():
                        upload_result_box = gr.Markdown("Glissez des fichiers pour enrichir la mémoire visuelle.")

            # ================= TAB 4: HISTORIQUE & EXPORT =================
            with gr.Tab("📄 Historique & Export"):
                gr.Markdown("### Exporter la session et les citations visuelles")
                export_md_btn = gr.Button("💾 Exporter le rapport de session (Markdown)", variant="primary")
                export_file_out = gr.File(label="Télécharger le rapport")

            # ================= TAB 5: DIAGNOSTICS =================
            with gr.Tab("⚙️ Diagnostics & Système"):
                diag_md = (
                    f"### 💻 Profil Matériel & Environnement\n\n"
                    f"- **Accélération CUDA** : `{'Oui' if hardware.has_cuda else 'Non (Mode CPU)'}`\n"
                    f"- **Périphérique de calcul** : `{hardware.device_name}` (Unités : `{hardware.device_count}`)\n"
                    f"- **Version CUDA** : `{hardware.cuda_version or 'N/A'}`\n"
                    f"- **Support Poppler (PDF)** : `{'Installé' if hardware.poppler_installed else 'Non détecté (recommandé pour PDF)'}`\n"
                    f"- **Système d'exploitation** : `{hardware.platform_info}`\n"
                    f"- **Version Python** : `{hardware.python_version}`\n"
                    f"- **Modèle configuré** : `{retriever.model_name}`\n"
                    f"- **Mode Mock actif** : `{'Oui (Démonstration)' if retriever.mock else 'Non (Byaldi réel)'}`\n"
                )
                gr.Markdown(diag_md)

        # ------------------ EVENT HANDLERS ------------------
        search_inputs = [
            query_box,
            k_slider,
            collection_dropdown,
            min_score_slider,
            dedup_checkbox,
            style_radio
        ]
        search_outputs = [
            result_gallery,
            annotated_display,
            heatmap_display,
            crop_display,
            answer_box,
            status_box
        ]

        search_btn.click(search_and_generate, inputs=search_inputs, outputs=search_outputs)
        query_box.submit(search_and_generate, inputs=search_inputs, outputs=search_outputs)

        example_btn1.click(lambda: "Quel schéma illustre le flux de données ?", outputs=[query_box])
        example_btn2.click(lambda: "Quelle est l'architecture du modèle ?", outputs=[query_box])
        example_btn3.click(lambda: "Quels sont les résultats et métriques d'évaluation ?", outputs=[query_box])

        refresh_mem_btn.click(
            refresh_memory_stats,
            outputs=[mem_stats_box, duplicates_box, collection_dropdown]
        )

        upload_btn.click(
            handle_upload,
            inputs=[file_uploader, target_coll_input, index_now_checkbox],
            outputs=[upload_result_box, collection_dropdown]
        )

        export_md_btn.click(download_session_markdown, outputs=[export_file_out])

        # Auto-refresh stats on load
        demo.load(refresh_memory_stats, outputs=[mem_stats_box, duplicates_box, collection_dropdown])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Lance le studio Visual-Memory-RAG")
    parser.add_argument("--index-name", default="demo", help="Nom de l'index Byaldi")
    parser.add_argument("--index-root", default=".byaldi", help="Dossier racine des index Byaldi")
    parser.add_argument("--model", default="vidore/colqwen2-v1.0", help="Modèle ColPali/ColQwen2")
    parser.add_argument("--mock", action="store_true", help="Active le mode mock hors-ligne")
    parser.add_argument("--share", action="store_true", help="Génère un lien public Gradio")
    parser.add_argument("--port", type=int, default=7860, help="Port local")
    args = parser.parse_args()

    retriever = VisualRetriever(model_name=args.model, index_root=args.index_root, mock=args.mock)
    try:
        if args.mock:
            retriever.index(str(GLOBAL_CONFIG.images_dir), args.index_name)
        else:
            retriever.load(args.index_name)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    app = build_app(retriever)
    app.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
