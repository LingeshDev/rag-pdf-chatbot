import gradio as gr
from rag_engine import build_vectorstore, build_qa_chain
import traceback

qa_chain = None

def ingest_pdf(pdf_file):
    global qa_chain
    if pdf_file is None:
        return "Please upload a PDF first."
    try:
        vectorstore = build_vectorstore(pdf_file)
        qa_chain = build_qa_chain(vectorstore)
        return "✅ PDF processed successfully! Ask me anything."
    except Exception as e:
        return f"❌ Error:\n{str(e)}\n\n{traceback.format_exc()}"

def answer_question(message, history):
    global qa_chain
    if qa_chain is None:
        return "⚠️ Please upload and process a PDF first."
    try:
        result = qa_chain.invoke({"query": message})
        answer = result["result"]
        sources = set()
        for doc in result["source_documents"]:
            page = doc.metadata.get("page", "?")
            sources.add(f"p.{int(page)+1}" if isinstance(page, (int, float)) else f"p.{page}")
        if sources:
            answer += f"\n\n📄 Sources: {', '.join(sorted(sources))}"
        return answer
    except Exception as e:
        return f"❌ Error: {str(e)}"

css = """
.gradio-container { max-width: 1000px !important; margin: auto !important; }
#pdf-col { background: var(--background-fill-secondary); border-radius: 12px; padding: 16px; }
#status-box textarea { font-size: 13px !important; }
footer { display: none !important; }
"""

with gr.Blocks(title="PDF Chatbot", css=css, theme=gr.themes.Soft()) as app:

    gr.Markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem'>
        <h1 style='font-size:24px; font-weight:600; margin-bottom:4px'>📄 PDF Chatbot</h1>
        <p style='color:gray; font-size:14px'>Powered by LangChain · FAISS · Groq (Llama 3.1)</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1, elem_id="pdf-col"):
            gr.Markdown("### Upload PDF")
            pdf_input = gr.File(label="", file_types=[".pdf"])
            status = gr.Textbox(
                label="Status",
                interactive=False,
                elem_id="status-box",
                lines=2
            )
            gr.Markdown("---")
            gr.Markdown("**Quick questions to try:**")
            gr.Markdown("""
- Summarise this document
- What are the key topics?
- List all definitions
- Explain the main concepts
            """)

        with gr.Column(scale=2):
            gr.ChatInterface(
                fn=answer_question,
                type="messages",
                chatbot=gr.Chatbot(
                    height=460,
                    placeholder="<div style='text-align:center; color:gray; padding:2rem'>Upload a PDF on the left, then ask me anything about it</div>",
                    show_label=False,
                    type="messages"
                ),
                textbox=gr.Textbox(
                    placeholder="Ask anything about your PDF...",
                    container=False,
                    lines=1
                ),
                submit_btn="Send",
                retry_btn=None,
                undo_btn=None,
                clear_btn="🗑️ Clear chat",
            )

    pdf_input.change(fn=ingest_pdf, inputs=pdf_input, outputs=status)

app.launch(share=True, inbrowser=True)