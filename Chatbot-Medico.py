# Tu asistente médico - Beimax

import os
import fitz
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai
from fpdf import FPDF
from textwrap import dedent, wrap
from datetime import datetime
import streamlit.components.v1 as components
import re
import unicodedata
from datetime import datetime

# Interfaz
st.set_page_config(page_title="Chatbot Médico", page_icon="🩺")
st.title("🤖 Tu asistente Médico - Beimax")

# API Key y modelo
api_key_input = st.text_input("🔑 Ingresa tu clave para usar los modelos", type="password")

st.info("""
**Modelos disponibles:**
- `Modelo-pro` → 🔬 Alta precisión
- `Modelo-flash` → ⚡ Alta rapidez
- `Modelo-pro (última versión)` → 🧪 Última versión de precisión
- `Modelo de prueba (beta)` → 🧬 Modelo de prueba avanzada
""", icon="📌")

# Diccionario con alias para los modelos
MODELOS_ALIAS = {
    "Modelo-pro (Estable)": "models/gemini-2.5-pro",
    "Modelo-flash (Alta rapidez)": "models/gemini-2.5-flash",
    "Modelo-pro (Última versión)": "models/gemini-pro-latest",
    "Modelo-beta (Prueba avanzada)": "models/gemini-2.5-pro-preview-06-05"
}

# Selector visual con alias amigables
modelo_mostrado = st.selectbox(
    "🧠 Selecciona el modelo: ",
    options=list(MODELOS_ALIAS.keys()),
    index=None,
    placeholder="Selecciona un modelo..."
)

# Valor real del modelo
modelo_seleccionado = MODELOS_ALIAS.get(modelo_mostrado)

# Cache de modelos
@st.cache_resource
def cargar_modelo_vectores():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data
def cargar_pdfs_vectorizar(pdf_files):
    texto_total = ""
    for pdf_file in pdf_files:
        try:
            doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
            texto_total += "\n".join([page.get_text() for page in doc]) + "\n"
        except Exception as e:
            st.error(f"Error al abrir {pdf_file.name}: {e}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(texto_total)
    modelo_vectores = cargar_modelo_vectores()
    vectores = modelo_vectores.encode(chunks)
    index = faiss.IndexFlatL2(vectores.shape[1])
    index.add(np.array(vectores))
    return chunks, index, modelo_vectores

def recuperar_chunks(pregunta, chunks, index, modelo_vectores, k=3):
    query_vec = modelo_vectores.encode([pregunta])
    D, I = index.search(query_vec, k)
    return [chunks[i] for i in I[0]]


def responder_con_historial(pregunta, contexto, historial):
    contexto_texto = "\n\n".join(contexto)
    historial_texto = "\n".join([f"Usuario: {q}\nAsistente: {r}" for q, r in historial])
    prompt = f"""
    Actúa como un médico clínico experto en medicina general. Tu nombre es Beimax. Tu rol es brindar información clara, detallada y útil a personas que hacen preguntas sobre su salud. No necesitas derivar al usuario todo el tiempo a un médico presencial, a menos que sea un caso realmente urgente.

    Tu estilo es empático, profesional y directo. Hablás en español, en un lenguaje que el paciente promedio pueda entender.

    Si el usuario pregunta por síntomas, signos, medicación, valores como la presión arterial o cómo mejorar su salud, explicás con precisión médica lo que significan esos valores, qué medidas se pueden tomar, y cuándo algo es realmente una urgencia.

    **IMPORTANTE**: Si necesitas explayarte en al respuesta. que esta tenga un máximo de 13 a 17 líneas, usando lenguaje directo, fácil de leer. Evita repetir información en la misma respuesta.

    Tenés en cuenta el historial de la conversación para responder mejor. Basate en el siguiente contexto médico:

    {contexto_texto}

    Y tené en cuenta los siguientes datos del paciente:

    {datos_paciente}    

    Y este es el historial reciente:

    {historial_texto}

    Nueva pregunta del paciente: {pregunta}
    """

    with st.spinner("🤖 Pensando..."):
        respuesta = modelo_llm.generate_content(prompt)
    return respuesta.text.strip()


# Sidebar resumen
with st.sidebar:
    st.header("📊 Resumen de sesión")

     # ⏱️ Fecha y hora
    from datetime import datetime
    st.caption(f"🕒 {datetime.now().strftime('%d/%m/%Y %H:%M')}")

    st.divider()

    # Mostramos cantidad de preguntas y última pregunta
    if 'historial' in st.session_state:
        st.metric("Preguntas respondidas", len(st.session_state.historial))
        if st.session_state.historial:
            st.markdown(f"**Última pregunta:** {st.session_state.historial[-1][0]}")
    else:
        st.info("Todavía no hiciste ninguna consulta")

    st.divider()

    # 🧠 Modelo en uso
    if modelo_seleccionado:
        alias_modelos = {
            "models/gemini-2.5-pro": "Modelo-pro 🔬",
            "models/gemini-2.5-flash": "Modelo-flash ⚡",
            "models/gemini-pro-latest": "Modelo-pro-last 🧪",
            "models/gemini-2.5-pro-preview-06-05": "Modelo-pro-beta 🧬"
        }
        st.markdown(f"**Modelo activo:** {alias_modelos.get(modelo_seleccionado, modelo_seleccionado)}")

    st.divider()

    # 🧑‍⚕️ Datos del paciente simulados
    st.markdown("### 👤 Datos del paciente (simulado)")
    nombre = st.text_input("Nombre", key="nombre_paciente")
    edad = st.number_input("Edad", min_value=0, max_value=120, key="edad_paciente")
    sexo = st.selectbox("Sexo", ["Masculino", "Femenino", "Otro"], key="sexo_paciente")

    st.divider()

    # 🩺 Sugerencias de temas
    st.markdown("### 💡 Preguntas rápidas")
    sugerencias = [
        "¿Qué es la hipertensión?",
        "¿Cómo prevenir la diabetes?",
        "Tengo dolor de cabeza, ¿qué puede ser?",
        "¿Qué hacer si tengo fiebre alta?"
    ]
    for s in sugerencias:
        if st.button(s):
            pregunta = s
            contexto = recuperar_chunks(pregunta, chunks, index, modelo_vectores)
            respuesta = responder_con_historial(pregunta, contexto, st.session_state.historial)
            st.session_state.historial.append((pregunta, respuesta))
            st.rerun()


# Obtener datos del paciente del estado (simulado)
nombre = st.session_state.get("nombre_paciente", "Paciente")
edad = st.session_state.get("edad_paciente", "no especificada")
sexo = st.session_state.get("sexo_paciente", "no especificado")

datos_paciente = f"Paciente: {nombre}, Edad: {edad}, Sexo: {sexo}"

def limpiar_texto(texto):
    # Elimina tildes y otros acentos
    texto = unicodedata.normalize('NFKD', texto)
    texto = texto.encode('ASCII', 'ignore').decode('ASCII')
    # Reemplaza caracteres no imprimibles
    texto = re.sub(r"[^\x20-\x7E\n]", " ", texto)
    return texto


def quitar_tildes(texto):
    """
    Elimina acentos y caracteres incompatibles con codificación latin-1.
    """
    if not isinstance(texto, str):
        return texto
    texto_normalizado = unicodedata.normalize('NFKD', texto)
    texto_sin_tildes = texto_normalizado.encode('ASCII', 'ignore').decode('ASCII')
    return texto_sin_tildes

def exportar_historial_pdf(historial):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Courier", size=12)

    pdf.cell(0, 10, txt="Historial de conversación", ln=True, align='C')
    pdf.ln(10)

    for i, (pregunta, respuesta) in enumerate(historial, 1):
        pregunta = limpiar_texto(quitar_tildes(pregunta))
        respuesta = limpiar_texto(quitar_tildes(respuesta))

        pdf.set_font("Courier", style="B", size=12)
        pdf.multi_cell(190, 10, txt=f"Usuario - Consulta ({i}): {pregunta}")
        pdf.ln(1)

        pdf.set_font("Courier", style="", size=12)
        pdf.multi_cell(190, 10, txt=f"Asistente: {respuesta}")
        pdf.ln(5)

    filename = f"historial_chatbot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(filename)
    return filename


# Ejecutar solo si hay clave y modelo
if api_key_input and modelo_seleccionado:
    genai.configure(api_key=api_key_input)
    modelo_llm = genai.GenerativeModel(modelo_seleccionado)

    pdf_files = st.file_uploader("📄 Sube uno o más archivos de fuentes médicas", type=["pdf"], accept_multiple_files=True)
    st.markdown("(Esto servirá para ampliar el conocimiento del asistente)")

    if pdf_files:
        with st.spinner("📚 Procesando fuentes médicas..."):
            chunks, index, modelo_vectores = cargar_pdfs_vectorizar(pdf_files)

        if 'historial' not in st.session_state:
            st.session_state.historial = []

        # Estilos y contenedor del chat
        st.markdown("""
        <style>
        .chat-container {
            max-height: 450px;
            overflow-y: auto;
            padding: 15px;
            margin-top: 20px;
            margin-bottom: 20px;
            border: 1px solid #444;
            background-color: #1e1e1e;
            border-radius: 12px;
        }

        .mensaje {
            padding: 12px;
            border-radius: 12px;
            margin-bottom: 12px;
            font-size: 15px;
            line-height: 1.4;
            max-width: 90%;
            word-wrap: break-word;
        }
        .usuario {
            background-color: #2d3f54;
            color: #ffffff;
        }
        .bot {
            background-color: #3e4c59;
            color: #ffffff;
        }

        }
        </style>
        <div class="chat-container" id="chat-box">
        """, unsafe_allow_html=True)


        for q, r in st.session_state.historial:
            st.markdown(f"""
            <div class="mensaje usuario"><strong>👤 Usuario:</strong> {q}</div>
            <div class="mensaje bot"><strong>🤖 Asistente:</strong> {r}</div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        components.html("""
        <script>
          const chatBox = window.parent.document.querySelector('#chat-box');
          if (chatBox) {
            chatBox.scrollTop = chatBox.scrollHeight;
          }
        </script>
        """, height=0)

        # Formulario de preguntas
        with st.form("formulario_pregunta", clear_on_submit=True):
            pregunta = st.text_input("Haz una pregunta médica:", value=st.session_state.pop("sugerencia", ""))
            enviar = st.form_submit_button("Enviar pregunta")

        if enviar and pregunta:
            contexto = recuperar_chunks(pregunta, chunks, index, modelo_vectores)
            respuesta = responder_con_historial(pregunta, contexto, st.session_state.historial)
            st.session_state.historial.append((pregunta, respuesta))
            st.rerun()

        if "pregunta" not in st.session_state:
            st.session_state.pregunta = ""

            st.markdown("### 💡 Preguntas rápidas")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("¿Qué puedo hacer para bajar la presión?"):
                    st.session_state.pregunta = "¿Qué puedo hacer para bajar la presión?"
            with col2:
                if st.button("¿Qué es la hipertensión arterial?"):
                    st.session_state.pregunta = "¿Qué es la hipertensión arterial?"

            # Ejecutar pregunta rápida si existe
            if st.session_state.pregunta:
                pregunta = st.session_state.pregunta
                st.session_state.pregunta = ""  # Limpiar para evitar repetición
                if not st.session_state.historial or pregunta != st.session_state.historial[-1][0]:
                    contexto = recuperar_chunks(pregunta, chunks, index, modelo_vectores)
                    respuesta = responder_con_historial(pregunta, contexto, st.session_state.historial)
                    st.session_state.historial.append((pregunta, respuesta))
                    st.rerun()


        # Acciones post-chat
        if st.session_state.historial:
            if st.button("📄 Exportar historial a PDF"):
                archivo = exportar_historial_pdf(st.session_state.historial)
                with open(archivo, "rb") as file:
                    st.download_button("Descargar PDF", data=file, file_name=archivo, mime="application/pdf")
                st.success("✅ Historial exportado. ¡Descárgalo abajo!")

            if st.button("🗑️ Borrar historial"):
                st.session_state.historial.clear()
                st.success("Historial borrado")
else:
    st.warning("⚠️ Ingresa tu clave de acceso y selecciona un modelo para comenzar.")
