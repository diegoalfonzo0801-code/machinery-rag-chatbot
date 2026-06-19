# Chatbot de IA para Gestión de Maquinaria (RAG Desktop App) 🤖🛠️

Este proyecto es una aplicación de escritorio avanzada para la **gestión y consulta interactiva de maquinaria**. Integra el poder de los Modelos de Lenguaje (LLMs) de Google con una arquitectura local de **RAG (Generación Aumentada por Recuperación)** para responder preguntas técnicas precisas y sugerir de forma contextual fotos y videos instructivos.

La interfaz está construida con **PyQt5** y ofrece una experiencia fluida, rápida y multiplataforma con soporte para cambio de temas y renderizado de video en tiempo real.

---

## 🧠 Arquitectura de IA & RAG

El sistema utiliza un pipeline de recuperación y generación semántica local:

1.  **Embeddings Semánticos:** Utiliza el modelo `all-MiniLM-L6-v2` de **SentenceTransformers** para convertir las fichas técnicas, descripciones de equipos y metadatos de medios en vectores matemáticos densos.
2.  **Indexación Vectorial (FAISS):** Los vectores se cargan en un índice **FAISS (Facebook AI Similarity Search)** en memoria. Cuando el usuario realiza una pregunta, se ejecuta una búsqueda de similitud de distancia L2 instantánea para recuperar los 5 fragmentos de información más relevantes.
3.  **Generación de Respuestas (Gemini):** El contexto recuperado por FAISS se formatea y se inyecta dinámicamente en el prompt de **Gemini 2.5 Flash** para que actúe como un experto, limitando las alucinaciones y garantizando respuestas basadas en manuales reales.
4.  **Búsqueda Multimedia Contextual:** Tras generar la respuesta, el sistema vectoriza el texto resultante de la IA y vuelve a consultar el índice FAISS para recuperar imágenes y videos asociados al tema conversado. Los archivos multimedia se leen de la base de datos **SQLite** (`maquinaria.db`) en formato BLOB y se renderizan de forma interactiva en el chat.
5.  **Procesamiento y Reproducción de Video:** Se utiliza **OpenCV (cv2)** e hilos secundarios (`QThread`) para decodificar y reproducir los videos de despiece e instrucciones dentro de burbujas interactivas en la ventana del chat.

---

## 🛠️ Instalación y Requisitos

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu-usuario/Portafolio_GitHub.git
cd Portafolio_GitHub/IA
```

### 2. Instalar dependencias de Python
Instala las librerías necesarias mediante `pip`:
```bash
pip install -r requirements.txt
```

> [!NOTE]
> La instalación de la librería **faiss-cpu** requiere compiladores de C++ en Windows. Si experimentas problemas al instalarla, asegúrate de tener las herramientas de desarrollo de Visual Studio instaladas.

### 3. Configurar la API Key de Gemini
Crea tu archivo de entorno `.env` copiando la plantilla:
```bash
copy .env.example .env
```
Edita el archivo `.env` e ingresa tu clave API de Gemini en la variable `GEMINI_API_KEY`.

---

## 🚀 Instrucciones de Uso

Inicia la aplicación de escritorio ejecutando el script principal:
```bash
python IA.py
```

### Secciones de la Aplicación:
*   **Chat IA:** Panel de conversación interactivo para chatear con el asistente de maquinaria. Si preguntas por un repuesto o despiece (por ejemplo: *"muéstrame un video de la transmisión"*), el chatbot recuperará los videos o imágenes sugeridos y los reproducirá directamente en el chat.
*   **Historial:** Consulta las preguntas anteriores almacenadas localmente en la base de datos.
*   **Gestión de Datos:** Interfaz de administración para cargar nuevos equipos, asignar descripciones y vincularles imágenes o videos locales asociados a palabras clave.
*   **Configuración:** Cambia entre el tema oscuro (*Dark Night*) y claro de forma dinámica.
