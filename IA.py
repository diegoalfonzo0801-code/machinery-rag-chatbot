import sys
import sqlite3
import os
import google.generativeai as genai
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import base64
import tempfile
import cv2
import random # <--- IMPORTACIÓN AÑADIDA

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLineEdit, QTextEdit, QComboBox, QLabel,
    QTabWidget, QFrame, QScrollArea, QMessageBox, QFileDialog,
    QProgressBar, QListWidget, QListWidgetItem, QDialog,
    QGridLayout, QSpacerItem, QTextBrowser, QStyle, QSlider, QLayout
)
from PyQt5.QtGui import (
    QIcon, QPixmap, QFont, QTextCursor, QDesktopServices,
    QColor, QPainter, QPolygon, QImage
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QUrl, QPoint

# --- CONFIGURACIÓN Y TEMAS ---
from dotenv import load_dotenv
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_VERSION = 'gemini-2.5-flash'
DB = 'maquinaria.db'

THEMES = {
    "Dark Night": {
        "main_bg": "#2b2b2b", "secondary_bg": "#3c3c3c", "text_color": "#f0f0f0",
        "text_color_light": "#ffffff", "accent_color_primary": "#007bff", "accent_color_secondary": "#0056b3",
        "user_bubble_bg": "#005c4b", "danger_color": "#d9534f"
    },
    "Modo Claro": {
        "main_bg": "#f0f0f0", "secondary_bg": "#ffffff", "text_color": "#000000",
        "text_color_light": "#000000", "accent_color_primary": "#007bff", "accent_color_secondary": "#0056b3",
        "user_bubble_bg": "#dcf8c6", "danger_color": "#d9534f"
    }
}

# --- FUNCIONES DE BASE DE DATOS Y LÓGICA DE IA (Completas y sin cambios) ---
def crear_tablas():
    conn = sqlite3.connect(DB); c = conn.cursor()
    c.execute('CREATE TABLE IF NOT EXISTS equipos (id INTEGER PRIMARY KEY, nombre TEXT NOT NULL UNIQUE, descripcion TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS partes (id INTEGER PRIMARY KEY, equipo_id INTEGER, parte TEXT NOT NULL, descripcion TEXT, FOREIGN KEY (equipo_id) REFERENCES equipos(id) ON DELETE CASCADE)')
    c.execute('CREATE TABLE IF NOT EXISTS imagenes (id INTEGER PRIMARY KEY, equipo_id INTEGER, nombre_archivo TEXT, datos_imagen BLOB, palabras_clave TEXT, FOREIGN KEY (equipo_id) REFERENCES equipos(id) ON DELETE CASCADE)')
    c.execute('CREATE TABLE IF NOT EXISTS videos (id INTEGER PRIMARY KEY, equipo_id INTEGER, nombre_archivo TEXT, datos_video BLOB, palabras_clave TEXT, FOREIGN KEY (equipo_id) REFERENCES equipos(id) ON DELETE CASCADE)')
    c.execute('CREATE TABLE IF NOT EXISTS historial (id INTEGER PRIMARY KEY, pregunta TEXT, respuesta TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)')
    conn.commit(); conn.close()

def guardar_equipo_y_partes(nombre_completo_equipo, descripcion_general, partes):
    conn = sqlite3.connect(DB); c = conn.cursor()
    c.execute("SELECT id FROM equipos WHERE nombre=?", (nombre_completo_equipo,))
    equipo_id = c.fetchone()
    if equipo_id:
        equipo_id = equipo_id[0]; c.execute("UPDATE equipos SET descripcion=? WHERE id=?", (descripcion_general, equipo_id)); c.execute("DELETE FROM partes WHERE equipo_id=?", (equipo_id,))
    else:
        c.execute("INSERT INTO equipos (nombre, descripcion) VALUES (?, ?)", (nombre_completo_equipo, descripcion_general)); equipo_id = c.lastrowid
    for parte_nombre, parte_desc in partes.items():
        if parte_desc.strip(): c.execute("INSERT INTO partes (equipo_id, parte, descripcion) VALUES (?, ?, ?)", (equipo_id, parte_nombre, parte_desc))
    conn.commit(); conn.close(); return equipo_id

def obtener_imagenes_por_equipo(equipo_id):
    conn = sqlite3.connect(DB); c = conn.cursor()
    c.execute("SELECT id, nombre_archivo, palabras_clave, datos_imagen FROM imagenes WHERE equipo_id=?", (equipo_id,))
    imagenes = c.fetchall(); conn.close(); return imagenes

def obtener_videos_por_equipo(equipo_id):
    conn = sqlite3.connect(DB); c = conn.cursor()
    c.execute("SELECT id, nombre_archivo, palabras_clave FROM videos WHERE equipo_id=?", (equipo_id,))
    videos = c.fetchall(); conn.close(); return videos

def guardar_video_bd(equipo_id, nombre_archivo, datos_video, palabras_clave):
    conn = sqlite3.connect(DB); c = conn.cursor()
    try: c.execute("INSERT INTO videos (equipo_id, nombre_archivo, datos_video, palabras_clave) VALUES (?, ?, ?, ?)", (equipo_id, nombre_archivo, datos_video, palabras_clave)); conn.commit(); return True
    except sqlite3.Error as e: print(f"Error al guardar video en BD: {e}"); return False
    finally: conn.close()

def eliminar_video_bd(video_id):
    conn = sqlite3.connect(DB); c = conn.cursor()
    try: c.execute("DELETE FROM videos WHERE id=?", (video_id,)); conn.commit(); return True
    except sqlite3.Error as e: print(f"Error al eliminar video de BD: {e}"); return False
    finally: conn.close()

def guardar_imagen_bd(equipo_id, nombre_archivo, datos_imagen, palabras_clave):
    conn = sqlite3.connect(DB); c = conn.cursor()
    try: c.execute("INSERT INTO imagenes (equipo_id, nombre_archivo, datos_imagen, palabras_clave) VALUES (?, ?, ?, ?)", (equipo_id, nombre_archivo, datos_imagen, palabras_clave)); conn.commit(); return True
    except sqlite3.Error as e: print(f"Error al guardar imagen en BD: {e}"); return False
    finally: conn.close()

def eliminar_imagen_bd(imagen_id):
    conn = sqlite3.connect(DB); c = conn.cursor()
    try: c.execute("DELETE FROM imagenes WHERE id=?", (imagen_id,)); conn.commit(); return True
    except sqlite3.Error as e: print(f"Error al eliminar imagen de BD: {e}"); return False
    finally: conn.close()

def guardar_historial(pregunta, respuesta):
    conn = sqlite3.connect(DB); c = conn.cursor()
    c.execute("INSERT INTO historial (pregunta, respuesta) VALUES (?, ?)", (pregunta, respuesta))
    conn.commit(); conn.close()

def cargar_historial():
    conn = sqlite3.connect(DB); c = conn.cursor()
    historial_data = c.execute("SELECT pregunta, respuesta FROM historial ORDER BY timestamp DESC").fetchall()
    conn.close(); return historial_data
    
genai.configure(api_key=GEMINI_API_KEY)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
faiss_index = None; id_to_data_map = []

def get_embedding(text):
    if not text: return np.array([])
    try: return embedding_model.encode(text)
    except Exception as e: print(f"Error al generar embedding: {e}"); return np.array([])

def actualizar_indice():
    global faiss_index, id_to_data_map; id_to_data_map, all_embeddings = [], []
    conn = sqlite3.connect(DB); c = conn.cursor()
    equipos_data = c.execute("SELECT id, nombre, descripcion FROM equipos").fetchall()
    partes_data = c.execute("SELECT T1.id, T2.nombre, T1.parte, T1.descripcion FROM partes AS T1 INNER JOIN equipos AS T2 ON T1.equipo_id = T2.id").fetchall()
    imagenes_data = c.execute("SELECT id, equipo_id, nombre_archivo, palabras_clave FROM imagenes").fetchall()
    videos_data = c.execute("SELECT id, equipo_id, nombre_archivo, palabras_clave FROM videos").fetchall()
    conn.close()
    for id, nombre, desc in equipos_data:
        text = f"Equipo: {nombre}\nDescripción: {desc}"
        all_embeddings.append(get_embedding(text)); id_to_data_map.append({"type": "equipo", "id_db": id, "doc": text})
    for id, eq_nombre, parte, desc in partes_data:
        text = f"Equipo: {eq_nombre}\nParte: {parte}\nDescripción: {desc}"
        all_embeddings.append(get_embedding(text)); id_to_data_map.append({"type": "parte", "id_db": id, "doc": text})
    for id, eq_id, fname, kwords in imagenes_data:
        text = f"Imagen del equipo ID {eq_id}, archivo {fname}. Palabras clave: {kwords}"
        all_embeddings.append(get_embedding(text)); id_to_data_map.append({"type": "imagen_metadata", "id_db": id, "doc": text})
    for id, eq_id, fname, kwords in videos_data:
        text = f"Video del equipo ID {eq_id}, archivo {fname}. Palabras clave: {kwords}"
        all_embeddings.append(get_embedding(text)); id_to_data_map.append({"type": "video_metadata", "id_db": id, "doc": text})
    if all_embeddings and any(e.size > 0 for e in all_embeddings):
        embeddings_matrix = np.array([e for e in all_embeddings if e.size > 0]).astype('float32')
        if embeddings_matrix.ndim == 2:
            faiss_index = faiss.IndexFlatL2(embeddings_matrix.shape[1])
            faiss_index.add(embeddings_matrix); print(f"FAISS index updated with {faiss_index.ntotal} documents.")

class ConsultaIATHread(QThread):
    finished = pyqtSignal(str, list, list)
    error = pyqtSignal(str); status_update = pyqtSignal(str)
    def __init__(self, faiss_index_param, id_to_data_map_param, pregunta):
        super().__init__(); self.faiss_index = faiss_index_param; self.id_to_data_map = id_to_data_map_param; self.pregunta = pregunta
        self.llm = genai.GenerativeModel(model_name=GEMINI_MODEL_VERSION)
    def run(self):
        try:
            self.status_update.emit("Buscando contexto..."); relevant_texts = []
            if self.faiss_index and self.faiss_index.ntotal > 0:
                query_embedding = get_embedding(self.pregunta)
                if query_embedding.size > 0:
                    k = min(5, self.faiss_index.ntotal); _, I = self.faiss_index.search(np.array([query_embedding]).astype('float32'), k)
                    for i_idx in I[0]:
                        if i_idx != -1: relevant_texts.append(self.id_to_data_map[i_idx]["doc"])
            context = "\n\n".join(relevant_texts)
            prompt = (f"Actúa como un experto en maquinaria. Usa el siguiente contexto para responder. Si no es suficiente, busca en la web.\n\nContexto:\n{context}\n\nPregunta: {self.pregunta}\n\nRespuesta:")
            self.status_update.emit("Generando respuesta con IA..."); response = self.llm.generate_content(prompt)
            final_response_text = response.text.strip() if response.candidates else "No se pudo generar respuesta."
            self.status_update.emit("Buscando medios basados en la respuesta..."); suggested_image_ids, suggested_video_ids = set(), set()
            if self.faiss_index and self.faiss_index.ntotal > 0:
                response_embedding = get_embedding(final_response_text)
                if response_embedding.size > 0:
                    k = min(5, self.faiss_index.ntotal); _, I = self.faiss_index.search(np.array([response_embedding]).astype('float32'), k)
                    for i_idx in I[0]:
                        if i_idx != -1:
                            entry = self.id_to_data_map[i_idx]
                            if entry["type"] == "imagen_metadata": suggested_image_ids.add(entry["id_db"])
                            elif entry["type"] == "video_metadata": suggested_video_ids.add(entry["id_db"])
            retrieved_image_data, retrieved_video_data = [], []
            conn = sqlite3.connect(DB); c = conn.cursor()
            for img_id in suggested_image_ids:
                img_data = c.execute("SELECT nombre_archivo, datos_imagen FROM imagenes WHERE id=?", (img_id,)).fetchone()
                if img_data: retrieved_image_data.append(img_data)
            for vid_id in suggested_video_ids:
                vid_data = c.execute("SELECT nombre_archivo, datos_video FROM videos WHERE id=?", (vid_id,)).fetchone()
                if vid_data: retrieved_video_data.append(vid_data)
            conn.close()
            self.finished.emit(final_response_text, retrieved_image_data, retrieved_video_data)
        except Exception as e: self.error.emit(f"Error en la consulta de IA: {e}")

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray, int)
    video_finished_signal = pyqtSignal()
    def __init__(self, video_path, parent=None):
        super().__init__(parent); self.video_path = video_path; self._run_flag = True; self._is_paused = False
    def run(self):
        cap = cv2.VideoCapture(self.video_path); fps = cap.get(cv2.CAP_PROP_FPS); delay_ms = int(1000 / fps) if fps > 0 else 33
        while self._run_flag and cap.isOpened():
            if not self._is_paused:
                ret, cv_img = cap.read()
                if ret: current_pos_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC)); self.change_pixmap_signal.emit(cv_img, current_pos_ms)
                else: break
            self.msleep(delay_ms)
        cap.release(); self.video_finished_signal.emit()
    def toggle_pause(self): self._is_paused = not self._is_paused
    def stop(self): self._run_flag = False; self.wait()

class InlineVideoPlayer(QWidget):
    def __init__(self, video_data, parent=None):
        super().__init__(parent); self.setMaximumWidth(500)
        self.temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4"); self.temp_file.write(video_data); self.temp_file.close()
        cap = cv2.VideoCapture(self.temp_file.name); self.video_duration_ms = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) * 1000) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0; cap.release()
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 5, 0, 5)
        self.video_frame_label = QLabel("Click en Play para iniciar"); self.video_frame_label.setAlignment(Qt.AlignCenter); self.video_frame_label.setStyleSheet("background-color: black; border-radius: 5px;"); self.video_frame_label.setMinimumHeight(240)
        self.play_button = QPushButton(); self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay)); self.play_button.setFixedSize(32, 32)
        self.position_slider = QSlider(Qt.Horizontal); self.position_slider.setRange(0, self.video_duration_ms)
        controls_layout = QHBoxLayout(); controls_layout.addWidget(self.play_button); controls_layout.addWidget(self.position_slider)
        layout.addWidget(self.video_frame_label); layout.addLayout(controls_layout)
        self.thread = VideoThread(self.temp_file.name)
        self.thread.change_pixmap_signal.connect(self.update_frame); self.thread.video_finished_signal.connect(self.on_video_finished); self.play_button.clicked.connect(self.play_pause_video)
    def play_pause_video(self):
        if not self.thread.isRunning():
            self.thread.start(); self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))
        else:
            self.thread.toggle_pause()
            if self.thread._is_paused: self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
            else: self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))
    def update_frame(self, cv_img, position_ms):
        self.video_frame_label.setPixmap(self.convert_cv_qt(cv_img)); self.position_slider.setValue(position_ms)
    def on_video_finished(self):
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay)); self.position_slider.setValue(0);
        if self.thread.isRunning(): self.thread.stop(); self.thread = VideoThread(self.temp_file.name); self.thread.change_pixmap_signal.connect(self.update_frame); self.thread.video_finished_signal.connect(self.on_video_finished)
    def convert_cv_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB); h, w, ch = rgb_image.shape; qt_format = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        return QPixmap.fromImage(qt_format).scaled(self.video_frame_label.width(), self.video_frame_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    def closeEvent(self, event):
        if self.thread.isRunning(): self.thread.stop()
        try: os.unlink(self.temp_file.name)
        except OSError: pass
        super().closeEvent(event)

class MessageBubble(QFrame):
    def __init__(self, text, is_user=False, parent=None):
        super().__init__(parent); self.setFrameShape(QFrame.StyledPanel); self.layout = QVBoxLayout(self); self.layout.setContentsMargins(10, 10, 10, 10)
        self.text_label = QLabel(text); self.text_label.setWordWrap(True); self.text_label.setTextInteractionFlags(Qt.TextSelectableByMouse); self.layout.addWidget(self.text_label)
        self.is_user = is_user
    def set_theme(self, theme):
        text_color = theme['text_color_light'] if self.is_user else theme['text_color']
        bubble_bg = theme['user_bubble_bg'] if self.is_user else theme['secondary_bg']
        if theme['main_bg'] != "#2b2b2b" and self.is_user: text_color = "#000000"
        self.setStyleSheet(f"QFrame {{ background-color: {bubble_bg}; border-radius: 8px; }}")
        self.text_label.setStyleSheet(f"color: {text_color}; background-color: transparent; font-size: 11pt;")
    def add_media(self, images_data, videos_data):
        if images_data:
            img_container = QWidget(); img_layout = QHBoxLayout(img_container)
            for name, data in images_data:
                pixmap = QPixmap(); pixmap.loadFromData(data); img_label = QLabel()
                img_label.setPixmap(pixmap.scaled(400, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)); img_layout.addWidget(img_label)
            self.layout.addWidget(img_container)
        if videos_data:
            for name, data in videos_data: self.layout.addWidget(InlineVideoPlayer(data))

class PopupImageViewer(QDialog):
    def __init__(self, pixmap, title="Imagen", parent=None):
        super().__init__(parent); self.setWindowTitle(title); layout = QVBoxLayout(self)
        image_label = QLabel(); image_label.setPixmap(pixmap); image_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(image_label); self.adjustSize()

class PopupVideoPlayer(QDialog):
    def __init__(self, video_data, title="Video", parent=None):
        super().__init__(parent); self.setWindowTitle(title); self.setMinimumSize(640, 480)
        self.temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4"); self.temp_file.write(video_data); self.temp_file.close()
        self.image_label = QLabel(self); self.image_label.setAlignment(Qt.AlignCenter); layout = QVBoxLayout(self); layout.addWidget(self.image_label)
        self.thread = VideoThread(self.temp_file.name); self.thread.change_pixmap_signal.connect(self.update_image); self.thread.video_finished_signal.connect(self.on_video_finished); self.thread.start()
    def update_image(self, cv_img, _): self.image_label.setPixmap(self.convert_cv_qt(cv_img))
    def on_video_finished(self): self.thread.stop(); self.close()
    def convert_cv_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB); h, w, ch = rgb_image.shape; qt_format = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        return QPixmap.fromImage(qt_format).scaled(self.width(), self.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    def closeEvent(self, event):
        self.thread.stop();
        try: os.unlink(self.temp_file.name)
        except OSError as e: print(f"Error borrando archivo temporal: {e}")
        event.accept()
        
class VentanaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("IA de Gestión de Maquinaria"); self.setGeometry(100, 100, 1200, 900)
        self.central_widget = QWidget(); self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.tabs = QTabWidget(); self.main_layout.addWidget(self.tabs)
        self.tab_consulta = QWidget(); self.tab_historial = QWidget(); self.tab_datos = QWidget(); self.tab_configuracion = QWidget()
        self.tabs.addTab(self.tab_consulta, "Chat IA"); self.tabs.addTab(self.tab_historial, "Historial"); self.tabs.addTab(self.tab_datos, "Gestión de Datos"); self.tabs.addTab(self.tab_configuracion, "Configuración")
        self.progress_bar = QProgressBar(self); self.progress_bar.setVisible(False); self.progress_bar.setRange(0, 0); self.main_layout.addWidget(self.progress_bar)
        self.init_pestana_consulta(); self.init_pestana_historial(); self.init_pestana_datos(); self.init_pestana_configuracion()
        self.apply_stylesheet(self.theme_combo.currentText())
        self.load_initial_data()

    def apply_stylesheet(self, theme_name):
        theme = THEMES.get(theme_name, THEMES["Dark Night"])
        stylesheet = f"""
            QMainWindow, QDialog {{ background-color: {theme['main_bg']}; color: {theme['text_color']}; }}
            QTabWidget::pane {{ border: none; }}
            QTabBar::tab {{ background: {theme['secondary_bg']}; color: {theme['text_color']}; border: 1px solid {theme['main_bg']}; padding: 8px; }}
            QTabBar::tab:selected {{ background: {theme['main_bg']}; border-bottom: 2px solid {theme['accent_color_primary']}; }}
            QPushButton {{ background-color: {theme['accent_color_primary']}; color: white; border-radius: 5px; padding: 8px 15px; border: none; font-weight: bold; }}
            QPushButton:hover {{ background-color: {theme['accent_color_secondary']}; }}
            QLineEdit, QTextEdit, QComboBox, QListWidget, QTextBrowser {{ background-color: {theme['secondary_bg']}; color: {theme['text_color']}; border: 1px solid #5a5a5a; border-radius: 5px; padding: 5px; }}
            QLabel {{ color: {theme['text_color']}; background-color: transparent; }}
            QFrame#data_frame {{ background-color: {theme['secondary_bg']}; border: 1px solid #4a4a4a; }}
            QProgressBar {{ border: 1px solid #5a5a5a; border-radius: 5px; text-align: center; color: {theme['text_color']}; background-color: {theme['secondary_bg']}; }}
            QProgressBar::chunk {{ background-color: {theme['accent_color_primary']}; }}
            QScrollArea#ChatScrollArea {{ border: none; background-color: {theme['main_bg']}; }}
            QWidget#ChatScrollContent {{ background-color: {theme['main_bg']}; }}
            QSlider::groove:horizontal {{ height: 8px; background: {theme['secondary_bg']}; border-radius: 4px; }}
            QSlider::handle:horizontal {{ background: {theme['accent_color_primary']}; border: 1px solid {theme['accent_color_primary']}; width: 16px; margin: -4px 0; border-radius: 8px; }}
            QSlider::sub-page:horizontal {{ background: {theme['accent_color_secondary']}; border-radius: 4px; }}
        """
        self.setStyleSheet(stylesheet)
        if hasattr(self, 'chat_layout'):
            for i in range(self.chat_layout.count()):
                layout_item = self.chat_layout.itemAt(i)
                if isinstance(layout_item, QLayout):
                    if layout_item.count() > 0 and layout_item.itemAt(0).widget() is not None:
                        bubble = layout_item.itemAt(0).widget()
                        if isinstance(bubble, MessageBubble):
                            bubble.set_theme(theme)

    def load_initial_data(self):
        if not GEMINI_API_KEY:
            QMessageBox.warning(
                self, 
                "Clave API Faltante", 
                "No se encontró la clave 'GEMINI_API_KEY' en el archivo .env.\n\n"
                "Por favor, configura tu clave API de Gemini en el archivo .env para poder utilizar las consultas de IA."
            )
        self.progress_bar.setVisible(True); self.progress_bar.setFormat("Cargando datos iniciales..."); QApplication.processEvents()
        self.cargar_nombres_equipos_existentes()
        if self.combo_equipo.count() > 0: self.combo_equipo.setCurrentIndex(0); self.cambiar_formulario_equipo(self.combo_equipo.currentText())
        self.progress_bar.setFormat("Actualizando índice de IA..."); QApplication.processEvents()
        actualizar_indice(); self.progress_bar.setVisible(False)

    def init_pestana_consulta(self):
        layout = QVBoxLayout(self.tab_consulta); self.chat_scroll_area = QScrollArea(); self.chat_scroll_area.setWidgetResizable(True)
        self.chat_scroll_area.setObjectName("ChatScrollArea")
        scroll_content = QWidget(); scroll_content.setObjectName("ChatScrollContent")
        self.chat_layout = QVBoxLayout(scroll_content); self.chat_layout.addStretch()
        self.chat_scroll_area.setWidget(scroll_content); layout.addWidget(self.chat_scroll_area)
        input_layout = QHBoxLayout(); self.input_pregunta = QLineEdit(); self.input_pregunta.setPlaceholderText("Escribe tu pregunta aquí..."); self.input_pregunta.returnPressed.connect(self.realizar_consulta_ia)
        input_layout.addWidget(self.input_pregunta); btn_consultar = QPushButton("Enviar"); btn_consultar.clicked.connect(self.realizar_consulta_ia)
        input_layout.addWidget(btn_consultar); layout.addLayout(input_layout)

    def add_message_to_chat(self, widget, is_user=False):
        theme_name = self.theme_combo.currentText(); theme = THEMES.get(theme_name, THEMES["Dark Night"])
        if isinstance(widget, MessageBubble): widget.set_theme(theme)
        wrapper_layout = QHBoxLayout()
        if is_user: wrapper_layout.addStretch()
        wrapper_layout.addWidget(widget, 0, Qt.AlignLeft if not is_user else Qt.AlignRight)
        if not is_user: wrapper_layout.addStretch()
        self.chat_layout.insertLayout(self.chat_layout.count() - 1, wrapper_layout)
        QApplication.processEvents()
        self.chat_scroll_area.verticalScrollBar().setValue(self.chat_scroll_area.verticalScrollBar().maximum())

    def realizar_consulta_ia(self):
        pregunta = self.input_pregunta.text().strip()
        if not pregunta: return
        self.pregunta_actual = pregunta
        user_bubble = MessageBubble(pregunta, is_user=True)
        self.add_message_to_chat(user_bubble, is_user=True)
        self.input_pregunta.clear()

        pregunta_lower = pregunta.lower()
        # --- NUEVO: LÓGICA PARA COMANDOS DIRECTOS ---
        if pregunta_lower in ["dame una imagen", "muestrame una imagen"]:
            self.handle_direct_media_request('image')
        elif pregunta_lower in ["dame un video", "muestrame un video"]:
            self.handle_direct_media_request('video')
        else:
            # --- Lógica original de Gemini ---
            self.progress_bar.setVisible(True)
            self.ia_thread = ConsultaIATHread(faiss_index, id_to_data_map, pregunta)
            self.ia_thread.finished.connect(self.mostrar_resultado_ia)
            self.ia_thread.error.connect(self.mostrar_error_ia)
            self.ia_thread.status_update.connect(self.progress_bar.setFormat)
            self.ia_thread.start()

    # --- NUEVO: MÉTODO PARA MANEJAR COMANDOS DIRECTOS ---
    def handle_direct_media_request(self, media_type):
        table = 'imagenes' if media_type == 'image' else 'videos'
        columns = 'nombre_archivo, datos_imagen' if media_type == 'image' else 'nombre_archivo, datos_video'
        
        conn = sqlite3.connect(DB)
        all_media = conn.execute(f"SELECT {columns} FROM {table}").fetchall()
        conn.close()

        if not all_media:
            msg = f"No se encontraron {media_type}s en la base de datos."
            bubble = MessageBubble(msg, is_user=False)
            self.add_message_to_chat(bubble, is_user=False)
            return

        chosen_media = random.choice(all_media)
        (name, data) = chosen_media

        msg = f"Aquí tienes un(a) {media_type} al azar de la base de datos:"
        bubble = MessageBubble(msg, is_user=False)
        
        if media_type == 'image':
            bubble.add_media([(name, data)], [])
        else:
            bubble.add_media([], [(name, data)])
            
        self.add_message_to_chat(bubble, is_user=False)

    def mostrar_resultado_ia(self, respuesta, suggested_image_data, suggested_video_data):
        self.progress_bar.setVisible(False)
        ai_bubble = MessageBubble(respuesta, is_user=False)
        ai_bubble.add_media(suggested_image_data, suggested_video_data)
        self.add_message_to_chat(ai_bubble, is_user=False)
        guardar_historial(self.pregunta_actual, respuesta)
        self.cargar_historial_consulta()

    def mostrar_error_ia(self, mensaje_error):
        self.progress_bar.setVisible(False)
        error_bubble = MessageBubble(f"Error en IA: {mensaje_error}", is_user=False)
        self.add_message_to_chat(error_bubble)

    def init_pestana_historial(self):
        layout = QVBoxLayout(self.tab_historial); layout.addWidget(QLabel("<h2>Historial de Consultas</h2>"))
        self.historial_list = QListWidget(); self.historial_list.itemClicked.connect(self.mostrar_detalle_historial); layout.addWidget(self.historial_list)
        self.historial_detalle_pregunta = QLabel("<b>Pregunta:</b>"); layout.addWidget(self.historial_detalle_pregunta)
        self.historial_detalle_respuesta = QTextEdit(); self.historial_detalle_respuesta.setReadOnly(True); layout.addWidget(self.historial_detalle_respuesta)
        self.cargar_historial_consulta()

    def cargar_historial_consulta(self):
        self.historial_list.clear(); historial_data = cargar_historial()
        for pregunta, respuesta in historial_data: item = QListWidgetItem(pregunta); item.setData(Qt.UserRole, (pregunta, respuesta)); self.historial_list.addItem(item)
    
    def mostrar_detalle_historial(self, item):
        pregunta, respuesta = item.data(Qt.UserRole); self.historial_detalle_pregunta.setText(f"<b>Pregunta:</b> {pregunta}"); self.historial_detalle_respuesta.setText(respuesta)

    def init_pestana_datos(self):
        data_widget = QWidget(); layout = QVBoxLayout(data_widget)
        frame_equipo = QFrame(); frame_equipo.setObjectName("data_frame"); l_equipo = QVBoxLayout(frame_equipo); l_equipo.addWidget(QLabel("<h4>Gestión de Equipos</h4>")); combo_layout = QHBoxLayout()
        combo_layout.addWidget(QLabel("Seleccionar Equipo:")); self.combo_equipo = QComboBox(); self.combo_equipo.currentIndexChanged[str].connect(self.cambiar_formulario_equipo)
        combo_layout.addWidget(self.combo_equipo); self.btn_eliminar_equipo = QPushButton("Eliminar Equipo"); self.btn_eliminar_equipo.clicked.connect(self.eliminar_equipo_actual)
        combo_layout.addWidget(self.btn_eliminar_equipo); l_equipo.addLayout(combo_layout); layout.addWidget(frame_equipo)
        frame_img = QFrame(); frame_img.setObjectName("data_frame"); l_img = QVBoxLayout(frame_img); l_img.addWidget(QLabel("<h4>Gestión de Imágenes</h4>")); add_img_layout = QHBoxLayout()
        self.input_ruta_imagen = QLineEdit(); add_img_layout.addWidget(self.input_ruta_imagen); btn_sel_img = QPushButton("Seleccionar..."); btn_sel_img.clicked.connect(self.seleccionar_imagen)
        add_img_layout.addWidget(btn_sel_img); l_img.addLayout(add_img_layout); l_img.addWidget(QLabel("Palabras Clave:")); self.input_palabras_clave_imagen = QLineEdit()
        l_img.addWidget(self.input_palabras_clave_imagen); btn_add_img = QPushButton("Añadir Imagen"); btn_add_img.clicked.connect(self.agregar_imagen_a_equipo)
        l_img.addWidget(btn_add_img); self.list_imagenes = QListWidget(); l_img.addWidget(self.list_imagenes); img_btns_layout = QHBoxLayout()
        btn_ver_img = QPushButton("Ver Imagen"); btn_ver_img.clicked.connect(self.ver_imagen_seleccionada); btn_del_img = QPushButton("Eliminar Imagen"); btn_del_img.clicked.connect(self.eliminar_imagen_seleccionada)
        img_btns_layout.addWidget(btn_ver_img); img_btns_layout.addWidget(btn_del_img); l_img.addLayout(img_btns_layout); layout.addWidget(frame_img)
        frame_vid = QFrame(); frame_vid.setObjectName("data_frame"); l_vid = QVBoxLayout(frame_vid); l_vid.addWidget(QLabel("<h4>Gestión de Videos</h4>")); add_vid_layout = QHBoxLayout()
        self.input_ruta_video = QLineEdit(); add_vid_layout.addWidget(self.input_ruta_video); btn_sel_vid = QPushButton("Seleccionar..."); btn_sel_vid.clicked.connect(self.seleccionar_video)
        add_vid_layout.addWidget(btn_sel_vid); l_vid.addLayout(add_vid_layout); l_vid.addWidget(QLabel("Palabras Clave:")); self.input_palabras_clave_video = QLineEdit()
        l_vid.addWidget(self.input_palabras_clave_video); btn_add_vid = QPushButton("Añadir Video"); btn_add_vid.clicked.connect(self.agregar_video_a_equipo)
        l_vid.addWidget(btn_add_vid); self.list_videos = QListWidget(); l_vid.addWidget(self.list_videos); vid_btns_layout = QHBoxLayout()
        btn_ver_vid = QPushButton("Ver Video"); btn_ver_vid.clicked.connect(self.ver_video_seleccionado); btn_del_vid = QPushButton("Eliminar Video"); btn_del_vid.clicked.connect(self.eliminar_video_seleccionado)
        vid_btns_layout.addWidget(btn_ver_vid); vid_btns_layout.addWidget(btn_del_vid); l_vid.addLayout(vid_btns_layout); layout.addWidget(frame_vid)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(data_widget); main_layout = QVBoxLayout(self.tab_datos); main_layout.addWidget(scroll)
        
    def init_pestana_configuracion(self):
        layout = QVBoxLayout(self.tab_configuracion); layout.addWidget(QLabel("<h2>Configuración de Tema</h2>"))
        self.theme_combo = QComboBox(); self.theme_combo.addItems(THEMES.keys())
        self.theme_combo.currentIndexChanged.connect(self.change_theme)
        layout.addWidget(self.theme_combo); layout.addStretch()

    def change_theme(self):
        theme_name = self.theme_combo.currentText()
        self.apply_stylesheet(theme_name)

    def cargar_nombres_equipos_existentes(self):
        conn = sqlite3.connect(DB); nombres = [row[0] for row in conn.execute("SELECT nombre FROM equipos ORDER BY nombre ASC").fetchall()]; conn.close()
        self.combo_equipo.blockSignals(True); self.combo_equipo.clear(); self.combo_equipo.addItem("Nuevo Equipo"); self.combo_equipo.addItems(nombres); self.combo_equipo.blockSignals(False)
    
    def cambiar_formulario_equipo(self, texto):
        self.list_imagenes.clear(); self.list_videos.clear()
        if texto != "Nuevo Equipo" and texto != "":
            conn = sqlite3.connect(DB); equipo_id_res = conn.execute("SELECT id FROM equipos WHERE nombre=?", (texto,)).fetchone()
            if equipo_id_res:
                equipo_id = equipo_id_res[0]
                for img_id, name, kwords, _ in obtener_imagenes_por_equipo(equipo_id): item = QListWidgetItem(f"{name} ({kwords})"); item.setData(Qt.UserRole, img_id); self.list_imagenes.addItem(item)
                for vid_id, name, kwords in obtener_videos_por_equipo(equipo_id): item = QListWidgetItem(f"{name} ({kwords})"); item.setData(Qt.UserRole, vid_id); self.list_videos.addItem(item)
            conn.close()

    def eliminar_equipo_actual(self):
        nombre_equipo = self.combo_equipo.currentText()
        if nombre_equipo == "Nuevo Equipo": return
        if QMessageBox.question(self, 'Confirmar', f"Eliminar '{nombre_equipo}'?", QMessageBox.Yes|QMessageBox.No) == QMessageBox.Yes:
            conn = sqlite3.connect(DB); conn.execute("DELETE FROM equipos WHERE nombre=?", (nombre_equipo,)); conn.commit(); conn.close()
            self.cargar_nombres_equipos_existentes(); actualizar_indice()

    def seleccionar_imagen(self): fname, _ = QFileDialog.getOpenFileName(self, "Seleccionar Imagen", "", "Imágenes (*.png *.jpg)"); self.input_ruta_imagen.setText(fname) if fname else None
    def seleccionar_video(self): fname, _ = QFileDialog.getOpenFileName(self, "Seleccionar Video", "", "Videos (*.mp4 *.avi)"); self.input_ruta_video.setText(fname) if fname else None

    def agregar_imagen_a_equipo(self):
        nombre_equipo = self.combo_equipo.currentText()
        if nombre_equipo == "Nuevo Equipo": QMessageBox.warning(self, "Advertencia", "Seleccione un equipo."); return
        ruta = self.input_ruta_imagen.text(); kwords = self.input_palabras_clave_imagen.text()
        if not ruta or not kwords: QMessageBox.warning(self, "Error", "Seleccione imagen y ponga palabras clave."); return
        conn = sqlite3.connect(DB); equipo_id = conn.execute("SELECT id FROM equipos WHERE nombre=?", (nombre_equipo,)).fetchone()[0]; conn.close()
        with open(ruta, 'rb') as f: datos = f.read()
        if guardar_imagen_bd(equipo_id, os.path.basename(ruta), datos, kwords): self.cambiar_formulario_equipo(nombre_equipo); actualizar_indice()

    def agregar_video_a_equipo(self):
        nombre_equipo = self.combo_equipo.currentText()
        if nombre_equipo == "Nuevo Equipo": QMessageBox.warning(self, "Advertencia", "Seleccione un equipo."); return
        ruta = self.input_ruta_video.text(); kwords = self.input_palabras_clave_video.text()
        if not ruta or not kwords: QMessageBox.warning(self, "Error", "Seleccione video y ponga palabras clave."); return
        conn = sqlite3.connect(DB); equipo_id = conn.execute("SELECT id FROM equipos WHERE nombre=?", (nombre_equipo,)).fetchone()[0]; conn.close()
        with open(ruta, 'rb') as f: datos = f.read()
        if guardar_video_bd(equipo_id, os.path.basename(ruta), datos, kwords): self.cambiar_formulario_equipo(nombre_equipo); actualizar_indice()
    
    def ver_imagen_seleccionada(self):
        item = self.list_imagenes.currentItem();
        if not item: return
        conn = sqlite3.connect(DB); result = conn.execute("SELECT datos_imagen, nombre_archivo FROM imagenes WHERE id=?", (item.data(Qt.UserRole),)).fetchone(); conn.close()
        if result: pixmap = QPixmap(); pixmap.loadFromData(result[0]); viewer = PopupImageViewer(pixmap, title=result[1], parent=self); viewer.exec_()

    def ver_video_seleccionado(self):
        item = self.list_videos.currentItem();
        if not item: return
        conn = sqlite3.connect(DB); result = conn.execute("SELECT datos_video, nombre_archivo FROM videos WHERE id=?", (item.data(Qt.UserRole),)).fetchone(); conn.close()
        if result: viewer = PopupVideoPlayer(result[0], title=result[1], parent=self); viewer.exec_()
            
    def eliminar_imagen_seleccionada(self):
        item = self.list_imagenes.currentItem();
        if not item: return
        if QMessageBox.question(self, 'Confirmar', '¿Eliminar imagen?', QMessageBox.Yes|QMessageBox.No) == QMessageBox.Yes:
            if eliminar_imagen_bd(item.data(Qt.UserRole)): self.cambiar_formulario_equipo(self.combo_equipo.currentText()); actualizar_indice()
            
    def eliminar_video_seleccionado(self):
        item = self.list_videos.currentItem();
        if not item: return
        if QMessageBox.question(self, 'Confirmar', '¿Eliminar video?', QMessageBox.Yes|QMessageBox.No) == QMessageBox.Yes:
            if eliminar_video_bd(item.data(Qt.UserRole)): self.cambiar_formulario_equipo(self.combo_equipo.currentText()); actualizar_indice()

if __name__ == '__main__':
    crear_tablas()
    app = QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec_())