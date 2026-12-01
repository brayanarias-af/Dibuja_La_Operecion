---
title: Dibuja la operación
sdk: gradio
sdk_version: 6.5.1
app_file: app.py
---

# Dibuja la operación - versión ligera

La cámara y HandLandmarker se ejecutan en el navegador con MediaPipe Tasks Vision. El canvas se actualiza localmente. El servidor solo recibe coordenadas al comprobar y conserva métricas numéricas, no imágenes ni video ni trazos. Necesita acceso inicial a jsDelivr y Google Cloud Storage para cargar el modelo web. No requiere instalar MediaPipe en Python.

## Colab
Abre el cuaderno V7, ejecuta las celdas y abre el enlace público. Usa Chrome o Edge, pulsa Activar cámara y concede permisos. Abre la mano con pulgar e índice separados para calibrar. Índice solo dibuja; dos dedos levantan el lápiz; pinza comprueba. El botón manual, ratón y teclado son alternativas. Separa los dígitos. Si se equivoca el reconocedor, corrige la evaluación. No hay penalizaciones.

## Hugging Face Spaces
Crea un Space público con SDK Gradio y sube app.py, requirements.txt y README.md a la raíz. Abre la aplicación directamente en su URL HTTPS (no dentro de un iframe si no permite cámara). Prueba el enlace antes de entregar.

## Sustentación
VENTANA_SUAVIZADO ajusta la longitud de la deque del navegador. La lista contiene puntos, la pila contiene trazos y permite deshacer, y el diccionario organiza los niveles. El servidor usa DataFrame y JSON para responder qué nivel necesita más práctica. El proyecto utiliza MediaPipe web, no gr.Image(streaming=True); se tomó esa decisión para evitar enviar fotogramas.

## Pruebas pendientes
Verificar carga de CDN y cámara real, fluidez y consumo de RAM en Colab. La detección depende del equipo, la iluminación y la distancia visible.
