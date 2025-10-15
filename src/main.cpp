#include "TensorFlowLite_ESP32.h"
#include <Arduino.h>


#include "esp_camera.h"
#include "model_data.h"

#include "TensorFlowLite_ESP32.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// === CONFIGURACIÓN DE LA CÁMARA (AI Thinker) ===
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// === MEMORIA PARA TENSORFLOW ===
constexpr int kTensorArenaSize = 64 * 1024;
static uint8_t tensor_arena[kTensorArenaSize] __attribute__((section(".psram")));

// === CLASES ===
const char* labels[4] = {"Papel", "Cartón", "Metal", "Plástico"};

tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\nInicializando...");

  // --- Configurar cámara ---
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.frame_size   = FRAMESIZE_96X96;
  config.pixel_format = PIXFORMAT_RGB565;
  config.fb_count     = 1;
  config.fb_location  = CAMERA_FB_IN_PSRAM;

  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("Error al inicializar la cámara");
    return;
  }

  Serial.println("Cámara inicializada correctamente");


  // Crear el objeto de logging (reporte de errores)
static tflite::ErrorReporter* error_reporter = nullptr; // reporte de errores


  // --- Cargar modelo ---
  const tflite::Model* model = tflite::GetModel(modelo_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Modelo incompatible");
    return;
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize, nullptr);

  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Error al asignar tensores");
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.println("Modelo cargado correctamente ✅");
}

void loop() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Error al capturar imagen");
    return;
  }

  // --- Preprocesamiento básico ---
  // Se asume que la entrada del modelo es 96x96x3 y tipo int8
  uint8_t* frame_data = fb->buf;

  for (int i = 0; i < 96 * 96 * 3 && i < input->bytes; i++) {
    input->data.int8[i] = (int8_t)(frame_data[i] - 128);  // normalización simple
  }

  // --- Inferencia ---
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Error al ejecutar inferencia");
    esp_camera_fb_return(fb);
    return;
  }

  // --- Leer resultados ---
  int8_t* results = output->data.int8;
  int best_idx = 0;
  int8_t best_val = results[0];
  for (int i = 1; i < 4; i++) {
    if (results[i] > best_val) {
      best_val = results[i];
      best_idx = i;
    }
  }

  Serial.print("Clasificación: ");
  Serial.println(labels[best_idx]);

  esp_camera_fb_return(fb);
  delay(2000);  // espera antes de siguiente frame
}
