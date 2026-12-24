// Validation de l'hypothese H1 : execution du modele de detection quantifie
// sur ESP32, et mesure de la latence d'inference et de l'empreinte memoire.
//
// Le programme ne communique pas et n'entraine rien. Il charge le modele issu
// de l'entrainement federe, le fait tourner sur des fenetres de test
// embarquees, et compare les scores obtenus a ceux calcules sur machine hote
// avec le meme modele quantifie. Cette comparaison verifie que le portage
// n'introduit aucun ecart numerique.

#include <cmath>
#include <cstdio>

#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "model_data.h"
#include "test_data.h"

namespace {

// L'arene contient les tenseurs intermediaires. Sa taille est surdimensionnee
// volontairement : le programme rapporte l'occupation reelle, qui est la
// valeur a reporter dans le memoire.
constexpr int kArenaSize = 16 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];

constexpr int kRepetitionsLatence = 200;

const tflite::Model* g_tfl_model = nullptr;
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_input = nullptr;
TfLiteTensor* g_output = nullptr;

// Quantifie une fenetre, execute l'inference, puis calcule l'erreur de
// reconstruction. La comparaison porte sur l'entree telle que le modele la
// voit, c'est a dire apres quantification puis dequantification, ce qui
// reproduit exactement le calcul fait sur machine hote.
float ScoreFenetre(const float* fenetre, int64_t* duree_us) {
  const bool entier = (g_input->type == kTfLiteInt8);
  float reference[WINDOW_SIZE];  // entree telle que le modele la voit

  if (entier) {
    const float si = g_input->params.scale;
    const int32_t zi = g_input->params.zero_point;
    int8_t* entree = g_input->data.int8;
    for (int j = 0; j < WINDOW_SIZE; ++j) {
      // rintf applique l'arrondi au plus proche pair, comme la fonction de
      // reference cote hote. lroundf arrondit les demis a l'oppose de zero
      // et produirait des ecarts d'un pas de quantification.
      int32_t v = static_cast<int32_t>(rintf(fenetre[j] / si)) + zi;
      if (v < -128) v = -128;
      if (v > 127) v = 127;
      entree[j] = static_cast<int8_t>(v);
      reference[j] = (static_cast<float>(entree[j]) - zi) * si;
    }
  } else {
    float* entree = g_input->data.f;
    for (int j = 0; j < WINDOW_SIZE; ++j) {
      entree[j] = fenetre[j];
      reference[j] = fenetre[j];
    }
  }

  const int64_t t0 = esp_timer_get_time();
  const TfLiteStatus st = g_interpreter->Invoke();
  const int64_t t1 = esp_timer_get_time();
  if (duree_us) *duree_us = t1 - t0;
  if (st != kTfLiteOk) return -1.0f;

  double acc = 0.0;
  if (g_output->type == kTfLiteInt8) {
    const float so = g_output->params.scale;
    const int32_t zo = g_output->params.zero_point;
    const int8_t* sortie = g_output->data.int8;
    for (int j = 0; j < WINDOW_SIZE; ++j) {
      const float yd = (static_cast<float>(sortie[j]) - zo) * so;
      const float d = reference[j] - yd;
      acc += static_cast<double>(d) * d;
    }
  } else {
    const float* sortie = g_output->data.f;
    for (int j = 0; j < WINDOW_SIZE; ++j) {
      const float d = reference[j] - sortie[j];
      acc += static_cast<double>(d) * d;
    }
  }
  return static_cast<float>(acc / WINDOW_SIZE);
}

}  // namespace

extern "C" void app_main(void) {
  printf("\n");
  printf("==============================================\n");
  printf("  Validation H1 : inference embarquee ESP32\n");
  printf("==============================================\n\n");

  const size_t heap_depart = esp_get_free_heap_size();

  g_tfl_model = tflite::GetModel(g_model);
  if (g_tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    printf("ERREUR : version de schema %lu, attendue %d\n",
           static_cast<unsigned long>(g_tfl_model->version()),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  // Le modele n'emploie que des couches entierement connectees et des
  // activations ReLU. Les operateurs de quantification sont declares par
  // precaution, le convertisseur pouvant en inserer.
  static tflite::MicroMutableOpResolver<4> resolver;
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddQuantize();
  resolver.AddDequantize();

  static tflite::MicroInterpreter interpreter(g_tfl_model, resolver,
                                              g_arena, kArenaSize);
  g_interpreter = &interpreter;

  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    printf("ERREUR : allocation des tenseurs impossible.\n");
    printf("Augmenter kArenaSize puis reconstruire.\n");
    return;
  }

  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);

  const bool entier_io = (g_input->type == kTfLiteInt8);
  printf("Modele\n");
  printf("  taille en flash        : %u octets (%.2f Ko)\n",
         g_model_len, g_model_len / 1024.0);
  printf("  interface              : %s\n",
         entier_io ? "entiers 8 bits" : "virgule flottante");
  if (entier_io) {
    printf("  entree                 : echelle %.8f, zero %ld\n",
           g_input->params.scale,
           static_cast<long>(g_input->params.zero_point));
    printf("  sortie                 : echelle %.8f, zero %ld\n",
           g_output->params.scale,
           static_cast<long>(g_output->params.zero_point));
  }

  printf("\nMemoire\n");
  printf("  arene declaree         : %d octets\n", kArenaSize);
  printf("  arene reellement usee  : %u octets (%.2f Ko)\n",
         static_cast<unsigned>(g_interpreter->arena_used_bytes()),
         g_interpreter->arena_used_bytes() / 1024.0);
  printf("  tas libre au depart    : %u octets\n",
         static_cast<unsigned>(heap_depart));
  printf("  tas libre apres init   : %u octets\n",
         static_cast<unsigned>(esp_get_free_heap_size()));

  // --- Verification numerique du portage -------------------------------
  int64_t duree;
  ScoreFenetre(g_test_windows[0], &duree);  // prechauffage

  float ecart_max = 0.0f;
  double ecart_moy = 0.0;
  int detections = 0, vrais_positifs = 0, faux_positifs = 0;

  for (int i = 0; i < N_TEST; ++i) {
    const float s = ScoreFenetre(g_test_windows[i], nullptr);
    const float e = fabsf(s - g_scores_reference[i]);
    if (e > ecart_max) ecart_max = e;
    ecart_moy += e;

    if (s > SEUIL_DETECTION) {
      ++detections;
      if (g_labels[i]) ++vrais_positifs; else ++faux_positifs;
    }
  }
  ecart_moy /= N_TEST;

  printf("\nVerification du portage (%d fenetres)\n", N_TEST);
  printf("  ecart max au score hote : %.9f\n", ecart_max);
  printf("  ecart moyen             : %.9f\n", ecart_moy);
  printf("  alertes emises          : %d (dont %d correctes, %d fausses)\n",
         detections, vrais_positifs, faux_positifs);

  // --- Mesure de la latence --------------------------------------------
  int64_t total = 0, mini = INT64_MAX, maxi = 0;
  for (int r = 0; r < kRepetitionsLatence; ++r) {
    const int i = r % N_TEST;
    ScoreFenetre(g_test_windows[i], &duree);
    total += duree;
    if (duree < mini) mini = duree;
    if (duree > maxi) maxi = duree;
  }

  // Chaine complete : quantification, inference, dequantification, erreur
  const int64_t t0 = esp_timer_get_time();
  for (int r = 0; r < kRepetitionsLatence; ++r) {
    ScoreFenetre(g_test_windows[r % N_TEST], nullptr);
  }
  const int64_t t_chaine = esp_timer_get_time() - t0;

  printf("\nLatence sur %d repetitions\n", kRepetitionsLatence);
  printf("  inference seule, moyenne : %.3f ms\n",
         total / 1000.0 / kRepetitionsLatence);
  printf("  inference seule, min     : %.3f ms\n", mini / 1000.0);
  printf("  inference seule, max     : %.3f ms\n", maxi / 1000.0);
  printf("  chaine complete, moyenne : %.3f ms\n",
         t_chaine / 1000.0 / kRepetitionsLatence);

  printf("\nMemoire apres execution\n");
  printf("  tas libre                : %u octets\n",
         static_cast<unsigned>(esp_get_free_heap_size()));
  printf("  minimum atteint          : %u octets\n",
         static_cast<unsigned>(esp_get_minimum_free_heap_size()));

  printf("\n--- Mesures a reporter en IV.2.1 ---\n");
  printf("  latence par fenetre      : %.3f ms\n",
         t_chaine / 1000.0 / kRepetitionsLatence);
  printf("  empreinte statique       : %.2f Ko\n", g_model_len / 1024.0);
  printf("  memoire d'execution      : %.2f Ko\n",
         g_interpreter->arena_used_bytes() / 1024.0);
  printf("  ecart au modele hote     : %.9f\n", ecart_max);
  printf("\nTermine.\n");

  while (true) {
    vTaskDelay(pdMS_TO_TICKS(10000));
  }
}
