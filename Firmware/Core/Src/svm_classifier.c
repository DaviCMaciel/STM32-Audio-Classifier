/*
 * svm_classifier.c
 * VERSÃO COM A BIBLIOTECA ARM (Teste com classes definidas)
 */

#include "svm_classifier.h"
#include "arm_math.h"
#include "svm_scaler_2.h"
#include "svm_models_2.h"
#include <string.h>
#include <stdio.h>
#include "main.h"

extern UART_HandleTypeDef huart2;

/* ===================================================================
 * 1. MAPA DE CLASSES E BUFFERS
 * =================================================================== */

const char* SVM_CLASS_NAMES[NUM_CLASSES] = {
    "0 SemCorona", "1 Oxidado", "2 Fezes", "3 Salgado", "4 Flashover"
};

static uint32_t class_votes[NUM_CLASSES];
static float32_t scaled_features[NUM_FEATURES];

/* ===================================================================
 * 2. FUNÇÃO STANDARD SCALER
 * =================================================================== */

static void apply_scaler(float32_t *features)
{
    arm_sub_f32(features, (float32_t*)SVM_SCALER_MEAN, scaled_features, NUM_FEATURES);

    // Divisão manual (segura e rápida)
    for (int i = 0; i < NUM_FEATURES; i++) {
        scaled_features[i] = scaled_features[i] / SVM_SCALER_SCALE[i];
    }
}

/* ===================================================================
 * 3. FUNÇÃO PRINCIPAL DE PREVISÃO
 * =================================================================== */

int32_t svm_classifier_predict(float32_t *features)
{

	// --- NOVO: ENVIAR VETOR DE FEATURES PELA SERIAL ---
	// Formato: "FEAT:v1,v2,v3,...,v16\r\n"
	char feat_buffer[512];
	int offset = 0;

	offset += snprintf(feat_buffer, sizeof(feat_buffer), "FEAT:");

	for (int i = 0; i < NUM_FEATURES; i++) {
		// %.10f dá precisão suficiente para ver o erro float32
	    offset += snprintf(feat_buffer + offset, sizeof(feat_buffer) - offset, "%.10f,", features[i]);
	}

	// Substituir a última vírgula por quebra de linha
	snprintf(feat_buffer + offset - 1, sizeof(feat_buffer) - offset + 1, "\r\n");

	HAL_UART_Transmit(&huart2, (uint8_t*)feat_buffer, strlen(feat_buffer), 100);
	// --------------------------------------------------

	// 1. Normalizar
    apply_scaler(features);

    // 2. Zerar votos
    memset(class_votes, 0, sizeof(class_votes));

    // Debug Header
    // char dbg[100];
    // HAL_UART_Transmit(&huart2, (uint8_t*)"\n--- ARM Lib Prediction ---\r\n", 28, 100);

    int32_t model_index = 0;

    // 3. Votação One-vs-One
    for (int i = 0; i < NUM_CLASSES; i++)
    {
        for (int j = i + 1; j < NUM_CLASSES; j++)
        {
            const arm_svm_rbf_instance_f32* model = all_svm_models[model_index];

            int32_t result;

            // --- AQUI ESTÁ A MUDANÇA: CHAMADA À BIBLIOTECA ---
            // Agora que o modelo tem .classes = {0, 1}, a função deve
            // conseguir escrever 0 ou 1 na variável 'result'.
            arm_svm_rbf_predict_f32(model, scaled_features, &result);
            // --------------------------------------------------

            // Debug dos valores RAW para confirmar se funcionou
            // snprintf(dbg, sizeof(dbg), "M %dvs%d RAW: %ld\r\n", i, j, (long)result);
            // HAL_UART_Transmit(&huart2, (uint8_t*)dbg, strlen(dbg), 100);

            // Contabilizar votos
            if (result == 0) {
                class_votes[i]++;
            } else {
                class_votes[j]++;
            }

            model_index++;
        }
    }

    // 4. Encontrar Vencedor
    int32_t max_votes = -1;
    int32_t winner_index = -1;

    for (int i = 0; i < NUM_CLASSES; i++)
    {
        if ((int32_t)class_votes[i] > max_votes)
        {
            max_votes = class_votes[i];
            winner_index = i;
        }
    }

    // --- NOVO: IMPRIMIR OS VOTOS (DEBUG) ---
    char vote_debug[128];

    // Formata uma string com os votos de cada classe
    int len = snprintf(vote_debug, sizeof(vote_debug),
    		"DEBUG_VOTOS: %lu  %lu  %lu  %lu  %lu\r\n",
            class_votes[0], class_votes[1], class_votes[2], class_votes[3], class_votes[4]);

    // Envia pela Serial (precisa do extern huart2 declarado no topo)
    HAL_UART_Transmit(&huart2, (uint8_t*)vote_debug, len, 100);
    // ---------------------------------------
    return winner_index;
}
