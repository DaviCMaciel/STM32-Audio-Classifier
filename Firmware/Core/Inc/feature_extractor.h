/*
 * feature_extractor.h
 * (Versão atualizada para Estratégia 1 + 3)
 */
#ifndef FEATURE_EXTRACTOR_H
#define FEATURE_EXTRACTOR_H

#include "arm_math.h"
#include "stdint.h"

/* --- Parâmetros Estratégia 1 --- */
#define FRAME_SIZE          5000
#define ADC_OFFSET          2048.0f
#define ADC_NORMALIZER      2048.0f

/* --- Parâmetros Estratégia 3 Simplificada (Log-Mel) --- */
/* (Valores do teu script gerador e mfcc_isoladorARM_12filt.h) */
#define LOGMEL_NUM_BANDS   12     // O teu 'melFilters' (NB_MFCC_NB_FILTER_MEL1)
#define LOGMEL_FRAME_LEN   2048   // O teu 'fftlength' (NB_MFCC_WIN_COEFS_WIN1)
#define LOGMEL_OVERLAP_RATIO 0.75f  // 75% overlap

/* --- Estruturas de Saída --- */

/**
 * @brief Estrutura para guardar as 4 características da Estratégia 1.
 */
typedef struct {
    float32_t rms;
    float32_t mae;
    float32_t std;
    uint32_t  zcr_count;
} TimeDomainFeatures;

/**
 * @brief Estrutura para guardar as 12 características (médias) da Estratégia 3.
 */
typedef struct {
    float32_t log_mel[LOGMEL_NUM_BANDS]; // Vetor para os 13 coeficientes
} LogMelFeatures;


/* --- Protótipos das Funções --- */

/**
 * @brief (Estratégia 1) Calcula as 4 características do Domínio do Tempo.
 *
 * @param p_raw_adc_data Ponteiro para os dados CONSTANTES (na FLASH).
 * @param p_features Ponteiro para a struct de saída.
 */
void calculate_time_domain_features(const float32_t* p_raw_adc_data, TimeDomainFeatures* p_features);

/**
 * @brief (Estratégia 3 Simplificada) Calcula a MÉDIA das 12 bandas Log-Mel.
 *
 * Esta função implementa manualmente: FFT -> Filtros -> Log -> Média.
 *
 * @param p_raw_adc_data Ponteiro para os dados CONSTANTES (na FLASH).
 * @param audio_len O comprimento total do áudio (ex: 5000).
 * @param p_features Ponteiro para a struct de saída.
 */
void calculate_log_mel_features(const float32_t* p_raw_adc_data, uint32_t audio_len, LogMelFeatures* p_features);

#endif // FEATURE_EXTRACTOR_H
