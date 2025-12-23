#include "feature_extractor.h"
#include "string.h"
#include <math.h>   // Para logf ()

/* --- INCLUDES PARA LOG-MEL (Estratégia 3 Simplificada) --- */
// (Certifica-te que estes ficheiros estão no teu projeto!)
#include "mfcc_isoladorARM_12filt.h"  // Os teus NOVOS coeficientes de 12 filtros
#include "arm_const_structs.h" // Constantes da CMSIS-DSP (para a FFT)

/* ===================================================================
 * BUFFERS GLOBAIS (Estáticos para não sobrecarregar a Stack)
 * =================================================================== */

/* --- Buffers para Estratégia 1 --- */
static float32_t float_buffer[FRAME_SIZE]; // 5000 amostras
static float32_t temp_buffer[FRAME_SIZE];  // 5000 amostras

/* --- Buffers para Estratégia 3 (Log-Mel) --- */

// Instância para a RFFT (Real FFT)
static arm_rfft_fast_instance_f32 rfft_inst;
// Flag para inicializar a FFT apenas uma vez
static int rfft_initialized = 0;

// Buffer para o frame "janelado" (windowed)
static float32_t logmel_frame_buffer[LOGMEL_FRAME_LEN];
// Buffer para a saída da FFT (tamanho 2048 para [R, I, R, I...])
static float32_t logmel_fft_buffer[LOGMEL_FRAME_LEN];
// Buffer para o Espectro de Potência (FFT de 2048 -> 1025 pontos de magnitude)
static float32_t logmel_power_spectrum[LOGMEL_FRAME_LEN / 2 + 1];
// Buffer para as 12 energias de UM frame
static float32_t logmel_energies[LOGMEL_NUM_BANDS];
// Buffer para ACUMULAR a soma de todos os frames
static float32_t logmel_sum[LOGMEL_NUM_BANDS];


/* ===================================================================
 * FUNÇÕES DA ESTRATÉGIA 1 (Já validadas)
 * =================================================================== */
/**
 * @brief Normaliza o buffer de entrada do ADC (float32_t) para
 * ponto flutuante [-1.0, 1.0] (float32_t).
 */
static void normalize_signal(const float32_t* p_raw_data, float32_t* p_out_buffer, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
    {
        /* O passo mais importante: replicar a normalização do Python */
        /* (amostra_float - 2048.0f) / 2048.0f */
        // O cast (float32_t) foi removido pois p_raw_data[i] já é float
        p_out_buffer[i] = (p_raw_data[i] - ADC_OFFSET) / ADC_NORMALIZER;
    }
}

/**
 * @brief Calcula a Contagem de Cruzamentos por Zero (ZCR).
 */
// CÓDIGO CORRIGIDO
static uint32_t calculate_zcr_count(float32_t* p_data, uint32_t len)
{
    uint32_t count = 0;
    for (uint32_t i = 1; i < len; i++)
    {
        /*
         * A lógica agora verifica explicitamente as mudanças de sinal,
         * tratando o '0.0' como se fosse um número positivo.
         */

        // CONDIÇÃO 1: Cruzou de negativo para positivo (ou zero)?
        if ( (p_data[i] >= 0.0f && p_data[i-1] < 0.0f) ||

        // CONDIÇÃO 2: Cruzou de positivo (ou zero) para negativo?
             (p_data[i] < 0.0f  && p_data[i-1] >= 0.0f) )
        {
            count++;
        }
    }
    return count;
}


/**
 * @brief Função principal: Calcula todas as 4 características (Estratégia 1).
 */
void calculate_time_domain_features(const float32_t* p_raw_adc_data, TimeDomainFeatures* p_features)
{

    float32_t rms_result;
    float32_t mean_abs_result;
    float32_t std_result;
    uint32_t  zcr_result;

    /* * PASSO 1: Normalizar o sinal
     * Converte o buffer [~0, ~4095] para [-1.0, 1.0]
     * e salva em 'g_float_buffer'.
     */
    normalize_signal(p_raw_adc_data, float_buffer, FRAME_SIZE);

    /* * PASSO 2: Característica 1 - RMS
     */
    arm_rms_f32(float_buffer, FRAME_SIZE, &rms_result);
    p_features->rms = rms_result;

    /* * PASSO 3: Característica 2 - MAE
     */
    arm_abs_f32(float_buffer, temp_buffer, FRAME_SIZE); // np.abs(y)
    arm_mean_f32(temp_buffer, FRAME_SIZE, &mean_abs_result); // np.mean(...)
    p_features->mae = mean_abs_result;

    /* * PASSO 4: Característica 3 - STD
     */
    arm_std_f32(float_buffer, FRAME_SIZE, &std_result);
    p_features->std = std_result;

    /* * PASSO 5: Característica 4 - ZCR
     */
    zcr_result = calculate_zcr_count(float_buffer, FRAME_SIZE);
    p_features->zcr_count = zcr_result;
}

/* ===================================================================
 * FUNÇÕES DA ESTRATÉGIA 3 SIMPLIFICADA (Novas)
 * =================================================================== */

/**
 * @brief Inicializa a instância da RFFT (se ainda não o foi)
 */
static void initialize_fft_instance(void)
{
    if (!rfft_initialized)
    {
        // Prepara a instância da FFT para processar 2048 pontos
        arm_rfft_fast_init_f32(&rfft_inst, LOGMEL_FRAME_LEN);
        rfft_initialized = 1;
    }
}

/**
 * @brief (NOVA FUNÇÃO) Calcula a MÉDIA das 12 bandas Log-Mel
 */
void calculate_log_mel_features(const float32_t* p_raw_adc_data, uint32_t audio_len, LogMelFeatures* p_features)
{
    // 1. Garante que a instância da FFT está inicializada
    initialize_fft_instance();

    // 2. Normaliza o sinal de entrada COMPLETO (5000 amostras)
    // Usamos g_float_buffer (FRAME_SIZE=5000)
    normalize_signal(p_raw_adc_data, float_buffer, audio_len);

    // 3. Define a lógica do "sliding window" (janela deslizante)
    uint32_t step = (uint32_t)((float)LOGMEL_FRAME_LEN * (1.0f - LOGMEL_OVERLAP_RATIO));
    if (step == 0) step = 1; // Garante que nunca é 0 (passo = 512)

    // 4. Zera o buffer de soma e o contador de frames
    memset(logmel_sum, 0, sizeof(logmel_sum));
    uint32_t total_frames = 0;

    // Constante "floor" para evitar log(0)
    const float32_t LOG_FLOOR = 1e-9f;

    // 5. Loop (Sliding Window)
    // Itera sobre o áudio normalizado (g_float_buffer)
    for (uint32_t start_idx = 0; start_idx + LOGMEL_FRAME_LEN <= audio_len; start_idx += step)
    {
        /* --- PASSO 3a: Aplicar Janela (Hanning) --- */
        // p_frame = g_float_buffer[start_idx] * mfcc_window_coefs_win1
        arm_mult_f32(&float_buffer[start_idx],       // Ponteiro para o frame atual
                     (float32_t*)mfcc_window_coefs_win1, // Ponteiro para a janela Hanning (precisa de cast)
                     logmel_frame_buffer,              // Buffer de saída "janelado"
                     LOGMEL_FRAME_LEN);

        /* --- PASSO 3b: Calcular FFT --- */
        // Calcula a FFT "in-place" (saída sobrepõe a entrada)
        arm_rfft_fast_f32(&rfft_inst, logmel_frame_buffer, logmel_fft_buffer, 0); // 0 = Forward FFT

        /* --- PASSO 3c: Calcular Espectro de Potência (Magnitude^2) --- */
        // A saída da FFT (logmel_fft_buffer) é [R(0), I(0), R(1), I(1), ... R(N/2), I(N/2)]
        // (I(0) e I(N/2) são sempre 0, mas a função lida com isso)
        // A função calcula (R^2 + I^2) para 1025 pontos.
        arm_cmplx_mag_squared_f32(logmel_fft_buffer,       // Entrada (intercalada)
                                  logmel_power_spectrum, // Saída (1025 pontos)
                                  LOGMEL_FRAME_LEN / 2 + 1);

        /* --- PASSO 3d: Aplicar os 12 Filtros Mel --- */
        uint32_t coef_index = 0;
        for (int i = 0; i < LOGMEL_NUM_BANDS; i++)
        {
            uint32_t start_bin = mfcc_filter_pos_mel1[i];
            uint32_t num_bins  = mfcc_filter_len_mel1[i];

            // Calcula o "Dot Product" (produto escalar) entre o espectro e os pesos do filtro
            arm_dot_prod_f32(
                &logmel_power_spectrum[start_bin], // Ponteiro para o espectro (onde o filtro começa)
                (float32_t*)&mfcc_filter_coefs_mel1[coef_index], // Coeficientes do filtro (cast)
                num_bins,                          // Quantos pontos multiplicar
                &logmel_energies[i]                // Onde guardar a energia somada
            );

            coef_index += num_bins; // Avança o ponteiro de coeficientes
        }

        /* --- PASSO 3e: Calcular Logaritmo --- */
        // (Opcional: converter para dB (10*log10(x)), mas log(x) é mais simples)
        for (int i = 0; i < LOGMEL_NUM_BANDS; i++)
        {
            // Adiciona um "floor" para evitar log(0) = -Infinito
            logmel_energies[i] = logf(logmel_energies[i] + LOG_FLOOR);
        }

        /* --- PASSO 3f: Acumular --- */
        // logmel_sum = logmel_sum + logmel_energies
        arm_add_f32(logmel_sum, logmel_energies, logmel_sum, LOGMEL_NUM_BANDS);

        total_frames++;
    }

    // 6. Calcula a média final
    if (total_frames > 0)
    {
        // p_features->log_mel = logmel_sum / total_frames
        arm_scale_f32(logmel_sum, 1.0f / (float32_t)total_frames, p_features->log_mel, LOGMEL_NUM_BANDS);
    }
    else
    {
        memset(p_features->log_mel, 0, sizeof(p_features->log_mel));
    }
}
