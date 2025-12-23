/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body (Adaptado para processar todos os áudios via UART)
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "arm_math.h"

/* --- NOSSOS INCLUDES --- */
#include "feature_extractor.h" // Inclui Estratégia 1 e 3 Simplificada
#include "svm_classifier.h"    // <-- NOSSO NOVO CLASSIFICADOR

#include <stdio.h>    // Necessário para snprintf
#include <stdbool.h>  // Necessário para bool
#include <string.h>   // Necessário para strlen

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/**
 * @brief Estrutura para agrupar as amostras de áudio
 */
typedef struct {
    const char* name;       // Nome da amostra (ex: "fez_103")
    const float32_t* data;        // Ponteiro para o array de dados (ex: fez_103)
    uint32_t length;      // Tamanho do array (ex: AUDIO_LEN_FEZ_103)
} AudioSample;

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define FRAME_SIZE          5000
// Tamanho em bytes que esperamos receber (5000 floats * 4 bytes = 20000 bytes)
#define AUDIO_SIZE_BYTES (FRAME_SIZE * sizeof(float32_t))
// Tamanho em bytes que esperamos receber (16 floats * 4 bytes = 64 bytes)
#define FEATURE_VECTOR_SIZE_BYTES (NUM_FEATURES * sizeof(float32_t))
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
UART_HandleTypeDef huart2;

/* USER CODE BEGIN PV */
// Buffer único para guardar as 16 características combinadas
// (Define NUM_FEATURES como 16 se o compilador reclamar, ou inclui svm_scaler.h)
#ifndef NUM_FEATURES
#define NUM_FEATURES 16
#endif

static float32_t audio_buffer[FRAME_SIZE];
static float32_t feature_vector[NUM_FEATURES];
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART2_UART_Init(void);
/* USER CODE BEGIN PFP */
/**
 * @brief Envia uma mensagem de resultado pela UART
 */
void send_result_uart(const char* name, int32_t predicted_index)
{
    char uart_buffer[256];
    const char* class_name = SVM_CLASS_NAMES[predicted_index];

    // Formata a string (para ficar legível)
    int len = snprintf(uart_buffer, sizeof(uart_buffer),
                   "Amostra: %-10s -> Previsao: %s\r\n",
                   name,
                   class_name);

    if (len > 0 && len < sizeof(uart_buffer)) {
        HAL_UART_Transmit(&huart2, (uint8_t*)uart_buffer, len, HAL_MAX_DELAY);
        HAL_Delay(50);
    }
}

void send_msg(const char* msg) {
    HAL_UART_Transmit(&huart2, (uint8_t*)msg, strlen(msg), HAL_MAX_DELAY);
}
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USART2_UART_Init();

  /* USER CODE BEGIN 2 */

  // --- INÍCIO DO PROCESSAMENTO EM LOTE ---

  /* 1. Define a estrutura para guardar os resultados */
  TimeDomainFeatures time_features;
  LogMelFeatures log_mel_features; // <-- ALTERADO

  /* USER CODE END 2 */
  // Mensagem de Boas-vindas (para sabermos que a placa arrancou)
  send_msg("\r\n=== CLASSIFICADOR DE ISOLADORES (STM32 AI) ===\r\n");
  send_msg("Aguardando 20.000 bytes de audio (5000 floats)...\r\n");
  //send_msg("Aguardando as 16 Features de audio...\r\n");
  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {

	  // Variável para o byte de sincronia
	  uint8_t sync_byte = 0;

	  // 1. AGUARDAR SINCRONIA ('S')
	  // A placa fica parada aqui até receber 1 byte.
	  // Usamos HAL_MAX_DELAY para não gastar CPU enquanto espera.
	  HAL_UART_Receive(&huart2, &sync_byte, 1, HAL_MAX_DELAY);

	  // Só avançamos se o byte recebido for 'S'
	  if (sync_byte == 'S')
	  {
		  // 2. ENVIAR CONFIRMAÇÃO (ACK)
		  // Diz ao Python: "Recebi o S, estou pronto para os dados!"
		  HAL_UART_Transmit(&huart2, (uint8_t*)"OK", 2, 100);

		  // Indica visualmente que vai começar a receber (Liga LED)
		  HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_SET);

		  // 3. LER DADOS PELA SERIAL (Bloqueante com Timeout)
		  // Agora lemos os 20.000 bytes.
		  // Usamos um timeout de 1000ms (1s) para não travar se o PC falhar.
		  HAL_StatusTypeDef status = HAL_UART_Receive(&huart2,
		                    (uint8_t*)audio_buffer,
		                    AUDIO_SIZE_BYTES,
		                    3000);

		  if (status == HAL_OK)
		  {

			  // 4. PROCESSAMENTO


			  // Extração Temporal
			  calculate_time_domain_features(audio_buffer, &time_features);

			  // Extração Espectral
			  // (Não usamos spec_features aqui, só log_mel)
			  calculate_log_mel_features(audio_buffer, FRAME_SIZE, &log_mel_features);

			  // Montar vetor de 16 features
			  feature_vector[0] = time_features.rms;
			  feature_vector[1] = time_features.mae;
			  feature_vector[2] = time_features.std;
			  feature_vector[3] = (float32_t)time_features.zcr_count;
			  memcpy(&feature_vector[4], log_mel_features.log_mel, 12 * sizeof(float32_t));


			  // --- INÍCIO DO CRONÓMETRO ---
			  uint32_t start_tick = HAL_GetTick();

			  // 5. CLASSIFICAÇÃO
			  int32_t result = svm_classifier_predict(feature_vector);

			  // --- FIM DO CRONÓMETRO ---
			  uint32_t end_tick = HAL_GetTick();
			  uint32_t tempo_ms = end_tick - start_tick;


			  /*
			  // 5. ENVIAR VETOR DE VOLTA (64 Bytes)
			  // Envia os bytes crus (Little Endian)
			  HAL_UART_Transmit(&huart2, (uint8_t*)feature_vector, FEATURE_VECTOR_SIZE_BYTES, 500);*/


			   // 6. ENVIAR RESPOSTA
			  const char* nome_classe = SVM_CLASS_NAMES[result];
			  char resp[100];

			  // Formatamos a resposta para incluir "(XX ms)"
			  int len = snprintf(resp, sizeof(resp), "PREVISAO: %s (%lu ms)\r\n", nome_classe, tempo_ms);
			  HAL_UART_Transmit(&huart2, (uint8_t*)resp, len, 100);

		  }

		  else
		  {
			  send_msg("Erro na recepcao UART.\r\n");
		  	  // Limpa o erro da UART para não travar
		  	  __HAL_UART_CLEAR_OREFLAG(&huart2);
		  	  __HAL_UART_CLEAR_NEFLAG(&huart2);
		  	  __HAL_UART_CLEAR_FEFLAG(&huart2);
		  }

		  // Desliga o LED no fim do ciclo
		  HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_RESET);

	  }

    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  // ... (função igual à anterior, sem alterações) ...
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 16;
  RCC_OscInitStruct.PLL.PLLN = 336;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
  RCC_OscInitStruct.PLL.PLLQ = 4;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART2_UART_Init(void)
{
  // ... (função igual à anterior, sem alterações) ...
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 115200;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  // ... (função igual à anterior, sem alterações) ...
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pin : B1_Pin */
  GPIO_InitStruct.Pin = B1_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_IT_FALLING;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(B1_GPIO_Port, &GPIO_InitStruct);

  /*Configure GPIO pin : LD2_Pin */
  GPIO_InitStruct.Pin = LD2_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(LD2_GPIO_Port, &GPIO_InitStruct);
}

/* USER CODE BEGIN 4 */
// (A nossa função 'send_features_via_uart' já está no PFP)
/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  __disable_irq();
  while (1)
  {
	    HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin); // Pisca LED
	    HAL_Delay(200);
  }
  /* USER CODE END Error_Handler_Debug */
}

#ifdef  USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  * where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
