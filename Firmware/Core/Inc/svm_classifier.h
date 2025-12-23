/*
 * svm_classifier.h
 *
 * Cabeçalho para o classificador SVM Multi-Classe (One-vs-One)
 * Usa os modelos exportados de svm_scaler.h e svm_models.h
 */

#ifndef SVM_CLASSIFIER_H_
#define SVM_CLASSIFIER_H_

#include "arm_math_types.h"
#include "svm_scaler_2.h"     // Para NUM_FEATURES (que é 16)

// Protótipo da nossa função principal de previsão
// Recebe 16 features, retorna um índice de classe (0-4)
int32_t svm_classifier_predict(float32_t *features);

// Mapeamento dos índices para os nomes das classes (para o main.c usar)
extern const char* SVM_CLASS_NAMES[5];


#endif /* SVM_CLASSIFIER_H_ */
