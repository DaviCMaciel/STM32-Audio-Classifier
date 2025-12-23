import numpy as np
import os
import sys
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

from dsp_utils import extrair_features_python_manual, NUM_FEATURES

# ==============================================================================
# VARIÁVEIS GLOBAIS E CONFIGURAÇÃO DE CAMINHOS
# ==============================================================================

# 1. Descobre onde este arquivo (train_and_export.py) está no disco
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Sobe um nível para chegar na pasta 'Software' 
# (Já que o script está em 'Software/src')
SOFTWARE_ROOT = os.path.dirname(SCRIPT_DIR)

# 3. Define o caminho padrão para a pasta de amostras do GitHub
DATASET_SAMPLES_PATH = os.path.join(SOFTWARE_ROOT, "dataset_samples")

# --- ESCOLHA DO DATASET ---
# Opção A: Usar o dataset pequeno do GitHub (Padrão para quem baixa o código)
CAMINHO_DATASET = DATASET_SAMPLES_PATH

# Validação simples para não dar erro depois
if not os.path.exists(CAMINHO_DATASET):
    print(f"ALERTA CRÍTICO: Dataset não encontrado em: {CAMINHO_DATASET}")
    print("Verifique se a pasta 'dataset_samples' existe ou ajuste o CAMINHO_DATASET.")
    sys.exit(1)

TEST_SIZE = 0.20  # 20% para teste

# ==============================================================================
# FUNÇÃO PARA CARREGAR O DATASET COMPLETO
# ==============================================================================
def carregar_dataset(dataset_path):
  """
  Varre a pasta do dataset, extrai as 16 features de cada .txt
  usando a função MANUAL (extrair_features_python_manual)
  e retorna X (features) e y (rótulos).
  """
  X_list = []
  y_list = []
  
  # Encontra as subpastas (que são as classes)
  try:
    nomes_classes = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
  except FileNotFoundError:
    print(f"ERRO: Pasta do dataset não encontrada em: {dataset_path}")
    return None, None, None
  
  if not nomes_classes:
    print(f"ERRO: Nenhuma subpasta (classe) encontrada em: {dataset_path}")
    return None, None, None

  print(f"Classes encontradas: {nomes_classes}")
  
  total_arquivos = 0
  
  # Itera por cada classe (subpasta)
  for classe in nomes_classes:
    pasta_classe = os.path.join(dataset_path, classe)
    
    # Itera por cada arquivo .txt na pasta da classe
    for nome_arquivo in os.listdir(pasta_classe):
      if nome_arquivo.endswith(".txt"):
        caminho_arquivo = os.path.join(pasta_classe, nome_arquivo)
        
        # Extrai as 16 features usando a função manual
        features = extrair_features_python_manual(caminho_arquivo)
        
        if features is not None:
          X_list.append(features)
          y_list.append(classe)
          total_arquivos += 1
        else:
          print(f"Aviso: Falha ao processar {caminho_arquivo}")
          
  if total_arquivos == 0:
    print("ERRO: Nenhum arquivo .txt foi processado com sucesso.")
    return None, None, None
  
  # Converte as listas para arrays numpy para o scikit-learn
  X = np.array(X_list, dtype=np.float32)
  y = np.array(y_list)
  
  return X, y, nomes_classes

# ==============================================================================
# LÓGICA PRINCIPAL DE SPLIT E TREINO
# ==============================================================================

def listar_todos_arquivos(dataset_path):
    """Retorna uma lista de (caminho_arquivo, label) para TODOS os ficheiros."""
    arquivos = []
    labels = []
    
    try:
        classes = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    except FileNotFoundError:
        print("Erro: Pasta não encontrada.")
        return [], [], []

    for cls in classes:
        pasta_classe = os.path.join(dataset_path, cls)
        for f in os.listdir(pasta_classe):
            if f.endswith(".txt"):
                arquivos.append(os.path.join(pasta_classe, f))
                labels.append(cls)
                
    return arquivos, labels, classes

# ==============================================================================
# 5. FUNÇÕES DO EXPORTADOR (NOVAS)
# ==============================================================================

def format_c_array(var_name, data, dtype="float32_t"):
    """Formata um array numpy para uma string de array C."""
    header = f"const {dtype} {var_name}[{len(data)}] = {{\n"
    body = ""
    for i, val in enumerate(data):
        if dtype == "float32_t":
            body += f"{val:.10e}f"
        else:
            body += f"{val}"
            
        if (i + 1) < len(data):
            body += ", "
        if (i + 1) % 10 == 0:
            body += "\n"
    
    return header + body + "\n};\n"

def format_c_svm_rbf_struct(model_name, clf):
    """Formata um único modelo SVM binário para a estrutura C da CMSIS-DSP."""
    
    # O scikit-learn inverte o intercept (rho)
    intercept = -clf.intercept_[0]
    
    # O scikit-learn usa classes 0 e 1, mas o dual_coef_ 
    # é armazenado como [+alpha] para a classe 1 e [-alpha] para a classe 0.
    # A CMSIS-DSP espera apenas os valores de alpha, então pegamos o valor absoluto.
    # NOTA: O dual_coef_[0] contém os coeficientes para os vetores de suporte de ambas as classes
    dual_coefs = clf.dual_coef_[0]
    
    # Os vetores de suporte
    support_vectors = clf.support_vectors_
    
    # O gamma (no scikit-learn 'scale' = 1 / (n_features * X.var()))
    # Vamos usar o valor numérico que ele calculou
    gamma = clf._gamma
    
    nb_support_vectors = support_vectors.shape[0]
    
    # Constrói a string C
    output = ""
    output += f"/* --- Modelo SVM Binário: {model_name} --- */\n"
    output += f"#define {model_name.upper()}_NUM_SAMPLES {nb_support_vectors}\n"
    output += f"#define {model_name.upper()}_GAMMA {gamma:.10e}f\n"
    output += f"#define {model_name.upper()}_INTERCEPT {intercept:.10e}f\n\n"
    
    # Array de Coeficientes Duplos (Alphas)
    output += format_c_array(f"{model_name}_dual_coefs", dual_coefs) + "\n"
    
    # Array de Vetores de Suporte (achatado)
    sv_flat = support_vectors.flatten()
    output += format_c_array(f"{model_name}_support_vectors", sv_flat) + "\n"
    
    # A estrutura de instância da CMSIS
    output += f"const arm_svm_rbf_instance_f32 {model_name}_inst = {{\n"
    output += f"    .nbOfSupportVectors = {model_name.upper()}_NUM_SAMPLES,\n"
    output += f"    .vectorDimension = {NUM_FEATURES},\n"
    output += f"    .intercept = {model_name.upper()}_INTERCEPT,\n"
    output += f"    .dualCoefficients = (float32_t*){model_name}_dual_coefs,\n"
    output += f"    .supportVectors = (float32_t*){model_name}_support_vectors,\n"
    output += f"    .classes = (int32_t*)svm_binary_classes,\n"
    output += f"    .gamma = {model_name.upper()}_GAMMA\n"
    output += "};\n\n"
    
    return output

# ==============================================================================
# 6. EXECUTOR PRINCIPAL (MODIFICADO PARA EXPORTAR)
# ==============================================================================
if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    
    print(f"--- Mapeando dataset em: {CAMINHO_DATASET} ---")
    
    # 1. Listar todos os arquivos
    all_files = []
    all_labels = []
    
    if not os.path.exists(CAMINHO_DATASET):
        print("Erro: Pasta não encontrada.")
        sys.exit(1)
        
    classes = sorted([d for d in os.listdir(CAMINHO_DATASET) if os.path.isdir(os.path.join(CAMINHO_DATASET, d))])
    print(f"Classes encontradas: {classes}")
    
    for cls in classes:
        pth = os.path.join(CAMINHO_DATASET, cls)
        for f in os.listdir(pth):
            if f.endswith(".txt"):
                all_files.append(os.path.join(pth, f))
                all_labels.append(cls)
                
    print(f"Total de arquivos: {len(all_files)}")
    
    # 2. Dividir em Treino e Teste
    print(f"\nDividindo dataset ({100 - TEST_SIZE*100:.0f}% Treino / {TEST_SIZE*100:.0f}% Teste)...")
    files_train, files_test, y_train_str, y_test_str = train_test_split(
        all_files, all_labels, 
        test_size=TEST_SIZE, 
        stratify=all_labels, 
        random_state=42
    )
    
    print(f"Amostras de Treino: {len(files_train)}")
    print(f"Amostras de Teste:  {len(files_test)}")
    
    # 3. Extrair Características do TREINO
    print("\nExtraindo características do conjunto de TREINO...")
    X_train = []
    y_train_final = [] # Caso algum arquivo falhe
    
    
    for i, f in enumerate(files_train):
        feat = extrair_features_python_manual(f)
        if feat:
            X_train.append(feat)
            y_train_final.append(y_train_str[i])
        if i % 100 == 0:
            print(f"Processado {i}/{len(files_train)}...", end='\r')
            
    
    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train_final)

    # --- APLICAR CORREÇÃO DE PRECISÃO AQUI ---
    print("Aplicando simulação de float32...")
    # Forçar float32
    X_train = X_train.astype(np.float32)
    
    # 4. Treinar Scaler e Exportar svm_scaler.h
    print("\nTreinando StandardScaler...")
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    # Transformar dados de treino
    X_train_scaled = scaler.transform(X_train).astype(np.float32)
    
    print("Gerando 'svm_scaler.h'...")
    with open("svm_scaler.h", "w") as f:
        print("/* Parâmetros do StandardScaler (Baseado no Treino) */", file=f)
        print("#ifndef SVM_SCALER_H_", file=f)
        print("#define SVM_SCALER_H_", file=f)
        print(f"\n#define NUM_FEATURES {NUM_FEATURES}\n", file=f)
        print(format_c_array("SVM_SCALER_MEAN", scaler.mean_), file=f)
        print(format_c_array("SVM_SCALER_SCALE", scaler.scale_), file=f)
        print("\n#endif // SVM_SCALER_H_", file=f)
    print("✅ svm_scaler.h gerado.")

    # 5. Treinar SVMs e Exportar svm_models.h
    print("\nTreinando e exportando modelos SVM...")
    
    class_name_to_index = {name: i for i, name in enumerate(classes)}
    model_instances = []
    
    with open("svm_models.h", "w") as f:
        print("/* Parâmetros dos 10 Modelos SVM (RBF, C=10.0) */", file=f)
        print("#ifndef SVM_MODELS_H_", file=f)
        print("#define SVM_MODELS_H_", file=f)
        print(f"\n#define NUM_CLASSES {len(classes)}", file=f)
        print(f"\nstatic const int32_t svm_binary_classes[2] = {{0,1}};\n\n", file=f)
        
        print("/* Mapeamento de Classes: */", file=f)
        for name, idx in class_name_to_index.items():
            print(f"/* {idx} = {name} */", file=f)
        print("\n", file=f)

        # Loop One-vs-One
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                class1_name = classes[i]
                class2_name = classes[j]
                class1_idx = class_name_to_index[class1_name]
                class2_idx = class_name_to_index[class2_name]
                
                model_name = f"svm_model_{class1_idx}_vs_{class2_idx}"
                print(f"  Treinando {model_name} ({class1_name} vs {class2_name})...")
                
                # Filtrar dados
                mask = (y_train == class1_name) | (y_train == class2_name)
                X_pair = X_train_scaled[mask]
                y_pair = y_train[mask]
                
                # Treinar
                clf = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42, decision_function_shape='ovo')
                clf.fit(X_pair, y_pair)
                
                # Exportar
                print(format_c_svm_rbf_struct(model_name, clf), file=f)
                model_instances.append(f"&{model_name}_inst")

        # Array de ponteiros
        print("/* Array de Ponteiros */", file=f)
        print("const arm_svm_rbf_instance_f32* all_svm_models[10] = {", file=f)
        print("    " + ",\n    ".join(model_instances), file=f)
        print("};", file=f)
        print("\n#endif // SVM_MODELS_2_H_", file=f)
        
    print("✅ svm_models.h gerado.")

    # 6. Salvar Lista de Teste
    print("\nSalvando lista de arquivos de teste...")
    with open("lista_arquivos_teste_novo.txt", "w") as f:
        for path in files_test:
            f.write(f"{path}\n")
    print("✅ lista_arquivos_teste_novo.txt gerada.")

    # 7. Benchmark Python (Opcional mas útil)
    print("\n--- BENCHMARK PYTHON (No conjunto de Teste) ---")
    print("Extraindo features do teste...")
    X_test = []
    y_test_final = []
    for i, f in enumerate(files_test):
        feat = extrair_features_python_manual(f)
        if feat:
            X_test.append(feat)
            y_test_final.append(y_test_str[i])
            
    X_test = np.array(X_test, dtype=np.float32)
    X_test_scaled = scaler.transform(X_test)
    
    # Treinar um modelo 'global' para ter uma noção da acurácia esperada
    print("Treinando modelo global para benchmark...")
    clf_global = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42, decision_function_shape='ovo')
    clf_global.fit(X_train_scaled, y_train)
    
    y_pred = clf_global.predict(X_test_scaled)
    acc = accuracy_score(y_test_final, y_pred)
    
    print(f"\n>>> Acurácia Esperada na Placa: {acc*100:.2f}% <<<")
    print("(Nota: A placa usa votação One-vs-One, o resultado pode variar ligeiramente)")