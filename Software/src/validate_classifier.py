import time
import numpy as np
import argparse
import serial.tools.list_ports
import sys
import os
import serial
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dsp_utils import extrair_features_python_manual, NUM_FEATURES
from train_and_export import CAMINHO_DATASET

# ==============================================================================
# CONFIGURAÇÕES
# ==============================================================================
def configurar_serial():
    """
    Gerencia a configuração da porta serial de forma interativa ou via argumentos.
    Retorna: (porta, baudrate)
    """
    # 1. Definir argumentos de linha de comando
    parser = argparse.ArgumentParser(description='Interface Serial STM32')
    parser.add_argument('--port', '-p', type=str, help='Porta Serial (ex: COM3 ou /dev/ttyUSB0)')
    parser.add_argument('--baud', '-b', type=int, default=115200, help='Baud Rate (Padrão: 115200)')
    
    # args, unknown = parser.parse_known_args() # Útil se rodar em notebooks, senão use parse_args()
    args = parser.parse_args()

    porta_escolhida = args.port
    baud_rate = args.baud

    # 2. Se a porta não foi passada via comando, vamos procurar automaticamente
    if not porta_escolhida:
        print("\n--- Buscando dispositivos seriais... ---")
        portas_disponiveis = list(serial.tools.list_ports.comports())
        
        if len(portas_disponiveis) == 0:
            print("❌ Nenhuma porta serial encontrada!")
            print("Verifique se a placa está conectada.")
            sys.exit(1)
            
        elif len(portas_disponiveis) == 1:
            # Se só tem uma, assume que é ela (conveniência)
            print(f"✅ Único dispositivo encontrado: {portas_disponiveis[0].device}")
            porta_escolhida = portas_disponiveis[0].device
            
        else:
            # Se tem várias, lista e pede para escolher
            print("Múltiplas portas encontradas:")
            for i, p in enumerate(portas_disponiveis):
                print(f"  [{i}] {p.device} - {p.description}")
            
            while True:
                try:
                    escolha = int(input(f"Escolha a porta (0-{len(portas_disponiveis)-1}): "))
                    if 0 <= escolha < len(portas_disponiveis):
                        porta_escolhida = portas_disponiveis[escolha].device
                        break
                except ValueError:
                    pass
                print("Opção inválida.")

    print(f"🔌 Configurado: {porta_escolhida} @ {baud_rate} bps\n")
    return porta_escolhida, baud_rate

def enviar_e_receber(ser, dados_bytes):
    ser.reset_input_buffer()
    ser.write(b'S')
    start = time.time()
    recebeu_ok = False
    while (time.time() - start) < 2.0:
        if ser.in_waiting >= 2:
            if ser.read(2) == b'OK':
                recebeu_ok = True
                break
    if not recebeu_ok:
        return "ERRO_SYNC", None
    ser.write(dados_bytes)
    start = time.time()
    debug_votos = None
    while (time.time() - start) < 2.0:
        if ser.in_waiting > 0:
            try:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if "DEBUG_VOTOS:" in line:
                    debug_votos = line
                if "PREVISAO:" in line:
                    return line.split("PREVISAO:")[1].strip(), debug_votos
            except:
                pass
    return "TIMEOUT", None


def validar_classificador():
    warnings.filterwarnings('ignore')
    
    # 1. Carregar a lista que DEFINE o modelo (o que a placa tem)
    if not os.path.exists(ARQUIVO_SPLIT_ORIGINAL):
        print(f"ERRO: Arquivo de split original '{ARQUIVO_SPLIT_ORIGINAL}' não encontrado!")
        sys.exit(1)
        
    with open(ARQUIVO_SPLIT_ORIGINAL, 'r') as f:
        files_excluded_from_training = set(os.path.normpath(line.strip()) for line in f.readlines() if line.strip())

    # 2. Carregar a lista que queremos VISUALIZAR agora
    lista_para_testar = []
    if os.path.exists(ARQUIVO_SPLIT_ORIGINAL):
        print(f"Filtrando teste por: {ARQUIVO_SPLIT_ORIGINAL}")
        with open(ARQUIVO_SPLIT_ORIGINAL, 'r') as f:
            filtro_set = set(os.path.normpath(line.strip()) for line in f.readlines() if line.strip())
            # Convertemos para lista ordenada
            lista_para_testar = sorted(list(filtro_set))
    else:
        print("Filtro não encontrado, testando todo o split original.")
        lista_para_testar = sorted(list(files_excluded_from_training))

    # 3. Construir TREINO (Sempre baseado no split original!)
    print("Recriando o Cérebro da Placa (Treino)...")
    X_train = []
    y_train_labels = []
    
    classes = sorted([d for d in os.listdir(CAMINHO_DATASET) if os.path.isdir(os.path.join(CAMINHO_DATASET, d))])
    
    for cls in classes:
        pth = os.path.join(CAMINHO_DATASET, cls)
        for f in sorted(os.listdir(pth)):
            if f.endswith(".txt"):
                full_path = os.path.normpath(os.path.join(pth, f))
                
                # O segredo: Treinar apenas com o que NÃO estava no split original
                # Independentemente do que estamos a testar agora
                if full_path not in files_excluded_from_training:
                    feat = extrair_features_python_manual(full_path)
                    if feat is not None:
                        X_train.append(feat)
                        y_train_labels.append(cls)

    X_train = np.array(X_train, dtype=np.float32)
    
    # 4. Treinar
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train).astype(np.float32)
    
    clf = SVC(kernel='rbf', C=10.0, gamma="scale", decision_function_shape='ovo', random_state=42)
    clf.fit(X_train_scaled, y_train_labels)
    print("Modelo Python pronto.")

    # 5. Testar apenas a lista pedida
    print(f"Testando {len(lista_para_testar)} arquivos...")
    divergencias = 0
    total = 0
    
    try:
        ser = serial.Serial(PORTA_SERIAL, BAUD_RATE, timeout=1)
        time.sleep(2)
        
        print(f"{'ARQUIVO':<30} | {'REAL':<15} | {'PYTHON':<15} | {'PLACA':<25} | {'STATUS'}")
        print("-" * 100)
        
        for f_path in lista_para_testar:
            if not os.path.exists(f_path): continue

            nome_arquivo = os.path.basename(f_path)
            classe_real = os.path.basename(os.path.dirname(f_path))
            
            # Carregar dados
            try:
                dados_float = np.loadtxt(f_path, dtype=np.float32)
                dados_bytes = dados_float.tobytes()
            except: continue

            # Python
            feat = extrair_features_python_manual(f_path)
            feat_scaled = scaler.transform([feat]).astype(np.float32)
            pred_python = clf.predict(feat_scaled)[0]
            
            # Placa
            pred_placa_raw, debug_votos = enviar_e_receber(ser, dados_bytes)
            
            if pred_placa_raw and "ERRO" not in pred_placa_raw and "TIMEOUT" not in pred_placa_raw:
                pred_placa = pred_placa_raw.split('(')[0].strip()
            else:
                pred_placa = "FALHA"

            match = (pred_placa[0] == pred_python[0])
            status = "✅ IGUAL" if match else "❌ DIFERENTE"
            
            if not match: divergencias += 1
            total += 1
            
            print(f"{nome_arquivo:<30} | {classe_real[:15]:<15} | {pred_python[:15]:<15} | {pred_placa_raw:<25} | {status}")
            
            if not match and debug_votos:
                print(f"    └-> {debug_votos}")
            
            time.sleep(0.05)

        print("\n" + "="*60)
        print(f" RELATÓRIO FINAL")
        print("="*60)
        print(f"Total: {total}")
        print(f"Divergências: {divergencias}")
        if total > 0:
            print(f"Concordância: {((total-divergencias)/total)*100:.2f}%")
        print("="*60)
        
        ser.close()

    except Exception as e:
        print(f"Erro Serial: {e}")