import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import time
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

model_name = "facebook/nllb-200-distilled-600M"

print(f"Cargando el modelo {model_name}... (La primera vez tardará en descargar)")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
device = "cpu"
model.to(device)

forced_bos_token_id = tokenizer.convert_tokens_to_ids("por_Latn")

def traducir(textos, num_beams=4, length_penalty=1.0):
 
    tokenizer.src_lang = "spa_Latn"
    
    inputs = tokenizer(textos, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs, 
            forced_bos_token_id=forced_bos_token_id,
            num_beams=int(num_beams), 
            length_penalty=float(length_penalty), 
            max_length=512
        )
    return tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)

def evaluar_modelo_base():
    df_test = pd.read_csv("datos/final/test.tsv", sep='\t', header=None, names=['es', 'pt'])
    textos_es = df_test['es'].tolist()[:100]
    referencias = [df_test['pt'].tolist()[:100]]

    start_time = time.time()
    traducciones = []
    for i in range(0, len(textos_es), 16):
        traducciones.extend(traducir(textos_es[i:i+16]))
    
    tiempo = time.time() - start_time
    bleu = BLEU().corpus_score(traducciones, referencias).score
    chrf = CHRF().corpus_score(traducciones, referencias).score

    print(f"BLEU: {bleu:.2f}, chrF: {chrf:.2f}, Tiempo: {tiempo:.2f}s")
    
    pd.DataFrame({'es': textos_es, 'pt_referencia': referencias[0], 'pt_base': traducciones}).to_csv("resultados/exp1_traducciones_base.tsv", sep='\t', index=False)

if __name__ == "__main__":
    evaluar_modelo_base()