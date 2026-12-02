import pandas as pd
from sacrebleu.metrics import BLEU, CHRF
from modelo_base import traducir
import time

def evaluar_experimento_3():
    df_test = pd.read_csv("datos/final/test.tsv", sep='\t', header=None, names=['es', 'pt'])
    textos_es = df_test['es'].tolist()[:100]
    referencias = [df_test['pt'].tolist()[:100]]

    bleu_metric = BLEU()
    chrf_metric = CHRF()

    print("Cargando traducciones del modelo base...")
    df_base = pd.read_csv("resultados/exp1_traducciones_base.tsv", sep='\t')
    trad_base = df_base['pt_base'].tolist()
    
    bleu_base = bleu_metric.corpus_score(trad_base, referencias).score
    chrf_base = chrf_metric.corpus_score(trad_base, referencias).score

    print("\nTraduciendo con modelo optimizado (Beams=4, Penalty=0.60)...")
    start_time = time.time()
    trad_opt = []
    for i in range(0, len(textos_es), 16):
        trad_opt.extend(traducir(textos_es[i:i+16], num_beams=4, length_penalty=0.60))
    tiempo_opt = time.time() - start_time

    bleu_opt = bleu_metric.corpus_score(trad_opt, referencias).score
    chrf_opt = chrf_metric.corpus_score(trad_opt, referencias).score

    resultados = {
        'Modelo': ['Base (Beams=4, Penalty=1.0)', 'Optimizado (Beams=4, Penalty=0.60)'],
        'BLEU': [round(bleu_base, 2), round(bleu_opt, 2)],
        'chrF': [round(chrf_base, 2), round(chrf_opt, 2)],
        'Tiempo (s)': [175.84, round(tiempo_opt, 2)]
    }
    
    df_resultados = pd.DataFrame(resultados)
    print("\n--- RESULTADOS EXPERIMENTO 3 ---")
    print(df_resultados.to_string(index=False))
    df_resultados.to_csv("resultados/tabla_final_experimentos.csv", index=False)

    df_ejemplos = pd.DataFrame({
        'es': textos_es[:5],
        'referencia': referencias[0][:5],
        'base': trad_base[:5],
        'optimizado': trad_opt[:5]
    })
    df_ejemplos.to_csv("resultados/ejemplos_cualitativos.tsv", sep='\t', index=False)
    print("¡Experimento 3 completado!")

if __name__ == "__main__":
    evaluar_experimento_3()