import random
import time
import pandas as pd
import numpy as np
from sacrebleu.metrics import CHRF
from modelo_base import traducir, tokenizer, model, device

class Gato:
    def __init__(self, num_beams, length_penalty):
        self.num_beams = num_beams
        self.length_penalty = length_penalty
        self.vel_num_beams = 0.0
        self.vel_length_penalty = 0.0
        self.fitness = float('inf')
        self.modo = "seeking" 

class CSO:
    def __init__(self, pop_size=10, max_iter=10, MR=0.3, SMP=3, SRD=0.2, CDC=1, c1=2.0):
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.MR = MR       
        self.SMP = SMP     
        self.SRD = SRD     
        self.CDC = 1       
        self.c1 = c1       
        
        self.poblacion = []
        self.mejor_gato_global = None
        self.historial_mejores = []
        
        print("Cargando datos de validación...")
        df_val = pd.read_csv("datos/final/val.tsv", sep='\t', header=None, names=['es', 'pt'])
        self.textos_val = df_val['es'].tolist()[:50]
        self.refs_val = [df_val['pt'].tolist()[:50]]
        self.chrf_metric = CHRF()

    def evaluar(self, gato):
        """Traduce el set de validación y calcula el chrF"""
        beams = int(round(gato.num_beams))
        penalty = gato.length_penalty
        
        beams = max(2, min(8, beams))
        penalty = max(0.6, min(1.4, penalty))
        
        gato.num_beams = beams
        gato.length_penalty = penalty

        traducciones = []
        batch_size = 10
        for i in range(0, len(self.textos_val), batch_size):
            batch = self.textos_val[i:i+batch_size]
            try:
               
                trad = traducir(batch, num_beams=beams, length_penalty=penalty)
                traducciones.extend(trad)
            except Exception as e:
                print(f"Error traduciendo: {e}")
                return 0.0 
        
       
        score_chrf = self.chrf_metric.corpus_score(traducciones, self.refs_val).score
        gato.fitness = score_chrf 
        return score_chrf

    def inicializar_poblacion(self):
        print("Inicializando población de gatos...")
        for _ in range(self.pop_size):
            nb = random.uniform(2, 8)
            lp = random.uniform(0.6, 1.4)
            gato = Gato(nb, lp)
            self.evaluar(gato)
            self.poblacion.append(gato)
            
        self.actualizar_mejor_global()

    def actualizar_mejor_global(self):
        mejor_actual = max(self.poblacion, key=lambda g: g.fitness)
        if self.mejor_gato_global is None or mejor_actual.fitness > self.mejor_gato_global.fitness:
            self.mejor_gato_global = Gato(mejor_actual.num_beams, mejor_actual.length_penalty)
            self.mejor_gato_global.fitness = mejor_actual.fitness

    def modo_busqueda(self, gato):
        """Exploración global mutando copias"""
        copias = []
        for _ in range(self.SMP):
            copia = Gato(gato.num_beams, gato.length_penalty)

            if random.random() < 0.5:

                copia.num_beams = copia.num_beams * (1 + random.choice([-1, 1]) * self.SRD * random.random())
            else:
  
                copia.length_penalty = copia.length_penalty * (1 + random.choice([-1, 1]) * self.SRD * random.random())
     
            copia.num_beams = max(2, min(8, copia.num_beams))
            copia.length_penalty = max(0.6, min(1.4, copia.length_penalty))
            
            self.evaluar(copia)
            copias.append(copia)
            
    
        mejor_copia = max(copias, key=lambda c: c.fitness)
        if mejor_copia.fitness > gato.fitness:
            gato.num_beams = mejor_copia.num_beams
            gato.length_penalty = mejor_copia.length_penalty
            gato.fitness = mejor_copia.fitness

    def modo_seguimiento(self, gato):
        """Explotación local actualizando velocidad y posición (tipo PSO)"""
        r1 = random.random()
        
        
        gato.vel_num_beams = gato.vel_num_beams + r1 * self.c1 * (self.mejor_gato_global.num_beams - gato.num_beams)
        
        gato.num_beams = gato.num_beams + gato.vel_num_beams

    
        gato.vel_length_penalty = gato.vel_length_penalty + r1 * self.c1 * (self.mejor_gato_global.length_penalty - gato.length_penalty)
        
        gato.length_penalty = gato.length_penalty + gato.vel_length_penalty

        gato.num_beams = max(2, min(8, gato.num_beams))
        gato.length_penalty = max(0.6, min(1.4, gato.length_penalty))
        
        self.evaluar(gato)

    def optimizar(self):
        self.inicializar_poblacion()
        self.historial_mejores.append(self.mejor_gato_global.fitness)
        
        print(f"Iteración 0 - Mejor chrF: {self.mejor_gato_global.fitness:.4f} (Beams: {self.mejor_gato_global.num_beams}, Penalty: {self.mejor_gato_global.length_penalty:.2f})")

        for iteracion in range(1, self.max_iter + 1):
        
            num_tracing = int(self.pop_size * self.MR)
            indices = list(range(self.pop_size))
            random.shuffle(indices)
            
            for i, gato in enumerate(self.poblacion):
                if i in indices[:num_tracing]:
                    gato.modo = "tracing"
                else:
                    gato.modo = "seeking"

       
            for gato in self.poblacion:
                if gato.modo == "seeking":
                    self.modo_busqueda(gato)
                else:
                    self.modo_seguimiento(gato)

            self.actualizar_mejor_global()
            self.historial_mejores.append(self.mejor_gato_global.fitness)
            
            print(f"Iteración {iteracion} - Mejor chrF: {self.mejor_gato_global.fitness:.4f} (Beams: {self.mejor_gato_global.num_beams}, Penalty: {self.mejor_gato_global.length_penalty:.2f})")

        return self.mejor_gato_global

if __name__ == "__main__":
    import csv
    import matplotlib.pyplot as plt
    
    print("Iniciando Experimento 2 (CSO con 3 semillas)...")
    semillas = [42, 123, 2024]
    
    historial_graficas = {42: [], 123: [], 2024: []}
    
    with open("resultados/exp2_historial_cso.csv", mode="w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["Ejecucion", "Semilla", "Iteracion", "Mejor_chrF", "Num_Beams", "Length_Penalty"])
        
        for idx, semilla in enumerate(semillas):
            print(f"\n--- EJECUCIÓN {idx+1} (Semilla {semilla}) ---")
            random.seed(semilla)
            np.random.seed(semilla)
            
           
            cso = CSO(pop_size=3, max_iter=4, MR=0.3, SMP=2, SRD=0.2)
            cso.textos_val = cso.textos_val[:10]
            cso.refs_val = [cso.refs_val[0][:10]]
            
            mejor = cso.optimizar()
            
            
            for iter_num, mejor_chrf in enumerate(cso.historial_mejores):
                escritor.writerow([idx+1, semilla, iter_num, round(mejor_chrf, 4), int(mejor.num_beams), round(mejor.length_penalty, 2)])
                historial_graficas[semilla].append(mejor_chrf)
            
            print(f"Terminada ejecución {idx+1}")

    print("\nGenerando gráfica de convergencia...")
    plt.figure(figsize=(8, 5))
    
    for semilla in semillas:
        iteraciones = range(len(historial_graficas[semilla]))
        plt.plot(iteraciones, historial_graficas[semilla], marker='o', label=f'Semilla {semilla}')
    
    plt.title('Convergencia de CSO - Mejor chrF en Validación')
    plt.xlabel('Iteración')
    plt.ylabel('Mejor chrF Acumulado')
    plt.legend()
    plt.grid(True)
    
    plt.savefig("resultados/grafica_convergencia_cso.png")
    print("¡Gráfica guardada en 'resultados/grafica_convergencia_cso.png'!")
    plt.show()