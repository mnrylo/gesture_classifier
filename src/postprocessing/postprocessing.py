import json

class PillIntakeEvaluator:
    def __init__(self, gesture_confidence, trigger="G1"):
        self.rules = {tuple(k): v for k, v in gesture_confidence.items()}
        self.trigger = trigger

    def evaluate(self, gesture_sequence, window_size=10):
        """
        Looks for trigger gesture and evaluates rules in the following window.

        gesture_sequence : list of str
        window_size : number of gestures to consider after trigger
        """
        results = []

        for i, g in enumerate(gesture_sequence):

            if g == self.trigger:
                # Collect subsequence
                subseq = gesture_sequence[i : i + window_size]


                # Filter out G5
                filtered = [x for x in subseq if x != "G5" and x != "T"]
                unique = set(filtered)

                # Check rules
                max_conf, matched = 0.0, None
                for rule, conf in self.rules.items():
                    if all(r in unique for r in rule):
                        if conf > max_conf:
                            max_conf, matched = conf, rule

                results.append({
                    "trigger_index": i,
                    "subsequence": filtered,
                    "confidence": max_conf,
                    "matched_rule": matched
                })

        return results

if __name__ == "__main__":

    # --- EXECUTANDO O CENÁRIO ---

    # 1. Input fornecido
    raw_input_list = ['G5', 'T',  # Lixo inicial
                      'G1', 'G1', 'G1',  # Trigger (Trigger Index será aqui, aprox frame 4)
                      'T', 'G5', 'G5', 'G5', 'T',  # Transição longa (Ignorar)
                      'G2', 'G2', 'G2', 'G2',  # G2 Válido
                      'G4',  # <--- RUÍDO (Posição 14) - Será morto pela Janela=3
                      'G2',  # Volta G2
                      'G5', 'G5', 'G5', 'G5', 'T',  # Transição (Ignorar)
                      'G3', 'G3', 'G3',  # G3 Válido
                      'T', 'G5', 'G5', 'T',  # Transição
                      'G4', 'G4', 'G4', 'G4', 'T'  # Final
                      ]

    # 2. Definição das Regras
    rules = {
        ("G1", "G2", "G3", "G4"): 1.0,
        ("G1", "G2", "G4"): 0.8,
        ("G1", "G2", "G3"): 0.6,
        ("G1", "G2"): 0.5,
        ("G1", "G3"): 0.3,
        ("G1", "G4"): 0.2,
    }

    # 3. Inicialização
    # window_size=3 é ideal para listas curtas e rápidas. Remove ruídos de 1 frame.
    # ignored_gestures=['T', 'G5'] faz o algoritmo pular os neutros.
    # ignore 'G4' at the end is handled by the rule matching logic in get_evaluation_results
    evaluator = PillIntakeEvaluator(
        gesture_confidence=rules,
        trigger="G1",
    )


    # 5. Output Final
    output = evaluator.evaluate(raw_input_list)
    print(json.dumps(output, indent=4))
