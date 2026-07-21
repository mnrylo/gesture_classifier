import json
from collections import deque
from collections import Counter


class PillIntakeEvaluator:
    def __init__(self,
                 gesture_confidence: dict = None,
                 trigger_gesture: str = "G1",
                 window_size: int = 3,  # Janela pequena ajustada para a densidade da sua lista
                 consistency_threshold: int = 2,
                 ignored_gestures: list = None):
        """
        Args:
            ignored_gestures (list): Gestures that are effectively 'Neutral' or 'Transition'
                                     and should not be recorded in the sequence.
        """
        # 1. Configuration
        if gesture_confidence is None:
            gesture_confidence = {}
        self.rules = {tuple(k): v for k, v in gesture_confidence.items()}

        if ignored_gestures is None:
            self.ignored_gestures = []
        else:
            self.ignored_gestures = ignored_gestures

        self.trigger_gesture = trigger_gesture
        self.window_size = window_size
        self.consistency_threshold = consistency_threshold

        # 2. State Variables
        self.gesture_buffer = deque(maxlen=window_size)
        self.last_stabilized_gesture = None
        self.stability_counter = 0

        # 3. Recording State
        self.is_recording = False
        self.recorded_sequence = []
        self.trigger_index = -1
        self.trigger_confidence = 0.0

    def process(self, raw_prediction: str, frame_index: int):
        # A. Smoothing (Majority Voting) - ELIMINA O G4 DA POSIÇÃO 14
        self.gesture_buffer.append(raw_prediction)
        if len(self.gesture_buffer) < self.window_size:
            return

        counts = Counter(self.gesture_buffer)
        dominant_gesture, _ = counts.most_common(1)[0]

        # B. Temporal Consistency
        if dominant_gesture == self.last_stabilized_gesture:
            self.stability_counter += 1
        else:
            self.last_stabilized_gesture = dominant_gesture
            self.stability_counter = 1

        if self.stability_counter < self.consistency_threshold:
            return

        valid_gesture = self.last_stabilized_gesture

        # C. Recording Logic
        # 1. Trigger Detection
        if not self.is_recording:
            if valid_gesture == self.trigger_gesture:
                self.is_recording = True
                self.trigger_index = frame_index  # Captura o índice onde o gatilho firmou
                self.recorded_sequence.append(valid_gesture)

        # 2. Sequence Building
        else:
            # Só adiciona se:
            # a) For diferente do último gravado (evita repetição G2, G2, G2)
            # b) NÃO estiver na lista de ignorados (pula T e G5)
            if valid_gesture not in self.ignored_gestures:
                if valid_gesture != self.recorded_sequence[-1]:
                    self.recorded_sequence.append(valid_gesture)

    def evaluate(self):
        """Returns the final formatted JSON."""
        if not self.recorded_sequence:
            return []

        # Logic to find the best match in rules
        # We check if the recorded sequence STARTS with a valid rule
        # (Handling the case where G4 might appear at the very end of the recording)
        matched_rule_name = "UNKNOWN_SEQUENCE"
        clean_subsequence = []

        # Iterates through rules to see if our sequence matches/contains one
        for rule_seq, rule_name in self.rules.items():
            # Check if recorded_sequence contains the rule (simplified for this example)
            # Converting to lists for comparison
            rec_list = list(self.recorded_sequence)
            rule_list = list(rule_seq)

            # Checks if the recorded sequence matches the rule elements up to the rule length
            if rec_list[:len(rule_list)] == rule_list:
                matched_rule_name = rule_name
                clean_subsequence = rule_list  # We report the clean matched part
                break

        # Fallback if no rule matched perfectly
        if not clean_subsequence:
            clean_subsequence = self.recorded_sequence

        return [{
            "trigger_index": self.trigger_index,
            "subsequence": clean_subsequence,
            "confidence": self.rules[rule_seq],
            "matched_rule": rule_seq
        }]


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
    trigger_gesture="G1",
    window_size=3,
    consistency_threshold=2,
    ignored_gestures=['T', 'G5']
)

# 4. Processamento
for i, gesture in enumerate(raw_input_list):
    evaluator.process(gesture, frame_index=i)

# 5. Output Final
output = evaluator.evaluate()
print(json.dumps(output, indent=4))