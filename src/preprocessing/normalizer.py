import numpy as np



class Normalizer:
    def __init__(self, method="zscore", params=None, **kwargs):
        """
        method : 'zscore' | 'minmax' | 'acc8g'
        params : dict com valores pré-calculados (para uso em inferência)
        """
        self.method = method
        self.params = params

    def fit(self, data):
        """
        data : numpy array no formato (N, 100, 6)
               N = número de janelas
        """
        flat = data.reshape(-1, data.shape[-1])

        if self.method == "zscore":
            mean = np.mean(flat, axis=0)
            std = np.std(flat, axis=0)
            self.params = {"mean": mean, "std": std}

        elif self.method == "minmax":
            min_ = np.min(flat, axis=0)
            max_ = np.max(flat, axis=0)
            self.params = {"min": min_, "max": max_}

        elif self.method == "acc8g":
            # Não requer fit, mas armazenamos fator de escala
            g = 9.81
            self.params = {"scale": 8 * g}  # ≈ 78.48

        return self

    def transform(self, data):
        if self.method == "zscore":
            return (data - self.params["mean"]) / (self.params["std"] + 1e-8)

        elif self.method == "minmax":
            return (data - self.params["min"]) / (self.params["max"] - self.params["min"] + 1e-8)

        elif self.method == "acc8g":
            out = data.copy()
            scale = self.params["scale"]
            # Normaliza apenas os 3 primeiros canais (acc_x, acc_y, acc_z)
            out[..., :3] = out[..., :3] / scale
            return out

    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)