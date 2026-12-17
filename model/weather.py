"""冻结的七维气象模型，仅计算中心化对数几率。"""
import torch

FEATURES = (
    "humidity_percent", "dew_point_c", "temp_dewpoint_diff_c", "wind_speed",
    "wind_direction_sin", "wind_direction_cos", "station_pressure_hpa",
)


@torch.no_grad()
def weather_score(weather, state, observed=None):
    """weather 为 [B,7]，state 为外部训练折拟合参数，observed 为 [B,1]。"""
    if weather.ndim != 2 or weather.shape[1] != len(FEATURES):
        raise ValueError("Expected weather [B,7]")
    if state.get("status", "fitted") != "fitted":
        return weather.new_zeros((len(weather), 1), dtype=torch.float32)
    x = weather.double()
    mean, scale, coef = (x.new_tensor(state[key]).reshape(7)
                         for key in ("mean", "scale", "coef"))
    z = (x - mean) / scale
    score = (z @ coef[:, None] + state["intercept"] - state["score_center"]).float()
    valid = torch.isfinite(score)
    if observed is not None:
        valid = valid & observed.to(device=x.device, dtype=torch.bool).reshape(len(x), 1)
    return torch.where(valid, score, torch.zeros_like(score))
