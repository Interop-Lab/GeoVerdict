import torch
from geoclip import GeoCLIP


def predict_image_location_by_geoclip(image_path: str, top_k: int = 1):
    model = GeoCLIP()
    top_pred_gps, top_pred_prob = model.predict(image_path, top_k=top_k)
    if isinstance(top_pred_gps, torch.Tensor):
        top_pred_gps = top_pred_gps.cpu().tolist()  # [[lat, lon], ...]

    if isinstance(top_pred_prob, torch.Tensor):
        top_pred_prob = top_pred_prob.cpu().tolist()  # [prob, ...]

    gps_list = [(float(lat), float(lon)) for lat, lon in top_pred_gps]
    prob_list = [float(p) for p in top_pred_prob]

    return gps_list, prob_list
