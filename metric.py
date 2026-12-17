"""Aggregate fog pixel counts and image-level alarms over valid pixels.

On negative images, count alarms at one or more predicted fog pixels and at
area shares of 0.1%, 0.5%, 1%, 2%, and 5%.
"""
def counts(name, pred, label):
    valid = label != 255
    fog = label == 1
    pixels = int(valid.sum())
    if not pixels:
        raise ValueError("No valid pixels: " + name)
    return dict(image_id=name, valid_pixels=pixels, negative=int(not fog.any()),
                predicted_fog=int((valid & pred).sum()), true_fog=int(fog.sum()),
                tp=int((pred & fog).sum()), fp=int((pred & (label == 0)).sum()),
                fn=int((~pred & fog).sum()))


def summarize(rows):
    tp, fp, fn = [sum(r[k] for r in rows) for k in ("tp", "fp", "fn")]
    neg = [r for r in rows if r["negative"]]
    pos = [r for r in rows if not r["negative"]]

    def rate(n, d):
        return n / d if d else None

    def ratio(n, d):
        return dict(count=n, total=d, percent=100 * n / d if d else None)

    alarms = {"at_least_1_pixel": ratio(sum(r["predicted_fog"] > 0 for r in neg), len(neg))}
    for t in [1, 5, 10, 20, 50]:
        count = sum(r["predicted_fog"] * 1000 >= t * r["valid_pixels"] for r in neg)
        alarms[f">={t/10:g}%"] = ratio(count, len(neg))
    return dict(images=len(rows), tp=tp, fp=fp, fn=fn, fog_iou=rate(tp, tp + fp + fn),
                dice=rate(2 * tp, 2 * tp + fp + fn), precision=rate(tp, tp + fp),
                recall=rate(tp, tp + fn), negative_alarms=alarms,
                positive_rejection=ratio(sum(r["predicted_fog"] == 0 for r in pos), len(pos)))
