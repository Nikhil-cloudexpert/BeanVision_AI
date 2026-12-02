"""Experimental sample-level visual quality summary.

The penalties below are inherited from the research prototype and are not
official coffee grading standards.
"""
from collections import Counter

DEFAULT_DEFECT_PENALTIES = {
    "good": 0, "cut": 15, "husk": 10, "immature": 20,
    "parchment": 10, "partial-black": 25, "shell": 15,
}

def get_quality_category(score):
    if score >= 90: return "Excellent visual indicators"
    if score >= 75: return "Good visual indicators"
    if score >= 60: return "Fair visual indicators"
    if score >= 40: return "Poor visual indicators"
    return "Very poor visual indicators"

def assess_quality(detections, classes, penalty_weights=None, low_confidence_threshold=0.60):
    weights = dict(DEFAULT_DEFECT_PENALTIES)
    if penalty_weights:
        weights.update(penalty_weights)
    class_counts = Counter(
        d["predicted_class"] for d in detections
        if d.get("predicted_class") in classes
    )
    counts = {name: class_counts.get(name, 0) for name in classes}
    total = sum(counts.values())
    good = counts.get("good", 0)
    defects = total - good
    if total == 0:
        return {
            "available": False,
            "message": "No valid bean classifications are available. Try a clearer image.",
            "total_detected": len(detections), "classified_beans": 0,
            "good_beans": 0, "defective_beans": 0,
            "good_percentage": None, "defect_percentage": None,
            "quality_score": None, "quality_category": "Unable to assess",
            "defect_distribution": {}, "recommendations": [
                "Check image quality and segmentation detections."
            ], "low_confidence_count": 0,
        }
    good_pct = 100.0 * good / total
    defect_pct = 100.0 * defects / total
    penalty = sum(counts[c] * float(weights.get(c, 0)) for c in classes if c != "good")
    score = round(max(0.0, min(100.0, 100.0 - penalty / total)), 1)
    distribution = {
        c: {"count": counts[c], "percentage": round(100.0 * counts[c] / total, 1)}
        for c in classes if c != "good"
    }
    nonzero = {k: v for k, v in distribution.items() if v["count"] > 0}
    common = max(nonzero, key=lambda k: nonzero[k]["count"]) if nonzero else None
    low = sum(1 for d in detections if d.get("score", 0.0) < low_confidence_threshold)
    recommendations = []
    if defects == 0:
        recommendations.append("No defects were predicted; visually verify all detections.")
    else:
        recommendations.append(f"{defect_pct:.1f}% of classified beans were predicted as defect categories.")
        if common:
            recommendations.append(f"Review {common}, the most frequent predicted defect category.")
    if low:
        recommendations.append(f"{low} low-confidence prediction(s) should be reviewed manually.")
    if good_pct < 50:
        recommendations.append("Fewer than half of classified beans were predicted as good.")
    if total < 20:
        recommendations.append("Small sample warning: this may not represent the entire batch.")
    recommendations.append("Experimental visual score only; not an official or validated coffee grade.")
    return {
        "available": True, "message": "Visual assessment calculated successfully.",
        "total_detected": len(detections), "classified_beans": total,
        "good_beans": good, "defective_beans": defects,
        "good_percentage": round(good_pct, 1), "defect_percentage": round(defect_pct, 1),
        "quality_score": score, "quality_category": get_quality_category(score),
        "most_common_defect": common, "defect_distribution": distribution,
        "recommendations": recommendations, "low_confidence_count": low,
        "scoring_method": "100 minus mean provisional defect penalty per classified bean.",
    }
