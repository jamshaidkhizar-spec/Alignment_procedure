import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
from PIL import Image

"""
Fixed RIM & Face Alignment Helper (Dial Indicator)
- Accepts dial indicator readings at 0°, 90°, 180°, 270°
- Returns input table, explanation lines, recommendations, and a schematic (PIL image)
This version converts the plot to a PIL Image before returning to Gradio to avoid BytesIO serialization errors.
"""

def analyze_rim_face(val_0, val_90, val_180, val_270, tol=0.05):
    # Robust input handling: convert None to 0.0 and ensure floats
    try:
        v0 = 0.0 if val_0 is None else float(val_0)
        v90 = 0.0 if val_90 is None else float(val_90)
        v180 = 0.0 if val_180 is None else float(val_180)
        v270 = 0.0 if val_270 is None else float(val_270)
        tolerance = float(tol)
    except Exception as e:
        # Return error tables and a blank image instead of raising
        inputs_df = pd.DataFrame([["Error parsing inputs", str(e)]], columns=["Parameter", "Value"])
        expl_df = pd.DataFrame([["Parsing error occurred."]], columns=["Explanation"])
        rec_df = pd.DataFrame([["Cannot analyze due to input parsing error."]], columns=["Recommendation"])
        blank = Image.new("RGB", (480, 480), color="white")
        return inputs_df, expl_df, rec_df, blank

    readings = {
        "0° (Top)": v0,
        "90° (Right)": v90,
        "180° (Bottom)": v180,
        "270° (Left)": v270
    }

    vals = np.array([v0, v90, v180, v270], dtype=float)
    avg_value = float(np.mean(vals))
    max_value = float(np.max(vals))
    min_value = float(np.min(vals))
    total_runout = float(max_value - min_value)

    recommendations = []
    explanation = []
    explanation.append(f"Average reading: {avg_value:.4f}")
    explanation.append(f"Max: {max_value:.4f}, Min: {min_value:.4f}")
    explanation.append(f"Total indicator runout (TIR): {total_runout:.4f}")

    if total_runout <= tolerance:
        recommendations.append(f"Alignment is within tolerance (TIR ≤ {tolerance:.4f}) ✅")
    else:
        recommendations.append(f"Alignment OUTSIDE tolerance (TIR > {tolerance:.4f}) ⚠️")
        # Vertical axis check (0° vs 180°)
        if abs(v0 - v180) > tolerance:
            if v0 > v180:
                recommendations.append("Top reading (0°) higher than bottom (180°): reduce top or raise bottom (vertical adjustment).")
            else:
                recommendations.append("Bottom reading (180°) higher than top (0°): reduce bottom or raise top (vertical adjustment).")
        else:
            recommendations.append("Vertical axis (0°-180°) within vertical tolerance.")

        # Horizontal axis check (90° vs 270°)
        if abs(v90 - v270) > tolerance:
            if v90 > v270:
                recommendations.append("Right reading (90°) higher than left (270°): reduce right or raise left (horizontal adjustment).")
            else:
                recommendations.append("Left reading (270°) higher than right (90°): reduce left or raise right (horizontal adjustment).")
        else:
            recommendations.append("Horizontal axis (90°-270°) within horizontal tolerance.")

        # If runout pattern suggests eccentricity (one side high and opposite low)
        # compute simple vector-like offset to suggest direction
        # X component (right - left), Y component (top - bottom)
        x_comp = v90 - v270
        y_comp = v0 - v180
        if abs(x_comp) > tolerance or abs(y_comp) > tolerance:
            # Suggest move direction: negative x_comp -> move right side outward or left inward
            move_x = -x_comp  # sign convention for suggestion wording
            move_y = -y_comp
            suggestions = []
            if abs(move_x) > tolerance:
                dir_x = "right" if move_x > 0 else "left"
                suggestions.append(f"Shift assembly slightly toward the {dir_x} on the horizontal plane (~{abs(move_x):.3f} units sign-indicative).")
            if abs(move_y) > tolerance:
                dir_y = "up" if move_y > 0 else "down"
                suggestions.append(f"Shift assembly slightly {dir_y} on the vertical plane (~{abs(move_y):.3f} units sign-indicative).")
            if suggestions:
                recommendations.append("Combined adjustment suggestion: " + " ".join(suggestions))

    # Build DataFrames
    inputs_df = pd.DataFrame(list(readings.items()), columns=["Position", "Reading"])
    expl_df = pd.DataFrame([[e] for e in explanation], columns=["Explanation"])
    rec_df = pd.DataFrame([[r] for r in recommendations], columns=["Recommendation"])

    # Plot schematic (circle with points)
    fig, ax = plt.subplots(figsize=(5,5), dpi=120)
    circle = plt.Circle((0,0), 1.0, fill=False, linestyle="--", color="gray")
    ax.add_patch(circle)

    # Draw axes
    ax.plot([-1.2, 1.2], [0,0], linewidth=0.6, color="lightgray")
    ax.plot([0,0], [-1.2, 1.2], linewidth=0.6, color="lightgray")

    # Points (scaled annotation)
    pts = {
        "0° (Top)": (0, 1.0, v0),
        "90° (Right)": (1.0, 0, v90),
        "180° (Bottom)": (0, -1.0, v180),
        "270° (Left)": (-1.0, 0, v270)
    }
    for label, (x, y, val) in pts.items():
        ax.plot(x, y, 'o', markersize=10)
        ax.text(x * 1.15, y * 1.15, f"{label}\n{val:.4f}", ha='center', va='center', fontsize=9)

    # Annotate TIR and tolerance on plot
    ax.text(0, -1.1, f"TIR: {total_runout:.4f}    Tol: {tolerance:.4f}", ha='center', fontsize=9)
    ax.set_title("RIM & Face Alignment (Dial Indicator)")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.tight_layout()

    # Convert figure to PIL Image (safe for Gradio)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    pil_img = Image.open(buf).convert("RGB")
    pil_img.load()

    return inputs_df, expl_df, rec_df, pil_img


# Gradio UI
with gr.Blocks(title="RIM & Face Alignment Helper (Dial Indicator)") as demo:
    gr.Markdown("# ⚙️ RIM & Face Alignment Helper (Dial Indicator)")
    gr.Markdown("Enter dial indicator readings at 0°, 90°, 180°, 270° (units: mm or µm consistent). Set tolerance as required.")

    with gr.Row():
        with gr.Column(scale=1):
            v0 = gr.Number(value=0.0, label="0° (Top)")
            v90 = gr.Number(value=0.0, label="90° (Right)")
            v180 = gr.Number(value=0.0, label="180° (Bottom)")
            v270 = gr.Number(value=0.0, label="270° (Left)")
            tol = gr.Number(value=0.05, label="Tolerance (TIR) (same units as readings)")
            analyze_btn = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=1):
            out_plot = gr.Image(type="pil", label="Dial Indicator Diagram")

    with gr.Row():
        inputs_tbl = gr.Dataframe(headers=["Position","Reading"], label="Inputs summary", wrap=True)
        expl_tbl = gr.Dataframe(headers=["Explanation"], label="Explanation", wrap=True)
    with gr.Row():
        rec_tbl = gr.Dataframe(headers=["Recommendation"], label="Recommendations", wrap=True)

    analyze_btn.click(
        fn=analyze_rim_face,
        inputs=[v0, v90, v180, v270, tol],
        outputs=[inputs_tbl, expl_tbl, rec_tbl, out_plot]
    )

if __name__ == "__main__":
    demo.launch()
