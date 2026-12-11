import pandas as pd
from gym_trading_env.renderer import Renderer

renderer = Renderer(render_logs_dir="render_logs")
renderer.add_line(
    name="Stop suiveur",
    function=lambda df: df.get("trailing_stop_price", pd.Series(index=df.index, dtype=float))
        .astype(object).where(lambda values: pd.notna(values), None),
    line_options={"width": 2, "color": "orange"},
)
renderer.app.config["SERVER_NAME"] = "127.0.0.1:5001"


@renderer.app.after_request
def relative_urls(response):
    # La page fournie par la bibliothèque fixe ses liens sur le port 5000.
    if response.mimetype == "text/html":
        response.set_data(response.get_data(as_text=True).replace("http://127.0.0.1:5000", ""))
    return response


if __name__ == "__main__":
    renderer.run()
